"""W1-1 unit tests: IdleWiredLimitHold state machine, MTPWiredLimitLease nesting, and smart clear_mlx_cache."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from ds41f_mlx.runtime.mtp_resources import (
    DEFAULT_IDLE_CACHE_CLEAR_THRESHOLD_BYTES,
    MAX_IDLE_WIRED_HOLD_SECONDS,
    IdleWiredLimitHold,
    MTPWiredLimitLease,
)


class _FakeMX:
    def __init__(self, *, recommended=400 * 1024**3, initial=0, cache_bytes=1 * 1024**3):
        self.recommended = recommended
        self.limit = initial
        self.cache_bytes = cache_bytes
        self.calls: list[tuple] = []

    def device_info(self):
        return {'max_recommended_working_set_size': self.recommended}

    def set_wired_limit(self, value):
        prev = self.limit
        self.calls.append(('set', value))
        self.limit = value
        return prev

    def synchronize(self, stream):
        self.calls.append(('sync', stream))

    def get_cache_memory(self):
        return self.cache_bytes

    def clear_cache(self):
        self.calls.append(('clear_cache',))
        self.cache_bytes = 0


class _FakeClock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_w1_1_hold_eliminates_between_turn_wired_teardown_with_native_lease():
    mx = _FakeMX(recommended=100, initial=7)
    clk = _FakeClock(10.0)
    clears = []
    hold = IdleWiredLimitHold(
        mx,
        'generation',
        hold_seconds=300.0,
        watermark_bytes=32 * 1024**3,
        clock=clk,
        free_memory_fn=lambda: 120 * 1024**3,
        on_release_clear_cache=lambda: clears.append('cleared'),
    )

    # Turn 1: cold acquire -> MTPWiredLimitLease -> BatchGenerator transfer & close -> release_to_idle
    hold.acquire()
    assert hold.state == 'active'
    assert mx.limit == 100
    assert hold.stats.colds == 1 and hold.stats.hits == 0

    with MTPWiredLimitLease(mx, 'generation') as lease:
        gen = SimpleNamespace(_old_wired_limit=mx.set_wired_limit(100))
        lease.transfer_to(gen)
        # Because hold already raised limit to 100, lease captured previous=100!
        assert gen._old_wired_limit == 100
    # BatchGenerator.close() restores gen._old_wired_limit (= 100, NOT 7!)
    mx.synchronize('generation')
    mx.set_wired_limit(gen._old_wired_limit)
    assert mx.limit == 100

    hold.release_to_idle()
    assert hold.state == 'held'
    assert mx.limit == 100
    assert not clears
    # Never dropped back to base limit 7 between turns.
    assert ('set', 7) not in mx.calls

    # 60s idle gap (< 300s) -> tick does NOT expire; Turn 2 reuses held residency as a warm hit!
    clk.advance(60.0)
    assert hold.tick() is False
    assert hold.state == 'held'

    hold.acquire()
    assert hold.state == 'active'
    assert hold.stats.colds == 1 and hold.stats.hits == 1
    assert mx.limit == 100

    hold.release_to_idle()
    assert hold.state == 'held'

    # Advance past 300s TTL -> tick releases wired limit back to 7 and invokes forced clear_cache!
    clk.advance(299.0)
    assert hold.tick() is False
    clk.advance(1.0)
    assert hold.tick() is True
    assert hold.state == 'released'
    assert mx.limit == 7
    assert hold.stats.expired == 1 and hold.stats.releases == 1
    assert clears == ['cleared']

    # Turn 3 after expiry re-acquires cleanly as cold #2
    hold.acquire()
    assert hold.state == 'active'
    assert hold.stats.colds == 2
    assert mx.limit == 100

    hold.shutdown()
    assert hold.state == 'closed'
    assert mx.limit == 7
    assert len(clears) == 2
    # Idempotent second shutdown
    hold.shutdown()
    assert len(clears) == 2
    with pytest.raises(RuntimeError, match='closed'):
        hold.acquire()


def test_w1_1_memory_watermark_pressure_releases_immediately_and_on_tick():
    mx = _FakeMX(recommended=100, initial=0)
    clk = _FakeClock(50.0)
    free_mem = [100 * 1024**3]
    clears = []
    hold = IdleWiredLimitHold(
        mx,
        'generation',
        hold_seconds=300.0,
        watermark_bytes=32 * 1024**3,
        clock=clk,
        free_memory_fn=lambda: free_mem[0],
        on_release_clear_cache=lambda: clears.append(1),
    )

    # Case 1: pressure already present on release_to_idle -> immediate release, never enters held
    hold.acquire()
    free_mem[0] = 20 * 1024**3
    hold.release_to_idle()
    assert hold.state == 'released'
    assert mx.limit == 0
    assert hold.stats.pressured == 1
    assert len(clears) == 1

    # Case 2: healthy on release_to_idle, then drops below watermark before TTL -> tick releases immediately
    free_mem[0] = 80 * 1024**3
    hold.acquire()
    hold.release_to_idle()
    assert hold.state == 'held'
    clk.advance(5.0)
    free_mem[0] = 16 * 1024**3
    assert hold.tick() is True
    assert hold.state == 'released'
    assert mx.limit == 0
    assert hold.stats.pressured == 2
    assert len(clears) == 2


def test_w1_1_cache_clear_skip_policy_and_force_override():
    mx = _FakeMX(recommended=100, initial=0, cache_bytes=2 * 1024**3)
    clk = _FakeClock(1.0)
    free_mem = [96 * 1024**3]
    hold = IdleWiredLimitHold(
        mx,
        'generation',
        hold_seconds=300.0,
        watermark_bytes=32 * 1024**3,
        clock=clk,
        free_memory_fn=lambda: free_mem[0],
    )

    # Released -> do NOT skip cache clear
    assert hold.should_skip_cache_clear() is False

    # Held + healthy + cache 2 GiB (< 8 GiB threshold) -> skip cache clear!
    hold.acquire()
    hold.release_to_idle()
    assert hold.should_skip_cache_clear() is True

    # Cache grows to >= 8 GiB -> do NOT skip cache clear!
    mx.cache_bytes = DEFAULT_IDLE_CACHE_CLEAR_THRESHOLD_BYTES
    assert hold.should_skip_cache_clear() is False

    # Cache drops back to 1 GiB, but free RAM drops below watermark -> do NOT skip!
    mx.cache_bytes = 1 * 1024**3
    free_mem[0] = 10 * 1024**3
    assert hold.should_skip_cache_clear() is False


def test_w1_1_options_validation_disabled_mode_and_clock_guard():
    mx = _FakeMX(recommended=100, initial=0)
    clk = _FakeClock(100.0)

    for bad in (-1.0, MAX_IDLE_WIRED_HOLD_SECONDS + 1.0, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='hold_seconds'):
            IdleWiredLimitHold(mx, 'generation', hold_seconds=bad)

    with pytest.raises(ValueError, match='watermark_bytes'):
        IdleWiredLimitHold(mx, 'generation', watermark_bytes=-1)

    # hold_seconds=0.0 disables idle hold cleanly (no-op)
    disabled = IdleWiredLimitHold(mx, 'generation', hold_seconds=0.0, clock=clk)
    disabled.acquire()
    disabled.release_to_idle()
    assert disabled.state == 'released'
    assert not mx.calls
    assert disabled.should_skip_cache_clear() is False

    # Monotonic clock regression fails closed
    hold = IdleWiredLimitHold(mx, 'generation', hold_seconds=60.0, clock=clk, free_memory_fn=lambda: 100 * 1024**3)
    hold.acquire()
    hold.release_to_idle()
    clk.t = 50.0
    with pytest.raises(RuntimeError, match='clock went backwards'):
        hold.tick()


def test_w1_1_force_release_on_fatal_error():
    mx = _FakeMX(recommended=100, initial=0)
    clk = _FakeClock(10.0)
    clears = []
    hold = IdleWiredLimitHold(
        mx,
        'generation',
        hold_seconds=300.0,
        watermark_bytes=32 * 1024**3,
        clock=clk,
        free_memory_fn=lambda: 100 * 1024**3,
        on_release_clear_cache=lambda: clears.append(1),
    )
    hold.acquire()
    hold.release_to_idle(force=True)
    assert hold.state == 'released'
    assert mx.limit == 0
    assert hold.stats.forced_releases == 1
    assert len(clears) == 1
