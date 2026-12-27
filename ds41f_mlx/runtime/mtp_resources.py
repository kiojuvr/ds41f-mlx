"""Request-scoped MTP wiring lease and bounded idle wired-limit hold.

This owns only an MLX resource limit, never target or speculative state. The
native BatchGenerator retains its ordinary close/restore contract after transfer.
When `IdleWiredLimitHold` is active around request leases, `MTPWiredLimitLease`
observes `previous == recommended` and restores to `recommended` on turn end,
preventing between-turn wired-memory teardown/rewire spikes while guaranteeing
bounded TTL expiry, memory-watermark release, and clean shutdown restore.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
import re
import subprocess
import threading
from time import monotonic
from typing import Any, Callable

DEFAULT_IDLE_WIRED_HOLD_SECONDS = 300.0
MAX_IDLE_WIRED_HOLD_SECONDS = 600.0
DEFAULT_IDLE_WATERMARK_BYTES = 32 * 1024**3
DEFAULT_IDLE_CACHE_CLEAR_THRESHOLD_BYTES = 8 * 1024**3
# Empirical macOS 26.5 + M3 Ultra (290 GiB / 13 MTLResidencySets) IOGPU idle
# residency drop window is ~2.0-2.5s; a 1.0s 1-element commit (~1.6 ms, <0.2%
# duty cycle) keeps 99.9% wired with zero 2.5s re-wire spikes and zero env vars.
DEFAULT_IDLE_RESIDENCY_REFRESH_SECONDS = 1.0


class _MachVMStatistics64(ctypes.Structure):
    _fields_ = [
        ('free_count', ctypes.c_uint32),
        ('active_count', ctypes.c_uint32),
        ('inactive_count', ctypes.c_uint32),
        ('wire_count', ctypes.c_uint32),
        ('zero_fill_count', ctypes.c_uint64),
        ('reactivations', ctypes.c_uint64),
        ('pageins', ctypes.c_uint64),
        ('pageouts', ctypes.c_uint64),
        ('faults', ctypes.c_uint64),
        ('cow_faults', ctypes.c_uint64),
        ('lookups', ctypes.c_uint64),
        ('hits', ctypes.c_uint64),
        ('purges', ctypes.c_uint64),
        ('purgeable_count', ctypes.c_uint32),
        ('speculative_count', ctypes.c_uint32),
        ('decompressions', ctypes.c_uint64),
        ('compressions', ctypes.c_uint64),
        ('swapins', ctypes.c_uint64),
        ('swapouts', ctypes.c_uint64),
        ('compressor_page_count', ctypes.c_uint32),
        ('throttled_count', ctypes.c_uint32),
        ('external_page_count', ctypes.c_uint32),
        ('internal_page_count', ctypes.c_uint32),
        ('total_uncompressed_pages_in_compressor', ctypes.c_uint64),
    ]


_HOST_VM_INFO64 = 4
_HOST_VM_INFO64_COUNT = ctypes.sizeof(_MachVMStatistics64) // 4
try:
    _LIBSYSTEM = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
    _MACH_HOST_SELF = _LIBSYSTEM.mach_host_self()
    _PAGE_SIZE = int(os.sysconf('SC_PAGE_SIZE'))
except Exception:
    _LIBSYSTEM = None
    _MACH_HOST_SELF = 0
    _PAGE_SIZE = 16384


def _macos_total_memory_bytes() -> int | None:
    try:
        pages = int(os.sysconf('SC_PHYS_PAGES'))
        page_size = int(os.sysconf('SC_PAGE_SIZE'))
        if pages > 0 and page_size > 0:
            return pages * page_size
    except Exception:
        pass
    try:
        out = subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=2)
        val = int(out.strip())
        return val if val > 0 else None
    except Exception:
        return None


def default_idle_watermark_bytes() -> int:
    total = _macos_total_memory_bytes()
    if total is None:
        return DEFAULT_IDLE_WATERMARK_BYTES
    return min(DEFAULT_IDLE_WATERMARK_BYTES, max(1024**3, total // 10))


def sample_macos_free_memory_bytes() -> int | None:
    """Read-only macOS available-memory probe (~0.8 us via Mach host_statistics64)."""
    if _LIBSYSTEM is not None and _MACH_HOST_SELF:
        try:
            info = _MachVMStatistics64()
            cnt = ctypes.c_uint32(_HOST_VM_INFO64_COUNT)
            if _LIBSYSTEM.host_statistics64(
                _MACH_HOST_SELF, _HOST_VM_INFO64, ctypes.byref(info), ctypes.byref(cnt)
            ) == 0:
                avail_pages = (
                    int(info.free_count)
                    + int(info.speculative_count)
                    + int(info.inactive_count)
                    + int(info.purgeable_count)
                )
                return avail_pages * _PAGE_SIZE
        except Exception:
            pass
    try:
        out = subprocess.check_output(['vm_stat'], text=True, timeout=2)
    except Exception:
        return None
    page_match = re.search(r'page size of (\d+) bytes', out)
    page_size = int(page_match.group(1)) if page_match else 16384
    counts: dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r'^([^:]+):\s+(\d+)\.$', line.strip())
        if m:
            counts[m.group(1).strip().lower()] = int(m.group(2))
    if not counts:
        return None
    avail_pages = (
        counts.get('pages free', 0)
        + counts.get('pages speculative', 0)
        + counts.get('pages inactive', 0)
        + counts.get('pages purgeable', 0)
    )
    return avail_pages * page_size


@dataclass
class IdleWiredHoldStats:
    hits: int = 0
    colds: int = 0
    expired: int = 0
    pressured: int = 0
    forced_releases: int = 0
    releases: int = 0
    cache_clears_skipped: int = 0
    cache_clears_executed: int = 0
    residency_refreshes: int = 0


class IdleWiredLimitHold:
    """Bounded idle wired-memory residency hold (states: released/active/held/closed).

    Modeled on TensorFold's idle_residency_hold state machine, adapted to MLX's
    `mx.set_wired_limit` + `mx.clear_cache` resource lifecycle:
      - `acquire()` wires to `max_recommended_working_set_size` on cold entry or
        reuses an already-held wired reservation in O(1) without churn.
      - `release_to_idle()` keeps the wired limit held for up to `hold_seconds`
        (capped at 600s) unless available memory is below `watermark_bytes`.
      - `tick()` releases expired or memory-pressured holds, synchronizing the
        stream, restoring the original base wired limit, and invoking the
        optional forced cache-clear hook.
      - `shutdown()` deterministically restores the base wired limit on close.
    """

    def __init__(
        self,
        mx,
        stream,
        *,
        hold_seconds: float = DEFAULT_IDLE_WIRED_HOLD_SECONDS,
        watermark_bytes: int | None = None,
        clock: Callable[[], float] = monotonic,
        free_memory_fn: Callable[[], int | None] | None = None,
        on_release_clear_cache: Callable[[], None] | None = None,
    ):
        hold_f = float(hold_seconds)
        if not math.isfinite(hold_f) or hold_f < 0.0 or hold_f > MAX_IDLE_WIRED_HOLD_SECONDS:
            raise ValueError(
                f'hold_seconds must be finite and in [0, {MAX_IDLE_WIRED_HOLD_SECONDS}], got {hold_seconds!r}'
            )
        wm = default_idle_watermark_bytes() if watermark_bytes is None else int(watermark_bytes)
        if wm < 0:
            raise ValueError(f'watermark_bytes must be >= 0, got {wm}')
        self.mx = mx
        self.stream = stream
        self.hold_seconds = hold_f
        self.watermark_bytes = wm
        self._clock = clock
        self._free_memory_fn = sample_macos_free_memory_bytes if free_memory_fn is None else free_memory_fn
        self._on_release_clear_cache = on_release_clear_cache
        self._lock = threading.RLock()
        self.state = 'released'
        self._borrows = 0
        self._base_limit = None
        self._recommended = None
        self._idle_since: float | None = None
        self._deadline: float | None = None
        self._last_now: float | None = None
        self._keepalive_zero: Any = None
        self.stats = IdleWiredHoldStats()

    def _now_locked(self) -> float:
        now = float(self._clock())
        if self._last_now is not None and now < self._last_now:
            raise RuntimeError('idle wired-limit hold clock went backwards')
        self._last_now = now
        return now

    def _sample_free_bytes(self) -> int | None:
        try:
            value = self._free_memory_fn()
            return None if value is None else int(value)
        except Exception:
            return None

    def _release_wired_locked(self) -> None:
        self._keepalive_zero = None
        if self._base_limit is not None:
            self.mx.synchronize(self.stream)
            self.mx.set_wired_limit(self._base_limit)
            self._base_limit = None
        self._recommended = None
        self._idle_since = None
        self._deadline = None
        self.state = 'released'
        self.stats.releases += 1
        if self._on_release_clear_cache is not None:
            self._on_release_clear_cache()

    def refresh_residency(self) -> bool:
        """Commit a 1-element GPU no-op while held so macOS Metal keeps sets wired.

        macOS 26.5 IOGPU can drop multi-set MTLResidencySet residency after
        ~2.0-2.5s of GPU idle even with a standing requestResidency() and
        non-zero wired limit. A 1.0s 4-byte GPU command buffer commit on
        `self.stream` (~1.6 ms) re-locks all attached residency sets for the
        duration of the bounded hold and stops immediately upon TTL expiry,
        memory pressure, or shutdown.
        """
        with self._lock:
            if self.state != 'held' or self._base_limit is None:
                return False
            default_device = getattr(self.mx, 'default_device', None)
            cpu_device = getattr(self.mx, 'cpu', None)
            if callable(default_device) and cpu_device is not None:
                try:
                    if default_device() == cpu_device:
                        return False
                except Exception:
                    pass
            arr_fn = getattr(self.mx, 'array', None)
            add_fn = getattr(self.mx, 'add', None)
            eval_fn = getattr(self.mx, 'eval', None)
            uint32_dt = getattr(self.mx, 'uint32', None)
            if not (callable(arr_fn) and callable(add_fn) and callable(eval_fn) and uint32_dt is not None):
                return False
            if self._keepalive_zero is None:
                self._keepalive_zero = arr_fn([0], dtype=uint32_dt)
                eval_fn(self._keepalive_zero)
            out = add_fn(self._keepalive_zero, self._keepalive_zero, stream=self.stream)
            eval_fn(out)
            self.mx.synchronize(self.stream)
            self.stats.residency_refreshes += 1
            return True

    def acquire(self) -> None:
        with self._lock:
            if self.state == 'closed':
                raise RuntimeError('idle wired-limit hold is closed')
            if self.hold_seconds == 0.0:
                return
            self._now_locked()
            if self.state == 'active':
                self._borrows += 1
                return
            if self.state == 'held':
                self.stats.hits += 1
                self.state = 'active'
                self._borrows = 1
                self._idle_since = None
                self._deadline = None
                return
            # state == 'released'
            recommended = self.mx.device_info().get('max_recommended_working_set_size')
            if recommended is not None:
                self._base_limit = self.mx.set_wired_limit(recommended)
                self._recommended = recommended
                self.stats.colds += 1
            self.state = 'active'
            self._borrows = 1

    def release_to_idle(self, *, force: bool = False) -> None:
        with self._lock:
            if self.state == 'closed' or self.hold_seconds == 0.0:
                return
            if self._borrows > 0:
                self._borrows -= 1
            if self._borrows > 0:
                return
            if self._base_limit is None:
                self.state = 'released'
                return
            if force:
                self.stats.forced_releases += 1
                self._release_wired_locked()
                return
            now = self._now_locked()
            free_bytes = self._sample_free_bytes()
            if free_bytes is not None and free_bytes < self.watermark_bytes:
                self.stats.pressured += 1
                self._release_wired_locked()
                return
            self.state = 'held'
            self._idle_since = now
            self._deadline = now + self.hold_seconds

    def force_release(self) -> bool:
        """Immediately drop a held (idle) reservation back to the base wired limit."""
        with self._lock:
            if self.state != 'held':
                return False
            self.stats.forced_releases += 1
            self._release_wired_locked()
            return True

    def tick(self) -> bool:
        """Check TTL expiry and free-memory watermark; returns True if released."""
        with self._lock:
            if self.state != 'held':
                return False
            now = self._now_locked()
            free_bytes = self._sample_free_bytes()
            pressured = free_bytes is not None and free_bytes < self.watermark_bytes
            expired = self._deadline is not None and now >= self._deadline
            if not (pressured or expired):
                return False
            if pressured:
                self.stats.pressured += 1
            else:
                self.stats.expired += 1
            self._release_wired_locked()
            return True

    def time_until_expiry(self) -> float | None:
        with self._lock:
            if self.state != 'held' or self._deadline is None:
                return None
            now = self._now_locked()
            return max(0.0, self._deadline - now)

    def should_skip_cache_clear(
        self,
        *,
        cache_bytes: int | None = None,
        threshold_bytes: int = DEFAULT_IDLE_CACHE_CLEAR_THRESHOLD_BYTES,
    ) -> bool:
        """True when Metal allocator pool should stay warm between back-to-back turns."""
        with self._lock:
            if self.hold_seconds == 0.0 or self.state not in ('active', 'held'):
                return False
            free_bytes = self._sample_free_bytes()
            if free_bytes is not None and free_bytes < self.watermark_bytes:
                return False
            if cache_bytes is None:
                getter = getattr(self.mx, 'get_cache_memory', None)
                if callable(getter):
                    try:
                        cache_bytes = int(getter())
                    except Exception:
                        cache_bytes = None
            if cache_bytes is not None and cache_bytes >= int(threshold_bytes):
                return False
            return True

    def shutdown(self) -> None:
        with self._lock:
            if self.state == 'closed':
                return
            self._borrows = 0
            if self._base_limit is not None:
                self._release_wired_locked()
            self.state = 'closed'

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                'state': self.state,
                'hold_seconds': self.hold_seconds,
                'watermark_bytes': self.watermark_bytes,
                'borrows': self._borrows,
                'recommended_limit': self._recommended,
                'base_limit': self._base_limit,
                'stats': {
                    'hits': self.stats.hits,
                    'colds': self.stats.colds,
                    'expired': self.stats.expired,
                    'pressured': self.stats.pressured,
                    'forced_releases': self.stats.forced_releases,
                    'releases': self.stats.releases,
                    'cache_clears_skipped': self.stats.cache_clears_skipped,
                    'cache_clears_executed': self.stats.cache_clears_executed,
                    'residency_refreshes': self.stats.residency_refreshes,
                },
            }


class MTPWiredLimitLease:
    def __init__(self, mx, stream):
        self.mx, self.stream = mx, stream
        self.previous = None
        self.limit = None
        self.transferred = False

    def __enter__(self):
        self.limit = self.mx.device_info().get('max_recommended_working_set_size')
        if self.limit is not None:
            self.previous = self.mx.set_wired_limit(self.limit)
        return self

    def transfer_to(self, generator):
        if self.transferred:
            raise RuntimeError('MTP wired-limit lease already transferred')
        if self.limit is not None:
            # The ordinary native constructor re-acquires the same limit.
            # Its close must restore our original limit, not the nested value.
            if generator._old_wired_limit != self.limit:
                # Dispose the newly constructed empty generator before the
                # lease restores its original limit. A deferred finalizer must
                # not later restore the mismatched nested limit over that value.
                generator.close()
                raise RuntimeError('MTP generator wired-limit acquisition mismatch')
            generator._old_wired_limit = self.previous
        self.transferred = True

    def __exit__(self, *_):
        if not self.transferred and self.previous is not None:
            self.mx.synchronize(self.stream)
            self.mx.set_wired_limit(self.previous)
            self.previous = None
