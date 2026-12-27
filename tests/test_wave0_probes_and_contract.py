"""Wave 0 unit tests: W0-1 idle TTFT probe, W0-2 startup timings, W0-3 5-gate kernel contract."""
from __future__ import annotations

import hashlib
import logging
import sys
import types

import numpy as np
import pytest

from tests._kernel_contract import (
    _bf16_chain_sum,
    _fp16_chain_sum,
    gate_batch_invariance,
    gate_fp32_accumulation,
    gate_nonfinite,
    gate_repeat_and_aliasing,
    gate_tile_edges,
    tile_edge_sizes,
)
from tools import probe_idle_ttft


# ---------------------------------------------------------------------------
# W0-1: Standalone Idle-Gap Warm TTFT Probe
# ---------------------------------------------------------------------------


def test_w0_1_idle_probe_happy_path_and_markdown_table():
    sleeps: list[float] = []
    ttfts = iter([420.0, 28.5, 31.0, 29.5])
    cached = iter([0, 32000, 32000, 32000])
    wired = iter([320.0, 355.0, 355.0, 355.0, 355.0, 355.0, 355.0])
    digest = hashlib.sha256(b"deterministic-sse").hexdigest()

    def fake_request(base_url, model, messages, *, max_tokens=32, timeout_s=300.0):
        return {
            "ttft_ms": next(ttfts),
            "elapsed_ms": 150.0,
            "prompt_tokens": 32064,
            "cached_tokens": next(cached),
            "completion_tokens": max_tokens,
            "finish_reason": "stop",
            "saw_done": True,
            "output_sha256": digest,
        }

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    def fake_mem() -> dict:
        return {"available": True, "wired_gib": next(wired), "free_gib": 120.0}

    report = probe_idle_ttft.run_idle_probe(
        base_url="http://127.0.0.1:8000",
        model="deepseek-v4.1-flash",
        messages=[{"role": "user", "content": "hello"}],
        gaps_s=[0, 15, 60],
        max_tokens=16,
        request_fn=fake_request,
        sleep_fn=fake_sleep,
        memory_fn=fake_mem,
    )

    assert sleeps == [15.0, 60.0]
    assert report["summary"]["all_sse_exact"] is True
    assert report["summary"]["all_warm_cache_hit"] is True
    assert report["summary"]["baseline_0s_ttft_ms"] == 28.5
    assert report["summary"]["max_gap_ttft_ms"] == 31.0
    assert [t["delta_vs_0s_ms"] for t in report["trials"]] == [0.0, 2.5, 1.0]

    md = probe_idle_ttft.format_markdown_table(report)
    assert "| 0.0 | 28.50 | +0.00 | 32000 / 32064 | 355.0 | 355.0 | PASS |" in md
    assert "| 60.0 | 29.50 | +1.00 | 32000 / 32064 | 355.0 | 355.0 | PASS |" in md


def test_w0_1_idle_probe_detects_sse_drift_and_cache_miss():
    digests = iter(["aaa", "aaa", "bbb"])
    cached = iter([0, 1000, 0])

    def fake_request(*args, **kwargs):
        return {
            "ttft_ms": 50.0,
            "elapsed_ms": 100.0,
            "prompt_tokens": 1024,
            "cached_tokens": next(cached),
            "completion_tokens": 8,
            "finish_reason": "stop",
            "saw_done": True,
            "output_sha256": next(digests),
        }

    report = probe_idle_ttft.run_idle_probe(
        base_url="http://127.0.0.1:8000",
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        gaps_s=[0, 15],
        request_fn=fake_request,
        sleep_fn=lambda _: None,
        memory_fn=lambda: {"available": False},
    )
    assert report["summary"]["all_sse_exact"] is False
    assert report["summary"]["all_warm_cache_hit"] is False
    assert report["trials"][0]["sse_exact"] is True
    assert report["trials"][1]["sse_exact"] is False
    assert report["trials"][1]["cache_hit"] is False


def test_w0_1_idle_probe_prime_failure_raises_and_synthetic_fallback():
    msgs = probe_idle_ttft.build_default_messages(None, "nonexistent", synthetic_repeat=2)
    assert len(msgs) == 1 and "verify_invariant" in msgs[0]["content"]

    with pytest.raises(RuntimeError, match="Prime request failed"):
        probe_idle_ttft.run_idle_probe(
            base_url="http://127.0.0.1:8000",
            model="m",
            messages=msgs,
            gaps_s=[0],
            request_fn=lambda *a, **kw: {"saw_done": False, "ttft_ms": None, "output_sha256": ""},
            sleep_fn=lambda _: None,
            memory_fn=lambda: {"available": False},
        )


# ---------------------------------------------------------------------------
# W0-2: Startup Timing Breakdown Logging
# ---------------------------------------------------------------------------


def test_w0_2_startup_load_timings_recorded_and_idempotent(monkeypatch, caplog):
    from ds41f_mlx.serving import capacity
    from ds41f_mlx.serving.internal_mtp import InternalMTPQualificationBackend

    load_calls = []

    class FakeLM:
        def __init__(self):
            self.configured = []
            self._p7_enable_overlap = False

        def configure_mtp(self, enabled, depth, **kwargs):
            self.configured.append((enabled, depth, kwargs))

    class FakeModel:
        def __init__(self):
            self.language_model = FakeLM()
            self._ds41_load_timings = {"io_read_s": 1.25, "moe_pack_s": 0.75}

    def fake_load(checkpoint, preserve_mtp=True, engram_ssd_offload=True):
        load_calls.append((checkpoint, preserve_mtp, engram_ssd_offload))
        return FakeModel(), object()

    # Inject lightweight stub modules before importing ProductionMTPBackend so
    # this test runs cleanly even in headless CPU-only environments without Metal.
    fake_omlx = types.ModuleType("omlx")
    fake_sched = types.ModuleType("omlx.scheduler")
    fake_sched.Scheduler = object
    fake_sched.SchedulerConfig = object
    fake_sched.SchedulerOutput = object
    fake_req = types.ModuleType("omlx.request")
    fake_req.Request = object
    fake_req.RequestOutput = object
    fake_req.RequestStatus = object
    fake_req.SamplingParams = object
    fake_patches = types.ModuleType("omlx.patches")
    fake_dsv41 = types.ModuleType("omlx.patches.deepseek_v41")
    fake_loading = types.ModuleType("omlx.patches.deepseek_v41.loading")
    fake_loading.load = fake_load
    fake_mtp = types.ModuleType("omlx.patches.mlx_lm_mtp")
    fake_bg = types.ModuleType("omlx.patches.mlx_lm_mtp.batch_generator")
    fake_bg.apply = lambda: True
    fake_rb = types.ModuleType("omlx.patches.mlx_lm_mtp.cache_rollback")
    fake_rb.apply = lambda: True
    fake_mtp.batch_generator = fake_bg
    fake_mtp.cache_rollback = fake_rb

    stubs = {
        "omlx.patches.deepseek_v41.loading": fake_loading,
        "omlx.patches.mlx_lm_mtp": fake_mtp,
        "omlx.patches.mlx_lm_mtp.batch_generator": fake_bg,
        "omlx.patches.mlx_lm_mtp.cache_rollback": fake_rb,
    }
    try:
        from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    except ImportError:
        stubs.update(
            {
                "omlx": fake_omlx,
                "omlx.scheduler": fake_sched,
                "omlx.request": fake_req,
                "omlx.patches": fake_patches,
                "omlx.patches.deepseek_v41": fake_dsv41,
            }
        )
        for name, mod in stubs.items():
            monkeypatch.setitem(sys.modules, name, mod)
        from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
        monkeypatch.delitem(sys.modules, "ds41f_mlx.serving.production_mtp", raising=False)
    else:
        for name, mod in stubs.items():
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setitem(sys.modules, "omlx.scheduler", fake_sched)

    monkeypatch.setattr(capacity, "freeze_checkpoint_config", lambda cp: None)

    backend = object.__new__(ProductionMTPBackend)
    backend._model = None
    backend._execution_tokenizer = None
    backend.checkpoint = "/fake/checkpoint"
    backend.decode_pipeline = None
    backend.load_timings = None

    with caplog.at_level(logging.INFO, logger="ds41f.operator.startup"):
        backend.load()
        backend.load()  # must be idempotent early-return

    assert len(load_calls) == 1
    assert backend.load_timings is not None
    for key in (
        "patch_apply_s",
        "omlx_load_s",
        "configure_mtp_s",
        "freeze_config_s",
        "decode_pipeline_install_s",
        "total_load_s",
        "omlx_io_read_s",
        "omlx_moe_pack_s",
    ):
        assert key in backend.load_timings, f"missing timing key: {key}"
        assert backend.load_timings[key] >= 0.0
    assert backend.load_timings["omlx_io_read_s"] == 1.25
    assert backend.load_timings["omlx_moe_pack_s"] == 0.75
    assert any("ProductionMTP load breakdown" in rec.message for rec in caplog.records)
    assert isinstance(backend, InternalMTPQualificationBackend)


# ---------------------------------------------------------------------------
# W0-3: 5-Gate Kernel Contract + Planted Failing Controls
# ---------------------------------------------------------------------------


def test_w0_3_gate1_nonfinite_pass_and_planted_control():
    good_fn = lambda x: x * np.float32(2.0) + np.float32(1.0)
    ref_fn = lambda x: x * 2.0 + 1.0
    gate_nonfinite(good_fn, ref_fn, width=64)

    # Planted control: silently turns NaN into 0.0 (similar to careless fmax/nan_to_num).
    bad_fn = lambda x: np.nan_to_num(x, nan=0.0, posinf=np.inf, neginf=-np.inf) * np.float32(2.0) + np.float32(1.0)
    with pytest.raises(AssertionError, match="NaN mask mismatch"):
        gate_nonfinite(bad_fn, ref_fn, width=64)


def test_w0_3_gate2_repeat_and_aliasing_pass_and_planted_controls():
    x = np.arange(32, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, 32, dtype=np.float32)

    out = gate_repeat_and_aliasing(lambda a, b: a + b, (x, y), repeats=5)
    assert np.array_equal(out, x + y)

    # Planted control A: nondeterministic output between runs.
    counter = {"n": 0}

    def nondet(a, b):
        counter["n"] += 1
        return a + b + np.float32(counter["n"] * 1e-6)

    with pytest.raises(AssertionError, match="nondeterministic"):
        gate_repeat_and_aliasing(nondet, (x.copy(), y.copy()), repeats=5)

    # Planted control B: mutates input array in place.
    def mutating(a, b):
        a[0] += np.float32(1.0)
        return a + b

    with pytest.raises(AssertionError, match="buffer mutated"):
        gate_repeat_and_aliasing(mutating, (x.copy(), y.copy()), repeats=5)


def test_w0_3_gate3_tile_edges_pass_and_planted_control():
    sizes = tile_edge_sizes(min_size=1, tile=64, step=1, max_size=129)
    assert sizes == [1, 63, 64, 65, 129]

    good_fn = lambda x: np.sum(x.astype(np.float32), axis=-1)
    ref_fn = lambda x: np.sum(x, axis=-1)
    gate_tile_edges(good_fn, ref_fn, sizes=sizes, abs_tol=1e-4, rel_tol=1e-4)

    # Planted control: drops tail elements beyond floor(N / 64) * 64.
    def tail_dropping(x):
        full = (x.shape[-1] // 64) * 64
        if full == 0:
            return np.zeros((x.shape[0],), dtype=np.float32)
        return np.sum(x[:, :full].astype(np.float32), axis=-1)

    with pytest.raises(AssertionError):
        gate_tile_edges(tail_dropping, ref_fn, sizes=sizes, abs_tol=1e-4, rel_tol=1e-4)


def test_w0_3_gate4_fp32_accumulation_pass_and_planted_controls():
    # Good FP32 accumulator passes.
    gate_fp32_accumulation(lambda a, b: np.sum(a.astype(np.float32) * b.astype(np.float32), dtype=np.float32))

    # Planted control A: BF16 accumulator MUST fail Gate 4.
    with pytest.raises(AssertionError, match="FP32 accumulation failed"):
        gate_fp32_accumulation(lambda a, b: _bf16_chain_sum(a * b))

    # Planted control B: FP16 accumulator overflows and MUST fail Gate 4.
    with pytest.raises(AssertionError):
        gate_fp32_accumulation(lambda a, b: _fp16_chain_sum(a * b))


def test_w0_3_gate5_batch_invariance_pass_and_planted_control():
    good_fn = lambda x: np.sum(x * x, axis=-1, keepdims=True)
    gate_batch_invariance(good_fn, width=64, batch_sizes=(1, 2, 3, 5, 8, 12, 16))

    # Planted control: mixes cross-row mean (batch-dependent reduction).
    bad_fn = lambda x: np.sum(x * x, axis=-1, keepdims=True) + np.mean(x, axis=0, keepdims=True)[:, :1]
    with pytest.raises(AssertionError, match="batch-invariance violation"):
        gate_batch_invariance(bad_fn, width=64, batch_sizes=(1, 2, 3, 5))
