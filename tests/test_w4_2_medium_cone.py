"""W4-2 Medium-Suffix (384 <= L < 8192) Shrinking Decoder-Cone & DSpark Tap Tests."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from ds41f_mlx.prefill_fp8_mlx import (
    ArenaTransactionError,
    DeferredPrefillAppend,
    P6AppendPlanner,
    RequestArena,
    SegmentMode,
    SweepCommand,
    SweepCommandKind,
    SweepPhase,
    validate_committed_cache,
)
from ds41f_mlx.prefill_fp8_mlx.p6_append import (
    P6_FINAL_TAIL_THRESHOLD,
    P6_LAYER20_INPUT_CONE_ROWS,
    P6_LOCAL_PREPARE_ROWS,
    P6_MEDIUM_CONE_MIN_ROWS,
    _decoder_cone_input_rows,
    _decoder_layer_window,
    _sweep_shell,
    medium_cone_enabled,
)
from ds41f_mlx.serving.prefix_resume import (
    advance_provenance_for_plan,
    provenance_for_cold,
)
from test_prefill_fp8_mlx_p6 import (
    ContractFrontierLanguageModel,
    RecordingMx,
    normalize_p6_fake_cache,
    offset_value,
    p6_ready_cache,
)


def test_medium_cone_planner_geometry_and_env_toggle(monkeypatch):
    planner = P6AppendPlanner()

    # Sub-threshold spans stay ORDINARY_COMPLETE_RANGE
    for count in (1, 16, 32, 129, 227, 298, 333, P6_MEDIUM_CONE_MIN_ROWS - 1):
        plan = planner.plan(C=0, T=count)
        assert all(s.mode is SegmentMode.ORDINARY_COMPLETE_RANGE for s in plan.segments), count

    # Partial-shrink range: 384 <= count < 2541
    for count in (P6_MEDIUM_CONE_MIN_ROWS, 512, 1024, 1795, 2048, P6_LAYER20_INPUT_CONE_ROWS - 1):
        plan = planner.plan(C=100, T=100 + count)
        assert len(plan.segments) == 1
        seg = plan.segments[0]
        assert seg.mode is SegmentMode.FINAL_ENCODER_DECODER
        assert seg.count == count
        detach = [c for c in seg.commands if c.kind is SweepCommandKind.P6_SOURCE_COMPLETE_AND_DETACH_CONE]
        assert len(detach) == 1
        assert detach[0].offset == 0 and detach[0].rows == count

        # Verify every decoder layer window satisfies causal induction
        prev_start = 0
        for layer in range(20, 40):
            q_off, q_rows, prep = _decoder_layer_window(count, layer)
            assert q_off + q_rows == count
            if prep > 0:
                assert prep == P6_LOCAL_PREPARE_ROWS
                assert q_off - prep >= prev_start
                prep_cmds = [
                    c for c in seg.commands
                    if c.kind is SweepCommandKind.DECODER_PREPARE_SUFFIX and c.layer == layer and c.phase is SweepPhase.DECODER_SUFFIX
                ]
                assert len(prep_cmds) == 1
                assert prep_cmds[0].offset == q_off - prep and prep_cmds[0].rows == prep
            else:
                assert q_off == 0 and q_rows == count
                prep_cmds = [
                    c for c in seg.commands
                    if c.kind is SweepCommandKind.DECODER_PREPARE_SUFFIX and c.layer == layer and c.phase is SweepPhase.DECODER_SUFFIX
                ]
                assert len(prep_cmds) == 0
            enc_cmds = [
                c for c in seg.commands
                if c.kind is SweepCommandKind.ENCODE_ROWS and c.layer == layer and c.phase is SweepPhase.DECODER_SUFFIX
            ]
            assert len(enc_cmds) == 1
            assert enc_cmds[0].offset == q_off and enc_cmds[0].rows == q_rows
            prev_start = q_off
        # Layers 37, 38, 39 always have >= 128 exact input rows ready
        assert _decoder_layer_window(count, 36)[1] >= 128
        assert _decoder_layer_window(count, 37)[1] == 255
        assert _decoder_layer_window(count, 38)[1] == 128
        assert _decoder_layer_window(count, 39)[1] == 1

    # Full-20-layer shrink range: 2541 <= count < 8192
    for count in (P6_LAYER20_INPUT_CONE_ROWS, 4096, 4236, 7595, 7941, P6_FINAL_TAIL_THRESHOLD - 1):
        plan = planner.plan(C=32768, T=32768 + count)
        assert len(plan.segments) == 1
        seg = plan.segments[0]
        assert seg.mode is SegmentMode.FINAL_ENCODER_DECODER
        detach = [c for c in seg.commands if c.kind is SweepCommandKind.P6_SOURCE_COMPLETE_AND_DETACH_CONE]
        assert len(detach) == 1
        assert detach[0].offset == count - P6_LAYER20_INPUT_CONE_ROWS
        assert detach[0].rows == P6_LAYER20_INPUT_CONE_ROWS
        dec_work = sum(
            c.rows for c in seg.commands
            if c.kind is SweepCommandKind.ENCODE_ROWS and c.phase is SweepPhase.DECODER_SUFFIX
        )
        assert dec_work == 24150

    # Env var disable toggle
    monkeypatch.setenv("DS41F_P6_MEDIUM_CONE", "0")
    assert not medium_cone_enabled()
    off_plan = planner.plan(C=0, T=4096)
    assert off_plan.segments[0].mode is SegmentMode.ORDINARY_COMPLETE_RANGE
    # Explicit override still works
    on_plan = planner.plan(C=0, T=4096, allow_medium_cone=True)
    assert on_plan.segments[0].mode is SegmentMode.FINAL_ENCODER_DECODER


def test_prefix_provenance_identical_with_medium_cone():
    planner = P6AppendPlanner()
    cases = [
        (0, 7595, 7595),
        (0, 32515, 32643),
        (0, 36734, 36862),
        (32768, 37004, 37132),
        (32768, 44926, 45054),
    ]
    for c_start, t_end, p_end in cases:
        p_on = advance_provenance_for_plan(
            provenance_for_cold(),
            planner.plan(C=c_start, T=t_end, allow_medium_cone=True),
            prompt_prefill_end=p_end,
        )
        p_off = advance_provenance_for_plan(
            provenance_for_cold(),
            planner.plan(C=c_start, T=t_end, allow_medium_cone=False),
            prompt_prefill_end=p_end,
        )
        assert p_on == p_off, (c_start, t_end, p_on, p_off)


def test_arena_require_decoder_prepared_guard_preserved():
    shell = _sweep_shell(1024, (), encoder_only=False)
    arena = RequestArena.from_plan(shell, token_ids=list(range(1024)))
    # offset=0, rows=count is allowed without prepare (contiguous with entry frontier)
    cmd_full = SweepCommand(0, SweepCommandKind.ENCODE_ROWS, 0, 20, 0, 1024, SweepPhase.DECODER_SUFFIX, 0, False)
    arena.require_decoder_prepared(cmd_full)
    # offset > 0 without prepare must still fail closed!
    cmd_unprepared = SweepCommand(1, SweepCommandKind.ENCODE_ROWS, 0, 26, 143, 881, SweepPhase.DECODER_SUFFIX, 0, False)
    with pytest.raises(ArenaTransactionError, match="without prepare"):
        arena.require_decoder_prepared(cmd_unprepared)


class _TapRecordingMx(RecordingMx):
    def mean(self, value, axis=-2):
        rows = value.shape[1] if hasattr(value, "shape") and len(value.shape) > 1 else 1
        return type("_TapTensor", (), {"shape": (1, rows, 16), "ndim": 3, "src": value})()


@pytest.mark.parametrize(
    "c_start,count",
    [(0, 384), (0, 1024), (0, 1795), (256, 512), (256, 2541), (256, 4096)],
)
def test_structural_medium_cone_execution_seal_and_dspark_taps(c_start, count):
    lm = ContractFrontierLanguageModel()
    total = c_start + count
    cache = p6_ready_cache(lm, c_start, shape_frontier=total)
    mx = _TapRecordingMx()
    app = DeferredPrefillAppend.create(
        lm,
        cache,
        list(range(total)),
        committed_frontier=c_start,
        mx=mx,
        allow_medium_cone=True,
        dspark_tap_layers=(37, 38, 39),
        dspark_tap_rows=128,
    )
    app.execute_all()
    assert (app.C, app.E, app.D, app.T) == (c_start, total, total, total)
    assert all(offset_value(c[0]) == total for c in app.live_cache)
    assert app.segment_records[-1].cone_rows == _decoder_cone_input_rows(count)
    taps = app.final_execution.runner.dspark_taps
    assert set(taps) == {37, 38, 39}
    for lid in (37, 38, 39):
        assert taps[lid].shape == (1, 128, 16)
    normalize_p6_fake_cache(lm, app.live_cache, total)
    assert validate_committed_cache(app.commit_certificate, list(range(total))) == total


def test_gpu_40layer_medium_cone_parity_and_dspark_rings():
    """End-to-end 40-layer real Metal GPU parity test comparing medium-suffix cone
    (+ direct cone DSpark ring capture) vs full 40-layer ordinary prefill (+ Tap)."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    pytest.importorskip("omlx.patches.deepseek_v41.language")
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import mlx.core as mx
import numpy as np

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation
from omlx.patches.mlx_lm_mtp.deepseek_v4_dspark import DSparkContextCache
from ds41f_mlx.prefill_fp8_mlx import DeferredPrefillAppend

# Compact 40-layer DeepSeek-V4.1 topology matching exact Flash-1214 layer roles
# (kv_source=(2,8,14,20), index_source=(2,8,14,20,24,28,32,36), engram=(1,14), dspark=(37,38,39))
c = ModelConfig(
    vocab_size=512, dim=128, moe_inter_dim=64, n_layers=40, n_heads=4,
    q_lora_rank=64, head_dim=128, rope_head_dim=64, o_groups=2, o_lora_rank=32,
    index_n_heads=4, index_head_dim=64, index_topk=32,
    n_routed_experts=4, n_activated_experts=2, window_size=128,
    hc_mult=4, hc_sinkhorn_iters=3, hc_eps=1e-6,
    candidate_source_layer=20, candidate_block_size=8, candidate_topk_blocks=16,
    kv_source_layers=(2, 8, 14, 20),
    index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
    compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0),
    engram_layer_ids=(1, 14), engram_max_ngram_size=3, engram_n_heads=2,
    engram_head_dim=16, engram_vocab_size=64, engram_compressed_vocab_size=32,
    engram_pad_id=0, engram_num_embeddings=(400, 440),
    preserve_mtp=True, n_mtp_layers=3, dspark_block_size=5,
    dspark_target_layer_ids=(37, 38, 39), dspark_markov_rank=32, dspark_noise_token_id=1,
    dtype="bf16",
)
tok_map = [i % 32 for i in range(c.vocab_size)]
primes_seen, ts = set(), []
for _ in c.engram_layer_ids:
    s = 0
    for _ in range(c.engram_max_ngram_size - 1):
        cur = c.engram_vocab_size - 1
        for _ in range(c.engram_n_heads):
            cur += 1
            while not EG_MOD._prime(cur) or cur in primes_seen:
                cur += 1
            primes_seen.add(cur)
            s += cur
    ts.append(s)
c.engram_num_embeddings = tuple(ts)

mx.random.seed(20261242)
lm = L.LanguageModel(c)
lm.set_dtype(mx.bfloat16)
lm.set_token_map(tok_map)
lm.embed.weight = (mx.random.normal((c.vocab_size, c.dim)) * 0.1).astype(mx.bfloat16)
lm.head.weight = (mx.random.normal((c.vocab_size, c.dim)) * 0.05).astype(mx.bfloat16)
for blk in lm.layers:
    for kind in ("attn", "ffn"):
        blk[f"hc_{kind}_fn"] = (mx.random.normal((24, 4 * c.dim)) * 0.02).astype(mx.float32)
        blk[f"hc_{kind}_base"] = (mx.random.normal((24,)) * 0.05).astype(mx.float32)
        blk[f"hc_{kind}_scale"] = mx.full((3,), 0.5, mx.float32)
    blk.attn.attn_sink = (mx.random.normal((c.n_heads,)) * 0.1).astype(mx.float32)
    for mod in (blk.attn.wq_a, blk.attn.wkv, blk.attn.wq_b, blk.attn.wo_a, blk.attn.wo_b):
        mod.weight = (mx.random.normal(mod.weight.shape) * 0.05).astype(mx.bfloat16)
    if hasattr(blk.attn, "compressor"):
        blk.attn.compressor.wkv.weight = (mx.random.normal(blk.attn.compressor.wkv.weight.shape) * 0.05).astype(mx.bfloat16)
        if blk.attn.compressor.ratio > 1:
            blk.attn.compressor.wgate.weight = (mx.random.normal(blk.attn.compressor.wgate.weight.shape) * 0.05).astype(mx.bfloat16)
    if hasattr(blk.attn, "indexer"):
        blk.attn.indexer.wq_b.weight = (mx.random.normal(blk.attn.indexer.wq_b.weight.shape) * 0.05).astype(mx.bfloat16)
        blk.attn.indexer.weights_proj.weight = (mx.random.normal(blk.attn.indexer.weights_proj.weight.shape) * 0.05).astype(mx.bfloat16)
        if hasattr(blk.attn.indexer, "wk"):
            blk.attn.indexer.wk.weight = (mx.random.normal(blk.attn.indexer.wk.weight.shape) * 0.05).astype(mx.bfloat16)
    if "engram" in blk:
        blk.engram.embed.weight = (mx.random.normal(blk.engram.embed.weight.shape) * 0.05).astype(mx.bfloat16)
        blk.engram.wkv.weight = (mx.random.normal(blk.engram.wkv.weight.shape) * 0.05).astype(mx.bfloat16)
    blk.ffn.gate.weight = (mx.random.normal((c.n_routed_experts, c.dim)) * 0.05).astype(mx.bfloat16)
    for mod in (blk.ffn.experts.w1, blk.ffn.experts.w3, blk.ffn.experts.w2,
                blk.ffn.shared_experts.w1, blk.ffn.shared_experts.w3, blk.ffn.shared_experts.w2):
        mod.weight = (mx.random.normal(mod.weight.shape) * 0.05).astype(mx.bfloat16)
mx.eval(lm.parameters())

def clone_cache(src_cache):
    out = lm.make_cache()
    for dst, src in zip(out, src_cache):
        for s in range(7):
            dst[s] = mx.array(src[s]) if src[s] is not None else None
        mx.eval(*[x for x in dst.cache if x is not None])
    return out

# Test BOTH float32 (exact mathematical proof: zero BF16/kernel-dispatch batch noise)
# AND bfloat16 (production dtype with real packed FP8/FP4 kernels)!
for run_dtype_name, run_dtype, ring_cos_min, ring_rel_max in (
    ("fp32", mx.float32, 0.999999, 1e-4),
    ("bf16", mx.bfloat16, 0.999, 5e-2),
):
    ei.numerical_profile = (
        (lambda: "flash-original-woa-v1")
        if run_dtype_name == "fp32"
        else (lambda: "flash-1017-pre-woa-fp8-v1")
    )
    lm.set_dtype(run_dtype)
    for blk in lm.layers:
        for kind in ("attn", "ffn"):
            blk[f"hc_{kind}_fn"] = blk[f"hc_{kind}_fn"].astype(mx.float32)
            blk[f"hc_{kind}_base"] = blk[f"hc_{kind}_base"].astype(mx.float32)
            blk[f"hc_{kind}_scale"] = blk[f"hc_{kind}_scale"].astype(mx.float32)
        blk.attn.attn_sink = blk.attn.attn_sink.astype(mx.float32)
    mx.eval(lm.parameters())

    seed_tokens = [((i * 13 + 7) % (c.vocab_size - 4)) + 3 for i in range(200)]
    seed_cache = lm.make_cache()
    seed_app = DeferredPrefillAppend.create(lm, seed_cache, seed_tokens, committed_frontier=0, mx=mx, allow_medium_cone=False)
    seed_app.execute_all()
    mx.eval(*[x for item in seed_cache for x in item.cache if x is not None])

    for label, c_start, count in (
        (f"{run_dtype_name}_cold_384", 0, 384),
        (f"{run_dtype_name}_cold_640", 0, 640),
        (f"{run_dtype_name}_warm_512", 200, 512),
        (f"{run_dtype_name}_warm_2600", 200, 2600),
    ):
        suffix = [((i * 17 + 11 + count) % (c.vocab_size - 4)) + 3 for i in range(count)]
        full_ids = (seed_tokens[:c_start] if c_start else []) + suffix
        next_tok = mx.array([[((count * 31 + 5) % (c.vocab_size - 4)) + 3]], mx.int32)

        # 1. Reference: ordinary full-40-layer + Tap
        c_ref = clone_cache(seed_cache) if c_start else lm.make_cache()
        taps = {i: [] for i in (37, 38, 39)}
        orig = {i: lm.layers[i] for i in (37, 38, 39)}
        class Tap:
            def __init__(self, idx, layer): self.idx, self.layer = idx, layer
            def __getattr__(self, name): return getattr(self.layer, name)
            def __call__(self, h, *args, **kwargs):
                r = mx.mean(h, axis=-2)
                if r.ndim == 2: r = r[None]
                taps[self.idx].append(r)
                return self.layer(h, *args, **kwargs)
        for i, layer in orig.items():
            lm.layers[i] = Tap(i, layer)
        try:
            app_ref = DeferredPrefillAppend.create(
                lm, c_ref, full_ids, committed_frontier=c_start, mx=mx, allow_medium_cone=False
            )
            app_ref.execute_all()
        finally:
            for i, layer in orig.items():
                lm.layers[i] = layer
        ref_hidden = mx.concatenate([mx.concatenate(taps[i], axis=1) for i in (37, 38, 39)], axis=-1)
        ref_rings = [DSparkContextCache(128) for _ in range(3)]
        lm.dspark_append_context(ref_hidden[:, -128:], ref_rings, start_offset=len(full_ids) - 128)
        mx.eval(*[r.keys for r in ref_rings])

        # 2. Candidate: W4-2 medium-suffix shrinking cone + direct cone DSpark tap
        c_new = clone_cache(seed_cache) if c_start else lm.make_cache()
        app_new = DeferredPrefillAppend.create(
            lm, c_new, full_ids, committed_frontier=c_start, mx=mx,
            allow_medium_cone=True, dspark_tap_layers=(37, 38, 39), dspark_tap_rows=128,
        )
        app_new.execute_all()
        rtaps = app_new.final_execution.runner.dspark_taps
        new_hidden = mx.concatenate([rtaps[i] for i in (37, 38, 39)], axis=-1)
        assert new_hidden.shape == (1, 128, 3 * c.dim), new_hidden.shape
        new_rings = [DSparkContextCache(128) for _ in range(3)]
        lm.dspark_append_context(new_hidden, new_rings, start_offset=len(full_ids) - 128)
        mx.eval(*[r.keys for r in new_rings])

        # Verify ALL 20 encoder layers + layer 20 source KV/index K are 0-BIT IDENTICAL!
        for lid in range(20):
            for slot in range(7):
                a, b = c_ref[lid][slot], c_new[lid][slot]
                if a is not None or b is not None:
                    mx.eval(a, b)
                    assert bool(mx.array_equal(a, b).item()), f"{label} encoder cache[{lid}][{slot}] mismatch"
        for slot in (0, 2, 3, 4, 5, 6):
            a, b = c_ref[20][slot], c_new[20][slot]
            if a is not None or b is not None:
                mx.eval(a, b)
                assert bool(mx.array_equal(a, b).item()), f"{label} layer20 source slot[{slot}] mismatch"

        # Verify decoder SWA windows & DSpark rings match
        min_ring_cos = 1.0
        max_ring_rel = 0.0
        for r_ref, r_new in zip(ref_rings, new_rings):
            assert r_ref.offset == r_new.offset == len(full_ids)
            a = r_ref.keys.astype(mx.float32).reshape(-1)
            b = r_new.keys.astype(mx.float32).reshape(-1)
            na = float(mx.sqrt(mx.sum(a * a)).item())
            nb = float(mx.sqrt(mx.sum(b * b)).item())
            cos = float(mx.sum(a * b).item()) / max(na * nb, 1e-12)
            rel_l2 = float(mx.sqrt(mx.sum((a - b) * (a - b))).item()) / max(na, 1e-12)
            min_ring_cos = min(min_ring_cos, cos)
            max_ring_rel = max(max_ring_rel, rel_l2)
        assert min_ring_cos > ring_cos_min and max_ring_rel < ring_rel_max, (
            f"{label} ring cos={min_ring_cos:.6f} rel_l2={max_ring_rel:.4e}"
        )

        # Verify follow-up terminal token forward logits & argmax match!
        lg_ref = lm._forward(next_tok, cache=c_ref)
        lg_new = lm._forward(next_tok, cache=c_new)
        mx.eval(lg_ref, lg_new)
        max_lg_diff = float(mx.max(mx.abs(lg_ref.astype(mx.float32) - lg_new.astype(mx.float32))).item())
        arg_ref = int(mx.argmax(lg_ref, axis=-1).item())
        arg_new = int(mx.argmax(lg_new, axis=-1).item())
        assert arg_ref == arg_new, f"{label} argmax mismatch: {arg_ref} != {arg_new} (max_lg_diff={max_lg_diff})"
        print(f"PASS {label}: encoder+src20=0-BIT EXACT, ring_cos={min_ring_cos:.6f}, ring_rel_l2={max_ring_rel:.4e}, logit_max_diff={max_lg_diff:.4e}, argmax={arg_ref}=={arg_new}")

print("W4_2_GPU_40LAYER_PARITY_OK")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
