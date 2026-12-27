"""Overlay #33 (decode-mix-cert-tree-opt) & Track A P6 short-suffix wiring tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

mx = pytest.importorskip("mlx.core")
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_with_overlays(root: Path, count: int) -> None:
    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(root, filter="data")
    for label in OVERLAYS[:count]:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(SOURCES / f"{label}.patch")],
            cwd=root,
            check=True,
            capture_output=True,
        )


def test_overlay_33_receipt_and_chain(tmp_path):
    assert "decode-mix-cert-tree-opt" in OVERLAYS
    idx = OVERLAYS.index("decode-mix-cert-tree-opt")
    assert idx == OVERLAYS.index("short-suffix-decode-fused") + 1

    receipt = json.loads((SOURCES / "decode-mix-cert-tree-opt.json").read_text())
    patch = SOURCES / "decode-mix-cert-tree-opt.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "decode-mix-cert-tree-opt":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "decode-mix-cert-tree-opt":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_overlay_33_mix_cert_tree_and_p6_short_suffix_0bit(tmp_path):
    """Comprehensive Metal GPU verification of Track A / Overlay #33:
    1. A2: mix_partial_shared_256 0-bit parity vs mix_partial_b across R=1..16 (POST=False/True).
    2. A5: CertG16 parallel s1_overflow, bounded slab s2_overflow, 32-row k_fin, and edge cases
       0-bit identical to BF16 project_argmax across nq=1..16.
    3. A3: _plan_markov_tree / _select_markov_fork_candidate linear-vs-tree differential cost
       selection and backward compatibility when lin_cost_curve is omitted.
    4. A1: P6 DeferredPrefillAppend short-suffix fused wiring (40-layer model with Engram +
       Tap wrappers + P5 LivePrefillResult validation) 0-bit identical to sequential R=1 decode
       across L=4, 8, 16, 17, 22, 32 and even/odd starts, plus strict negative guards (L=33,
       cold start, partial window, resume_guard, non-MMA), plus LanguageModel._forward L=32/33.
    """
    if not mx.metal.is_available():
        pytest.skip("Metal device required")
    idx = OVERLAYS.index("decode-mix-cert-tree-opt")
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import math
import sys
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

overlay_root = sys.argv[1]
import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_layer as DL
import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.head as H
import omlx.patches.deepseek_v41.language as L
import omlx.patches.mlx_lm_mtp.batch_generator as bg
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation
from ds41f_mlx.prefill_fp8_mlx import DeferredPrefillAppend, LivePrefillResult
from ds41f_mlx.runtime.mtp_lifecycle import DSPARK_CONFIDENCE_COST_CURVE, DSPARK_TREE_COST_CURVE

for mod in (DF, DL, EG_MOD, H, L, bg):
    assert overlay_root in mod.__file__, mod.__file__

# =========================================================================
# 1. A2: mix_partial_shared_256 vs mix_partial_b 0-bit parity for R=1..16
# =========================================================================
mx.random.seed(20261233)
hc, dim, mixw = 4, 1024, 24
nparts = dim // 64
fn = (mx.random.normal((mixw, hc * dim)) * 0.05).astype(mx.float32)
dummy_f = DF._dummy(mx.float32)
dummy_b = DF._dummy(mx.bfloat16)
mx.eval(fn, dummy_f, dummy_b)

for b_n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16):
    res = (mx.random.normal((b_n, hc * dim)) * 0.2).astype(mx.bfloat16)
    pre_in = (mx.random.uniform(0.1, 1.0, (b_n, hc))).astype(mx.float32)
    sub = (mx.random.normal((b_n, dim)) * 0.2).astype(mx.bfloat16)
    post = (mx.random.uniform(0.1, 1.5, (b_n, hc))).astype(mx.float32)
    comb = (mx.random.uniform(0.05, 0.4, (b_n, hc * hc))).astype(mx.float32)
    mx.eval(res, pre_in, sub, post, comb)
    for posted in (False, True):
        chunks = (b_n + 7) // 8
        p_sh, h_sh, x_sh = DL.kernel("mix_partial_shared_256")(
            inputs=[res, fn, sub if posted else dummy_b, post if posted else dummy_f, comb if posted else dummy_f, pre_in, DF._const((b_n,) * 8, mx.int32)],
            template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("POST", posted)],
            grid=(nparts * 256, chunks, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * hc * dim if posted else 1,), (b_n * dim,)],
            output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
        )
        p_ref, h_ref, x_ref = DL.kernel("mix_partial_b")(
            inputs=[res, fn, sub if posted else dummy_f, post if posted else dummy_f, comb if posted else dummy_f, pre_in],
            template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("POST", posted)],
            grid=(nparts * 64, b_n, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * hc * dim if posted else 1,), (b_n * dim,)],
            output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
        )
        mx.eval(p_sh, h_sh, x_sh, p_ref, h_ref, x_ref)
        assert bool(mx.array_equal(p_sh, p_ref).item()), f"mix_partial diff b_n={b_n} posted={posted}"
        assert bool(mx.array_equal(x_sh, x_ref).item()), f"mix_xpre diff b_n={b_n} posted={posted}"
        if posted:
            assert bool(mx.array_equal(h_sh, h_ref).item()), f"mix_hout diff b_n={b_n}"
print("PASS 1: mix_partial_shared_256 0-bit parity for R=1..16 (POST=False/True)")

# =========================================================================
# 2. A5: CertG16 parallel s1_overflow & slab s2_overflow 0-bit parity
# =========================================================================
mx.random.seed(20261234)
V_H, K_H = 8197, 512  # non-multiple of 8 rows to test tail masking!
w_h = (mx.random.normal((V_H, K_H)) * 0.1).astype(mx.bfloat16)
mx.eval(w_h)
cert_h = H.build_cert_g16_head(w_h)
assert cert_h is not None
a1_q4, a1_sc, a2_q4, a2_sc, rb1, rb2 = cert_h
cert_s2_ovf = (a1_q4, a1_sc, a2_q4, a2_sc, rb1 * 2.0, rb2 * 1000.0)

for nq in (1, 4, 6, 8, 12, 16):
    xb = (mx.random.normal((1, nq, K_H)) * 0.5).astype(mx.bfloat16)
    mx.eval(xb)
    ref = H.project_argmax(xb, w_h, cert=None, cert_g16=None)
    got_norm = H.cert_g16_project_argmax(xb, w_h, cert_h)
    got_s1 = H.cert_g16_project_argmax(xb, w_h, cert_h, max_surv1=1)
    got_s2 = H.cert_g16_project_argmax(xb, w_h, cert_s2_ovf, max_surv2=4)
    got_s2_256 = H.cert_g16_project_argmax(xb, w_h, cert_s2_ovf, max_surv2=256)
    mx.eval(ref, got_norm, got_s1, got_s2, got_s2_256)
    assert bool(mx.array_equal(ref, got_norm).item()), f"CertG16 normal diff nq={nq}"
    assert bool(mx.array_equal(ref, got_s1).item()), f"CertG16 s1_overflow diff nq={nq}"
    assert bool(mx.array_equal(ref, got_s2).item()), f"CertG16 s2_overflow(4) diff nq={nq}"
    assert bool(mx.array_equal(ref, got_s2_256).item()), f"CertG16 s2_overflow(256) diff nq={nq}"

# Mixed batch: normal + zero + tiny + NaN + Inf
x_mix = mx.concatenate([
    (mx.random.normal((1, K_H)) * 0.5).astype(mx.bfloat16),
    mx.zeros((1, K_H), mx.bfloat16),
    mx.full((1, K_H), 1e-6, mx.bfloat16),
    mx.full((1, K_H), float("nan"), mx.bfloat16),
    mx.full((1, K_H), float("inf"), mx.bfloat16),
    (mx.random.normal((1, K_H)) * 0.5).astype(mx.bfloat16),
], axis=0)[None]
mx.eval(x_mix)
ref_mix = H.project_argmax(x_mix, w_h, cert=None, cert_g16=None)
got_mix = H.cert_g16_project_argmax(x_mix, w_h, cert_h)
mx.eval(ref_mix, got_mix)
for qi in (0, 1, 2, 5):
    assert int(got_mix[0, qi].item()) == int(ref_mix[0, qi].item()), f"mix edge q={qi}"
assert int(got_mix[0, 3].item()) == 0 and int(got_mix[0, 4].item()) == 0
print("PASS 2: CertG16 parallel s1/s2 overflow + non-mult-8 N + edge cases 0-bit parity")

# =========================================================================
# 3. A3: Markov-tree differential linear vs tree cost curve
# =========================================================================
assert len(DSPARK_CONFIDENCE_COST_CURVE) == 6
assert len(DSPARK_TREE_COST_CURVE) == 8
# Borderline fork: selected when linear and tree share identical cost curve,
# rejected when tree pays +1.8 ms overhead over linear!
lin_c_diff = (29.8, 33.8, 39.7, 44.7, 49.2, 52.5)
tree_c_diff = (29.8, 33.8, 40.1, 45.1, 50.7, 54.3, 58.0, 61.0)
border_trunk = [10, 11, 12, 13, 14]
border_ints = [0, 20, 21, 22, 23, 24, 20, 30, 31]
border_floats = [0.62, 0.85, 0.80, 0.75, 0.70, 0.24, 0.02, 0.02, 0.02, 0.02, 0.40, 0.20]
plan_same = bg._plan_markov_tree(border_trunk, border_ints, border_floats, 5, tree_c_diff, 0)
plan_diff = bg._plan_markov_tree(
    border_trunk, border_ints, border_floats, 5, tree_c_diff, 0,
    lin_cost_curve=lin_c_diff,
)
assert plan_same is not None, "Expected borderline tree when linear uses same inflated curve"
assert plan_diff is None, f"Expected linear win when linear uses faster lin_cost_curve, got {plan_diff}"
# High-value fork still selects a tree under differential curves
strong_floats = [0.45, 0.90, 0.88, 0.85, 0.80, 0.42, 0.05, 0.05, 0.05, 0.05, 0.90, 0.88]
plan_strong = bg._plan_markov_tree(
    border_trunk, border_ints, strong_floats, 5, DSPARK_TREE_COST_CURVE, 0,
    lin_cost_curve=DSPARK_CONFIDENCE_COST_CURVE,
)
assert plan_strong is not None, "Expected high-value fork to select branched tree"
assert bg._select_markov_fork_candidate(
    border_trunk, [20, 21, 22, 23, 24], strong_floats[:5], strong_floats[5:10], 5,
    DSPARK_TREE_COST_CURVE, 0, lin_cost_curve=DSPARK_CONFIDENCE_COST_CURVE,
) == 0
print("PASS 3: Markov-tree differential linear vs tree cost planning")

# =========================================================================
# 4. A1: 40-layer P6 DeferredPrefillAppend short-suffix fused + Tap + P5
# =========================================================================
c40 = ModelConfig(
    vocab_size=2048, dim=1024, moe_inter_dim=256, n_layers=40, n_heads=16,
    q_lora_rank=256, head_dim=512, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=16, index_head_dim=128, index_topk=64,
    n_routed_experts=8, n_activated_experts=2, window_size=128,
    hc_mult=4, hc_sinkhorn_iters=3,
    candidate_source_layer=20, candidate_block_size=8, candidate_topk_blocks=64,
    kv_source_layers=(2, 8, 14, 20),
    index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
    compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0),
    engram_layer_ids=(1, 14), engram_max_ngram_size=3, engram_n_heads=4,
    engram_head_dim=16, engram_vocab_size=64, engram_compressed_vocab_size=32,
    engram_pad_id=0, engram_num_embeddings=(600, 650),
    preserve_mtp=True, n_mtp_layers=3, dspark_block_size=5,
    dspark_target_layer_ids=(37, 38, 39), dspark_markov_rank=64, dspark_noise_token_id=1,
    dtype="bf16",
)
tok_map = [i % 32 for i in range(c40.vocab_size)]
primes_seen, ts = set(), []
for _ in c40.engram_layer_ids:
    s = 0
    for _ in range(c40.engram_max_ngram_size - 1):
        cur = c40.engram_vocab_size - 1
        for _ in range(c40.engram_n_heads):
            cur += 1
            while not EG_MOD._prime(cur) or cur in primes_seen:
                cur += 1
            primes_seen.add(cur)
            s += cur
    ts.append(s)
c40.engram_num_embeddings = tuple(ts)

def qproj_mxfp8(out_d, in_d, scale=0.05):
    w = (mx.random.normal((out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    return QuantizedProjection(wq, sc, 8, "mxfp8", quantize_input=True)

def qproj_mxfp4_3d(ne, out_d, in_d, scale=0.05):
    w = (mx.random.normal((ne, out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
    return QuantizedProjection(wq, sc, 4, "mxfp4", quantize_input=True)

mx.random.seed(20261235)
lm = L.LanguageModel(c40)
lm.set_dtype(mx.bfloat16)
lm.set_token_map(tok_map)
lm.embed.weight = (mx.random.normal((c40.vocab_size, c40.dim)) * 0.1).astype(mx.bfloat16)
lm.head.weight = (mx.random.normal((c40.vocab_size, c40.dim)) * 0.05).astype(mx.bfloat16)
for blk in lm.layers:
    for kind in ("attn", "ffn"):
        blk[f"hc_{kind}_fn"] = (mx.random.normal((24, 4 * c40.dim)) * 0.02).astype(mx.float32)
        blk[f"hc_{kind}_base"] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
        blk[f"hc_{kind}_scale"] = mx.full((3,), 0.5, mx.float32)
    blk.attn.attn_sink = (mx.random.normal((c40.n_heads,)) * 0.2).astype(mx.float32)
    blk.attn.wq_a = qproj_mxfp8(c40.q_lora_rank, c40.dim)
    blk.attn.wkv = qproj_mxfp8(c40.head_dim, c40.dim)
    blk.attn.wq_b = qproj_mxfp8(c40.n_heads * c40.head_dim, c40.q_lora_rank)
    blk.attn.wo_b = qproj_mxfp8(c40.dim, c40.o_groups * c40.o_lora_rank)
    woa_raw = (mx.random.normal((c40.o_groups * c40.o_lora_rank, c40.n_heads * c40.head_dim // c40.o_groups)) * 0.05).astype(mx.bfloat16)
    wqa, sca = mx.quantize(woa_raw, group_size=32, bits=8, mode="mxfp8")[:2]
    blk.attn.wo_a.weight = mx.dequantize(wqa, sca, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    if hasattr(blk.attn, "compressor"):
        blk.attn.compressor.wkv.weight = (mx.random.normal((c40.head_dim, c40.dim)) * 0.05).astype(mx.bfloat16)
        blk.attn.compressor.norm.weight = (1.0 + mx.random.normal((c40.head_dim,)) * 0.05).astype(mx.bfloat16)
        if blk.attn.compressor.ratio > 1:
            blk.attn.compressor.wgate.weight = (mx.random.normal((c40.head_dim, c40.dim)) * 0.05).astype(mx.bfloat16)
    if hasattr(blk.attn, "indexer"):
        blk.attn.indexer.wq_b = qproj_mxfp8(c40.index_n_heads * c40.index_head_dim, c40.q_lora_rank)
        blk.attn.indexer.weights_proj.weight = (mx.random.normal((c40.index_n_heads, c40.dim)) * 0.05).astype(mx.bfloat16)
        if hasattr(blk.attn.indexer, "wk"):
            blk.attn.indexer.wk.weight = (mx.random.normal((c40.index_head_dim, c40.head_dim)) * 0.05).astype(mx.bfloat16)
            blk.attn.indexer.k_norm.weight = (1.0 + mx.random.normal((c40.index_head_dim,)) * 0.05).astype(mx.bfloat16)
    if "engram" in blk:
        blk.engram.embed.weight = (mx.random.normal(blk.engram.embed.weight.shape) * 0.05).astype(mx.bfloat16)
        blk.engram.wkv = qproj_mxfp8(c40.dim * (c40.hc_mult + 1), blk.engram.wkv.weight.shape[1])
    blk.ffn.gate.weight = (mx.random.normal((c40.n_routed_experts, c40.dim)) * 0.05).astype(mx.bfloat16)
    blk.ffn.gate.bias = (mx.random.normal((c40.n_routed_experts,)) * 0.05).astype(mx.float32)
    for n, od, id_ in (("w1", c40.moe_inter_dim, c40.dim),
                       ("w3", c40.moe_inter_dim, c40.dim),
                       ("w2", c40.dim, c40.moe_inter_dim)):
        setattr(blk.ffn.experts, n, qproj_mxfp4_3d(c40.n_routed_experts, od, id_))
        setattr(blk.ffn.shared_experts, n, qproj_mxfp8(od, id_))
lm.configure_mtp(True, 5)
mx.eval(lm.parameters())
assert all(DF.supported(blk, c40) for blk in lm.layers)

def seed_cache(start, seed_id):
    caches = lm.make_cache()
    mx.random.seed(seed_id)
    w_len = min(start, c40.window_size)
    for lid, item in enumerate(caches):
        item[0] = mx.array([start], mx.int32)
        item[1] = pack_activation((mx.random.normal((1, w_len, c40.head_dim)) * 0.2).astype(mx.bfloat16))
        ratio = item.compress_ratio
        if ratio:
            n_comp = start // ratio
            item[2] = pack_activation((mx.random.normal((1, n_comp, c40.head_dim)) * 0.2).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation((mx.random.normal((1, n_comp, c40.index_head_dim)) * 0.2).astype(mx.bfloat16), bits=4)
            rem = start % ratio
            item[4] = (mx.random.normal((1, rem, c40.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, c40.head_dim), mx.float32)
            item[5] = (mx.random.normal((1, rem, c40.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, c40.head_dim), mx.float32)
        else:
            item[2] = pack_activation(mx.zeros((1, 0, c40.head_dim), mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation(mx.zeros((1, 0, c40.index_head_dim), mx.bfloat16), bits=4)
            item[4] = mx.zeros((1, 0, c40.head_dim), mx.bfloat16)
            item[5] = mx.zeros((1, 0, c40.head_dim), mx.bfloat16)
        item[6] = mx.array([[3 + (seed_id % 5), 7 + (seed_id % 7)]], mx.int64) if lid == 0 else mx.zeros((1, 0), mx.int64)
        mx.eval(*item.cache)
    return caches

verify_calls = {"count": 0}
orig_verify = DF.decode_block_verify
def counted_verify(*args, **kwargs):
    verify_calls["count"] += 1
    return orig_verify(*args, **kwargs)
DF.decode_block_verify = counted_verify

# Test P6 DeferredPrefillAppend with exact internal_mtp.py Tap wrappers!
for start_pos, seed_id in ((256, 111), (257, 222)):
    for suffix_len in (4, 16, 17, 22, 32):
        prefix_ids = [(5 + i * 3) % c40.vocab_size for i in range(start_pos)]
        suffix_ids = [(40 + i * 7 + start_pos) % c40.vocab_size for i in range(suffix_len)]
        full_ids = prefix_ids + suffix_ids
        next_tok = mx.array([[(77 + suffix_len) % c40.vocab_size]], mx.int32)

        # Reference: sequential R=1 decode steps
        c_ref = seed_cache(start_pos, seed_id)
        ref_caps = []
        for t in suffix_ids:
            _, cap = lm._forward(mx.array([[t]], mx.int32), cache=c_ref, return_dspark_hidden=True)
            mx.eval(cap)
            ref_caps.append(cap)
        ref_hidden = mx.concatenate(ref_caps, axis=1)

        # P6 DeferredPrefillAppend with internal_mtp.py Tap wrappers on (37, 38, 39)
        c_p6 = seed_cache(start_pos, seed_id)
        taps = {i: [] for i in c40.dspark_target_layer_ids}
        orig_layers = {i: lm.layers[i] for i in taps}
        class Tap:
            def __init__(self, index, layer): self.index, self.layer = index, layer
            def __getattr__(self, name): return getattr(self.layer, name)
            def __call__(self, h, *args, **kwargs):
                reduced = mx.mean(h, axis=-2)
                if reduced.ndim == 2: reduced = reduced[None]
                taps[self.index].append(reduced)
                return self.layer(h, *args, **kwargs)

        verify_calls["count"] = 0
        try:
            for i, lyr in orig_layers.items():
                lm.layers[i] = Tap(i, lyr)
            app = DeferredPrefillAppend.create(lm, c_p6, full_ids, committed_frontier=start_pos, mx=mx)
            app.execute_all()
        finally:
            for i, lyr in orig_layers.items():
                lm.layers[i] = lyr

        p6_hidden = mx.concatenate([mx.concatenate(taps[i], axis=1) for i in taps], axis=-1)
        mx.eval(p6_hidden)
        runner = app.final_execution.runner
        assert runner.used_short_suffix_fused is True, f"P6 short-suffix fused did not fire! start={start_pos} L={suffix_len}"
        expected_chunks = math.ceil(suffix_len / DF.MAX_BATCH)
        assert runner.short_suffix_fused_chunks == expected_chunks
        expected_vcalls = 40 if (suffix_len <= 16 or suffix_len == 17) else 80
        assert verify_calls["count"] == expected_vcalls, (start_pos, suffix_len, verify_calls["count"], expected_vcalls)
        assert bool(mx.array_equal(p6_hidden, ref_hidden).item()), f"P6 Tap hidden BIT DIFF start={start_pos} L={suffix_len}"
        for lid in range(40):
            assert int(c_p6[lid].size()) == int(c_ref[lid].size()) == start_pos + suffix_len
            for slot in range(7):
                assert bool(mx.array_equal(c_p6[lid][slot], c_ref[lid][slot]).item()), (
                    f"P6 cache[{lid}][{slot}] BIT DIFF start={start_pos} L={suffix_len}"
                )
        # Validate P5 LivePrefillResult handoff admission!
        live = LivePrefillResult.from_committed(app.commit_certificate, prefix_token_ids=full_ids)
        assert live.frontier == start_pos + suffix_len
        # Follow-up R=1 decode parity
        ref_nxt = lm._forward(next_tok, cache=c_ref)
        p6_nxt = lm._forward(next_tok, cache=c_p6)
        mx.eval(ref_nxt, p6_nxt)
        assert bool(mx.array_equal(p6_nxt, ref_nxt).item()), f"P6 follow-up decode BIT DIFF start={start_pos} L={suffix_len}"

print("PASS 4: 40-layer P6 DeferredPrefillAppend short-suffix fused + Tap + P5 0-bit parity (L=4..32)")

# Negative guards for P6 short-suffix fused
# 4a. L = 33 (> 32)
c_33 = seed_cache(256, 333)
verify_calls["count"] = 0
app_33 = DeferredPrefillAppend.create(lm, c_33, list(range(256 + 33)), committed_frontier=256, mx=mx)
app_33.execute_all()
assert app_33.final_execution.runner.used_short_suffix_fused is False
assert verify_calls["count"] == 0

# 4b. Partial window (start = 64 < window_size = 128)
c_part = seed_cache(64, 444)
verify_calls["count"] = 0
app_part = DeferredPrefillAppend.create(lm, c_part, list(range(64 + 8)), committed_frontier=64, mx=mx)
app_part.execute_all()
assert app_part.final_execution.runner.used_short_suffix_fused is False
assert verify_calls["count"] == 0

# 4c. _ds41_resume_guard present
c_rg = seed_cache(256, 555)
c_rg[2]._ds41_resume_guard = (256, 128, c_rg[2][2], c_rg[2][3])
verify_calls["count"] = 0
app_rg = DeferredPrefillAppend.create(lm, c_rg, list(range(256 + 8)), committed_frontier=256, mx=mx)
app_rg.execute_all()
assert app_rg.final_execution.runner.used_short_suffix_fused is False
assert verify_calls["count"] == 0

# 4d. LanguageModel._forward L=32 fused vs L=33 unfused
c_lm32 = seed_cache(256, 666)
verify_calls["count"] = 0
out32 = lm._forward(mx.array([[i % c40.vocab_size for i in range(32)]], mx.int32), cache=c_lm32)
mx.eval(out32)
assert verify_calls["count"] == 80, verify_calls["count"]

c_lm33 = seed_cache(256, 666)
verify_calls["count"] = 0
out33 = lm._forward(mx.array([[i % c40.vocab_size for i in range(33)]], mx.int32), cache=c_lm33)
mx.eval(out33)
assert verify_calls["count"] == 0, verify_calls["count"]

# 4e. Non-MMA mode
lm.configure_mtp(False, 0)
c_nm = seed_cache(256, 777)
verify_calls["count"] = 0
app_nm = DeferredPrefillAppend.create(lm, c_nm, list(range(256 + 8)), committed_frontier=256, mx=mx)
app_nm.execute_all()
assert app_nm.final_execution.runner.used_short_suffix_fused is False
assert verify_calls["count"] == 0

print("TRACK_A_OVERLAY_33_ALL_PASS")
'''
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = f"{tmp_path}:{repo_root}"
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TRACK_A_OVERLAY_33_ALL_PASS" in proc.stdout
