"""Overlay #40 (w4-3-draft-selection) receipt integrity, R=1..32 0-bit Metal parity,
3-tier 7->15->31 ContextCopy ramp, and clock-free SplitCal / SibCal / Renewal-Reward tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace as NS

import pytest

mx = pytest.importorskip("mlx.core")
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES, apply_mtp_patches


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_all_overlays(root: Path) -> None:
    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(root, filter="data")
    apply_mtp_patches(root)


def test_overlay_40_receipt_and_chain(tmp_path):
    assert "w4-3-draft-selection" in OVERLAYS
    idx = OVERLAYS.index("w4-3-draft-selection")
    assert idx == OVERLAYS.index("topk512-bounded") + 1

    receipt = json.loads((SOURCES / "w4-3-draft-selection.json").read_text())
    patch = SOURCES / "w4-3-draft-selection.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "w4-3-draft-selection":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "w4-3-draft-selection":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_mtp_lifecycle_passes_w4_3_defaults_and_falls_back():
    from ds41f_mlx.runtime import mtp_lifecycle as ml

    assert ml.DSPARK_ONLINE_CALIBRATION is True
    assert ml.DSPARK_RENEWAL_REWARD is True
    assert len(ml.DSPARK_CONFIDENCE_COST_CURVE) == 6
    assert len(ml.DSPARK_STOCHASTIC_COST_CURVE) == 6
    assert len(ml.DSPARK_TREE_COST_CURVE) == 8

    seen_new = []

    class FullStubLM:
        _config = NS(dspark_block_size=5, n_mtp_layers=3, dspark_target_layer_ids=(37, 38, 39))

        def configure_mtp(
            self,
            enabled,
            depth=5,
            *,
            confidence_threshold=None,
            confidence_min_depth=1,
            confidence_cost_curve=None,
            suffix_graft=False,
            markov_tree=False,
            tree_cost_curve=None,
            draft_head_mode=None,
            target_head_mode="int8",
            pack_moe_scales=False,
            shared_gumbel=False,
            shared_gumbel_top16_switch=True,
            adaptive_km_depth=False,
            dual_conf_cutoff=False,
            stochastic_pld=False,
            stochastic_cost_curve=None,
            online_calibration=False,
            renewal_reward=False,
        ):
            seen_new.append((
                enabled, depth, confidence_cost_curve, tree_cost_curve,
                stochastic_cost_curve, online_calibration, renewal_reward,
            ))

    ml.configure_mtp_production_defaults(FullStubLM())
    assert seen_new == [(
        True,
        5,
        ml.DSPARK_CONFIDENCE_COST_CURVE,
        ml.DSPARK_TREE_COST_CURVE,
        ml.DSPARK_STOCHASTIC_COST_CURVE,
        True,
        True,
    )]

    # Fallback compatibility when an older stub lacks W4-3 kwargs
    seen_old = []

    class OldStubLM:
        _config = NS(dspark_block_size=5, n_mtp_layers=3, dspark_target_layer_ids=(37, 38, 39))

        def configure_mtp(
            self,
            enabled,
            depth=5,
            *,
            confidence_threshold=None,
            confidence_min_depth=1,
            confidence_cost_curve=None,
            suffix_graft=False,
            markov_tree=False,
            tree_cost_curve=None,
            draft_head_mode=None,
            target_head_mode="int8",
            pack_moe_scales=False,
            shared_gumbel=False,
            shared_gumbel_top16_switch=True,
            adaptive_km_depth=False,
            dual_conf_cutoff=False,
            stochastic_pld=False,
        ):
            seen_old.append((enabled, depth, target_head_mode))

    ml.configure_mtp_production_defaults(OldStubLM())
    assert seen_old == [(True, 5, ml.DSPARK_TARGET_HEAD_MODE)]


def test_w4_3_wide32_metal_bit_exact_parity(tmp_path):
    """Verify R=1..32 0-bit batch invariance across MoE dedup wide32, Engram, Head, and Block."""
    if not mx.metal.is_available():
        pytest.skip("Metal device required")
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace as NS
import mlx.core as mx
import numpy as np

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_moe as DM
import omlx.patches.deepseek_v41.engram as ENG
import omlx.patches.deepseek_v41.head as HEAD
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation

assert str(sys.argv[1]) in DF.__file__
assert DF.MAX_BATCH == 32
assert ENG._ROWWISE_ROWS == 32
assert HEAD.MAX_ROWS == 33

mx.random.seed(123)
c = ModelConfig(
    dim=1024, moe_inter_dim=256, n_layers=2, n_heads=8, q_lora_rank=256,
    head_dim=256, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=8, index_head_dim=64, index_topk=8,
    n_routed_experts=24, n_activated_experts=6, window_size=32,
    hc_mult=4, hc_sinkhorn_iters=3, candidate_source_layer=-1,
    kv_source_layers=(1,), index_source_layers=(1,),
    compress_ratios=(0, 2), dtype="bf16",
)

def qproj_mxfp8(out_d, in_d, scale=0.05):
    w = (mx.random.normal((out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    mx.eval(wq, sc)
    return QuantizedProjection(wq, sc, 8, "mxfp8", quantize_input=True)

def qproj_mxfp4_3d(ne, out_d, in_d, scale=0.05):
    w = (mx.random.normal((ne, out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
    mx.eval(wq, sc)
    return QuantizedProjection(wq, sc, 4, "mxfp4", quantize_input=True)

# 1. Single-pass dedup MoE R=17, 24, 31, 32 vs R=1 bit-for-bit exactness
moe = NS(
    gate=NS(
        weight=(mx.random.normal((c.n_routed_experts, c.dim)) * 0.04).astype(mx.bfloat16),
        bias=mx.linspace(0.5, -0.5, c.n_routed_experts).astype(mx.float32),
    ),
    experts=NS(
        w1=qproj_mxfp4_3d(c.n_routed_experts, c.moe_inter_dim, c.dim),
        w3=qproj_mxfp4_3d(c.n_routed_experts, c.moe_inter_dim, c.dim),
        w2=qproj_mxfp4_3d(c.n_routed_experts, c.dim, c.moe_inter_dim),
    ),
    shared_experts=NS(
        w1=qproj_mxfp8(c.moe_inter_dim, c.dim),
        w3=qproj_mxfp8(c.moe_inter_dim, c.dim),
        w2=qproj_mxfp8(c.dim, c.moe_inter_dim),
    ),
)
x32 = (mx.random.normal((32, c.dim)) * 0.5).astype(mx.bfloat16)
mx.eval(x32, moe.gate.weight, moe.gate.bias)
ref_moe = mx.concatenate([DM.fused_decode_moe_nb(moe, x32[i:i+1], c, mma=True)[0] for i in range(32)], axis=0)
mx.eval(ref_moe)
ref_u16 = np.asarray(ref_moe.view(mx.uint16))
for nb in (17, 20, 24, 31, 32):
    out, _, _ = DM.fused_decode_moe_nb(moe, x32[:nb], c, mma=True)
    mx.eval(out)
    assert np.array_equal(np.asarray(out.view(mx.uint16)), ref_u16[:nb]), f"MoE bit diff at nb={nb}"

# 2. CertG16 & CertINT8 & BF16 head project_argmax / project_logits for nq=17..32 vs nq=1
w_head = (mx.random.normal((4096, 1024)) * 0.05).astype(mx.bfloat16)
mx.eval(w_head)
cert_g16 = HEAD.build_cert_g16_head(w_head)
cert_i8 = HEAD.build_cert_int8_head(w_head)
hx = (mx.random.normal((1, 32, 1024)) * 0.6).astype(mx.bfloat16)
mx.eval(hx)
ref_arg = mx.concatenate([HEAD.project_argmax(hx[:, i:i+1], w_head, cert_g16=cert_g16) for i in range(32)], axis=1)
mx.eval(ref_arg)
ref_arg_np = np.asarray(ref_arg)
for nq in (17, 24, 32):
    a_g16 = HEAD.project_argmax(hx[:, :nq], w_head, cert_g16=cert_g16)
    a_i8 = HEAD.project_argmax(hx[:, :nq], w_head, cert=cert_i8)
    a_bf = mx.argmax(HEAD.project_logits(hx[:, :nq], w_head), axis=-1).astype(mx.int32)
    mx.eval(a_g16, a_i8, a_bf)
    assert np.array_equal(np.asarray(a_g16), ref_arg_np[:, :nq]), f"CertG16 mismatch at nq={nq}"
    assert np.array_equal(np.asarray(a_i8), ref_arg_np[:, :nq]), f"CertINT8 mismatch at nq={nq}"
    assert np.array_equal(np.asarray(a_bf), ref_arg_np[:, :nq]), f"BF16 logits mismatch at nq={nq}"

# 3. Engram rowwise M=17, 24, 32 vs M=1 bit-exactness (MXFP8 & BF16)
c_eng = NS(
    engram_num_embeddings=[64], engram_max_ngram_size=4, engram_n_heads=4,
    engram_head_dim=64, dim=512, hc_mult=4, norm_eps=1e-20,
)
eng = ENG.Engram(c_eng, 0)
eng.set_dtype(mx.bfloat16)
eng.embed.weight = (mx.random.normal(eng.embed.weight.shape) * 1.5).astype(mx.bfloat16)
eng.q_weight = (mx.ones((4, 512)) + mx.random.normal((4, 512)) * 0.1).astype(mx.bfloat16)
eng.k_weight = (mx.ones((4, 512)) + mx.random.normal((4, 512)) * 0.1).astype(mx.bfloat16)
eng_w = (mx.random.normal(eng.wkv.weight.shape) * 0.1).astype(mx.bfloat16)
qw_ew, sc_ew = mx.quantize(eng_w, group_size=32, bits=8, mode="mxfp8")[:2]
eng_ids = np.random.default_rng(77).integers(0, 64, size=(1, 32, 12), dtype=np.int64)
eng_h = (mx.random.normal((1, 32, 4, 512)) * 1.5).astype(mx.bfloat16)
mx.eval(eng.embed.weight, eng.q_weight, eng.k_weight, eng_w, qw_ew, sc_ew, eng_h)

orig_bf16 = eng.wkv
orig_bf16.weight = eng_w
for mode_label, wkv_mod in (
    ("mxfp8", QuantizedProjection(qw_ew, sc_ew, 8, "mxfp8", quantize_input=True)),
    ("bf16", orig_bf16),
):
    eng.wkv = wkv_mod
    ref_eng = [eng(eng_h[:, r:r+1], eng_ids[:, r:r+1, :], None) for r in range(32)]
    mx.eval(*ref_eng)
    for m in (17, 24, 32):
        got = eng(eng_h[:, :m], eng_ids[:, :m, :], None)
        mx.eval(got)
        for r in range(m):
            assert bool(mx.array_equal(got[:, r:r+1], ref_eng[r])), f"Engram({mode_label}) M={m} r={r}"

# 4. Full Block decode_block_verify at R=17, 24, 32 vs sequential R=1 decode_block!
def make_block(layer_id):
    blk = L.Block(c, layer_id)
    blk.set_dtype(mx.bfloat16)
    for kind in ("attn", "ffn"):
        blk[f"hc_{kind}_fn"] = (mx.random.normal((24, 4 * c.dim)) * 0.02).astype(mx.float32)
        blk[f"hc_{kind}_scale"] = mx.full((3,), 0.5, mx.float32)
        blk[f"hc_{kind}_base"] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
    att = blk.attn
    att.attn_sink = (mx.random.normal((c.n_heads,)) * 0.2).astype(mx.float32)
    att.wq_a = qproj_mxfp8(c.q_lora_rank, c.dim)
    att.wkv = qproj_mxfp8(c.head_dim, c.dim)
    att.wq_b = qproj_mxfp8(c.n_heads * c.head_dim, c.q_lora_rank)
    woa_raw = (mx.random.normal((c.o_groups * c.o_lora_rank, c.n_heads * c.head_dim // c.o_groups)) * 0.05).astype(mx.bfloat16)
    wq_a, sc_a = mx.quantize(woa_raw, group_size=32, bits=8, mode="mxfp8")[:2]
    att.wo_a.weight = mx.dequantize(wq_a, sc_a, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    att.wo_b = qproj_mxfp8(c.dim, c.o_groups * c.o_lora_rank)
    blk.ffn.gate.weight = (mx.random.normal((c.n_routed_experts, c.dim)) * 0.03).astype(mx.bfloat16)
    blk.ffn.gate.bias = mx.linspace(0.5, -0.5, c.n_routed_experts).astype(mx.float32)
    blk.ffn.experts.w1 = qproj_mxfp4_3d(c.n_routed_experts, c.moe_inter_dim, c.dim)
    blk.ffn.experts.w3 = qproj_mxfp4_3d(c.n_routed_experts, c.moe_inter_dim, c.dim)
    blk.ffn.experts.w2 = qproj_mxfp4_3d(c.n_routed_experts, c.dim, c.moe_inter_dim)
    blk.ffn.shared_experts.w1 = qproj_mxfp8(c.moe_inter_dim, c.dim)
    blk.ffn.shared_experts.w3 = qproj_mxfp8(c.moe_inter_dim, c.dim)
    blk.ffn.shared_experts.w2 = qproj_mxfp8(c.dim, c.moe_inter_dim)
    object.__setattr__(blk, "_omlx_verify_exact", True)
    object.__setattr__(blk, "_omlx_verify_exact_all_mma", True)
    mx.eval(blk.parameters())
    return blk

blk0 = make_block(0)
blk1 = make_block(1)
assert DF.supported(blk0, c) and DF.supported(blk1, c)
start = 40
def make_primed_cache(ratio):
    bc = DeepseekV41Cache(ratio)
    bc[1] = pack_activation((mx.random.normal((1, c.window_size, c.head_dim)) * 0.2).astype(mx.bfloat16))
    if ratio:
        n_comp = start // ratio
        bc[2] = pack_activation((mx.random.normal((1, n_comp, c.head_dim)) * 0.2).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
        bc[3] = pack_activation((mx.random.normal((1, n_comp, c.index_head_dim)) * 0.2).astype(mx.bfloat16), bits=4)
        rem = start % ratio
        bc[4] = mx.zeros((1, rem, c.head_dim), mx.float32)
        bc[5] = mx.zeros((1, rem, c.head_dim), mx.float32)
    bc[0] = mx.array([start], mx.int32)
    bc.advance(start)
    mx.eval([v for v in bc.cache if v is not None])
    return bc

def clone_cache(src):
    dst = DeepseekV41Cache(src.compress_ratio)
    dst.cache = [mx.array(v) if v is not None else None for v in src.cache]
    dst.advance(src.size())
    mx.eval([v for v in dst.cache if v is not None])
    return dst

base0 = make_primed_cache(0)
base1 = make_primed_cache(2)
h_ver = (mx.random.normal((1, 32, c.hc_mult, c.dim)) * 0.2).astype(mx.bfloat16)
p_ver = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), (1, 32, c.hc_mult))
mx.eval(h_ver, p_ver)

def run_seq(nb):
    c0, c1 = clone_cache(base0), clone_cache(base1)
    outs = []
    for j in range(nb):
        hj, pj = DF.decode_block(blk0, h_ver[:, j:j+1], p_ver[:, j:j+1], c0, {}, start + j, c)
        hj, pj = DF.decode_block(blk1, hj, pj, c1, {}, start + j, c)
        outs.append(hj)
    y = mx.concatenate(outs, axis=1)
    mx.eval(y)
    return np.asarray(y.view(mx.uint16))

def run_blk(nb):
    c0, c1 = clone_cache(base0), clone_cache(base1)
    c0._mtp_verify_state = {}
    c1._mtp_verify_state = {}
    hb, pb = DF.decode_block_verify(blk0, h_ver[:, :nb], p_ver[:, :nb], c0, {}, start, c)
    hb, pb = DF.decode_block_verify(blk1, hb, pb, c1, {}, start, c)
    mx.eval(hb)
    return np.asarray(hb.view(mx.uint16))

for nb in (17, 24, 32):
    r_seq = run_seq(nb)
    r_blk = run_blk(nb)
    assert np.array_equal(r_seq, r_blk), f"Full Block R={nb} decode_block_verify bit mismatch!"

print("WIDE32_METAL_0BIT_PARITY_OK")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{repo_root}"
    res = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "WIDE32_METAL_0BIT_PARITY_OK" in res.stdout


def test_w4_3_copy_3tier_and_calibrator_contracts(tmp_path):
    """Verify 7->15->31 3-tier copy ramp, SplitCal, SibCal, Renewal-Reward, k=0 bonus, and autoskip."""
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
import omlx.patches.mlx_lm_mtp.context_copy as cc
import omlx.patches.mlx_lm_mtp.batch_generator as bg

assert str(sys.argv[1]) in cc.__file__
assert str(sys.argv[1]) in bg.__file__

# --- 1. 3-tier 7 -> 15 -> 31 ContextCopy ramp ---
assert cc.MAX_COPY == 15
assert cc.MAX_COPY_WIDE == 31
assert cc._MID_VERBATIM == 32

block = list(range(5000, 5200))  # 200 unique tokens
history = block + [99999] + block[:35]
anchor = block[35]  # 36-token verbatim match (>= 32, < 64)
c = cc.ContextCopy(image_token_id=777)
c.sync(history, [anchor], len(history))

# Tier 0 (streak 0): narrow = 7
p0 = c.propose_wide(anchor, room=100, narrow=7, wide=31)
assert len(p0) == 7 and p0 == block[36:43]

# Tier 1 (streak 1, full accept of 7 + >=32 verbatim match): mid = 15
c.observe(7, 7)
assert c.wide is True and c.wide_streak == 1
c.sync(history + [anchor], block[36:44], len(history) + 8)
p1 = c.propose_wide(block[43], room=100, narrow=7, wide=31)
assert len(p1) == 15 and p1 == block[44:59]

# Tier 2 (streak 2): stays mid=15 when verbatim match < 64 (_CAP), preventing wasted
# R=32 passes on short 32..63-token verbatim blocks (e.g. JSON tool blocks).
c.observe(15, 15)
assert c.wide is True and c.wide_streak == 2
c.sync(history + [anchor] + block[36:44], block[44:60], len(history) + 24)
p1b = c.propose_wide(block[59], room=100, narrow=7, wide=31)
assert len(p1b) == 15 and p1b == block[60:75]

# Once a full _CAP=64 verbatim match is confirmed with streak>=2, escalates to wide=31!
c.observe(15, 15)
assert c.wide is True and c.wide_streak == 3
c.sync(history + [anchor] + block[36:60], block[60:76], len(history) + 40)
p2 = c.propose_wide(block[75], room=100, narrow=7, wide=31)
assert len(p2) == 31 and p2 == block[76:107]

# Room cap respects remaining budget
p_cap = c.propose_wide(block[75], room=20, narrow=7, wide=31)
assert len(p_cap) == 20 and p_cap == block[76:96]

# Partial accept resets immediately to tier 0 (narrow = 7)
c.observe(20, 31)
assert c.wide is False and c.wide_streak == 0
p3 = c.propose_wide(block[75], room=100, narrow=7, wide=31)
assert len(p3) == 7 and p3 == block[76:83]

# Short verbatim span (< 32) stays narrow even with streak >= 2
short_b = list(range(6000, 6050))
hs = short_b + [88888] + short_b[:20]
cs = cc.ContextCopy()
cs.sync(hs, [short_b[20]], len(hs))
cs.observe(7, 7)
cs.observe(15, 15)
ps = cs.propose_wide(short_b[20], room=100, narrow=7, wide=31)
assert len(ps) == 7

# Legacy 2-tier wide=15 preserves exact _CAP=64 behavior
c15 = cc.ContextCopy()
c15.sync(history, [anchor], len(history))  # 36-token match < 64
c15.observe(7, 7)
assert len(c15.propose_wide(anchor, room=100, narrow=7, wide=15)) == 7

# --- 2. _DraftCalibrator: Renewal-Reward, SplitCal, k=0 counterfactual bonus, SibCal, Autoskip ---
curve = (27.7, 32.9, 38.1, 42.8, 46.3, 50.7)
tree_curve = (27.7, 32.9, 38.1, 42.9, 47.4, 51.9, 55.8, 59.3)

# Renewal-Reward protects k=1 from false hot-streak d0 skips (p1=0.25 > 0.19)
# while trimming low-marginal k>=2 drafts during fast streams (rate=0.08 tok/ms)
# and still allowing k=0 on genuinely degenerate rounds (p1=0.15 < 0.19)!
hard_p = [0.25, 0.20, 0.15, 0.10, 0.10]
k_ratio_h, _ = bg._choose_linear_cut_k(hard_p, curve, min_k=0, rate=None)
k_rr_h, _ = bg._choose_linear_cut_k(hard_p, curve, min_k=0, rate=0.08)
assert k_ratio_h == 1 and k_rr_h == 1, f"expected k=1 protection, got {k_ratio_h}, {k_rr_h}"

degen_p = [0.15, 0.10, 0.05, 0.05, 0.05]
k_rr_d, _ = bg._choose_linear_cut_k(degen_p, curve, min_k=0, rate=0.08)
assert k_rr_d == 0, f"expected k=0 on degenerate round, got {k_rr_d}"

mid_p = [0.85, 0.35, 0.15, 0.10, 0.10]
k_ratio_m, _ = bg._choose_linear_cut_k(mid_p, curve, min_k=0, rate=None)
k_rr_m, _ = bg._choose_linear_cut_k(mid_p, curve, min_k=0, rate=0.08)
assert k_ratio_m == 2 and k_rr_m == 1, f"expected ratio=2 rr=1, got {k_ratio_m}, {k_rr_m}"

# Renewal-Reward keeps deeper drafts on easy rounds during a slow stream (rate=0.05)
easy_p = [0.95, 0.90, 0.85, 0.42, 0.85]
k_ratio_e, _ = bg._choose_linear_cut_k(easy_p, curve, min_k=0, rate=None)
k_rr_e, _ = bg._choose_linear_cut_k(easy_p, curve, min_k=0, rate=0.05)
assert k_rr_e >= k_ratio_e and k_rr_e == 5

# SplitCal adapts downward when ConfidenceHead over-predicts (T>0) and stays deterministic
cal_s1 = bg._DraftCalibrator(is_sampled=True)
cal_s2 = bg._DraftCalibrator(is_sampled=True)
for cal in (cal_s1, cal_s2):
    for _ in range(25):
        cal.observe(
            raw_probs=[0.85, 0.80, 0.75, 0.70, 0.65],
            native_k=3, native_m=0, emitted_tokens=1, modelled_ms=42.8,
        )
assert cal_s1.factor(0) == cal_s2.factor(0) < 0.40
assert cal_s1.calibrate_probs([0.85])[0] < 0.35

# Counterfactual k=0 bonus update restores factor when skipped drafts would have matched
cal_z = bg._DraftCalibrator(is_sampled=False)
for _ in range(20):
    cal_z.observe(raw_probs=[0.80], native_k=1, native_m=0, emitted_tokens=1, modelled_ms=32.9)
low_f = cal_z.factor(0)
assert low_f < 0.45
for _ in range(25):
    cal_z.observe(raw_probs=[0.50], native_k=0, native_m=0, emitted_tokens=1, modelled_ms=27.7, d0_match=True)
assert cal_z.factor(0) > low_f + 0.30

# SibCal increases p2 on high runner-up hit streams and reduces p2 on low hit streams
cal_hi = bg._DraftCalibrator(is_sampled=False)
cal_lo = bg._DraftCalibrator(is_sampled=False)
for _ in range(25):
    cal_hi.observe(raw_probs=[0.6, 0.6], native_k=2, native_m=0, emitted_tokens=1, modelled_ms=38.1,
                   raw_p2=[0.12, 0.12], sib_obs_limit=1, sib_hit_pos=0)
    cal_lo.observe(raw_probs=[0.6, 0.6], native_k=2, native_m=0, emitted_tokens=1, modelled_ms=38.1,
                   raw_p2=[0.25, 0.25], sib_obs_limit=1, sib_hit_pos=-1)
assert cal_hi.sib_factor() > 1.35
assert cal_lo.sib_factor() < 0.50

# Renewal-Reward Markov Tree accepts high-value branch and rejects weak branch
plan_win = bg._plan_markov_tree(
    [1, 2, 3, 4, 5],
    [0, 11, 12, 13, 14, 15, 11, 21, 31],
    [0.45, 0.85, 0.85, 0.80, 0.75, 0.40, 0.10, 0.10, 0.10, 0.10, 0.85, 0.85],
    5, tree_curve, 0, max_nodes=8, lin_cost_curve=curve, rate=0.055,
)
assert plan_win is not None and len(plan_win[1]) <= 8

plan_lose = bg._plan_markov_tree(
    [1, 2, 3, 4, 5],
    [0, 11, 12, 13, 14, 15, 11, 21, 31],
    [0.92, 0.90, 0.88, 0.85, 0.80, 0.03, 0.02, 0.02, 0.02, 0.02, 0.50, 0.50],
    5, tree_curve, 0, max_nodes=8, lin_cost_curve=curve, rate=0.08,
)
assert plan_lose is None

# Degenerate-stream clock-free autoskip never fires on healthy streams, fires on 0-accept noise
cal_ok = bg._DraftCalibrator(is_sampled=False)
for _ in range(32):
    cal_ok.observe(raw_probs=[0.6], native_k=2, native_m=1, emitted_tokens=2, modelled_ms=38.1)
    assert cal_ok.consume_autoskip() is False

cal_deg = bg._DraftCalibrator(is_sampled=True)
for _ in range(16):
    cal_deg.observe(raw_probs=[0.4], native_k=1, native_m=0, emitted_tokens=1, modelled_ms=33.9)
skips = sum(1 for _ in range(20) if cal_deg.consume_autoskip())
assert skips == 16

print("W4_3_COPY_AND_CALIBRATOR_OK")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{repo_root}"
    res = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "W4_3_COPY_AND_CALIBRATOR_OK" in res.stdout
