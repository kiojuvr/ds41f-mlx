"""Overlay #16 (prefill-attn-act-fused) receipt integrity and Metal GPU parity/bit-exact tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

mx = pytest.importorskip('mlx.core')
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES, apply_mtp_patches


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_all_overlays(root: Path) -> None:
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(root, filter='data')
    apply_mtp_patches(root)


def test_prefill_attn_act_fused_overlay_receipt_and_chain(tmp_path):
    assert 'prefill-attn-act-fused' in OVERLAYS
    idx = OVERLAYS.index('prefill-attn-act-fused')
    assert idx == OVERLAYS.index('target-proj-bfx-fused') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=tmp_path,
            check=True,
        )
    receipt = json.loads((SOURCES / 'prefill-attn-act-fused.json').read_text())
    assert _sha256(SOURCES / 'prefill-attn-act-fused.patch') == receipt['patch_sha256']
    for rel, entry in receipt['files'].items():
        assert _sha256(tmp_path / rel) == entry['after'], rel


def test_prefill_attn_act_fused_metal_parity_and_bit_exactness(tmp_path):
    """Verify on Metal GPU:
    1. Lossless BF16 KV pre-decode (window FP8*2^e, pooled FP4*FP8) is 100% bit-exact to unpack_activation.
    2. Vectorized BF16 activation/HC/routing kernels (quantize_fp8_activation across all 65,536 BF16
       patterns & non-contiguous slices, quantize_fp8_from_groups, quantize_paired_swiglu_activation,
       quantize_swiglu_activation, fused_hc_post, combine_sorted_experts) are 100% raw uint16 bit-exact
       to their scalar reference kernels.
    3. 2-Stage 4x4-MMA prefill_two_stage_attention_fused matches reference across odd L=17 start=0,
       SWA, compressed start=1024, partial old_len < W, CED skip old_len=0, huge sink=150 (overflow-free),
       dynamic quant_pre_woa True/False, and multi-chunk q_chunk (0 uint16 diff for q_chunk >= W).
    4. prefill_two_stage_attention_explicit (via kernels.packed_sparse_attention) matches
       pa.rounded_packed_attention on P6 suffix cone geometry (including all-masked rows) while
       leaving L <= 16 100% bit-exact on pa.rounded_packed_attention.
    5. Attention.__call__ respects dynamic numerical_profile() gating, caches _pooled_bf16 per chunk,
       and Indexer caches _prefill_candidates_flat across layers sharing candidate blocks.
    """
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import os
import sys
from types import SimpleNamespace
import mlx.core as mx
import numpy as np

overlay_root = sys.argv[1]
# Preserve compiled native glm_fast extension from site-packages if installed, then overlay v16 patches.
import omlx.patches.deepseek_v41 as _pkg
_pkg.__path__.insert(0, os.path.join(overlay_root, "omlx", "patches", "deepseek_v41"))

from omlx.patches.deepseek_v41 import activation as ACT
from omlx.patches.deepseek_v41 import fused_attention as FA
from omlx.patches.deepseek_v41 import hyper_connection as HC
from omlx.patches.deepseek_v41 import kernels as K
from omlx.patches.deepseek_v41 import language as LANG
from omlx.patches.deepseek_v41 import packed_attention as PA
from omlx.patches.deepseek_v41 import quantization as Q
from omlx.patches.deepseek_v41 import routing as RT
from omlx.custom_kernels.glm_moe_dsa import fast as glm_fast

for mod in (ACT, FA, HC, K, LANG, RT):
    assert overlay_root in mod.__file__, f"expected overlay module, got {mod.__file__}"

def assert_u16_exact(name, a, b):
    mx.eval(a, b)
    diff = int(mx.sum(a.view(mx.uint16) != b.view(mx.uint16)).item())
    assert diff == 0, f"{name}: {diff} raw uint16 mismatches"

mx.random.seed(2026)

# 1. Lossless BF16 KV decode bit-exactness
win_p = Q.pack_activation((mx.random.normal((1, 256, 512)) * 0.5).astype(mx.bfloat16))
pool_p = Q.pack_activation(
    (mx.random.normal((1, 512, 512)) * 0.5).astype(mx.bfloat16),
    bits=4, group_size=16, e4m3_scale=True,
)
assert_u16_exact("decode_win", FA.decode_window_kv_bf16(win_p), Q.unpack_activation(win_p)[0])
assert_u16_exact(
    "decode_pool",
    FA.decode_pooled_kv_bf16(pool_p),
    Q.unpack_activation(pool_p, bits=4, group_size=16, e4m3_scale=True)[0],
)

# 2. Vectorized BF16 activation, HC post, and routing bit-exactness vs scalar reference kernels
u16 = mx.arange(65536, dtype=mx.uint16)
u16_fin = mx.where((u16 & 0x7F80) == 0x7F80, mx.array(0, mx.uint16), u16).reshape(2048, 32)
x_all = u16_fin.view(mx.bfloat16)
ref_all = ACT._kernel()(
    inputs=[x_all], template=[("T", mx.bfloat16)],
    grid=(x_all.size, 1, 1), threadgroup=(256, 1, 1),
    output_shapes=[x_all.shape], output_dtypes=[mx.bfloat16],
)[0]
assert_u16_exact("fp8_all_65536", ACT.quantize_fp8_activation(x_all), ref_all)

# Non-contiguous slice test
x_nc = mx.random.normal((64, 256)).astype(mx.bfloat16)[:, ::2]
ref_nc = ACT._kernel()(
    inputs=[mx.contiguous(x_nc)], template=[("T", mx.bfloat16)],
    grid=(x_nc.size, 1, 1), threadgroup=(256, 1, 1),
    output_shapes=[x_nc.shape], output_dtypes=[mx.bfloat16],
)[0]
assert_u16_exact("fp8_noncontig", ACT.quantize_fp8_activation(x_nc), ref_nc)

x_grp = mx.random.normal((1, 8, 64, 1024)).astype(mx.bfloat16)
ref_grp = ACT.quantize_fp8_activation(x_grp.transpose(0, 2, 1, 3).flatten(-2))
assert_u16_exact("fp8_from_groups", ACT.quantize_fp8_from_groups(x_grp), ref_grp)

pair = mx.random.normal((128, 9216)).astype(mx.bfloat16)
w_t = mx.random.uniform(0.0, 1.0, (128,)).astype(mx.float32)
for weights, lim, tag in [(w_t, 7.0, "w_lim"), (None, 0.0, "nw_nolim")]:
    ref_p = ACT._kernel(paired=True)(
        inputs=[pair, weights if weights is not None else mx.ones((1,)), mx.array([lim], mx.float32)],
        template=[("T", mx.bfloat16), ("N", pair.size // 2), ("D", 4608), ("WEIGHTED", weights is not None)],
        grid=(pair.size // 2, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(128, 4608)], output_dtypes=[mx.bfloat16],
    )[0]
    assert_u16_exact(f"paired_swiglu_{tag}", ACT.quantize_paired_swiglu_activation(pair, weights, mx.bfloat16, lim), ref_p)

    g_t, u_t = mx.contiguous(pair[:, :4608]), mx.contiguous(pair[:, 4608:])
    ref_s = ACT._kernel(tail=True)(
        inputs=[g_t, u_t, weights if weights is not None else mx.ones((1,)), mx.array([lim], mx.float32)],
        template=[("T", mx.bfloat16), ("D", 4608), ("WEIGHTED", weights is not None)],
        grid=(g_t.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[g_t.shape], output_dtypes=[mx.bfloat16],
    )[0]
    assert_u16_exact(f"swiglu_{tag}", ACT.quantize_swiglu_activation(g_t, u_t, weights, mx.bfloat16, lim), ref_s)

hc_x = mx.random.normal((1, 64, 5120)).astype(mx.bfloat16)
hc_res = mx.random.normal((1, 64, 4, 5120)).astype(mx.bfloat16)
hc_post = mx.random.normal((1, 64, 4)).astype(mx.float32)
hc_comb = mx.random.normal((1, 64, 4, 4)).astype(mx.float32)
ref_hc = HC._post_kernel()(
    inputs=[hc_x, hc_res, hc_post, hc_comb], template=[("T", mx.bfloat16), ("D", 5120)],
    grid=(hc_x.size, 1, 1), threadgroup=(256, 1, 1),
    output_shapes=[hc_res.shape], output_dtypes=[mx.bfloat16],
)[0]
assert_u16_exact("hc_post_bf4", HC.fused_hc_post(hc_x, hc_res, hc_post, hc_comb), ref_hc)

rt_x = mx.random.normal((64 * 6, 1, 5120)).astype(mx.bfloat16)
rt_inv = mx.array(np.random.default_rng(3).permutation(64 * 6), dtype=mx.uint32)
rt_sh = mx.random.normal((1, 64, 5120)).astype(mx.bfloat16)
ref_rt = RT._kernel()(
    inputs=[rt_x, rt_inv, rt_sh], template=[("T", mx.bfloat16), ("D", 5120), ("K", 6)],
    grid=(rt_sh.size, 1, 1), threadgroup=(256, 1, 1),
    output_shapes=[rt_sh.shape], output_dtypes=[mx.bfloat16],
)[0]
assert_u16_exact("combine_sorted_bf8", RT.combine_sorted_experts(rt_x, rt_inv, rt_sh), ref_rt)

# 3. 2-Stage fused prefill attention parity across edge geometries & chunking
H, D, RD = 64, 512, 64
has_glm = glm_fast.has_symbol("deepseek_v41_packed_attention")
for name, L, start, old_len, W, C, NC, ratio, quant_pre_woa, big_sink in [
    ("odd_L17_start0_swa",      17,    0,   0, 128,   0,   0, 0, False, False),
    ("L64_start0_swa_qT",       64,    0,   0, 512,   0,   0, 0, True,  False),
    ("L64_start1024_comp_qT",   64, 1024, 128, 128, 512, 600, 2, True,  False),
    ("L64_start1024_comp_qF",   64, 1024, 128, 128, 512, 600, 2, False, False),
    ("partial_old50_L100",     100,   50,  50, 128, 128, 200, 1, False, False),
    ("ced_skip_old0_start500",  64,  500,   0, 128, 256, 600, 1, False, False),
    ("big_sink_150",            32, 1024, 128, 128, 128, 600, 2, True,  True),
]:
    q_raw = (mx.random.normal((1, L, H, D)) * 0.25).astype(mx.bfloat16)
    win = Q.pack_activation((mx.random.normal((1, old_len + L, D)) * 0.25).astype(mx.bfloat16))
    pooled = (
        Q.pack_activation((mx.random.normal((1, NC, D)) * 0.25).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
        if NC else mx.zeros((1, 0, D // 2 + D // 16), mx.uint8)
    )
    ci = mx.array(np.random.default_rng(100 + L).integers(-1, max(1, NC), size=(1, L, C), dtype=np.int32)) if C else mx.zeros((1, L, 0), mx.int32)
    sink = (mx.ones((H,), mx.float32) * 150.0) if big_sink else (mx.random.normal((H,)) * 0.5).astype(mx.float32)
    angles = mx.arange(start, start + L, dtype=mx.float32)[:, None] * (1.0 / (10000.0 ** (mx.arange(0, RD, 2, dtype=mx.float32) / RD)))[None, :]
    cos, sin = mx.cos(angles), mx.sin(angles)

    out_gm = FA.prefill_two_stage_attention_fused(
        q_raw, win, pooled, ci, sink, D ** -0.5,
        start=start, ratio=ratio, window_size=W, cos=cos, sin=sin, quant_pre_woa=quant_pre_woa,
    )
    mx.eval(out_gm)
    assert out_gm.shape == (1, 8, L, 4096) and out_gm.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(out_gm)).item()), f"{name}: non-finite output"
    if has_glm:
        q_hm = ACT.rope_activation(q_raw, cos, sin, out_heads_major=True)
        o_hm = glm_fast.deepseek_v41_packed_attention(
            q_hm, win[:, None], pooled, ci[:, None].astype(mx.uint32),
            sink, D ** -0.5, start, max(ratio, 1), W,
        )
        ref_gm = ACT.rope_activation(o_hm, cos, sin, inverse=True, quantize=quant_pre_woa, heads_major=True, out_groups=8)
        mx.eval(ref_gm)
        diff = mx.abs(out_gm.astype(mx.float32) - ref_gm.astype(mx.float32))
        mean_abs = float(mx.mean(diff).item())
        max_abs = float(mx.max(diff).item())
        assert mean_abs < 1.5e-4, f"{name}: mean_abs={mean_abs}"
        if not quant_pre_woa:
            assert max_abs < 5e-3, f"{name}: max_abs={max_abs}"

# Multi-chunk q_chunk >= W bit-exactness
L_ch, W_ch, C_ch, NC_ch = 200, 128, 128, 150
q_ch = (mx.random.normal((1, L_ch, H, D)) * 0.25).astype(mx.bfloat16)
win_ch = Q.pack_activation((mx.random.normal((1, L_ch, D)) * 0.25).astype(mx.bfloat16))
pool_ch = Q.pack_activation((mx.random.normal((1, NC_ch, D)) * 0.25).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
ci_ch = mx.array(np.random.default_rng(77).integers(-1, NC_ch, size=(1, L_ch, C_ch), dtype=np.int32))
sink_ch = (mx.random.normal((H,)) * 0.5).astype(mx.float32)
ang_ch = mx.arange(0, L_ch, dtype=mx.float32)[:, None] * (1.0 / (10000.0 ** (mx.arange(0, RD, 2, dtype=mx.float32) / RD)))[None, :]
cos_ch, sin_ch = mx.cos(ang_ch), mx.sin(ang_ch)
assert_u16_exact(
    "q_chunk_128_vs_8192",
    FA.prefill_two_stage_attention_fused(
        q_ch, win_ch, pool_ch, ci_ch, sink_ch, D ** -0.5,
        start=0, ratio=2, window_size=W_ch, cos=cos_ch, sin=sin_ch, quant_pre_woa=True, q_chunk=128,
    ),
    FA.prefill_two_stage_attention_fused(
        q_ch, win_ch, pool_ch, ci_ch, sink_ch, D ** -0.5,
        start=0, ratio=2, window_size=W_ch, cos=cos_ch, sin=sin_ch, quant_pre_woa=True, q_chunk=8192,
    ),
)

# 4. Explicit P6 suffix cone path (L > 16) vs rounded_packed_attention, and L <= 16 untouched bit-exact
for L_c, expect_exact in [(16, True), (37, False)]:
    q_c = (mx.random.normal((1, L_c, H, D)) * 0.25).astype(mx.bfloat16)
    win_c = Q.pack_activation((mx.random.normal((1, 200, D)) * 0.25).astype(mx.bfloat16))
    pool_c = Q.pack_activation((mx.random.normal((1, 300, D)) * 0.25).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
    rng = np.random.default_rng(500 + L_c)
    wi_np = rng.integers(-1, 200, size=(1, L_c, 127), dtype=np.int32)
    ci_np = rng.integers(-1, 300, size=(1, L_c, 256), dtype=np.int32)
    wi_np[0, 0, :] = -1
    ci_np[0, 0, :] = -1
    wi_c, ci_c = mx.array(wi_np), mx.array(ci_np)
    sink_c = (mx.random.normal((H,)) * 0.5).astype(mx.float32)
    ref_c = PA.rounded_packed_attention(q_c, win_c, pool_c, wi_c, ci_c, sink_c, D ** -0.5)
    out_c = K.packed_sparse_attention(q_c, win_c, pool_c, wi_c, ci_c, sink_c, D ** -0.5)
    mx.eval(ref_c, out_c)
    if expect_exact:
        assert_u16_exact("packed_sparse_L16_untouched", out_c, ref_c)
    else:
        assert bool(mx.all(mx.isfinite(out_c)).item())
        assert float(mx.max(mx.abs(out_c[:, 0])).item()) == 0.0
        diff_c = mx.abs(out_c.astype(mx.float32) - ref_c.astype(mx.float32))
        assert float(mx.mean(diff_c).item()) < 1e-4
        assert float(mx.max(diff_c).item()) < 2e-3

# 5. Attention.__call__ dynamic profile gating + _pooled_bf16 & _prefill_candidates_flat caching
cfg = SimpleNamespace(
    dim=512, q_lora_rank=128, n_heads=64, head_dim=512, rope_head_dim=64,
    o_groups=8, o_lora_rank=64, window_size=128, norm_eps=1e-6,
    rope_theta=10000.0, compress_rope_theta=160000.0, original_seq_len=65536,
    rope_factor=16.0, beta_fast=32, beta_slow=1,
    compress_ratios=[2, 2], kv_source_layers=[0], index_source_layers=[],
    candidate_source_layer=-1, candidate_block_size=16, candidate_topk_blocks=4,
    index_n_heads=8, index_head_dim=64, index_topk=32,
)
att0 = LANG.Attention(cfg, 0)
att1 = LANG.Attention(cfg, 1)
# Quantize wo_b to exercise quantize_fp8_from_groups path
for att in (att0, att1):
    w_q, w_s = mx.quantize((mx.random.normal((512, 512)) * 0.04).astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")[:2]
    att.wo_b = Q.QuantizedProjection(w_q, w_s, 8, "mxfp8", biases=None, group_size=32, quantize_input=True)
    att.wq_b.weight = (mx.random.normal(att.wq_b.weight.shape) * 0.02).astype(mx.bfloat16)
    att.wo_a.weight = (mx.random.normal(att.wo_a.weight.shape) * 0.02).astype(mx.bfloat16)
    att.wq_a.weight = (mx.random.normal(att.wq_a.weight.shape) * 0.02).astype(mx.bfloat16)
    att.wkv.weight = (mx.random.normal(att.wkv.weight.shape) * 0.02).astype(mx.bfloat16)
    if hasattr(att, "compressor"):
        att.compressor.wkv.weight = (mx.random.normal(att.compressor.wkv.weight.shape) * 0.02).astype(mx.bfloat16)
        att.compressor.wgate.weight = (mx.random.normal(att.compressor.wgate.weight.shape) * 0.02).astype(mx.bfloat16)

from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
x_in = (mx.random.normal((1, 24, 512)) * 0.25).astype(mx.bfloat16)
ci_shared = mx.array(np.random.default_rng(11).integers(-1, 12, size=(1, 24, 32), dtype=np.int32))
seen_quant_flags = []
orig_fn = LANG.prefill_two_stage_attention_fused
def spy_fn(*args, **kwargs):
    seen_quant_flags.append((kwargs.get("quant_pre_woa"), kwargs.get("pooled_bf16") is not None))
    return orig_fn(*args, **kwargs)
LANG.prefill_two_stage_attention_fused = spy_fn

import ds41f_mlx.execution_identity as _exec_id
for prof, expect_q in [("flash-1017-pre-woa-fp8-v1", True), ("flash-original-woa-v1", False)]:
    _exec_id._admitted_variant = SimpleNamespace(numerics=prof)
    c0, c1 = DeepseekV41Cache(2), DeepseekV41Cache(0)
    shared = {"idx": ci_shared}
    y0 = att0(x_in, c0, shared, 0)
    assert "_pooled_bf16" in shared and shared["_pooled_bf16"][0] is shared["kv"]
    cached_arr = shared["_pooled_bf16"][1]
    y1 = att1(x_in, c1, shared, 0)
    assert shared["_pooled_bf16"][1] is cached_arr
    mx.eval(y0, y1)
    assert y0.shape == (1, 24, 512) and y1.shape == (1, 24, 512)
    assert seen_quant_flags[-2:] == [(expect_q, True), (expect_q, True)]

# Verify Indexer _prefill_candidates_flat caching across layers sharing blocks
cfg_idx = SimpleNamespace(
    dim=64, q_lora_rank=32, head_dim=64, norm_eps=1e-6, rope_head_dim=32,
    rope_theta=10000.0, compress_rope_theta=160000.0, original_seq_len=65536,
    rope_factor=16.0, beta_fast=32, beta_slow=1,
    kv_source_layers=[], index_n_heads=4, index_head_dim=32, index_topk=16,
    candidate_source_layer=0, candidate_block_size=8, candidate_topk_blocks=4,
)
idx1 = LANG.Indexer(cfg_idx, 1)
idx2 = LANG.Indexer(cfg_idx, 2)
for idx_m in (idx1, idx2):
    idx_m.wq_b.weight = (mx.random.normal(idx_m.wq_b.weight.shape) * 0.02).astype(mx.bfloat16)
    idx_m.weights_proj.weight = (mx.random.normal(idx_m.weights_proj.weight.shape) * 0.02).astype(mx.bfloat16)
blocks = mx.array(np.random.default_rng(13).integers(0, 4, size=(1, 20, 4), dtype=np.int32))
shared_idx = {
    "index_k": Q.pack_activation((mx.random.normal((1, 40, 32)) * 0.25).astype(mx.bfloat16), bits=4),
    "candidates": blocks,
}
x_i = (mx.random.normal((1, 20, 64)) * 0.25).astype(mx.bfloat16)
qr_i = (mx.random.normal((1, 20, 32)) * 0.25).astype(mx.bfloat16)
out_i1 = idx1(x_i, qr_i, None, DeepseekV41Cache(0), shared_idx, 20, 1)
assert "_prefill_candidates_flat" in shared_idx and shared_idx["_prefill_candidates_flat"][0] is blocks
flat_cached = shared_idx["_prefill_candidates_flat"][1]
out_i2 = idx2(x_i, qr_i, None, DeepseekV41Cache(0), shared_idx, 20, 1)
assert shared_idx["_prefill_candidates_flat"][1] is flat_cached
mx.eval(out_i1, out_i2)
assert out_i1.shape == (1, 20, 16) and out_i2.shape == (1, 20, 16)

print("ALL OVERLAY 16 METAL TESTS PASSED")
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f'STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    assert 'ALL OVERLAY 16 METAL TESTS PASSED' in proc.stdout
