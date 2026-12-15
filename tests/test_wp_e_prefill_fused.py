"""WP-E (prefill-fused) overlay integrity, Metal kernel bit-exactness, and prefill parity tests."""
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


def test_prefill_fused_overlay_receipt_and_chain(tmp_path):
    assert 'prefill-fused' in OVERLAYS
    assert OVERLAYS.index('prefill-fused') == OVERLAYS.index('wide-verify-copy') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS:
        patch = SOURCES / f'{label}.patch'
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(patch)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'prefill-fused':
            receipt = json.loads((SOURCES / 'prefill-fused.json').read_text())
            assert _sha256(patch) == receipt['patch_sha256']
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_wp_e_metal_kernels_parity_and_boundaries(tmp_path):
    """End-to-end Metal verification of all WP-E prefill kernels against exact oracles."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace
import mlx.core as mx
import numpy as np

import ds41f_mlx.execution_identity as ei
from ds41f_mlx.model_execution import activation as base_act
from ds41f_mlx.model_execution import quantization as base_quant

# Load native glm_moe_dsa if available BEFORE overlaying pure-python omlx
try:
    from omlx.custom_kernels.glm_moe_dsa import fast as _glm_fast
except Exception:
    _glm_fast = None

overlay_root = sys.argv[1]
sys.path.insert(0, overlay_root)
for _k in list(sys.modules):
    if _k.startswith('omlx.patches'):
        del sys.modules[_k]
import omlx
omlx.__path__.insert(0, overlay_root + '/omlx')

from omlx.patches.deepseek_v41 import (
    activation as act,
    engram as eng,
    fused_attention as fa,
    hyper_connection as hc,
    kernels as kern,
    language as lang,
    packed_attention as pa,
    packed_kv as pkv,
    quantization as quant,
)
from omlx.patches.deepseek_v41.config import ModelConfig

assert overlay_root in fa.__file__
assert overlay_root in pkv.__file__
assert overlay_root in lang.__file__


def exact(a, b, msg=''):
    aa = np.asarray(a.view(mx.uint8))
    bb = np.asarray(b.view(mx.uint8))
    diff = int(np.count_nonzero(aa != bb))
    assert diff == 0, f'{msg}: {diff}/{aa.size} byte mismatches'


mx.random.seed(2026)

# 1. C0 bit-exact fused_mma_attention vs _mma_attention (prefill, decode, partial valid)
H, D, W, C = 64, 512, 128, 512
scale = D ** -0.5
sink = (mx.random.normal((H,)) * 0.1).astype(mx.float32)
for L, nc in [(1, 2048), (4, 1024), (128, 1024), (256, 2048)]:
    nw = 127 + L
    q = (mx.random.normal((1, L, H, D)) * 0.1).astype(mx.bfloat16)
    win = quant.pack_activation((mx.random.normal((1, nw, D)) * 0.1).astype(mx.bfloat16))
    pooled = quant.pack_activation((mx.random.normal((1, nc, D)) * 0.1).astype(mx.bfloat16), 4, 16, True)
    wi = (mx.arange(L)[:, None] + mx.arange(W)[None, :])[None].astype(mx.int32)
    # Include some -1 masked slots to test invalid handling
    ci_np = np.sort(np.random.default_rng(L + nc).integers(-16, nc, size=(1, L, C), dtype=np.int32), axis=-1)
    ci_np[ci_np < 0] = -1
    ci = mx.array(ci_np, mx.int32)
    ref = pa._mma_attention(q, win, pooled, wi, ci, sink, scale)
    got = pa.rounded_packed_attention(q, win, pooled, wi, ci, sink, scale)
    mx.eval(ref, got)
    exact(got, ref, f'fused_mma_attention L={L} nc={nc}')
print('PASS 1: fused_mma_attention C0 bit-exact')

# 2. fused_pack_activation bit-exact vs ds41f_mlx baseline_quant (all boundaries, dtypes, exponents, strides)
codes = np.asarray(mx.from_fp8(mx.arange(127, dtype=mx.uint8), dtype=mx.float32))
mid = (codes[:-1] + codes[1:]) / 2
edges = np.concatenate([mid, np.nextafter(mid, -np.inf), np.nextafter(mid, np.inf)])
rows = np.zeros((len(edges) * 2 + 2, 32), np.float32)
rows[: 2 * len(edges), 0] = np.concatenate([edges, -edges])
rows[: 2 * len(edges), -1] = 448
rows[-1] = -0.0
for dtype in (mx.float32, mx.float16, mx.bfloat16):
    exps = (-10, 0, 6) if dtype == mx.float16 else (-110, -10, 0, 10, 110)
    for e in exps:
        x = mx.array(rows * np.float32(2.0**e)).astype(dtype)
        exact(quant.pack_activation(x), base_quant.pack_activation(x), f'pack fp8 dtype={dtype} e={e}')
    for n in (1, 4, 65, 129):
        x = mx.random.normal((1, n * 2, 512)).astype(dtype)[:, ::2]
        for bits, gs, e4m3 in ((8, 32, False), (4, 32, False), (4, 16, True), (8, 16, False)):
            exact(
                quant.pack_activation(x, bits, gs, e4m3),
                base_quant.pack_activation(x, bits, gs, e4m3),
                f'pack ({bits},{gs},{e4m3}) dtype={dtype} n={n}',
            )
    exact(
        quant.pack_activation(mx.zeros((1, 0, 512), dtype)),
        base_quant.pack_activation(mx.zeros((1, 0, 512), dtype)),
        f'pack empty dtype={dtype}',
    )
print('PASS 2: fused_pack_activation bit-exact across all boundaries/dtypes/strides')

# 3. quantize_fp4_activation bit-exact vs compiled reference
for dtype in (mx.bfloat16, mx.float16, mx.float32):
    x4 = (mx.random.normal((1, 64, 16, 128)) * 0.3).astype(dtype)
    ref4 = quant._compiled_quantize_activation(x4, 4, 32, False)
    got4 = quant.quantize_activation(x4, bits=4)
    mx.eval(ref4, got4)
    exact(got4, ref4, f'quantize_fp4_activation dtype={dtype}')
print('PASS 3: quantize_fp4_activation bit-exact')

# 4. rope_activation: all layouts, fused exact pre_woa, fused exact FP4, range vs mx.array, profile gate
cfg = SimpleNamespace(
    rope_head_dim=64, rope_theta=10000.0, compress_rope_theta=1000000.0,
    original_seq_len=32768, beta_fast=32, beta_slow=1, rope_factor=4.0,
)
L = 64
pos_range = range(1000, 1000 + L)
pos_arr = mx.arange(1000, 1000 + L)
xr = (mx.random.normal((1, L, 64, 512)) * 0.2).astype(mx.bfloat16)
xr_hm = mx.contiguous(xr.transpose(0, 2, 1, 3))
mx.eval(xr, xr_hm, pos_arr)

# Standard vs _rope_apply (100% BIT-EXACT!)
params = (64, 1000000.0, 32768, 4.0, 32.0, 1.0)
cos, sin = lang._rope_table(params, (1000, 1000 + L, 1))
ref_std = lang._rope_apply(xr, cos, sin, False)
got_std = lang.rope(xr, pos_range, cfg, True, inverse=False)
mx.eval(ref_std, got_std)
exact(got_std, ref_std, 'rope_activation vs _rope_apply')

# out_heads_major bit-exact vs standard.transpose(0, 2, 1, 3)
got_ohm = lang.rope(xr, pos_range, cfg, True, inverse=False, out_heads_major=True)
mx.eval(got_ohm)
exact(got_ohm, got_std.transpose(0, 2, 1, 3), 'rope out_heads_major')

# heads_major + inverse + quantize=True + out_groups=8 bit-exact vs separate rope + quantize_pre_woa + transpose
ref_inv_unq = lang.rope(xr, pos_range, cfg, True, inverse=True)
ref_inv_q = base_act.quantize_pre_woa(ref_inv_unq.reshape(1, L, 8, 4096)).transpose(0, 2, 1, 3)
got_inv_q_gm = lang.rope(xr_hm, pos_range, cfg, True, inverse=True, quantize=True, heads_major=True, out_groups=8)
got_inv_q_tm = lang.rope(xr_hm, pos_range, cfg, True, inverse=True, quantize=True, heads_major=True)
mx.eval(ref_inv_q, got_inv_q_gm, got_inv_q_tm)
exact(got_inv_q_gm, ref_inv_q, 'rope heads_major + inv + pre_woa + out_groups')
exact(got_inv_q_tm.reshape(1, L, 8, 4096).transpose(0, 2, 1, 3), ref_inv_q, 'rope heads_major + inv + pre_woa')

# Fused rope + FP4 for Indexer Q bit-exact vs quantize_activation(rope(...), bits=4)
iq_in = (mx.random.normal((1, L, 64, 128)) * 0.2).astype(mx.bfloat16)
ref_iq = quant.quantize_activation(lang.rope(iq_in, pos_range, cfg, True), bits=4)
got_iq = lang.rope(iq_in, pos_range, cfg, True, quantize='fp4')
mx.eval(ref_iq, got_iq)
exact(got_iq, ref_iq, 'rope + fp4')

# Zero-sync mx.array positions matches range positions 100% BIT-EXACTLY!
got_arr = lang.rope(xr, pos_arr, cfg, True, inverse=False)
mx.eval(got_arr)
exact(got_arr, got_std, 'rope mx.array vs range')

# Decode-isolation guard: standard unquantized rope on L<=16 stays on _rope_apply
# (avoiding custom Metal launch / meta alloc inside R=1..16 decode/verify).
orig_rope_act = lang.rope_activation
rope_act_calls = []
def _spy_rope_act(*args, **kwargs):
    rope_act_calls.append(kwargs)
    return orig_rope_act(*args, **kwargs)
lang.rope_activation = _spy_rope_act
try:
    x_dec = (mx.random.normal((1, 16, 4, 128)) * 0.2).astype(mx.bfloat16)
    out_dec = lang.rope(x_dec, range(100, 116), cfg, True, inverse=False)
    mx.eval(out_dec)
    assert len(rope_act_calls) == 0, f'expected _rope_apply on L=16 standard rope, got {rope_act_calls}'
    out_dec_fp4 = lang.rope(x_dec, range(100, 116), cfg, True, quantize='fp4')
    mx.eval(out_dec_fp4)
    assert len(rope_act_calls) == 1, 'expected rope_activation on quantize=fp4'
    x_pf = (mx.random.normal((1, 17, 4, 128)) * 0.2).astype(mx.bfloat16)
    out_pf = lang.rope(x_pf, range(100, 117), cfg, True, inverse=False)
    mx.eval(out_pf)
    assert len(rope_act_calls) == 2, 'expected rope_activation on L=17 prefill'
finally:
    lang.rope_activation = orig_rope_act

# Dynamic numerical_profile gating
orig_np = ei.numerical_profile
try:
    ei.numerical_profile = lambda: 'flash-1017-pre-woa-fp8-v1'
    assert lang._pre_woa_fp8_enabled() is True
    ei.numerical_profile = lambda: 'flash-original-woa-v1'
    assert lang._pre_woa_fp8_enabled() is False
    ei.numerical_profile = lambda: 'unadmitted-profile'
    try:
        lang._pre_woa_fp8_enabled()
        raise AssertionError('should reject unadmitted profile')
    except RuntimeError:
        pass
finally:
    ei.numerical_profile = orig_np
print('PASS 4: rope_activation all layouts + exact pre_woa + exact FP4 + profile gating')

# 5. Tiled 8x8 FP32 MMA fused_hc_projection vs scalar reference
fn_w = (mx.random.normal((24, 4 * 512)) * 0.02).astype(mx.float32)
for rows_hc in (256, 512, 777):
    xh = (mx.random.normal((1, rows_hc, 4, 512)) * 0.1).astype(mx.bfloat16)
    flat = xh.flatten(-2).astype(mx.float32)
    ref_hc = (flat @ fn_w.T) * mx.rsqrt(mx.mean(flat * flat, -1, keepdims=True) + 1e-6)
    got_hc = hc.fused_hc_projection(xh, fn_w, 1e-6)
    mx.eval(ref_hc, got_hc)
    md = float(mx.max(mx.abs(ref_hc - got_hc)).item())
    assert md < 5e-5, f'hc_projection rows={rows_hc} md={md}'
print('PASS 5: tiled fused_hc_projection exact FP32 parity')

# 6. Fast Indexer scores (_INDEX_MMA_Q4K32) + _radix_index_topk + index_select
# Verify R=1..16 decode/verify never allocates decoded keys buffer or enters _radix_index_topk;
# R>=17 prefill uses Q4K32 and _radix_index_topk.
assert kern._can_use_decoded_index_mma(mx.zeros((1, 16, 64, 128), mx.bfloat16), mx.zeros((1, 512, 68), mx.uint8)) is False
assert kern._can_use_decoded_index_mma(mx.zeros((1, 17, 64, 128), mx.bfloat16), mx.zeros((1, 512, 68), mx.uint8)) is True
orig_radix_fn = kern._radix_index_topk
radix_calls = []
def _spy_radix(*args, **kwargs):
    radix_calls.append(args[0].shape[1])
    return orig_radix_fn(*args, **kwargs)
kern._radix_index_topk = _spy_radix
try:
    iq16 = quant.quantize_activation((mx.random.normal((1, 16, 64, 128)) * 0.2).astype(mx.bfloat16), bits=4)
    ik4k = quant.pack_activation((mx.random.normal((1, 4096, 128)) * 0.2).astype(mx.bfloat16), bits=4)
    iw16 = (mx.random.normal((1, 16, 64)) * 0.1).astype(mx.float32)
    r16_i, r16_b = kern.packed_index_topk(iq16, ik4k, iw16, 4080, 1, 512, block_count=64, block_size=16)
    mx.eval(r16_i, r16_b)
    assert len(radix_calls) == 0, f'expected no _radix_index_topk for R=16 verify, got {radix_calls}'
    iq17 = quant.quantize_activation((mx.random.normal((1, 17, 64, 128)) * 0.2).astype(mx.bfloat16), bits=4)
    iw17 = (mx.random.normal((1, 17, 64)) * 0.1).astype(mx.float32)
    r17_i, r17_b = kern.packed_index_topk(iq17, ik4k, iw17, 4079, 1, 512, block_count=64, block_size=16)
    mx.eval(r17_i, r17_b)
    assert radix_calls == [17], f'expected _radix_index_topk on L=17 prefill, got {radix_calls}'
finally:
    kern._radix_index_topk = orig_radix_fn
for L_idx, nkeys, blk_cnt in [(17, 512, 16), (64, 4096, 64)]:
    iq = quant.quantize_activation((mx.random.normal((1, L_idx, 64, 128)) * 0.2).astype(mx.bfloat16), bits=4)
    ik = quant.pack_activation((mx.random.normal((1, nkeys, 128)) * 0.2).astype(mx.bfloat16), bits=4)
    iw = (mx.random.normal((1, L_idx, 64)) * 0.1).astype(mx.float32)
    start_pos = nkeys - L_idx
    # Compare _INDEX_MMA_Q4K32 vs original _INDEX_MMA directly
    ref_sc = kern._kernel('index_mma')(
        inputs=[iq, ik, iw, mx.zeros((1,), mx.int32), mx.array([64, nkeys, nkeys, start_pos, 1, 0], mx.int32)],
        template=[('D', 128), ('CANDIDATES', False), ('HEAD_SPLIT', True), ('HEADS', 64), ('RATIO', 1)],
        grid=(((nkeys + 15) // 16) * 128, L_idx, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, L_idx, nkeys)], output_dtypes=[mx.float32],
    )[0]
    got_sc = kern.packed_index_scores(iq, ik, iw, start_pos, 1)
    mx.eval(ref_sc, got_sc)
    valid_mask = ref_sc > -1e20
    assert bool(mx.array_equal(valid_mask, got_sc > -1e20)), 'causal mask mismatch'
    md = float(mx.max(mx.abs(mx.where(valid_mask, ref_sc - got_sc, 0.0))).item())
    assert md < 1e-5, f'index_scores md={md}'

    # Compare _radix_index_topk vs _tile_topk on same scores
    if nkeys >= 4096:
        r_idx, r_blk = kern._radix_index_topk(iq, ik, iw, start_pos, 1, 512, block_count=blk_cnt, block_size=16)
        t_val, t_ids = kern._tile_topk(got_sc, 512)
        t_idx = mx.sort(mx.where(t_val > -float('inf'), t_ids, -1), axis=-1)
        tb_val, tb_ids = kern._tile_topk(got_sc, blk_cnt, block_size=16, force_latest=True, start=start_pos, ratio=1)
        t_blk = mx.sort(mx.where(tb_val > -float('inf'), tb_ids, -1), axis=-1)
        mx.eval(r_idx, r_blk, t_idx, t_blk)
        exact(r_idx, t_idx, 'radix_index_topk idx')
        exact(r_blk, t_blk, 'radix_index_topk blocks')

# Edge cases for index_select: ties, -inf rows, n < K, explicit candidates
sc_edge = mx.array([[[1.0, 2.0, 2.0, -float('inf'), 0.5, 2.0],
                     [-float('inf'), -float('inf'), -float('inf'), -float('inf'), -float('inf'), -float('inf')]]], mx.float32)
cands_edge = mx.array([[[10, 20, 30, 40, 50, 60], [10, 20, 30, 40, 50, 60]]], mx.int32)
for K_sel in (2, 4, 8):
    got_s = kern.index_select(sc_edge, K_sel, cands_edge)
    order = mx.argsort(-sc_edge, axis=-1)[..., :min(K_sel, 6)].astype(mx.int32)
    valid = mx.take_along_axis(sc_edge, order, axis=-1) > -float('inf')
    idx_e = mx.take_along_axis(cands_edge, order, -1)
    ref_s = mx.sort(mx.where(valid, idx_e, -1), axis=-1)
    if K_sel > 6:
        ref_s = mx.concatenate([mx.full((1, 2, K_sel - 6), -1, mx.int32), ref_s], axis=-1)
    mx.eval(got_s, ref_s)
    exact(got_s, ref_s, f'index_select edge K={K_sel}')
print('PASS 6: fast packed_index_scores + radix_index_topk + index_select')

# 7. Fused Engram gating (with and without image_mask; verify count<=16 untouched)
for has_mask in (False, True):
    Le = 32
    he = (mx.random.normal((1, Le, 4, 512)) * 0.2).astype(mx.bfloat16)
    kve = (mx.random.normal((1, Le, 5 * 512)) * 0.2).astype(mx.bfloat16)
    qw = (mx.random.normal((4, 512)) * 0.3 + 1.0).astype(mx.bfloat16)
    kw = (mx.random.normal((4, 512)) * 0.3 + 1.0).astype(mx.bfloat16)
    imask = mx.array([[i % 5 == 0 for i in range(Le)]]) if has_mask else None
    got_e = eng.fused_engram_gate(he, kve, qw, kw, imask, 1e-6)
    key, value = mx.split(kve, [4 * 512], axis=-1)
    key = key.astype(mx.float32).reshape(*he.shape)
    xf = he.astype(mx.float32)
    inv_e = mx.rsqrt(mx.mean(xf * xf, -1) + 1e-6) * mx.rsqrt(mx.mean(key * key, -1) + 1e-6)
    dot = mx.sum(xf * qw * kw * key, -1) * inv_e * 512**-0.5
    gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
    gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001)), gate)
    if imask is not None:
        gate = mx.where(imask[..., None], 0, gate)
    ref_e = (xf + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(he.dtype)
    mx.eval(got_e, ref_e)
    md = float(mx.max(mx.abs(got_e.astype(mx.float32) - ref_e.astype(mx.float32))).item())
    assert md <= 0.01, f'engram gate has_mask={has_mask} md={md}'
    if imask is not None:
        # Masked rows must be exact pass-through of h!
        exact(got_e[:, ::5], he[:, ::5], 'engram gate image_mask exact passthrough')
print('PASS 7: fused_engram_gate parity + image_mask passthrough')

print('ALL_WP_E_METAL_CHECKS_PASSED')
'''

    env = dict(os.environ)
    env['PYTHONPATH'] = f"{repo_root}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path)],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode == 0, f'STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    assert 'ALL_WP_E_METAL_CHECKS_PASSED' in proc.stdout
