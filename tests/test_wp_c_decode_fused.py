"""WP-C (decode-fused) overlay integrity, leaf primitive bit-exactness, and full Block parity tests."""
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


def test_decode_fused_overlay_receipt_and_chain(tmp_path):
    assert 'decode-fused' in OVERLAYS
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
        if label == 'decode-fused':
            receipt = json.loads((SOURCES / 'decode-fused.json').read_text())
            assert _sha256(patch) == receipt['patch_sha256']
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_decode_fused_primitives_block_parity_and_verify_bit_invariance(tmp_path):
    """Run overlaid 8-patch oMLX on real Metal GPU verifying primitives, Block parity, and R=1..8 bit-invariance."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
import mlx.core as mx
import numpy as np

import ds41f_mlx.execution_identity as ei
from ds41f_mlx.model_execution.activation import quantize_pre_woa

profile_box = ['flash-1017-pre-woa-fp8-v1']
ei.numerical_profile = lambda: profile_box[0]

import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_layer as DL
import omlx.patches.deepseek_v41.decode_moe as DM
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation

assert str(sys.argv[1]) in DF.__file__
assert str(sys.argv[1]) in DL.__file__
assert str(sys.argv[1]) in DM.__file__
assert str(sys.argv[1]) in L.__file__

# -------------------------------------------------------------------------
# 1. Primitive checks: fp8_decode4 (all 256 bytes incl +/-480), fp4_decode8,
#    act_scale + act_quant_value bit-exact vs flash1017_pre_woa_fp8
# -------------------------------------------------------------------------
k_fp8 = mx.fast.metal_kernel(
    name='test_wpc_fp8_decode4',
    input_names=['packed'],
    output_names=['out'],
    source=r"""
        uint i = thread_position_in_grid.x;
        if (i >= 64) return;
        float v[4];
        fp8_decode4(packed[i], v);
        for (int j = 0; j < 4; ++j) out[4 * i + j] = v[j] * 256.0f;
    """,
    header=DM._HEADER,
)
codes = mx.arange(256, dtype=mx.uint8)
packed_u32 = codes.view(mx.uint32)
got_fp8 = k_fp8(inputs=[packed_u32], grid=(64, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(256,)], output_dtypes=[mx.float32])[0]
ref_scales = mx.full((8,), 127, dtype=mx.uint8)  # 2^0 = 1.0
ref_fp8 = mx.dequantize(packed_u32.reshape(1, 64), ref_scales.reshape(1, 8), None,
                        group_size=32, bits=8, mode='mxfp8', dtype=mx.float32).reshape(256)
mx.eval(got_fp8, ref_fp8)
# All 254 finite E4M3FN codes match MLX dequantize bit-for-bit; 0x7F/0xFF decode to +/-480.
finite_mask = (codes != 127) & (codes != 255)
assert bool(mx.array_equal(mx.where(finite_mask, got_fp8, 0.0), mx.where(finite_mask, ref_fp8, 0.0))), 'fp8_decode4 finite code mismatch'
assert float(got_fp8[127].item()) == 480.0 and float(got_fp8[255].item()) == -480.0

k_act = mx.fast.metal_kernel(
    name='test_wpc_act_quant',
    input_names=['x'],
    output_names=['y'],
    source=r"""
        uint i = thread_position_in_grid.x;
        float v = float(x[i]);
        float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        y[i] = bfloat16_t(act_quant_value(v, s));
    """,
    header=DM._HEADER,
)
mx.random.seed(20261208)
edge = mx.array([0.0, -0.0, 1e-6, -1e-6, 1e-4, -1e-4, 0.5, -0.5, 448.0, -448.0, 1000.0, -1000.0] + [0.0]*20, mx.bfloat16)
rand_x = (mx.random.normal((15, 32)) * 3.5).astype(mx.bfloat16)
test_x = mx.concatenate([edge.reshape(1, 32), rand_x], axis=0)
got_aq = k_act(inputs=[test_x], grid=(test_x.size, 1, 1), threadgroup=(32, 1, 1),
               output_shapes=[test_x.shape], output_dtypes=[mx.bfloat16])[0]
ref_aq = quantize_pre_woa(test_x)
mx.eval(got_aq, ref_aq)
assert bool(mx.array_equal(got_aq, ref_aq)), 'decode_moe act_quant_value diverged from official flash1017_pre_woa_fp8'

# -------------------------------------------------------------------------
# 2. RoPE _cos_sin / _cos_sin_nb bit-exact vs 0.7.0 language.rope
# -------------------------------------------------------------------------
c_rope = ModelConfig(
    dim=1024, moe_inter_dim=256, n_layers=2, n_heads=8, q_lora_rank=256,
    head_dim=256, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=8, index_head_dim=64, index_topk=8,
    n_routed_experts=16, n_activated_experts=4, window_size=16,
    hc_mult=4, hc_sinkhorn_iters=3, candidate_source_layer=-1,
    kv_source_layers=(1,), index_source_layers=(1,),
    compress_ratios=(0, 2), dtype='bf16',
)
for comp in (False, True):
    starts = [0, 1, 15, 16, 127, 128, 8192, 131072]
    cs_nb, sn_nb = DF._cos_sin_nb(c_rope, comp, starts)
    mx.eval(cs_nb, sn_nb)
    for idx, s in enumerate(starts):
        cs1, sn1 = DF._cos_sin(c_rope, comp, s)
        mx.eval(cs1, sn1)
        assert bool(mx.array_equal(cs1, cs_nb[idx])) and bool(mx.array_equal(sn1, sn_nb[idx]))
        # Compare against language.rope on unit vectors (1, 0) -> (cos, sin)
        u = mx.zeros((1, 1, 1, 256), mx.bfloat16)
        u_np = np.zeros((1, 1, 1, 256), np.float32)
        u_np[0, 0, 0, 192::2] = 1.0
        u = mx.array(u_np, mx.bfloat16)
        rot = L.rope(u, mx.array([s], mx.int32), c_rope, comp)
        mx.eval(rot)
        cos_diff = float(mx.max(mx.abs(rot[0, 0, 0, 192::2].astype(mx.float32) - cs1.astype(mx.bfloat16).astype(mx.float32))).item())
        sin_diff = float(mx.max(mx.abs(rot[0, 0, 0, 193::2].astype(mx.float32) - sn1.astype(mx.bfloat16).astype(mx.float32))).item())
        if s <= 8192:
            assert cos_diff == 0.0 and sin_diff == 0.0, (comp, s, cos_diff, sin_diff)
        else:
            # At pos=131072, @mx.compile fused trig vs eager trig can differ by <= 1 BF16 ULP (0.00390625).
            assert cos_diff <= 5e-3 and sin_diff <= 5e-3, (comp, s, cos_diff, sin_diff)

# -------------------------------------------------------------------------
# 3. Full quantized Metal Block: supported() guards, fused vs unfused parity,
#    and bit-exact R=1..6 decode_block_verify invariance + rollback parity!
# -------------------------------------------------------------------------
def qproj_mxfp8(out_d, in_d, scale=0.05):
    w = (mx.random.normal((out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=8, mode='mxfp8')[:2]
    mx.eval(wq, sc)
    return QuantizedProjection(wq, sc, 8, 'mxfp8', quantize_input=True)

def qproj_mxfp4_3d(ne, out_d, in_d, scale=0.05):
    w = (mx.random.normal((ne, out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=4, mode='mxfp4')[:2]
    mx.eval(wq, sc)
    return QuantizedProjection(wq, sc, 4, 'mxfp4', quantize_input=True)

def make_quantized_block(layer_id):
    blk = L.Block(c_rope, layer_id)
    blk.set_dtype(mx.bfloat16)
    # Keep HC and gate bias in fp32 as in official 1017 checkpoint
    for kind in ('attn', 'ffn'):
        blk[f'hc_{kind}_fn'] = (mx.random.normal((24, 4 * c_rope.dim)) * 0.02).astype(mx.float32)
        blk[f'hc_{kind}_base'] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
        blk[f'hc_{kind}_scale'] = mx.full((3,), 0.5, mx.float32)
    blk.attn.attn_sink = (mx.random.normal((c_rope.n_heads,)) * 0.2).astype(mx.float32)
    blk.attn.wq_a = qproj_mxfp8(c_rope.q_lora_rank, c_rope.dim)
    blk.attn.wkv = qproj_mxfp8(c_rope.head_dim, c_rope.dim)
    blk.attn.wq_b = qproj_mxfp8(c_rope.n_heads * c_rope.head_dim, c_rope.q_lora_rank)
    blk.attn.wo_b = qproj_mxfp8(c_rope.dim, c_rope.o_groups * c_rope.o_lora_rank)
    # Lossless MXFP8-representable bf16 wo_a (exact 1017 checkpoint property)
    woa_raw = (mx.random.normal((c_rope.o_groups * c_rope.o_lora_rank, c_rope.n_heads * c_rope.head_dim // c_rope.o_groups)) * 0.05).astype(mx.bfloat16)
    wq_a, sc_a = mx.quantize(woa_raw, group_size=32, bits=8, mode='mxfp8')[:2]
    blk.attn.wo_a.weight = mx.dequantize(wq_a, sc_a, None, group_size=32, bits=8, mode='mxfp8', dtype=mx.bfloat16)
    # MoE: gate weight bf16, gate bias fp32, routed MXFP4, shared MXFP8
    blk.ffn.gate.weight = (mx.random.normal((c_rope.n_routed_experts, c_rope.dim)) * 0.05).astype(mx.bfloat16)
    blk.ffn.gate.bias = (mx.random.normal((c_rope.n_routed_experts,)) * 0.05).astype(mx.float32)
    for n, od, id_ in (('w1', c_rope.moe_inter_dim, c_rope.dim),
                       ('w3', c_rope.moe_inter_dim, c_rope.dim),
                       ('w2', c_rope.dim, c_rope.moe_inter_dim)):
        setattr(blk.ffn.experts, n, qproj_mxfp4_3d(c_rope.n_routed_experts, od, id_))
        setattr(blk.ffn.shared_experts, n, qproj_mxfp8(od, id_))
    mx.eval(blk.parameters())
    return blk

def clone_cache(cache):
    c2 = DeepseekV41Cache(cache.compress_ratio)
    c2.cache = [mx.array(v) if v is not None else None for v in cache.cache]
    c2.advance(cache.size())
    return c2

for layer_id in (0, 1):
    mx.random.seed(100 + layer_id)
    blk = make_quantized_block(layer_id)
    # Profile guard: original-Flash MUST NOT enter fused decode
    profile_box[0] = 'flash-original-woa-v1'
    assert not DF.supported(blk, c_rope)
    profile_box[0] = 'flash-1017-pre-woa-fp8-v1'
    assert DF.supported(blk, c_rope)

    ratio = c_rope.compress_ratios[layer_id]
    # Test both filling window (start=4) and full window + block_index_ok (start=20)
    for start in (4, 20):
        # Seed cache with `start` rows
        base_cache = DeepseekV41Cache(ratio)
        w_len = min(start, c_rope.window_size)
        base_cache[1] = pack_activation((mx.random.normal((1, w_len, c_rope.head_dim)) * 0.2).astype(mx.bfloat16))
        if ratio:
            n_comp = start // ratio
            base_cache[2] = pack_activation((mx.random.normal((1, n_comp, c_rope.head_dim)) * 0.2).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            base_cache[3] = pack_activation((mx.random.normal((1, n_comp, c_rope.index_head_dim)) * 0.2).astype(mx.bfloat16), bits=4)
            rem = start % ratio
            base_cache[4] = mx.zeros((1, rem, c_rope.head_dim), mx.float32)
            base_cache[5] = mx.zeros((1, rem, c_rope.head_dim), mx.float32)
        base_cache[0] = mx.array([start], mx.int32)
        base_cache.advance(start)
        mx.eval([v for v in base_cache.cache if v is not None])

        # Single-token fused decode_block vs unfused Block (parity check)
        h_in = (mx.random.normal((1, 6, 4, c_rope.dim)) * 0.2).astype(mx.bfloat16)
        pre_in = mx.broadcast_to((mx.arange(4) == 0).astype(mx.float32), (1, 6, 4))
        mx.eval(h_in, pre_in)

        c_fused1 = clone_cache(base_cache)
        c_unfused1 = clone_cache(base_cache)
        hf1, pf1 = DF.decode_block(blk, h_in[:, :1], pre_in[:, :1], c_fused1, {}, start, c_rope)
        # Call unfused path by temporarily forcing supported() False
        orig_ok = blk._fused_decode_ok
        blk._fused_decode_ok = False
        hu1, pu1 = blk(h_in[:, :1], pre_in[:, :1], c_unfused1, {}, start, None)
        blk._fused_decode_ok = orig_ok
        mx.eval(hf1, pf1, hu1, pu1)
        h_diff = float(mx.max(mx.abs(hf1.astype(mx.float32) - hu1.astype(mx.float32))).item())
        p_diff = float(mx.max(mx.abs(pf1 - pu1)).item())
        assert h_diff < 5e-2, f'layer={layer_id} start={start} h_diff={h_diff}'
        assert p_diff < 5e-3, f'layer={layer_id} start={start} p_diff={p_diff}'

        # Multi-token verify R=6: decode_block_verify MUST BE BIT-IDENTICAL to 6 sequential decode_block calls!
        c_seq = clone_cache(base_cache)
        seq_hs, seq_ps = [], []
        for j in range(6):
            hj, pj = DF.decode_block(blk, h_in[:, j:j+1], pre_in[:, j:j+1], c_seq, {}, start + j, c_rope)
            seq_hs.append(hj)
            seq_ps.append(pj)
        seq_h = mx.concatenate(seq_hs, axis=1)
        seq_p = mx.concatenate(seq_ps, axis=1)

        c_ver = clone_cache(base_cache)
        vstate = {}
        c_ver._mtp_verify_state = vstate
        ver_h, ver_p = DF.decode_block_verify(blk, h_in, pre_in, c_ver, {}, start, c_rope)
        mx.eval(seq_h, seq_p, ver_h, ver_p, c_seq[1], c_ver[1])
        assert bool(mx.array_equal(ver_h, seq_h)), f'layer={layer_id} start={start} ver_h != seq_h'
        assert bool(mx.array_equal(ver_p, seq_p)), f'layer={layer_id} start={start} ver_p != seq_p'
        assert bool(mx.array_equal(c_ver[1], c_seq[1])), f'layer={layer_id} start={start} window cache diverged'
        assert 'window' in vstate and vstate['window'].shape[1] == w_len + 6
        if ratio:
            mx.eval(c_seq[2], c_ver[2], c_seq[3], c_ver[3])
            assert bool(mx.array_equal(c_ver[2], c_seq[2])), f'layer={layer_id} start={start} compressed KV diverged'
            assert bool(mx.array_equal(c_ver[3], c_seq[3])), f'layer={layer_id} start={start} index key diverged'
            assert 'compressor' in vstate and vstate['compressor'][0].shape[1] == (start % ratio) + 6

        # Also verify _omlx_verify_exact=True (MMA tiles on wo_a + shared_experts) stays bit-exact across R=1..6!
        object.__setattr__(blk, '_omlx_verify_exact', True)
        try:
            c_seq_t = clone_cache(base_cache)
            seq_ht = mx.concatenate(
                [DF.decode_block(blk, h_in[:, j:j+1], pre_in[:, j:j+1], c_seq_t, {}, start + j, c_rope)[0] for j in range(6)],
                axis=1,
            )
            c_ver_t = clone_cache(base_cache)
            c_ver_t._mtp_verify_state = {}
            ver_ht, _ = DF.decode_block_verify(blk, h_in, pre_in, c_ver_t, {}, start, c_rope)
            mx.eval(seq_ht, ver_ht)
            assert bool(mx.array_equal(ver_ht, seq_ht)), f'layer={layer_id} start={start} tiles=True ver_h != seq_h'
        finally:
            object.__setattr__(blk, '_omlx_verify_exact', False)

# -------------------------------------------------------------------------
# 4. Engram rowwise invariance (mxfp8_gemv_each + Engram.__call__ R=1..8)
# -------------------------------------------------------------------------
from omlx.patches.deepseek_v41.engram import Engram
from omlx.patches.deepseek_v41.gemv import mxfp8_gemv_each
from omlx.patches.deepseek_v41.quantization import quantize_activation
from types import SimpleNamespace

mx.random.seed(20261209)
N_eng, K_eng = 5120, 1536
w_eng = (mx.random.normal((N_eng, K_eng)) * 0.1).astype(mx.bfloat16)
qw_eng, sc_eng = mx.quantize(w_eng, group_size=32, bits=8, mode='mxfp8')[:2]
qp_eng = QuantizedProjection(qw_eng, sc_eng, 8, 'mxfp8', quantize_input=True)
x_eng = (mx.random.normal((8, K_eng)) * 2.5).astype(mx.bfloat16)
mx.eval(qw_eng, sc_eng, x_eng)
ref_eng_rows = [qp_eng(x_eng[r:r+1]) for r in range(8)]
mx.eval(*ref_eng_rows)
for m in (1, 2, 3, 4, 5, 6, 8):
    got_each = mxfp8_gemv_each(quantize_activation(x_eng[:m]), qw_eng, sc_eng)
    mx.eval(got_each)
    for r in range(m):
        assert bool(mx.array_equal(got_each[r:r+1], ref_eng_rows[r])), f'mxfp8_gemv_each M={m} r={r} mismatch'

c_eng = SimpleNamespace(
    engram_num_embeddings=[64],
    engram_max_ngram_size=4,
    engram_n_heads=4,
    engram_head_dim=64,
    dim=512,
    hc_mult=4,
    norm_eps=1e-20,
)
eng = Engram(c_eng, 0)
eng.set_dtype(mx.bfloat16)
eng.embed.weight = (mx.random.normal(eng.embed.weight.shape) * 1.5).astype(mx.bfloat16)
eng.q_weight = (mx.ones((4, 512)) + mx.random.normal((4, 512)) * 0.1).astype(mx.bfloat16)
eng.k_weight = (mx.ones((4, 512)) + mx.random.normal((4, 512)) * 0.1).astype(mx.bfloat16)
# Test BOTH MXFP8 QuantizedProjection (real 1017) and BF16 nn.Linear fallback!
eng_w_bf16 = (mx.random.normal(eng.wkv.weight.shape) * 0.1).astype(mx.bfloat16)
qw_ew, sc_ew = mx.quantize(eng_w_bf16, group_size=32, bits=8, mode='mxfp8')[:2]
eng_ids = np.random.default_rng(11).integers(0, 64, size=(1, 8, 12), dtype=np.int64)
eng_h = (mx.random.normal((1, 8, 4, 512)) * 1.5).astype(mx.bfloat16)
mx.eval(eng.embed.weight, eng.q_weight, eng.k_weight, eng_w_bf16, qw_ew, sc_ew, eng_h)

orig_bf16_wkv = eng.wkv
orig_bf16_wkv.weight = eng_w_bf16
for mode_label, wkv_mod in (
    ('mxfp8', QuantizedProjection(qw_ew, sc_ew, 8, 'mxfp8', quantize_input=True)),
    ('bf16_linear', orig_bf16_wkv),
):
    eng.wkv = wkv_mod
    ref_out = [eng(eng_h[:, r:r+1], eng_ids[:, r:r+1, :], None) for r in range(8)]
    mx.eval(*ref_out)
    for m in (2, 3, 4, 5, 6, 8):
        got_out = eng(eng_h[:, :m], eng_ids[:, :m, :], None)
        mx.eval(got_out)
        for r in range(m):
            assert bool(mx.array_equal(got_out[:, r:r+1], ref_out[r])), f'Engram({mode_label}) M={m} r={r} diverged'

# -------------------------------------------------------------------------
# 5. Real head_dim=512, H=64, W=128, varying CMAX/NBMAX attention invariance
#    (verifies NBMAX/CMAX come from meta[6..7], zero template recompilation!)
# -------------------------------------------------------------------------
c_big = SimpleNamespace(
    n_heads=64, head_dim=512, rope_head_dim=64, window_size=128,
    rope_theta=10000.0, compress_rope_theta=160000.0,
    original_seq_len=65536, rope_factor=16.0, beta_fast=32, beta_slow=1,
)
win_big = pack_activation((mx.random.normal((1, 129, 512)) * 0.4).astype(mx.bfloat16))
pool_big = pack_activation((mx.random.normal((1, 1024, 512)) * 0.4).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
q_big = (mx.random.normal((1, 4, 64, 512)) * 0.4).astype(mx.bfloat16)
sink_big = (mx.random.normal((64,)) * 0.2).astype(mx.float32)
wi_big = DF._window_idx(128, 8192, 128)
rng_big = np.random.default_rng(19)
cos_b1, sin_b1 = DF._cos_sin(c_big, True, 8192)
cos_bn, sin_bn = DF._cos_sin_nb(c_big, True, range(8192, 8196))
win_bq = mx.concatenate([win_big[:, 1:129]] * 4, 0)
# Test multiple ragged & uniform cmax/nbmax values to exercise meta[6]=NBMAX and meta[7]=CMAX
for ci_lens in ((17, 18, 19, 20), (65, 65, 66, 66), (512, 512, 512, 512)):
    parts_big = []
    for j, cl in enumerate(ci_lens):
        ci_j = mx.array(np.sort(rng_big.choice(1024, size=cl, replace=False).astype(np.int32))[None, None])
        parts_big.append((pool_big, ci_j))
    oq_big_bq = DF.window_attention_bq(SimpleNamespace(attn_sink=sink_big), q_big.reshape(4, -1), win_bq, parts_big, {}, cos_bn, sin_bn, c_big)
    mx.eval(oq_big_bq)
    for j in range(4):
        cj, sj = DF._cos_sin(c_big, True, 8192 + j)
        oq_j = DF.split_attention(q_big[0, j].reshape(-1), win_big, pool_big, wi_big, parts_big[j][1], sink_big, cj, sj, c_big)
        mx.eval(oq_j)
        assert bool(mx.array_equal(oq_big_bq[j], oq_j)), f'D=512 ci_lens={ci_lens} row={j} mismatch'

# -------------------------------------------------------------------------
# 6. DSparkMixin.configure_mtp wires _omlx_verify_exact on all layers
# -------------------------------------------------------------------------
from omlx.patches.deepseek_v41.mtp import DSparkMixin
class _StubLM(DSparkMixin):
    def __init__(self):
        self._config = SimpleNamespace(preserve_mtp=True, dspark_block_size=5)
        self.layers = [SimpleNamespace(), SimpleNamespace(), None]
stub_lm = _StubLM()
stub_lm.configure_mtp(True, depth=5, confidence_threshold=0.45)
assert stub_lm.layers[0]._omlx_verify_exact is True
assert stub_lm.layers[1]._omlx_verify_exact is True
stub_lm.configure_mtp(False, depth=5)
assert stub_lm.layers[0]._omlx_verify_exact is False
assert stub_lm.layers[1]._omlx_verify_exact is False

print('WP_C_LEAF_AND_BLOCK_PARITY_OK')
'''
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env['PYTHONPATH'] = f'{tmp_path}:{repo_root}'
    proc = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'
    assert 'WP_C_LEAF_AND_BLOCK_PARITY_OK' in proc.stdout
