"""WP-D (wide-verify-copy) overlay integrity, R=1..16 Metal bit-exactness, and adaptive 7->15 copy tests."""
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


def test_wide_verify_copy_overlay_receipt_and_chain(tmp_path):
    assert 'wide-verify-copy' in OVERLAYS
    idx = OVERLAYS.index('wide-verify-copy')
    assert idx == OVERLAYS.index('decode-fused') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=tmp_path, check=True, capture_output=True,
        )
    receipt = json.loads((SOURCES / 'wide-verify-copy.json').read_text())
    assert _sha256(SOURCES / 'wide-verify-copy.patch') == receipt['patch_sha256']
    for rel, entry in receipt['files'].items():
        assert _sha256(tmp_path / rel) == entry['after'], rel


def test_wide_verify_metal_bit_exact_r1_to_r16_and_rollback(tmp_path):
    """Verify fp8_mma16, NB=9..16 MoE, Engram R=1..16, full Block R=16 in all 3 modes, and rollback."""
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
ei.numerical_profile = lambda: 'flash-1017-pre-woa-fp8-v1'

import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_layer as DL
import omlx.patches.deepseek_v41.decode_moe as DM
import omlx.patches.deepseek_v41.engram as ENG
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation, quantize_activation

assert str(sys.argv[1]) in DF.__file__
assert DF.MAX_BATCH >= 16
assert ENG._ROWWISE_ROWS >= 16

c = ModelConfig(
    dim=1024, moe_inter_dim=256, n_layers=2, n_heads=8, q_lora_rank=256,
    head_dim=256, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=8, index_head_dim=64, index_topk=8,
    n_routed_experts=16, n_activated_experts=4, window_size=32,
    hc_mult=4, hc_sinkhorn_iters=3, candidate_source_layer=-1,
    kv_source_layers=(1,), index_source_layers=(1,),
    compress_ratios=(0, 2), dtype='bf16',
)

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

def make_block(layer_id):
    blk = L.Block(c, layer_id)
    blk.set_dtype(mx.bfloat16)
    for kind in ('attn', 'ffn'):
        blk[f'hc_{kind}_fn'] = (mx.random.normal((24, 4 * c.dim)) * 0.02).astype(mx.float32)
        blk[f'hc_{kind}_base'] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
        blk[f'hc_{kind}_scale'] = mx.full((3,), 0.5, mx.float32)
    blk.attn.attn_sink = (mx.random.normal((c.n_heads,)) * 0.2).astype(mx.float32)
    blk.attn.wq_a = qproj_mxfp8(c.q_lora_rank, c.dim)
    blk.attn.wkv = qproj_mxfp8(c.head_dim, c.dim)
    blk.attn.wq_b = qproj_mxfp8(c.n_heads * c.head_dim, c.q_lora_rank)
    blk.attn.wo_b = qproj_mxfp8(c.dim, c.o_groups * c.o_lora_rank)
    woa_raw = (mx.random.normal((c.o_groups * c.o_lora_rank, c.n_heads * c.head_dim // c.o_groups)) * 0.05).astype(mx.bfloat16)
    wq_a, sc_a = mx.quantize(woa_raw, group_size=32, bits=8, mode='mxfp8')[:2]
    blk.attn.wo_a.weight = mx.dequantize(wq_a, sc_a, None, group_size=32, bits=8, mode='mxfp8', dtype=mx.bfloat16)
    blk.ffn.gate.weight = (mx.random.normal((c.n_routed_experts, c.dim)) * 0.05).astype(mx.bfloat16)
    blk.ffn.gate.bias = (mx.random.normal((c.n_routed_experts,)) * 0.05).astype(mx.float32)
    for n, od, id_ in (('w1', c.moe_inter_dim, c.dim),
                       ('w3', c.moe_inter_dim, c.dim),
                       ('w2', c.dim, c.moe_inter_dim)):
        setattr(blk.ffn.experts, n, qproj_mxfp4_3d(c.n_routed_experts, od, id_))
        setattr(blk.ffn.shared_experts, n, qproj_mxfp8(od, id_))
    mx.eval(blk.parameters())
    return blk

def clone_cache(cache):
    c2 = DeepseekV41Cache(cache.compress_ratio)
    c2.cache = [mx.array(v) if v is not None else None for v in cache.cache]
    c2.advance(cache.size())
    return c2

# -------------------------------------------------------------------------
# 1. Leaf fp8_mma16 & wide MoE bit-exactness vs NB=1 across NB = 1, 8, 9, 12, 15, 16
# -------------------------------------------------------------------------
mx.random.seed(20261209)
blk0 = make_block(0)
assert DF.supported(blk0, c)

x16 = (mx.random.normal((16, c.dim)) * 0.3).astype(mx.bfloat16)
xq16 = quantize_activation(x16).astype(mx.float32)
qrq16 = quantize_activation((mx.random.normal((16, c.q_lora_rank)) * 0.3).astype(mx.bfloat16)).astype(mx.float32)
oq16 = quantize_activation((mx.random.normal((16, c.n_heads * c.head_dim)) * 0.3).astype(mx.bfloat16)).astype(mx.float32)
yq16 = quantize_activation((mx.random.normal((16, c.o_groups * c.o_lora_rank)) * 0.3).astype(mx.bfloat16)).astype(mx.float32)
cos16, sin16 = DF._cos_sin_nb(c, False, range(100, 116))
mx.eval(x16, xq16, qrq16, oq16, yq16, cos16, sin16)

for mma in (False, True):
    ref_qa = mx.concatenate([DF.gemv_fp8_nb(xq16[r:r+1], blk0.attn.wq_a, blk0.attn.wkv, mma=mma)[0] for r in range(16)], 0)
    ref_kv = mx.concatenate([DF.gemv_fp8_nb(xq16[r:r+1], blk0.attn.wq_a, blk0.attn.wkv, mma=mma)[1] for r in range(16)], 0)
    ref_wqb = mx.concatenate([DF.wqb_rope_nb(blk0.attn, qrq16[r:r+1], cos16[r:r+1], sin16[r:r+1], c, mma) for r in range(16)], 0)
    ref_woa = mx.concatenate([DF.woa_nb(blk0.attn, oq16[r:r+1], c, mma) for r in range(16)], 0)
    ref_wob = mx.concatenate([DF.gemv_fp8_nb(yq16[r:r+1], blk0.attn.wo_b, mma=mma)[0] for r in range(16)], 0)
    ref_moe = mx.concatenate([DM.fused_decode_moe_nb(blk0.ffn, x16[r:r+1], c, mma=mma)[0] for r in range(16)], 0)
    mx.eval(ref_qa, ref_kv, ref_wqb, ref_woa, ref_wob, ref_moe)
    for nb in (1, 2, 5, 8, 9, 10, 12, 15, 16):
        g_qa, g_kv = DF.gemv_fp8_nb(xq16[:nb], blk0.attn.wq_a, blk0.attn.wkv, mma=mma)
        g_wqb = DF.wqb_rope_nb(blk0.attn, qrq16[:nb], cos16[:nb], sin16[:nb], c, mma)
        g_woa = DF.woa_nb(blk0.attn, oq16[:nb], c, mma)
        g_wob = DF.gemv_fp8_nb(yq16[:nb], blk0.attn.wo_b, mma=mma)[0]
        g_moe = DM.fused_decode_moe_nb(blk0.ffn, x16[:nb], c, mma=mma)[0]
        mx.eval(g_qa, g_kv, g_wqb, g_woa, g_wob, g_moe)
        assert bool(mx.array_equal(g_qa, ref_qa[:nb])), f'qa mma={mma} nb={nb}'
        assert bool(mx.array_equal(g_kv, ref_kv[:nb])), f'kv mma={mma} nb={nb}'
        assert bool(mx.array_equal(g_wqb, ref_wqb[:nb])), f'wqb mma={mma} nb={nb}'
        assert bool(mx.array_equal(g_woa, ref_woa[:nb])), f'woa mma={mma} nb={nb}'
        assert bool(mx.array_equal(g_wob, ref_wob[:nb])), f'wob mma={mma} nb={nb}'
        assert bool(mx.array_equal(g_moe, ref_moe[:nb])), f'moe mma={mma} nb={nb}'

# -------------------------------------------------------------------------
# 2. Engram rowwise bit-exactness across M = 1, 8, 9, 12, 15, 16 (MXFP8 & BF16)
# -------------------------------------------------------------------------
c_eng = SimpleNamespace(
    engram_num_embeddings=[64], engram_max_ngram_size=4, engram_n_heads=4,
    engram_head_dim=64, dim=512, hc_mult=4, norm_eps=1e-20,
)
eng = ENG.Engram(c_eng, 0)
eng.set_dtype(mx.bfloat16)
eng.embed.weight = (mx.random.normal(eng.embed.weight.shape) * 1.5).astype(mx.bfloat16)
eng.q_weight = (mx.ones((4, 512)) + mx.random.normal((4, 512)) * 0.1).astype(mx.bfloat16)
eng.k_weight = (mx.ones((4, 512)) + mx.random.normal((4, 512)) * 0.1).astype(mx.bfloat16)
eng_w = (mx.random.normal(eng.wkv.weight.shape) * 0.1).astype(mx.bfloat16)
qw_ew, sc_ew = mx.quantize(eng_w, group_size=32, bits=8, mode='mxfp8')[:2]
eng_ids = np.random.default_rng(77).integers(0, 64, size=(1, 16, 12), dtype=np.int64)
eng_h = (mx.random.normal((1, 16, 4, 512)) * 1.5).astype(mx.bfloat16)
mx.eval(eng.embed.weight, eng.q_weight, eng.k_weight, eng_w, qw_ew, sc_ew, eng_h)

orig_bf16 = eng.wkv
orig_bf16.weight = eng_w
for mode_label, wkv_mod in (
    ('mxfp8', QuantizedProjection(qw_ew, sc_ew, 8, 'mxfp8', quantize_input=True)),
    ('bf16', orig_bf16),
):
    eng.wkv = wkv_mod
    ref_out = [eng(eng_h[:, r:r+1], eng_ids[:, r:r+1, :], None) for r in range(16)]
    mx.eval(*ref_out)
    for m in (8, 9, 12, 15, 16):
        got = eng(eng_h[:, :m], eng_ids[:, :m, :], None)
        mx.eval(got)
        for r in range(m):
            assert bool(mx.array_equal(got[:, r:r+1], ref_out[r])), f'Engram({mode_label}) M={m} r={r}'

# -------------------------------------------------------------------------
# 3. Full Block R=16 decode_block_verify bit-exact vs 16x decode_block
#    in ALL THREE modes: (False, False), (True, False), (True, True)
#    + verify rollback state across window & compressor!
# -------------------------------------------------------------------------
for layer_id in (0, 1):
    mx.random.seed(200 + layer_id)
    blk = make_block(layer_id)
    ratio = c.compress_ratios[layer_id]
    for start in (4, 36):
        base_cache = DeepseekV41Cache(ratio)
        w_len = min(start, c.window_size)
        base_cache[1] = pack_activation((mx.random.normal((1, w_len, c.head_dim)) * 0.2).astype(mx.bfloat16))
        if ratio:
            n_comp = start // ratio
            base_cache[2] = pack_activation((mx.random.normal((1, n_comp, c.head_dim)) * 0.2).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            base_cache[3] = pack_activation((mx.random.normal((1, n_comp, c.index_head_dim)) * 0.2).astype(mx.bfloat16), bits=4)
            rem = start % ratio
            base_cache[4] = mx.zeros((1, rem, c.head_dim), mx.float32)
            base_cache[5] = mx.zeros((1, rem, c.head_dim), mx.float32)
        base_cache[0] = mx.array([start], mx.int32)
        base_cache.advance(start)
        mx.eval([v for v in base_cache.cache if v is not None])

        h_in = (mx.random.normal((1, 16, 4, c.dim)) * 0.2).astype(mx.bfloat16)
        pre_in = mx.broadcast_to((mx.arange(4) == 0).astype(mx.float32), (1, 16, 4))
        mx.eval(h_in, pre_in)

        for exact_flag, all_mma_flag in ((False, False), (True, False), (True, True)):
            object.__setattr__(blk, '_omlx_verify_exact', exact_flag)
            object.__setattr__(blk, '_omlx_verify_exact_all_mma', all_mma_flag)
            c_seq = clone_cache(base_cache)
            seq_hs, seq_ps = [], []
            for j in range(16):
                hj, pj = DF.decode_block(blk, h_in[:, j:j+1], pre_in[:, j:j+1], c_seq, {}, start + j, c)
                seq_hs.append(hj)
                seq_ps.append(pj)
            seq_h = mx.concatenate(seq_hs, axis=1)
            seq_p = mx.concatenate(seq_ps, axis=1)

            c_ver = clone_cache(base_cache)
            vstate = {}
            c_ver._mtp_verify_state = vstate
            ver_h, ver_p = DF.decode_block_verify(blk, h_in, pre_in, c_ver, {}, start, c)
            mx.eval(seq_h, seq_p, ver_h, ver_p, c_seq[1], c_ver[1])
            tag = f'L={layer_id} start={start} exact={exact_flag} all_mma={all_mma_flag}'
            assert bool(mx.array_equal(ver_h, seq_h)), f'{tag} ver_h != seq_h'
            assert bool(mx.array_equal(ver_p, seq_p)), f'{tag} ver_p != seq_p'
            assert bool(mx.array_equal(c_ver[1], c_seq[1])), f'{tag} window diverged'
            assert vstate['window'].shape[1] == w_len + 16
            if ratio:
                mx.eval(c_seq[2], c_ver[2], c_seq[3], c_ver[3])
                assert bool(mx.array_equal(c_ver[2], c_seq[2])), f'{tag} compressed KV diverged'
                assert bool(mx.array_equal(c_ver[3], c_seq[3])), f'{tag} index key diverged'
                assert vstate['compressor'][0].shape[1] == (start % ratio) + 16

print('WP_D_METAL_R16_BIT_EXACT_OK')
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
    assert 'WP_D_METAL_R16_BIT_EXACT_OK' in proc.stdout


def test_wide_context_copy_ramp_safety_and_batch_generator(tmp_path):
    """Verify 7->15 ramp, image/frontier guards, 1-arg observe compat, stats padding, and E2E BatchGenerator."""
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace as NS
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: 'flash-original-woa-v1'

from omlx.patches.mlx_lm_mtp import context_copy as cc
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import cache_rollback
from omlx.patches.mlx_lm_mtp.semantic_horizon import SemanticGuardError
from omlx.patches.deepseek_v41.mtp import DSparkMixin
from mlx_lm.generate import BatchGenerator

assert str(sys.argv[1]) in cc.__file__
assert cc.MAX_COPY == 15 and cc._NARROW_COPY == 7 and cc._MIN_COPY == 2

# 1. Adaptive 7 -> 15 ramp with 64-token verbatim match & reset on partial accept
verbatim_block = list(range(1000, 1120))  # 120 unique tokens
# Prompt contains verbatim_block, separator, then first 63 tokens of verbatim_block
history = verbatim_block + [9999] + verbatim_block[:63]
anchor = verbatim_block[63]  # 64th token -> exact 64-token verbatim match!
c = cc.ContextCopy(image_token_id=777)
c.sync(history, [anchor], len(history))

# Initial state: wide=False -> proposes narrow 7 tokens
p1 = c.propose_wide(anchor, room=100, narrow=7, wide=15)
assert p1 == verbatim_block[64:71] and len(p1) == 7

# Full accept of all 7 -> wide becomes True -> 64-token match expands to 15!
c.observe(7, 7)
assert c.wide is True
c.sync(history + [anchor], verbatim_block[64:72], len(history) + 8)
# Now query ends at verbatim_block[71] (still 64-token verbatim match with 48 tokens following)
p2 = c.propose_wide(verbatim_block[71], room=100, narrow=7, wide=15)
assert p2 == verbatim_block[72:87] and len(p2) == 15

# Room cap: when only 10 tokens of max_tokens room remain, caps cleanly at 10
p_cap = c.propose_wide(verbatim_block[71], room=10, narrow=7, wide=15)
assert p_cap == verbatim_block[72:82] and len(p_cap) == 10
assert c.propose_wide(verbatim_block[71], room=1, narrow=7, wide=15) == []

# Non-verbatim match (< 64 tokens) stays narrow (7) even when wide=True!
short_span = list(range(2000, 2030))
h_short = short_span + list(range(3000, 3030)) + [8888] + short_span[:20]
c_short = cc.ContextCopy(image_token_id=777)
c_short.sync(h_short, [short_span[20]], len(h_short))
c_short.observe(7, 7)
assert c_short.wide is True
p_short = c_short.propose_wide(short_span[20], room=100, narrow=7, wide=15)
assert len(p_short) == 7 and p_short == short_span[21:28]

# Partial accept resets wide=False -> drops back to narrow 7!
c.observe(10, 15)
assert c.wide is False
p3 = c.propose_wide(verbatim_block[71], room=100, narrow=7, wide=15)
assert p3 == verbatim_block[72:79] and len(p3) == 7

# 1-arg observe() backward compatibility
c.observe(7, 7)
assert c.wide is True
c.observe(7)
assert c.wide is False

# 2. image_token_id exclusion in query AND source span (truncates cleanly, never emits image token)
img_block = list(range(4000, 4064)) + [4100, 4101, 4102, 4103, 777, 4105, 4106, 4107]
h_img = img_block + [9998] + img_block[:63]
c_img = cc.ContextCopy(image_token_id=777)
c_img.sync(h_img, [img_block[63]], len(h_img))
c_img.observe(7, 7)
p_img = c_img.propose_wide(img_block[63], room=100, narrow=7, wide=15)
assert p_img == [4100, 4101, 4102, 4103] and 777 not in p_img

# Image token immediately after match (0 valid follow tokens) -> skipped!
img_zero = list(range(4200, 4264)) + [777, 4300, 4301]
h_img0 = img_zero + [9997] + img_zero[:63]
c_img0 = cc.ContextCopy(image_token_id=777)
c_img0.sync(h_img0, [img_zero[63]], len(h_img0))
assert c_img0.propose_wide(img_zero[63], room=100, narrow=7, wide=15) == []

# 3. _context_copy_drafts gating:
#    - without _omlx_copy_max_depth: stays at exact depth (=3)
#    - with _omlx_copy_max_depth=15: uses 7 -> 15 ramp
orig_host_fn = bg._dspark_host
try:
    host_no_wide = NS(args=NS(image_token_id=777))
    bg._dspark_host = lambda _: host_no_wide
    g1 = NS(model=host_no_wide, uids=[1], tokens=[history], max_tokens=[200], _num_tokens=[0])
    s1 = bg._MtpState(depth=3, controller=NS(cur=3), hist_offset=len(history) - 1)
    assert len(bg._context_copy_drafts(g1, s1, [anchor])) == 3

    host_wide = NS(args=NS(image_token_id=777), _omlx_copy_max_depth=15)
    bg._dspark_host = lambda _: host_wide
    g2 = NS(model=host_wide, uids=[1], tokens=[history], max_tokens=[200], _num_tokens=[0])
    s2 = bg._MtpState(depth=5, controller=NS(cur=5), hist_offset=len(history) - 1)
    out7 = bg._context_copy_drafts(g2, s2, [anchor])
    assert out7 == verbatim_block[64:71] and len(out7) == 7
    # Frontier violation still fails closed!
    s2.hist_offset += 1
    try:
        bg._context_copy_drafts(g2, s2, [anchor])
        raise AssertionError('expected SemanticGuardError')
    except SemanticGuardError:
        pass
finally:
    bg._dspark_host = orig_host_fn

# 4. DSparkMixin.configure_mtp wires _omlx_copy_max_depth=15
class _StubLM(DSparkMixin):
    def __init__(self):
        self._config = NS(preserve_mtp=True, dspark_block_size=5)
        self.layers = [NS(), NS()]
stub = _StubLM()
stub.configure_mtp(True, depth=5)
assert stub._omlx_copy_max_depth >= 15
assert stub.layers[0]._omlx_verify_exact is True
assert stub.layers[0]._omlx_verify_exact_all_mma is True
stub.configure_mtp(False, depth=5)
assert stub._omlx_copy_max_depth is None
assert stub.layers[0]._omlx_verify_exact is False
assert stub.layers[0]._omlx_verify_exact_all_mma is False

# 5. End-to-end BatchGenerator with wide k=7 and k=15 (> state.depth=3!)
#    Tests stats.depth_drafted padding, mtp_partial_rollback, and exact greedy parity!
sys.path.insert(0, str(sys.argv[2]))
from test_compressed_growth import small_model

model = small_model()
model.configure_mtp(True, 3)
assert model._omlx_copy_max_depth >= 15
bg.apply()
cache_rollback.apply()

# Construct a prompt containing the exact generated sequence of small_model so
# ContextCopy hits narrow=7 then expands to wide=15 (> state.depth=3)!
prompt_base = [3, 4, 5, 6, 7, 8]
def run_gen(prompt, max_toks=60):
    gen = BatchGenerator(
        model,
        sampler=lambda lp: mx.argmax(lp, -1),
        max_tokens=max_toks,
        prefill_batch_size=1,
        completion_batch_size=1,
    )
    gen.insert([prompt], max_tokens=[max_toks])
    out = []
    try:
        for _ in range(max_toks + 20):
            _, responses = gen.next()
            for r in responses:
                out.append(int(r.token))
                if r.finish_reason:
                    return out, gen
        raise AssertionError('generation did not finish')
    finally:
        gen.close()

cc.ENABLED = False
expected_base, _ = run_gen(prompt_base, max_toks=50)
# Embed a synthetic 120-token verbatim prompt that ends with prompt_base, then test with wide copy!
# Even better: directly verify BatchGenerator with a real 15-token copy proposal (both full accept & partial reject!)
cc.ENABLED = True
seen_k = []
seen_stats_lens = []
orig_verify = bg._run_verify_cycle_chain
def spy_verify(g, s, **kw):
    k = int(s.drafts.shape[0])
    seen_k.append(k)
    res = orig_verify(g, s, **kw)
    seen_stats_lens.append(len(s.stats.depth_drafted))
    return res

# First run: force a real 7-token then 15-token verbatim copy on top of small_model!
# Build expected output for a prompt containing a 70-token prefix + expected tokens!
cc.ENABLED = False
expected_110, _ = run_gen(prompt_base, max_toks=110)
# Create a prompt that starts with expected_110 (so it exists in context!), followed by a marker and first 64 tokens
# Actually, greedy output depends on prompt; so compute expected_long on `prompt_long` with cc.ENABLED=False,
# then verify `cc.ENABLED=True` produces BIT-IDENTICAL tokens AND test wide k=15 via propose_wide!
# Better yet: inject a controlled prompt_long whose own greedy output is deterministic, AND also test a
# propose_wide override that returns 7 then 15 tokens (both exact and with flip at pos 10 to exercise rollback)!
for mode in ('full_accept_15', 'partial_reject_at_10'):
    seen_k.clear()
    seen_stats_lens.clear()
    cc.ENABLED = False
    expected, _ = run_gen(prompt_base, max_toks=45)
    cc.ENABLED = True
    orig_pw = cc.ContextCopy.propose_wide
    def fake_propose_wide(self, anchor, *, room, narrow=7, wide=15):
        done = len(self.ids) - len(prompt_base)
        take = min(room, min(15, wide) if self.wide else narrow)
        if take < 2:
            return []
        cand = list(expected[done + 1 : done + 1 + take])
        if len(cand) < 2:
            return []
        if mode == 'partial_reject_at_10' and len(cand) == 15:
            cand[10] = (cand[10] + 1) % 64
        return cand
    cc.ContextCopy.propose_wide = fake_propose_wide
    bg._run_verify_cycle_chain = spy_verify
    try:
        actual, _ = run_gen(prompt_base, max_toks=45)
    finally:
        cc.ContextCopy.propose_wide = orig_pw
        bg._run_verify_cycle_chain = orig_verify
    assert actual == expected, f'{mode}: output diverged'
    assert 7 in seen_k and 15 in seen_k, f'{mode}: expected k=7 and k=15 in {seen_k}'
    assert max(seen_stats_lens) >= 15, f'{mode}: depth_drafted not padded: {seen_stats_lens}'

print('WP_D_WIDE_COPY_AND_E2E_OK')
'''
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env['PYTHONPATH'] = f'{tmp_path}:{repo_root}'
    proc = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path), str(repo_root / 'tests')],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'
    assert 'WP_D_WIDE_COPY_AND_E2E_OK' in proc.stdout
