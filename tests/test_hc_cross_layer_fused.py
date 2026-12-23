"""Overlay #30 (hc-cross-layer-fused) receipt, 0-bit kernel parity, and cross-layer deferral tests."""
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
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_with_overlays(root: Path, count: int) -> None:
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(root, filter='data')
    for label in OVERLAYS[:count]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=root,
            check=True,
            capture_output=True,
        )


def test_overlay_30_receipt_and_chain(tmp_path):
    assert 'hc-cross-layer-fused' in OVERLAYS
    idx = OVERLAYS.index('hc-cross-layer-fused')
    assert idx == OVERLAYS.index('compress-index-fused') + 1

    receipt = json.loads((SOURCES / 'hc-cross-layer-fused.json').read_text())
    patch = SOURCES / 'hc-cross-layer-fused.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    header_before = None
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'hc-cross-layer-fused':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
            dl_text = (tmp_path / 'omlx/patches/deepseek_v41/decode_layer.py').read_text()
            header_before = dl_text.split('_HEADER = _MOE_HEADER + r"""', 1)[1].split('"""', 1)[0]
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'hc-cross-layer-fused':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel
            dl_text = (tmp_path / 'omlx/patches/deepseek_v41/decode_layer.py').read_text()
            header_after = dl_text.split('_HEADER = _MOE_HEADER + r"""', 1)[1].split('"""', 1)[0]
            assert header_after == header_before, 'existing _HEADER must remain unchanged'


def test_hc_cross_layer_fused_0bit_exactness(tmp_path):
    """Verify 0-bit exact parity for mix_partial_shared_256 (R=1..16, POST=False/True),
    37/40-style cross-layer hc_post deferral across Engram boundaries + DSpark capture,
    and standalone Block.__call__ safety."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    idx = OVERLAYS.index('hc-cross-layer-fused')
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: 'flash-1017-pre-woa-fp8-v1'

overlay_root = sys.argv[1]
import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_layer as DL
import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation

for mod in (DF, DL, EG_MOD, L):
    assert overlay_root in mod.__file__, mod.__file__

# 6-layer model with Engram at layers (1, 4):
# - Layer 0 precedes Engram L1 -> must NOT defer
# - Layer 1 precedes normal L2 -> DEFERS into L2
# - Layer 2 precedes normal L3 -> DEFERS into L3
# - Layer 3 precedes Engram L4 -> must NOT defer
# - Layer 4 precedes normal L5 -> DEFERS into L5
# - Layer 5 is final layer     -> must NOT defer
# DSpark targets (2, 3, 4, 5) cover both deferred (2, 3, 5) and post-Engram non-deferred (4)!
c_base = ModelConfig(
    vocab_size=4096, dim=1024, moe_inter_dim=256, n_layers=6, n_heads=16,
    q_lora_rank=256, head_dim=512, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=16, index_head_dim=128, index_topk=64,
    n_routed_experts=8, n_activated_experts=2, window_size=128,
    hc_mult=4, hc_sinkhorn_iters=3,
    candidate_source_layer=3, candidate_block_size=8, candidate_topk_blocks=64,
    kv_source_layers=(1, 3), index_source_layers=(1, 3, 5),
    compress_ratios=(0, 2, 2, 1, 1, 1, 0, 0, 0),
    engram_layer_ids=(1, 4), engram_max_ngram_size=3, engram_n_heads=4,
    engram_head_dim=16, engram_vocab_size=100, engram_compressed_vocab_size=32,
    engram_pad_id=0, engram_num_embeddings=(880, 960),
    preserve_mtp=True, n_mtp_layers=3, dspark_block_size=5,
    dspark_target_layer_ids=(2, 3, 4, 5), dspark_markov_rank=64, dspark_noise_token_id=1,
    dtype='bf16',
)
tok_map = [i % 32 for i in range(4096)]
primes_seen, ts = set(), []
for _ in c_base.engram_layer_ids:
    s = 0
    for _ in range(c_base.engram_max_ngram_size - 1):
        cur = c_base.engram_vocab_size - 1
        for _ in range(c_base.engram_n_heads):
            cur += 1
            while not EG_MOD._prime(cur) or cur in primes_seen:
                cur += 1
            primes_seen.add(cur)
            s += cur
    ts.append(s)
c_base.engram_num_embeddings = tuple(ts)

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

mx.random.seed(20261230)
lm = L.LanguageModel(c_base)
lm.set_dtype(mx.bfloat16)
lm.set_token_map(tok_map)
lm.embed.weight = (mx.random.normal((c_base.vocab_size, c_base.dim)) * 0.1).astype(mx.bfloat16)
lm.head.weight = (mx.random.normal((c_base.vocab_size, c_base.dim)) * 0.05).astype(mx.bfloat16)
for blk in lm.layers:
    for kind in ('attn', 'ffn'):
        blk[f'hc_{kind}_fn'] = (mx.random.normal((24, 4 * c_base.dim)) * 0.02).astype(mx.float32)
        blk[f'hc_{kind}_base'] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
        blk[f'hc_{kind}_scale'] = mx.full((3,), 0.5, mx.float32)
    blk.attn.attn_sink = (mx.random.normal((c_base.n_heads,)) * 0.2).astype(mx.float32)
    blk.attn.wq_a = qproj_mxfp8(c_base.q_lora_rank, c_base.dim)
    blk.attn.wkv = qproj_mxfp8(c_base.head_dim, c_base.dim)
    blk.attn.wq_b = qproj_mxfp8(c_base.n_heads * c_base.head_dim, c_base.q_lora_rank)
    blk.attn.wo_b = qproj_mxfp8(c_base.dim, c_base.o_groups * c_base.o_lora_rank)
    woa_raw = (mx.random.normal((c_base.o_groups * c_base.o_lora_rank, c_base.n_heads * c_base.head_dim // c_base.o_groups)) * 0.05).astype(mx.bfloat16)
    wqa, sca = mx.quantize(woa_raw, group_size=32, bits=8, mode='mxfp8')[:2]
    blk.attn.wo_a.weight = mx.dequantize(wqa, sca, None, group_size=32, bits=8, mode='mxfp8', dtype=mx.bfloat16)
    if hasattr(blk.attn, 'compressor'):
        blk.attn.compressor.wkv.weight = (mx.random.normal((c_base.head_dim, c_base.dim)) * 0.05).astype(mx.bfloat16)
        blk.attn.compressor.norm.weight = (1.0 + mx.random.normal((c_base.head_dim,)) * 0.05).astype(mx.bfloat16)
        if blk.attn.compressor.ratio > 1:
            blk.attn.compressor.wgate.weight = (mx.random.normal((c_base.head_dim, c_base.dim)) * 0.05).astype(mx.bfloat16)
    if hasattr(blk.attn, 'indexer'):
        blk.attn.indexer.wq_b = qproj_mxfp8(c_base.index_n_heads * c_base.index_head_dim, c_base.q_lora_rank)
        blk.attn.indexer.weights_proj.weight = (mx.random.normal((c_base.index_n_heads, c_base.dim)) * 0.05).astype(mx.bfloat16)
        if hasattr(blk.attn.indexer, 'wk'):
            blk.attn.indexer.wk.weight = (mx.random.normal((c_base.index_head_dim, c_base.head_dim)) * 0.05).astype(mx.bfloat16)
            blk.attn.indexer.k_norm.weight = (1.0 + mx.random.normal((c_base.index_head_dim,)) * 0.05).astype(mx.bfloat16)
    if 'engram' in blk:
        blk.engram.embed.weight = (mx.random.normal(blk.engram.embed.weight.shape) * 0.05).astype(mx.bfloat16)
        blk.engram.wkv = qproj_mxfp8(c_base.dim * (c_base.hc_mult + 1), blk.engram.wkv.weight.shape[1])
    blk.ffn.gate.weight = (mx.random.normal((c_base.n_routed_experts, c_base.dim)) * 0.05).astype(mx.bfloat16)
    blk.ffn.gate.bias = (mx.random.normal((c_base.n_routed_experts,)) * 0.05).astype(mx.float32)
    for n, od, id_ in (('w1', c_base.moe_inter_dim, c_base.dim),
                       ('w3', c_base.moe_inter_dim, c_base.dim),
                       ('w2', c_base.dim, c_base.moe_inter_dim)):
        setattr(blk.ffn.experts, n, qproj_mxfp4_3d(c_base.n_routed_experts, od, id_))
        setattr(blk.ffn.shared_experts, n, qproj_mxfp8(od, id_))
lm.configure_mtp(True, 5)
mx.eval(lm.parameters())
assert all(DF.supported(blk, c_base) for blk in lm.layers)

# 1. Kernel-level 0-bit exactness: mix_partial_shared_256 vs mix_partial_b for R = 1, 2, 4, 8, 9, 12, 16 (POST=False/True)
blk0 = lm.layers[0]
hc, dim = c_base.hc_mult, c_base.dim
nparts, mixw = dim // 64, 24
for b_n in (1, 2, 4, 8, 9, 12, 16):
    res = (mx.random.normal((b_n, hc * dim)) * 0.4).astype(mx.bfloat16)
    pre_in = (mx.random.normal((b_n, hc)) * 0.3).astype(mx.float32)
    sub = (mx.random.normal((b_n, dim)) * 0.4).astype(mx.bfloat16)
    post = (mx.random.normal((b_n, hc)) * 0.3).astype(mx.float32)
    comb = (mx.random.normal((b_n, hc * hc)) * 0.2).astype(mx.float32)
    mx.eval(res, pre_in, sub, post, comb)
    for posted in (False, True):
        dummy = DF._dummy(mx.float32)
        p_ref, h_ref, x_ref = DL.kernel('mix_partial_b')(
            inputs=[res, blk0['hc_attn_fn'], sub if posted else dummy, post if posted else dummy,
                    comb if posted else dummy, pre_in],
            template=[('HC', hc), ('DIM', dim), ('MIX', mixw), ('NPART', nparts), ('POST', posted)],
            grid=(nparts * 64, b_n, 1), threadgroup=(64, 1, 1),
            output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * hc * dim if posted else 1,), (b_n * dim,)],
            output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
        )
        chunks = (b_n + 7) // 8
        p_new, h_new, x_new = DL.kernel('mix_partial_shared_256')(
            inputs=[res, blk0['hc_attn_fn'], sub if posted else DF._dummy(mx.bfloat16),
                    post if posted else dummy, comb if posted else dummy, pre_in,
                    DF._const((b_n,) * 8, mx.int32)],
            template=[('HC', hc), ('DIM', dim), ('MIX', mixw), ('NPART', nparts), ('POST', posted)],
            grid=(nparts * 256, chunks, 1), threadgroup=(256, 1, 1),
            output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * hc * dim if posted else 1,), (b_n * dim,)],
            output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
        )
        mx.eval(p_ref, h_ref, x_ref, p_new, h_new, x_new)
        assert bool(mx.array_equal(p_ref, p_new).item()), f'partial BIT DIFF R={b_n} POST={posted}'
        assert bool(mx.array_equal(x_ref, x_new).item()), f'xpre BIT DIFF R={b_n} POST={posted}'
        if posted:
            assert bool(mx.array_equal(h_ref, h_new).item()), f'hout BIT DIFF R={b_n} POST={posted}'

print('PASS 1: mix_partial_shared_256 0-bit exactness across R=1..16 and POST=False/True')

def seed_cache(start, seed_id):
    caches = lm.make_cache()
    mx.random.seed(seed_id)
    w_len = min(start, c_base.window_size)
    for lid, item in enumerate(caches):
        item[0] = mx.array([start], mx.int32)
        item[1] = pack_activation((mx.random.normal((1, w_len, c_base.head_dim)) * 0.2).astype(mx.bfloat16))
        ratio = item.compress_ratio
        if ratio:
            n_comp = start // ratio
            item[2] = pack_activation((mx.random.normal((1, n_comp, c_base.head_dim)) * 0.2).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation((mx.random.normal((1, n_comp, c_base.index_head_dim)) * 0.2).astype(mx.bfloat16), bits=4)
            rem = start % ratio
            item[4] = (mx.random.normal((1, rem, c_base.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, c_base.head_dim), mx.float32)
            item[5] = (mx.random.normal((1, rem, c_base.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, c_base.head_dim), mx.float32)
        else:
            item[2] = pack_activation(mx.zeros((1, 0, c_base.head_dim), mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation(mx.zeros((1, 0, c_base.index_head_dim), mx.bfloat16), bits=4)
            item[4] = mx.zeros((1, 0, c_base.head_dim), mx.bfloat16)
            item[5] = mx.zeros((1, 0, c_base.head_dim), mx.bfloat16)
        item[6] = mx.array([[3 + (seed_id % 5), 7 + (seed_id % 7)]], mx.int64) if lid == 0 else mx.zeros((1, 0), mx.int64)
        item.advance(start)
    mx.eval([x for c in caches for x in c.cache if x is not None])
    return caches

def clone_caches(caches):
    out = []
    for c in caches:
        c2 = DeepseekV41Cache(c.compress_ratio)
        c2.cache = [mx.array(v) if v is not None else None for v in c.cache]
        c2.advance(c.size())
        out.append(c2)
    return out

def assert_caches_bit_exact(a, b, tag):
    for lid, (ca, cb) in enumerate(zip(a, b)):
        assert ca.size() == cb.size(), f'{tag} L{lid} size'
        for slot in range(7):
            va, vb = ca[slot], cb[slot]
            assert (va is None) == (vb is None), f'{tag} L{lid} s{slot}'
            if va is not None:
                mx.eval(va, vb)
                assert va.shape == vb.shape, f'{tag} L{lid} s{slot} shape'
                assert bool(mx.array_equal(va, vb).item()), f'{tag} L{lid} s{slot} BIT DIFF'

# Helper: run un-deferred baseline (mix_partial_b only + _defer_hc_post_allow disabled)
orig_decode_block = DF.decode_block
orig_decode_block_verify = DF.decode_block_verify
orig_decode_block_ragged = DF.decode_block_ragged_verify
orig_mix_nb = DF.mix_nb

def run_undeferred(fn):
    def mix_nb_legacy(blk, kind, c, res, pre_in, sub=None, post=None, comb=None):
        b_n, hc_, dim_ = res.shape[0], c.hc_mult, c.dim
        n_, nparts_, mixw_ = hc_ * dim_, dim_ // 64, (2 + hc_) * hc_
        eps, hc_eps = DF._scalars(c)
        dummy = DF._dummy(mx.float32)
        posted = sub is not None
        partial, hout, xpre = DL.kernel('mix_partial_b')(
            inputs=[res, blk[f'hc_{kind}_fn'], sub if posted else dummy, post if posted else dummy,
                    comb if posted else dummy, pre_in],
            template=[('HC', hc_), ('DIM', dim_), ('MIX', mixw_), ('NPART', nparts_), ('POST', posted)],
            grid=(nparts_ * 64, b_n, 1), threadgroup=(64, 1, 1),
            output_shapes=[(b_n * nparts_ * (mixw_ + 2),), (b_n * n_ if posted else 1,), (b_n * dim_,)],
            output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
        )
        h = hout.reshape(b_n, n_) if posted else res
        norm = blk.attn_norm if kind == 'attn' else blk.ffn_norm
        need_xq = kind == 'attn'
        coef, xn, xq = DL.kernel('mix_final_b')(
            inputs=[partial, xpre, norm.weight, blk[f'hc_{kind}_scale'], blk[f'hc_{kind}_base'], eps, hc_eps],
            template=[('HC', hc_), ('DIM', dim_), ('MIX', mixw_), ('NPART', nparts_),
                      ('ITERS', c.hc_sinkhorn_iters), ('TPG', 1024), ('NEED_XQ', need_xq)],
            grid=((dim_ // 1024 + 1) * 1024, b_n, 1), threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * mixw_,), (b_n * dim_,), (b_n * dim_ if need_xq else 1,)],
            output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
        )
        return coef.reshape(b_n, mixw_), xn.reshape(b_n, dim_), (xq.reshape(b_n, dim_) if need_xq else None), h

    def wrap_no_defer(orig_fn, shared_idx):
        def inner(*args, **kwargs):
            args[shared_idx]['_defer_hc_post_allow'] = False
            return orig_fn(*args, **kwargs)
        return inner

    DF.mix_nb = mix_nb_legacy
    DF.decode_block = wrap_no_defer(orig_decode_block, 4)
    DF.decode_block_verify = wrap_no_defer(orig_decode_block_verify, 4)
    DF.decode_block_ragged_verify = wrap_no_defer(orig_decode_block_ragged, 5)
    try:
        return fn()
    finally:
        DF.mix_nb = orig_mix_nb
        DF.decode_block = orig_decode_block
        DF.decode_block_verify = orig_decode_block_verify
        DF.decode_block_ragged_verify = orig_decode_block_ragged

# 2. Instrument deferral schedule check on R=1 and R=12
seen_defer = []
def spy_verify(blk, h, pre, cache, shared, start, c):
    had_def = '_deferred_hc_post' in shared
    allow = bool(shared.get('_defer_hc_post_allow', False))
    seen_defer.append((blk.attn._layer, had_def, allow))
    return orig_decode_block_verify(blk, h, pre, cache, shared, start, c)

# Check R=1 (decode_block), R=4, R=6, R=12 (decode_block_verify), and tree verify with DSpark capture!
for r_n in (1, 4, 6, 12):
    toks = mx.array([[100 + j * 13 for j in range(r_n)]], mx.uint32)
    base = seed_cache(257, 2000 + r_n)
    c_new = clone_caches(base)
    c_old = clone_caches(base)
    if r_n == 1:
        lg_new, hd_new = lm(toks, cache=c_new, return_dspark_hidden=True)
        lg_old, hd_old = run_undeferred(lambda: lm(toks, cache=c_old, return_dspark_hidden=True))
    else:
        if r_n == 12:
            seen_defer.clear()
            DF.decode_block_verify = spy_verify
        try:
            lg_new, hd_new = lm(toks, cache=c_new, n_confirmed=1, return_dspark_hidden=True)
        finally:
            DF.decode_block_verify = orig_decode_block_verify
        lg_old, hd_old = run_undeferred(lambda: lm(toks, cache=c_old, n_confirmed=1, return_dspark_hidden=True))
    mx.eval(lg_new, hd_new, lg_old, hd_old)
    assert bool(mx.array_equal(lg_new, lg_old).item()), f'R={r_n} logits BIT DIFF'
    assert bool(mx.array_equal(hd_new, hd_old).item()), f'R={r_n} DSpark hidden BIT DIFF'
    assert_caches_bit_exact(c_new, c_old, f'R={r_n}')

# Verify exact deferral schedule on 6-layer model with Engram at (1, 4):
# (layer, received_deferred_from_prev, allowed_to_defer_to_next)
assert seen_defer == [
    (0, False, False),  # precedes Engram L1 -> no defer
    (1, False, True),   # defers into L2
    (2, True, True),    # consumes L1, defers into L3
    (3, True, False),   # consumes L2, precedes Engram L4 -> no defer
    (4, False, True),   # Engram L4 saw materialized h; defers into L5
    (5, True, False),   # consumes L4, final layer -> no defer
], f'unexpected deferral schedule: {seen_defer}'

# 3. Tree verify (R=6) with DSpark capture: 0-bit identical vs un-deferred
parents = [-1, 0, 1, 0, 3, 4]
tree_toks = mx.array([[31, 41, 51, 61, 71, 81]], mx.uint32)
base_t = seed_cache(257, 2500)
c_t_new, c_t_old = clone_caches(base_t), clone_caches(base_t)
tl_new, th_new = lm(tree_toks, cache=c_t_new, n_confirmed=1, verify_tree_parents=parents, return_dspark_hidden=True)
tl_old, th_old = run_undeferred(lambda: lm(tree_toks, cache=c_t_old, n_confirmed=1, verify_tree_parents=parents, return_dspark_hidden=True))
mx.eval(tl_new, th_new, tl_old, th_old)
assert bool(mx.array_equal(tl_new, tl_old).item()), 'tree logits BIT DIFF'
assert bool(mx.array_equal(th_new, th_old).item()), 'tree hidden BIT DIFF'
assert_caches_bit_exact(c_t_new, c_t_old, 'tree')

# 4. Ragged multi-branch verify (B=3, R_tot=12 > 8) with DSpark capture: 0-bit identical vs un-deferred
r_starts = [256, 257, 260]
r_inps = [
    mx.array([[15, 25, 35, 45]], mx.uint32),
    mx.array([[55, 65, 75, 85, 95]], mx.uint32),
    mx.array([[105, 115, 125]], mx.uint32),
]
r_bases = [seed_cache(s, 3000 + i) for i, s in enumerate(r_starts)]
r_new = [clone_caches(c) for c in r_bases]
r_old = [clone_caches(c) for c in r_bases]
rl_new, rh_new = lm.forward_ragged_branches(r_inps, r_new, verify=True, return_dspark_hidden=True)
rl_old, rh_old = run_undeferred(lambda: lm.forward_ragged_branches(r_inps, r_old, verify=True, return_dspark_hidden=True))
mx.eval(*rl_new, *rh_new, *rl_old, *rh_old)
for b in range(3):
    assert bool(mx.array_equal(rl_new[b], rl_old[b]).item()), f'ragged b={b} logits BIT DIFF'
    assert bool(mx.array_equal(rh_new[b], rh_old[b]).item()), f'ragged b={b} hidden BIT DIFF'
    assert_caches_bit_exact(r_new[b], r_old[b], f'ragged b={b}')

# 5. Standalone Block.__call__ / decode_block_verify safety (never defers without opt-in!)
base_s = seed_cache(256, 3500)
h_in1 = (mx.random.normal((1, 1, hc, dim)) * 0.3).astype(mx.bfloat16)
pre1 = mx.array([[[1.0, 0.0, 0.0, 0.0]]], mx.float32)
sh_standalone = {}
h_out_s, pre_out_s = lm.layers[0](h_in1, pre1, base_s[0], sh_standalone, 256, None)
assert '_deferred_hc_post' not in sh_standalone, 'standalone Block.__call__ must not defer!'
base_s2 = seed_cache(256, 3500)
h_out_ref, pre_out_ref = run_undeferred(lambda: lm.layers[0](h_in1, pre1, base_s2[0], {}, 256, None))
mx.eval(h_out_s, pre_out_s, h_out_ref, pre_out_ref)
assert bool(mx.array_equal(h_out_s, h_out_ref).item()), 'standalone Block.__call__ BIT DIFF'
assert bool(mx.array_equal(pre_out_s, pre_out_ref).item()), 'standalone Block.__call__ pre BIT DIFF'

print('PASS 2: Full E2E 0-bit exactness across R=1/4/6/12, Markov tree, ragged batch, DSpark capture, and standalone safety')
'''
    env = dict(os.environ, PYTHONPATH=f'{tmp_path}:{repo_root}')
    res = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f'STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'PASS 2:' in res.stdout
