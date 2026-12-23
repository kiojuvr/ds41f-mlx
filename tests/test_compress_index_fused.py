"""Overlay #29 (compress-index-fused) receipt, kernel parity, and 0-bit R-invariance tests."""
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


def test_overlay_29_receipt_and_chain(tmp_path):
    assert 'compress-index-fused' in OVERLAYS
    idx = OVERLAYS.index('compress-index-fused')
    assert idx == OVERLAYS.index('prefix-resume-guard') + 1

    receipt = json.loads((SOURCES / 'compress-index-fused.json').read_text())
    patch = SOURCES / 'compress-index-fused.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    header_before = None
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'compress-index-fused':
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
        if label == 'compress-index-fused':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel
            dl_text = (tmp_path / 'omlx/patches/deepseek_v41/decode_layer.py').read_text()
            header_after = dl_text.split('_HEADER = _MOE_HEADER + r"""', 1)[1].split('"""', 1)[0]
            assert header_after == header_before, 'existing _HEADER must remain unchanged'


def test_compress_index_fused_metal_parity_and_r_invariance(tmp_path):
    """Verify kernel-level parity, FP4 tie rounding, fallback guards, and 0-bit R-invariance
    across decode_block (R=1), decode_block_verify (R=1..16), compress_index_tree, and
    decode_block_ragged_verify."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    idx = OVERLAYS.index('compress-index-fused')
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: 'flash-1017-pre-woa-fp8-v1'

overlay_root = sys.argv[1]
import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_layer as DL
import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation, quantize_activation

for mod in (DF, DL, EG_MOD, L):
    assert overlay_root in mod.__file__, mod.__file__

c_base = ModelConfig(
    vocab_size=4096, dim=1024, moe_inter_dim=256, n_layers=5, n_heads=16,
    q_lora_rank=256, head_dim=512, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=16, index_head_dim=128, index_topk=64,
    n_routed_experts=8, n_activated_experts=2, window_size=128,
    hc_mult=4, hc_sinkhorn_iters=3,
    candidate_source_layer=3, candidate_block_size=8, candidate_topk_blocks=64,
    kv_source_layers=(1, 3), index_source_layers=(1, 3, 4),
    compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
    engram_layer_ids=(1, 4), engram_max_ngram_size=3, engram_n_heads=4,
    engram_head_dim=16, engram_vocab_size=100, engram_compressed_vocab_size=32,
    engram_pad_id=0, engram_num_embeddings=(880, 960),
    preserve_mtp=True, n_mtp_layers=3, dspark_block_size=5,
    dspark_target_layer_ids=(2, 3, 4), dspark_markov_rank=64, dspark_noise_token_id=1,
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

mx.random.seed(20261223)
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
    # Real Flash-1214 layout: BF16 nn.Linear for compressor.wkv/wgate, indexer.wk/weights_proj, MXFP8 for indexer.wq_b!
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

# 1. Verify eligibility guards return True on all real-layout layers
assert DF._comp_triple_ok(lm.layers[1].attn, c_base, True, True)
assert DF._pool_pack_ok(lm.layers[1].attn, c_base)
assert DF._idx_wqb_rope_ok(lm.layers[1].attn.indexer, c_base)
assert DF._comp_triple_ok(lm.layers[3].attn, c_base, True, True)
assert DF._pool_pack_ok(lm.layers[3].attn, c_base)
assert DF._idx_wqb_rope_ok(lm.layers[3].attn.indexer, c_base)
assert DF._idx_wproj_ok(lm.layers[4].attn.indexer, c_base)
assert DF._idx_wqb_rope_ok(lm.layers[4].attn.indexer, c_base)

# 2. Verify exact FP4 tie-rounding boundaries (incl. +-3.5f) in comp_pool_pack_both (ratio=1 & ratio=2)
tie_vals = np.array([-6.0, -5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25,
                     0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] * 32, dtype=np.float32)
kv_tie_bf = mx.array(tie_vals[None, :], dtype=mx.bfloat16)
att_r1 = lm.layers[3].attn
att_r2 = lm.layers[1].attn
cos_z = mx.ones((1, c_base.rope_head_dim // 2), dtype=mx.float32)
sin_z = mx.zeros((1, c_base.rope_head_dim // 2), dtype=mx.float32)
# Ratio 1 exact byte parity on identical inputs
ckv_f, ik_f = DF._fused_pool_pack_both(kv_tie_bf, None, None, att_r1, cos_z, sin_z, c_base, 1, 1)
lat_ref = att_r1.compressor.norm(kv_tie_bf[None])
ckv_ref = pack_activation(L.rope(lat_ref, [0], c_base, True), bits=4, group_size=16, e4m3_scale=True)
ik_ref = pack_activation(L.rope(att_r1.indexer.k_norm(att_r1.indexer.wk(lat_ref)), [0], c_base, True), bits=4)
mx.eval(ckv_f, ik_f, ckv_ref, ik_ref)
assert bool(mx.array_equal(ckv_f, ckv_ref).item()), f'ratio=1 comp_kv byte diff: {int(mx.sum(ckv_f != ckv_ref).item())}'
assert bool(mx.array_equal(ik_f, ik_ref).item()), f'ratio=1 index_k byte diff: {int(mx.sum(ik_f != ik_ref).item())}'

# Ratio 2 exact byte parity on identical inputs
kv_tie_2 = mx.array(np.stack([tie_vals, tie_vals * 0.5], axis=0), dtype=mx.float32)
gate_tie_2 = mx.array(np.stack([np.ones(512, np.float32) * 0.3, np.ones(512, np.float32) * -0.4], axis=0), dtype=mx.float32)
ckv2_f, ik2_f = DF._fused_pool_pack_both(None, kv_tie_2, gate_tie_2, att_r2, cos_z, sin_z, c_base, 2, 1)
pooled_ref = mx.sum(kv_tie_2.reshape(1, 1, 2, 512) * mx.softmax(gate_tie_2.reshape(1, 1, 2, 512), axis=2), axis=2)
lat2_ref = att_r2.compressor.norm(pooled_ref.astype(mx.bfloat16))
ckv2_ref = pack_activation(L.rope(lat2_ref, [0], c_base, True), bits=4, group_size=16, e4m3_scale=True)
ik2_ref = pack_activation(L.rope(att_r2.indexer.k_norm(att_r2.indexer.wk(lat2_ref)), [0], c_base, True), bits=4)
mx.eval(ckv2_f, ik2_f, ckv2_ref, ik2_ref)
assert bool(mx.array_equal(ckv2_f, ckv2_ref).item()), f'ratio=2 comp_kv byte diff: {int(mx.sum(ckv2_f != ckv2_ref).item())}'
assert bool(mx.array_equal(ik2_f, ik2_ref).item()), f'ratio=2 index_k byte diff: {int(mx.sum(ik2_f != ik2_ref).item())}'

# 3. Kernel-level R-invariance across R = 1, 4, 8, 9, 12, 16 (crossing the 8-row chunk boundary!)
x16 = (mx.random.normal((16, c_base.dim)) * 0.5).astype(mx.bfloat16)
qr16 = (mx.random.normal((16, c_base.q_lora_rank)) * 0.5).astype(mx.bfloat16)
qrq16 = quantize_activation(qr16)
cos16, sin16 = DF._cos_sin_nb(c_base, True, range(200, 216))
mx.eval(x16, qr16, qrq16, cos16, sin16)

kv1_r2, g1_r2, w1_r2 = DF._fused_comp_triple(x16[:1], att_r2.compressor, att_r2.indexer, c_base, 2, True)
w1_dn = DF._fused_idx_wproj(x16[:1], lm.layers[4].attn.indexer, c_base)
q1_wqb = DF._fused_idx_wqb_rope_fp4(qrq16[:1], att_r1.indexer, cos16[:1], sin16[:1], c_base)
mx.eval(kv1_r2, g1_r2, w1_r2, w1_dn, q1_wqb)
for r_n in (4, 8, 9, 12, 16):
    kvr, gr, wr = DF._fused_comp_triple(x16[:r_n], att_r2.compressor, att_r2.indexer, c_base, 2, True)
    wdnr = DF._fused_idx_wproj(x16[:r_n], lm.layers[4].attn.indexer, c_base)
    qr_wqb = DF._fused_idx_wqb_rope_fp4(qrq16[:r_n], att_r1.indexer, cos16[:r_n], sin16[:r_n], c_base)
    mx.eval(kvr, gr, wr, wdnr, qr_wqb)
    assert bool(mx.array_equal(kv1_r2, kvr[:, :1]).item()), f'comp_triple kv R={r_n}'
    assert bool(mx.array_equal(g1_r2, gr[:, :1]).item()), f'comp_triple gate R={r_n}'
    assert bool(mx.array_equal(w1_r2, wr[:, :1]).item()), f'comp_triple w R={r_n}'
    assert bool(mx.array_equal(w1_dn, wdnr[:, :1]).item()), f'idx_wproj R={r_n}'
    assert bool(mx.array_equal(q1_wqb, qr_wqb[:, :1]).item()), f'idx_wqb_rope_fp4 R={r_n}'

print('PASS 1: Kernel exactness (incl. +-3.5f FP4 tie rounding) and R=1..16 invariance')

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

def run_seq_r1(toks, cache):
    lgs, hds = [], []
    for j in range(int(toks.shape[1])):
        lg, hd = lm(toks[:, j : j + 1], cache=cache, return_dspark_hidden=True)
        lgs.append(lg)
        hds.append(hd)
    out_lg, out_hd = mx.concatenate(lgs, axis=1), mx.concatenate(hds, axis=1)
    mx.eval(out_lg, out_hd)
    return out_lg, out_hd

# 4. End-to-end 0-bit R-invariance: R=1 vs R=6 & R=12 verify on even (256) and odd (257) starts + rollback
for start in (256, 257):
    for r_n in (6, 12):
        toks = mx.array([[10 + j * 7 + start for j in range(r_n)]], mx.uint32)
        base = seed_cache(start, 900 + start + r_n)
        c_seq = clone_caches(base)
        c_ver = clone_caches(base)
        seq_lg, seq_hd = run_seq_r1(toks, c_seq)
        ver_lg, ver_hd = lm(toks, cache=c_ver, n_confirmed=1, return_dspark_hidden=True)
        mx.eval(ver_lg, ver_hd)
        assert bool(mx.array_equal(seq_lg, ver_lg).item()), f'start={start} R={r_n} logits BIT DIFF'
        assert bool(mx.array_equal(seq_hd, ver_hd).item()), f'start={start} R={r_n} hidden BIT DIFF'
        assert_caches_bit_exact(c_seq, c_ver, f'start={start} R={r_n}')
        # Rollback parity at accepted=2
        c_rb = clone_caches(base)
        lm(toks, cache=c_rb, n_confirmed=1)
        assert lm.mtp_partial_rollback(c_rb, 2, r_n - 1)
        c_ref_rb = clone_caches(base)
        run_seq_r1(toks[:, :3], c_ref_rb)
        assert_caches_bit_exact(c_rb, c_ref_rb, f'rollback start={start} R={r_n}')

# 5. Branching Markov tree verify parity on even (256) & odd (257) starts
parents = [-1, 0, 1, 0, 3, 1]
tree_toks = mx.array([[21, 33, 45, 57, 69, 81]], mx.uint32)
for start in (256, 257):
    base = seed_cache(start, 1200 + start)
    c_tree = clone_caches(base)
    tree_lg, tree_hd = lm(
        tree_toks, cache=c_tree, n_confirmed=1,
        verify_tree_parents=parents, return_dspark_hidden=True,
    )
    mx.eval(tree_lg, tree_hd)
    spec = c_tree[0]._mtp_tree_stash[4]
    for node_i in range(len(parents)):
        anc = spec['ancestors'][node_i]
        path_toks = mx.array([[int(tree_toks[0, a].item()) for a in anc]], mx.uint32)
        c_path = clone_caches(base)
        p_lg, p_hd = run_seq_r1(path_toks, c_path)
        assert bool(mx.array_equal(tree_lg[:, node_i : node_i + 1], p_lg[:, -1:]).item()), f'tree start={start} node={node_i} logits'
        assert bool(mx.array_equal(tree_hd[:, node_i : node_i + 1], p_hd[:, -1:]).item()), f'tree start={start} node={node_i} hidden'

# 6. Ragged multi-branch verify (B=3, R_tot=12 > 8, mixed even/odd starts) vs sequential R=1
r_starts = [256, 257, 260]
r_inps = [
    mx.array([[15, 25, 35, 45]], mx.uint32),
    mx.array([[55, 65, 75, 85, 95]], mx.uint32),
    mx.array([[105, 115, 125]], mx.uint32),
]
r_bases = [seed_cache(s, 1500 + i) for i, s in enumerate(r_starts)]
r_rag = [clone_caches(c) for c in r_bases]
r_seq = [clone_caches(c) for c in r_bases]
rag_lg, rag_hd = lm.forward_ragged_branches(r_inps, r_rag, verify=True, return_dspark_hidden=True)
mx.eval(*rag_lg, *rag_hd)
for b in range(3):
    slg, shd = run_seq_r1(r_inps[b], r_seq[b])
    assert bool(mx.array_equal(rag_lg[b], slg).item()), f'ragged b={b} logits'
    assert bool(mx.array_equal(rag_hd[b], shd).item()), f'ragged b={b} hidden'
    assert_caches_bit_exact(r_rag[b], r_seq[b], f'ragged b={b}')

# 7. Graceful fallback guard when weights are QuantizedProjection instead of BF16 nn.Linear
saved_wkv = att_r1.compressor.wkv
att_r1.compressor.wkv = qproj_mxfp8(c_base.head_dim, c_base.dim)
assert not DF._comp_triple_ok(att_r1, c_base, True, True)
att_r1.compressor.wkv = saved_wkv

print('PASS 2: Full E2E 0-bit R-invariance across R=1, R=6/12 verify, Markov tree, and ragged batch')
'''
    env = dict(os.environ, PYTHONPATH=f'{tmp_path}:{repo_root}')
    res = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f'STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'PASS 2:' in res.stdout


def test_compress_index_fused_0bit_exact_vs_v28(tmp_path):
    """Regression guard: assert 100% 0-bit exact parity between v28 (prefix-resume-guard)
    and v29 (compress-index-fused) on logits, DSpark hidden captures, and all 7 cache slots
    across R=1, R=6/12 verify, branching Markov tree, ragged verify, and sub-1e-4 inputs."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    idx = OVERLAYS.index('compress-index-fused')
    v28_root = tmp_path / 'v28'
    v29_root = tmp_path / 'v29'
    v28_root.mkdir()
    v29_root.mkdir()
    _extract_with_overlays(v28_root, idx)
    _extract_with_overlays(v29_root, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    worker = r'''
import hashlib, json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: 'flash-1017-pre-woa-fp8-v1'

overlay_root, out_path, expect_fused = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == '1'
import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation

for mod in (DF, EG_MOD, L):
    assert overlay_root in mod.__file__, mod.__file__
assert hasattr(DF, '_fused_comp_triple') == expect_fused

c_base = ModelConfig(
    vocab_size=4096, dim=1024, moe_inter_dim=256, n_layers=5, n_heads=16,
    q_lora_rank=256, head_dim=512, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=16, index_head_dim=128, index_topk=64,
    n_routed_experts=8, n_activated_experts=2, window_size=128,
    hc_mult=4, hc_sinkhorn_iters=3,
    candidate_source_layer=3, candidate_block_size=8, candidate_topk_blocks=64,
    kv_source_layers=(1, 3), index_source_layers=(1, 3, 4),
    compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
    engram_layer_ids=(1, 4), engram_max_ngram_size=3, engram_n_heads=4,
    engram_head_dim=16, engram_vocab_size=100, engram_compressed_vocab_size=32,
    engram_pad_id=0, engram_num_embeddings=(880, 960),
    preserve_mtp=True, n_mtp_layers=3, dspark_block_size=5,
    dspark_target_layer_ids=(2, 3, 4), dspark_markov_rank=64, dspark_noise_token_id=1,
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

mx.random.seed(20261224)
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
if expect_fused:
    assert DF._comp_triple_ok(lm.layers[1].attn, c_base, True, True)
    assert DF._pool_pack_ok(lm.layers[1].attn, c_base)
    assert DF._idx_wqb_rope_ok(lm.layers[1].attn.indexer, c_base)

def sha(arr):
    if arr is None:
        return 'NONE'
    mx.eval(arr)
    return f'{list(arr.shape)}:{arr.dtype}:{hashlib.sha256(np.asarray(arr.view(mx.uint8)).tobytes()).hexdigest()}'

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

def record_caches(caches):
    return {f'L{l}_s{s}': sha(ca[s]) for l, ca in enumerate(caches) for s in range(7)}

out = {}
# 1. R=1, R=6, R=12 at even (256) and odd (257) starts
for start in (256, 257):
    for r_n in (1, 6, 12):
        toks = mx.array([[10 + j * 7 + start for j in range(r_n)]], mx.uint32)
        ca = seed_cache(start, 900 + start + r_n)
        if r_n == 1:
            lg, hd = lm(toks, cache=ca, return_dspark_hidden=True)
        else:
            lg, hd = lm(toks, cache=ca, n_confirmed=1, return_dspark_hidden=True)
        out[f'seq_s{start}_R{r_n}'] = {'lg': sha(lg), 'hd': sha(hd), **record_caches(ca)}

# 2. Branching Markov tree verify at even & odd starts
parents = [-1, 0, 1, 0, 3, 1]
tree_toks = mx.array([[21, 33, 45, 57, 69, 81]], mx.uint32)
for start in (256, 257):
    ca = seed_cache(start, 1200 + start)
    lg, hd = lm(tree_toks, cache=ca, n_confirmed=1, verify_tree_parents=parents, return_dspark_hidden=True)
    out[f'tree_s{start}'] = {'lg': sha(lg), 'hd': sha(hd), **record_caches(ca)}

# 3. Ragged verify (B=3, R_tot=12, mixed even/odd starts)
r_starts = [256, 257, 260]
r_inps = [
    mx.array([[15, 25, 35, 45]], mx.uint32),
    mx.array([[55, 65, 75, 85, 95]], mx.uint32),
    mx.array([[105, 115, 125]], mx.uint32),
]
r_cas = [seed_cache(s, 1500 + i) for i, s in enumerate(r_starts)]
rag_lg, rag_hd = lm.forward_ragged_branches(r_inps, r_cas, verify=True, return_dspark_hidden=True)
for b in range(3):
    out[f'rag_b{b}'] = {'lg': sha(rag_lg[b]), 'hd': sha(rag_hd[b]), **record_caches(r_cas[b])}

# 4. Tiny sub-1e-4 qr input into idx.wq_b (guards against attn_mid 1e-4 floor bug)
mx.random.seed(777)
tiny_qr = (mx.random.normal((4, c_base.q_lora_rank)) * 1e-6).astype(mx.bfloat16)
idx_m = lm.layers[3].attn.indexer
if expect_fused:
    cos4, sin4 = DF._cos_sin_nb(c_base, True, range(256, 260))
    q_tiny = DF._fused_idx_wqb_rope_fp4(tiny_qr, idx_m, cos4, sin4, c_base)
else:
    q_tiny = L.rope(
        DF._rows(idx_m.wq_b, tiny_qr[None]).reshape(1, 4, c_base.index_n_heads, c_base.index_head_dim),
        range(256, 260), c_base, True, quantize='fp4',
    )
out['tiny_qr_wqb'] = {'q': sha(q_tiny)}

out_path.write_text(json.dumps(out))
'''
    out28 = tmp_path / 'v28.json'
    out29 = tmp_path / 'v29.json'
    for root, outp, flag in ((v28_root, out28, '0'), (v29_root, out29, '1')):
        env = dict(os.environ, PYTHONPATH=f'{root}:{repo_root}')
        res = subprocess.run(
            [sys.executable, '-c', worker, str(root), str(outp), flag],
            env=env, capture_output=True, text=True,
        )
        assert res.returncode == 0, f'flag={flag}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'

    d28 = json.loads(out28.read_text())
    d29 = json.loads(out29.read_text())
    assert d28.keys() == d29.keys()
    diffs = [
        (k, f, d28[k][f], d29[k][f])
        for k in sorted(d28)
        for f in sorted(d28[k])
        if d28[k][f] != d29[k][f]
    ]
    assert not diffs, f'v28 vs v29 0-bit parity diffs ({len(diffs)}): {diffs[:5]}'
