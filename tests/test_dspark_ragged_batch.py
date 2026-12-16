"""Overlay #20 (dspark-ragged-batch) & Priority 3 PrefixSharedBranchRunner Metal 0-bit tests."""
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
from ds41f_mlx.runtime.parallel_branches import (
    RAGGED_BACKBONE_MS_16,
    SkeletonOfThoughtRunner,
    allocate_ragged_draft_budget,
    parse_skeleton_points,
)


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


def test_overlay_20_receipt_and_chain(tmp_path):
    assert 'dspark-ragged-batch' in OVERLAYS
    idx = OVERLAYS.index('dspark-ragged-batch')
    assert idx == OVERLAYS.index('dspark-markov-tree') + 1

    receipt = json.loads((SOURCES / 'dspark-ragged-batch.json').read_text())
    patch = SOURCES / 'dspark-ragged-batch.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'dspark-ragged-batch':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'dspark-ragged-batch':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_allocate_ragged_draft_budget_and_skeleton_parser():
    # 1. Heterogeneous B=4: 2 high-conf branches + 2 uncertain branches -> shifts drafts to high-conf!
    high = [0.95, 0.90, 0.85, 0.80, 0.75]
    low = [0.10, 0.01, 0.001, 0.0, 0.0]
    alloc = allocate_ragged_draft_budget([high, low, high, low], max_total_rows=16)
    assert len(alloc) == 4
    assert sum(1 + k for k in alloc) <= 16
    assert alloc[0] >= 4 and alloc[2] >= 4
    assert alloc[1] == 0 and alloc[3] == 0

    # 2. All-high B=4: fills up to max_total_rows=16 (3 drafts/branch on average)
    alloc_all_hi = allocate_ragged_draft_budget([high, high, high, high], max_total_rows=16)
    assert sum(1 + k for k in alloc_all_hi) == 16
    assert all(k >= 2 for k in alloc_all_hi)

    # 3. Weak B=8: stays at R=8 (k=0 everywhere, avoids mma8->mma16 cliff!)
    weak = [0.20, 0.04]
    alloc_w8 = allocate_ragged_draft_budget([weak] * 8, max_total_rows=16)
    assert alloc_w8 == [0] * 8

    # 4. Strong B=8: leaps across mma16 to R=16 (k=1 everywhere)
    strong2 = [0.95, 0.90]
    alloc_s8 = allocate_ragged_draft_budget([strong2] * 8, max_total_rows=16)
    assert sum(1 + k for k in alloc_s8) == 16

    # 5. Determinism check
    assert alloc == allocate_ragged_draft_budget([high, low, high, low], max_total_rows=16)

    # 6. Skeleton parser (English + Japanese + Markdown)
    outline = """
    Here is the outline:
    1. **Memory Roofline**: Bandwidth vs unique routed experts
    2. Speculative Tree Verification: Markov-Tree bounds
    3）並列サブタスク設計：プレフィックス共有バッチ
    - 4: Synthesis & Tradeoffs
    """
    pts = parse_skeleton_points(outline, max_branches=4)
    assert len(pts) == 4
    assert 'Memory Roofline' in pts[0]
    assert '並列サブタスク設計' in pts[2]
    assert pts[3] == 'Synthesis & Tradeoffs'


def test_ragged_batch_metal_bit_exactness_and_e2e(tmp_path):
    """Metal GPU 0-bit verification of Overlay #20 + PrefixSharedBranchRunner + SkeletonOfThoughtRunner."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_with_overlays(tmp_path, len(OVERLAYS))
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from dataclasses import replace
import numpy as np
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: 'flash-1017-pre-woa-fp8-v1'

overlay_root = sys.argv[1]
import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.language as L
import omlx.patches.deepseek_v41.mtp as MTP_MOD
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation
from ds41f_mlx.runtime.parallel_branches import PrefixSharedBranchRunner, SkeletonOfThoughtRunner

for mod in (DF, EG_MOD, L, MTP_MOD):
    assert overlay_root in mod.__file__, mod.__file__

c_base = ModelConfig(
    vocab_size=4096, dim=1024, moe_inter_dim=256, n_layers=5, n_heads=16,
    q_lora_rank=256, head_dim=512, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=8, index_head_dim=64, index_topk=64,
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

mx.random.seed(20261217)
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
        blk.attn.compressor.wkv = qproj_mxfp8(c_base.head_dim, c_base.dim)
        if blk.attn.compressor.ratio > 1:
            blk.attn.compressor.wgate = qproj_mxfp8(c_base.head_dim, c_base.dim)
    if hasattr(blk.attn, 'indexer'):
        blk.attn.indexer.wq_b = qproj_mxfp8(c_base.index_n_heads * c_base.index_head_dim, c_base.q_lora_rank)
        blk.attn.indexer.weights_proj = qproj_mxfp8(c_base.index_n_heads, c_base.dim)
        if hasattr(blk.attn.indexer, 'wk'):
            blk.attn.indexer.wk = qproj_mxfp8(c_base.index_head_dim, c_base.head_dim)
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
for s_idx, st in enumerate(lm.mtp):
    for kind in ('attn', 'ffn'):
        st[f'hc_{kind}_fn'] = (mx.random.normal((24, 4 * c_base.dim)) * 0.02).astype(mx.float32)
        st[f'hc_{kind}_base'] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
        st[f'hc_{kind}_scale'] = mx.full((3,), 0.5, mx.float32)
    st.attn.attn_sink = (mx.random.normal((c_base.n_heads,)) * 0.2).astype(mx.float32)
    if s_idx == 0:
        st.main_proj = qproj_mxfp8(c_base.dim, c_base.dim * len(c_base.dspark_target_layer_ids))
    st.attn.wq_a = qproj_mxfp8(c_base.q_lora_rank, c_base.dim)
    st.attn.wkv = qproj_mxfp8(c_base.head_dim, c_base.dim)
    st.attn.wq_b = qproj_mxfp8(c_base.n_heads * c_base.head_dim, c_base.q_lora_rank)
    st.attn.wo_b = qproj_mxfp8(c_base.dim, c_base.o_groups * c_base.o_lora_rank)
    woa_raw = (mx.random.normal((c_base.o_groups * c_base.o_lora_rank, c_base.n_heads * c_base.head_dim // c_base.o_groups)) * 0.05).astype(mx.bfloat16)
    wqa, sca = mx.quantize(woa_raw, group_size=32, bits=8, mode='mxfp8')[:2]
    st.attn.wo_a.weight = mx.dequantize(wqa, sca, None, group_size=32, bits=8, mode='mxfp8', dtype=mx.bfloat16)
    st.ffn.gate.weight = (mx.random.normal((c_base.n_routed_experts, c_base.dim)) * 0.05).astype(mx.bfloat16)
    st.ffn.gate.bias = (mx.random.normal((c_base.n_routed_experts,)) * 0.05).astype(mx.float32)
    for n, od, id_ in (('w1', c_base.moe_inter_dim, c_base.dim),
                       ('w3', c_base.moe_inter_dim, c_base.dim),
                       ('w2', c_base.dim, c_base.moe_inter_dim)):
        setattr(st.ffn.experts, n, qproj_mxfp4_3d(c_base.n_routed_experts, od, id_))
        setattr(st.ffn.shared_experts, n, qproj_mxfp8(od, id_))
lm.mtp[-1].markov_head.embed.weight = (mx.random.normal((c_base.vocab_size, c_base.dspark_markov_rank)) * 0.2).astype(mx.bfloat16)
lm.mtp[-1].markov_head.head.weight = (mx.random.normal((c_base.vocab_size, c_base.dspark_markov_rank)) * 0.2).astype(mx.bfloat16)
lm.mtp[-1].confidence_head.proj.weight = mx.full((1, c_base.dim + c_base.dspark_markov_rank), 0.01, mx.bfloat16)
lm.configure_mtp(True, 5)
mx.eval(lm.parameters())
assert all(DF.supported(blk, c_base) for blk in lm.layers)
assert all(DF.supported(st, st._config) for st in lm.mtp)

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
        assert ca.size() == cb.size(), f'{tag} layer {lid} size {ca.size()} != {cb.size()}'
        for slot in range(7):
            va, vb = ca[slot], cb[slot]
            assert (va is None) == (vb is None), f'{tag} layer {lid} slot {slot}'
            if va is not None:
                mx.eval(va, vb)
                assert va.shape == vb.shape, f'{tag} layer {lid} slot {slot} shape {va.shape} != {vb.shape}'
                assert bool(mx.array_equal(va, vb).item()), f'{tag} layer {lid} slot {slot} BIT DIFF'

# =========================================================================
# 1. Full-window ragged B=4 (starts=256,257,261,262; rows=[5,3,4,4], R=16)
#    + independent per-branch rollback m=[4,0,2,3] + next-step parity!
# =========================================================================
starts_4 = [256, 257, 261, 262]
inps_4 = [
    mx.array([[5, 11, 17, 23, 29]], mx.uint32),
    mx.array([[41, 47, 53]], mx.uint32),
    mx.array([[61, 67, 71, 73]], mx.uint32),
    mx.array([[83, 89, 97, 101]], mx.uint32),
]
base_4 = [seed_cache(s, 500 + i) for i, s in enumerate(starts_4)]
rag_4 = [clone_caches(c) for c in base_4]
seq_4 = [clone_caches(c) for c in base_4]

rag_lg, rag_hd = lm.forward_ragged_branches(inps_4, rag_4, verify=True, return_dspark_hidden=True)
seq_lg, seq_hd = [], []
for i in range(4):
    lg_i, hd_i = lm(inps_4[i], cache=seq_4[i], n_confirmed=1, return_dspark_hidden=True)
    seq_lg.append(lg_i)
    seq_hd.append(hd_i)
mx.eval(*rag_lg, *rag_hd, *seq_lg, *seq_hd)
for i in range(4):
    assert bool(mx.array_equal(rag_lg[i], seq_lg[i]).item()), f'R=16 logits BIT DIFF branch {i}'
    assert bool(mx.array_equal(rag_hd[i], seq_hd[i]).item()), f'R=16 hidden BIT DIFF branch {i}'

# Independent rollback per branch with different accepted counts!
acc_4 = [4, 0, 2, 3]
for i in range(4):
    k_i = int(inps_4[i].shape[1]) - 1
    assert lm.mtp_partial_rollback(rag_4[i], acc_4[i], k_i)
    assert lm.mtp_partial_rollback(seq_4[i], acc_4[i], k_i)
    assert_caches_bit_exact(rag_4[i], seq_4[i], f'R=16 rollback branch {i}')

# Follow-up ragged step after rollback (proves ping-pong growth intact!)
next_4 = [mx.array([[111 + i]], mx.uint32) for i in range(4)]
rag_n = lm.forward_ragged_branches(next_4, rag_4, verify=False)
seq_n = [lm(next_4[i], cache=seq_4[i]) for i in range(4)]
mx.eval(*rag_n, *seq_n)
for i in range(4):
    assert bool(mx.array_equal(rag_n[i], seq_n[i]).item()), f'post-rollback BIT DIFF branch {i}'
    assert_caches_bit_exact(rag_4[i], seq_4[i], f'post-rollback cache branch {i}')

# =========================================================================
# 2. Partial/filling-window ragged B=3 (starts=10,128,256; rows=[2,3,3], R=8)
# =========================================================================
starts_3 = [10, 128, 256]
inps_3 = [
    mx.array([[13, 19]], mx.uint32),
    mx.array([[31, 37, 43]], mx.uint32),
    mx.array([[59, 61, 67]], mx.uint32),
]
base_3 = [seed_cache(s, 800 + i) for i, s in enumerate(starts_3)]
rag_3 = [clone_caches(c) for c in base_3]
seq_3 = [clone_caches(c) for c in base_3]
rag_lg3 = lm.forward_ragged_branches(inps_3, rag_3, verify=True)
seq_lg3 = [lm(inps_3[i], cache=seq_3[i], n_confirmed=1) for i in range(3)]
mx.eval(*rag_lg3, *seq_lg3)
for i in range(3):
    assert bool(mx.array_equal(rag_lg3[i], seq_lg3[i]).item()), f'filling-win logits BIT DIFF branch {i}'
    k_i = int(inps_3[i].shape[1]) - 1
    assert lm.mtp_partial_rollback(rag_3[i], 0, k_i)
    assert lm.mtp_partial_rollback(seq_3[i], 0, k_i)
    assert_caches_bit_exact(rag_3[i], seq_3[i], f'filling-win rollback branch {i}')

# =========================================================================
# 2b. Batched multi-branch DSpark append_context_branches + proposal_forward_branches
#     (B=4, d=4, R_ds=16 MMA16) vs 4x sequential dspark_forward -> 0-BIT DIFF!
# =========================================================================
from omlx.patches.deepseek_v41.dspark import append_context_branches
k_in_ds = c_base.dim * len(c_base.dspark_target_layer_ids)
mx.random.seed(7777)
ds_hids = [
    (mx.random.normal((1, m_b, k_in_ds)) * 0.1).astype(mx.bfloat16)
    for m_b in (3, 1, 4, 2)
]
ds_anchors = [mx.array([[15 + i * 7]], mx.uint32) for i in range(4)]
ds_rings_bat = [lm.make_dspark_cache() for _ in range(4)]
ds_rings_seq = [lm.make_dspark_cache() for _ in range(4)]
for i in range(4):
    st_ring = 256 + i * 3
    for s_idx in range(3):
        init_k = (mx.random.normal((1, 1, 128, c_base.head_dim)) * 0.1).astype(mx.bfloat16)
        ds_rings_bat[i][s_idx].keys = mx.array(init_k)
        ds_rings_bat[i][s_idx].offset = st_ring
        ds_rings_seq[i][s_idx].keys = mx.array(init_k)
        ds_rings_seq[i][s_idx].offset = st_ring
mx.eval(*ds_hids, *[r.keys for rb in ds_rings_bat for r in rb], *[r.keys for rb in ds_rings_seq for r in rb])

bat_lg, bat_hd = lm.dspark_forward_branches(ds_hids, ds_anchors, ds_rings_bat, draft_length=4)
seq_ds_lg, seq_ds_hd = [], []
for i in range(4):
    lg_i, hd_i = lm.dspark_forward(ds_hids[i], ds_anchors[i], ds_rings_seq[i], draft_length=4)
    seq_ds_lg.append(lg_i)
    seq_ds_hd.append(hd_i)
mx.eval(*bat_lg, *bat_hd, *seq_ds_lg, *seq_ds_hd,
        *[r.keys for rb in ds_rings_bat for r in rb], *[r.keys for rb in ds_rings_seq for r in rb])
for i in range(4):
    for s_idx in range(3):
        assert ds_rings_bat[i][s_idx].offset == ds_rings_seq[i][s_idx].offset
        assert bool(mx.array_equal(ds_rings_bat[i][s_idx].keys, ds_rings_seq[i][s_idx].keys).item()), f'DSpark ring {s_idx} BIT DIFF branch {i}'
    assert bool(mx.array_equal(bat_lg[i], seq_ds_lg[i]).item()), f'DSpark batched logits BIT DIFF branch {i}'
    assert bool(mx.array_equal(bat_hd[i], seq_ds_hd[i]).item()), f'DSpark batched hidden BIT DIFF branch {i}'

print('METAL_RAGGED_BIT_EXACT_PASS')

# =========================================================================
# 3. End-to-End PrefixSharedBranchRunner: B=4 spec vs B=4 nospec vs 4x sequential
# =========================================================================
shared_prefix = [10 + (i % 50) for i in range(140)]
suffixes = [
    [100, 101, 102],
    [200, 201, 202, 203, 204],
    [300],
    [400, 401, 402, 403, 404, 405, 406],
]
runner = PrefixSharedBranchRunner(lm)

res_spec = runner.run(shared_prefix, suffixes, max_tokens=16, speculation=True, retain_caches=True)
res_nospec = runner.run(shared_prefix, suffixes, max_tokens=16, speculation=False, retain_caches=True)
res_seq = [
    runner.run(shared_prefix, [s], max_tokens=16, speculation=True, retain_caches=True).branches[0]
    for s in suffixes
]

assert res_spec.total_generated_tokens == 64
assert any(r > 4 for r in res_spec.ragged_row_histogram), f'Expected ragged spec rows > 4, got {res_spec.ragged_row_histogram}'
for i in range(4):
    t_sp = res_spec.branches[i].generated_tokens
    t_no = res_nospec.branches[i].generated_tokens
    t_sq = res_seq[i].generated_tokens
    assert t_sp == t_no == t_sq, f'Branch {i} E2E token mismatch!\nspec={t_sp}\nnospec={t_no}\nseq={t_sq}'
    assert_caches_bit_exact(res_spec.branches[i].target_cache, res_seq[i].target_cache, f'E2E target branch {i}')
    for ri, (ra, rb) in enumerate(zip(res_spec.branches[i].dspark_rings, res_seq[i].dspark_rings)):
        assert ra.offset == rb.offset
        assert bool(mx.array_equal(ra.keys, rb.keys).item()), f'E2E DSpark ring {ri} diff branch {i}'

# =========================================================================
# 4. SkeletonOfThoughtRunner E2E smoke test
# =========================================================================
sot = SkeletonOfThoughtRunner(
    runner,
    encode_chat=lambda s: [5 + (ord(ch) % 40) for ch in s[:140]] + [7, 8],
    encode_text=lambda s: [20 + (ord(ch) % 40) for ch in s[:12]],
    decode_tokens=lambda toks: '1. Alpha: first\n2. Beta: second\n3. Gamma: third' if len(toks) <= 8 else 'body ' + str(len(toks)),
)
sot_res = sot.run('Explain MoE parallelism', num_sections=3, outline_max_tokens=8, section_max_tokens=10)
assert len(sot_res.outline_points) == 3
assert len(sot_res.section_texts) == 3
assert '## 1. Alpha: first' in sot_res.assembled_text
assert sot_res.phase2_result.total_generated_tokens == 30

print(f'E2E_RAGGED_RUNNER_PASS hist={res_spec.ragged_row_histogram}')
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
    assert 'METAL_RAGGED_BIT_EXACT_PASS' in proc.stdout
    assert 'E2E_RAGGED_RUNNER_PASS' in proc.stdout
