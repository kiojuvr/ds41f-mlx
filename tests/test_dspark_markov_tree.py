"""Overlay #19 (dspark-markov-tree) receipt, Metal GPU bit-exactness, rollback & E2E tests."""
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


def test_overlay_19_receipt_and_chain(tmp_path):
    assert 'dspark-markov-tree' in OVERLAYS
    idx = OVERLAYS.index('dspark-markov-tree')
    assert idx == OVERLAYS.index('dspark-suffix-graft') + 1

    receipt = json.loads((SOURCES / 'dspark-markov-tree.json').read_text())
    patch = SOURCES / 'dspark-markov-tree.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'dspark-markov-tree':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'dspark-markov-tree':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_mtp_lifecycle_passes_markov_tree_and_falls_back():
    from ds41f_mlx.runtime import mtp_lifecycle as ml

    assert ml.DSPARK_MARKOV_TREE is True
    assert len(ml.DSPARK_TREE_COST_CURVE) == 8

    seen_tree = []

    class TreeStubLM:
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
        ):
            seen_tree.append((enabled, depth, suffix_graft, markov_tree, tree_cost_curve))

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
        ):
            seen_old.append((enabled, depth, suffix_graft))

    class FakeCache:
        def __init__(self, n):
            self._n = n
            self.offset = n
            self.keys = None

        def size(self):
            return self._n

    class FakeBG:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    for lm in (TreeStubLM(), OldStubLM()):
        s = ml.OMLXMTPGenerationSession(
            model=lm,
            initial_cache=[FakeCache(4) for _ in range(40)],
            initial_token_ids=[1, 2, 3, 4],
            dspark_context=ml.DSparkCommittedContext(
                caches=tuple(FakeCache(4) for _ in range(3)),
                frontier=4,
                target_layer_ids=(37, 38, 39),
                stage_count=3,
            ),
            batch_generator_factory=FakeBG,
        )
        s.close()

    assert len(seen_tree) == 1
    assert seen_tree[0][3] is True
    assert seen_tree[0][4] == ml.DSPARK_TREE_COST_CURVE
    assert len(seen_old) == 1
    assert seen_old[0][2] is True


def test_markov_tree_metal_bit_exactness_and_e2e(tmp_path):
    """Comprehensive Metal GPU verification of Overlay #19:
    1. markov_top2_from_token bit-exactness vs markov_argmax_from_token and FP32 projection (incl. ties).
    2. NgramHash.hash_tree bit-exactness vs sequential NgramHash along every path.
    3. _plan_markov_tree optimal subtree selection and edge cases.
    4. Full 5-layer quantized Metal model (D=512, WIN_MODE=3, ratio=0/2/2/1/1, candidate_source_layer=3,
       downstream indexer layer=4, Engram layers 1 & 4): 0-bit diff on EVERY tree node 0..7 across
       start in (256, 257, 261, 262) and both b_full < candidate_topk_blocks and b_full > candidate_topk_blocks.
    5. mtp_partial_rollback_tree 0-bit cache slot parity + post-rollback next-step parity for trunk,
       primary alt branch, secondary leaf branch, and root-only paths.
    6. End-to-end BatchGenerator greedy bit-exactness (markov_tree=True == False == R=1) with tree_cycles > 0.
    """
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_with_overlays(tmp_path, len(OVERLAYS))
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace
import numpy as np
import mlx.core as mx
import mlx.nn as nn

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: 'flash-1017-pre-woa-fp8-v1'

overlay_root = sys.argv[1]
import omlx.patches.deepseek_v41.head as H_MOD
import omlx.patches.deepseek_v41.dspark as DS_MOD
import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_layer as DL
import omlx.patches.deepseek_v41.language as L
import omlx.patches.deepseek_v41.mtp as MTP_MOD
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation
import omlx.patches.mlx_lm_mtp.batch_generator as bg
import omlx.patches.mlx_lm_mtp.cache_rollback as cr
import omlx.patches.mlx_lm_mtp.context_copy as cc_mod

for mod in (H_MOD, DS_MOD, EG_MOD, DF, DL, L, MTP_MOD, bg):
    assert overlay_root in mod.__file__, mod.__file__

# =========================================================================
# 1. markov_top2_from_token Metal GPU bit-exactness (incl. exact ties)
# =========================================================================
mx.random.seed(1901)
V_MK, K_MK = 8192, 256
emb_w = (mx.random.normal((V_MK, K_MK)) * 0.25).astype(mx.bfloat16)
head_w = (mx.random.normal((V_MK, K_MK)) * 0.25).astype(mx.bfloat16)
bias = (mx.random.normal((V_MK,)) * 1.5).astype(mx.float32)
mx.eval(emb_w, head_w, bias)

for tok_val in (0, 17, 4095, 8191):
    tid = mx.array([tok_val], dtype=mx.uint32)
    t1, t2, margin, emb_out = H_MOD.markov_top2_from_token(tid, emb_w, head_w, bias)
    t1_arg, emb_arg = H_MOD.markov_argmax_from_token(tid, emb_w, head_w, bias)
    logits_ref, emb_ref = H_MOD.markov_project_from_token(tid, emb_w, head_w, bias=bias)
    mx.eval(t1, t2, margin, emb_out, t1_arg, emb_arg, logits_ref, emb_ref)
    assert int(t1.item()) == int(t1_arg.item()), 'top2 tok1 != argmax tok1'
    assert bool(mx.array_equal(emb_out, emb_arg).item()), 'top2 emb != argmax emb'
    assert bool(mx.array_equal(emb_out, emb_ref).item()), 'top2 emb != proj emb'
    row_np = np.asarray(logits_ref[0], dtype=np.float32)
    # Stable sort descending by value, ascending by index
    order = sorted(range(V_MK), key=lambda i: (-float(row_np[i]), i))
    assert int(t1.item()) == order[0], (int(t1.item()), order[0])
    assert int(t2.item()) == order[1], (int(t2.item()), order[1])
    expected_margin = float(row_np[order[0]] - row_np[order[1]])
    assert abs(float(margin.item()) - expected_margin) < 1e-6, (float(margin.item()), expected_margin)

# Exact tie test: rows 100, 200, 300 all equal max value -> tok1=100, tok2=200, margin=0.0
zero_w = mx.zeros((V_MK, K_MK), dtype=mx.bfloat16)
tie_bias = mx.full((V_MK,), -10.0, dtype=mx.float32)
tie_np = np.full((V_MK,), -10.0, dtype=np.float32)
tie_np[300] = 5.0
tie_np[100] = 5.0
tie_np[200] = 5.0
tie_bias = mx.array(tie_np, dtype=mx.float32)
t1, t2, margin, _ = H_MOD.markov_top2_from_token(mx.array([7], mx.uint32), emb_w, zero_w, tie_bias)
mx.eval(t1, t2, margin)
assert int(t1.item()) == 100 and int(t2.item()) == 200 and float(margin.item()) == 0.0

# =========================================================================
# 2. NgramHash.hash_tree bit-exactness
# =========================================================================
c_eng = ModelConfig(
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
# Fix exact engram_num_embeddings by checking primes cleanly
tok_map = [i % 32 for i in range(4096)]
# Compute exact table sizes for engram_vocab_size=100, max_ngram=3, n_heads=4, 2 layers
primes_seen = set()
table_sizes = []
for _ in c_eng.engram_layer_ids:
    s = 0
    for _ in range(c_eng.engram_max_ngram_size - 1):
        cur = c_eng.engram_vocab_size - 1
        for _ in range(c_eng.engram_n_heads):
            cur += 1
            while not EG_MOD._prime(cur) or cur in primes_seen:
                cur += 1
            primes_seen.add(cur)
            s += cur
    table_sizes.append(s)
c_eng.engram_num_embeddings = tuple(table_sizes)
hasher = EG_MOD.NgramHash(c_eng, tok_map)

parents_8 = (-1, 0, 1, 2, 3, 1, 5, 0)
tree_ids = np.array([[5, 11, 17, 23, 29, 41, 47, 53]], dtype=np.int64)
hist_in = np.array([[3, 7]], dtype=np.int64)
img_mask = np.array([[False, False, True, False, False, False, False, False]])
h_tree = hasher.hash_tree(tree_ids, parents_8, hist_in, img_mask)
spec_tmp = DF.build_tree_spec(parents_8, 256, 128)
for node_i in range(8):
    anc = list(spec_tmp['ancestors'][node_i])
    seq_ids = tree_ids[:, anc]
    seq_mask = img_mask[:, anc]
    h_seq, _ = hasher(seq_ids, hist_in, seq_mask)
    assert np.array_equal(h_tree[:, node_i], h_seq[:, -1]), f'hash_tree mismatch at node {node_i}'

# =========================================================================
# 3. _plan_markov_tree unit contracts
# =========================================================================
cost8 = (33.8, 38.3, 43.8, 48.3, 52.4, 55.6, 60.2, 64.6)
# High-confidence trunk -> returns None (linear + suffix graft wins)
plan_hi = bg._plan_markov_tree(
    [10, 11, 12, 13, 14],
    [0, 20, 21, 22, 23, 24, 20, 30, 31],
    [0.98, 0.97, 0.96, 0.95, 0.94, 0.01, 0.01, 0.01, 0.01, 0.01, 0.8, 0.8],
    5, cost8, 0,
)
assert plan_hi is None, f'Expected None for high-conf trunk, got {plan_hi}'

# Uncertain d1 (p1=0.45, p2=0.40) with confident continuation -> picks branched tree R<=8
plan_br = bg._plan_markov_tree(
    [10, 11, 12, 13, 14],
    [0, 20, 21, 22, 23, 24, 20, 30, 31],
    [0.45, 0.90, 0.88, 0.85, 0.80, 0.40, 0.05, 0.05, 0.05, 0.05, 0.90, 0.88],
    5, cost8, 0,
)
assert plan_br is not None, 'Expected branched tree for uncertain d1'
b_toks, b_par = plan_br
assert len(b_par) <= 8 and len(b_toks) == len(b_par) - 1 and b_par[0] == -1
assert any(b_par[i] != i - 1 for i in range(1, len(b_par))), 'Must contain a branch'

# Deduplicate when alt0 == trunk[f_star]
plan_dup = bg._plan_markov_tree(
    [10, 11, 12, 13, 14],
    [0, 10, 11, 12, 13, 14, 10, 30, 31],
    [0.45, 0.90, 0.88, 0.85, 0.80, 0.40, 0.05, 0.05, 0.05, 0.05, 0.90, 0.88],
    5, cost8, 0,
)
assert plan_dup is None

# Respect room_depth=1
plan_room = bg._plan_markov_tree(
    [10, 11, 12, 13, 14],
    [0, 20, 21, 22, 23, 24, 20, 30, 31],
    [0.45, 0.90, 0.88, 0.85, 0.80, 0.40, 0.05, 0.05, 0.05, 0.05, 0.90, 0.88],
    5, cost8, 0, room_depth=1,
)
if plan_room is not None:
    # Every node depth must be <= 1 (parent == 0)
    assert all(p == 0 for p in plan_room[1][1:])

# =========================================================================
# 4 & 5. Full 5-layer quantized Metal GPU tree verify + rollback bit-exactness
# =========================================================================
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

def make_quantized_lm(cand_topk_blocks, index_topk=64):
    mx.random.seed(20261216)
    from dataclasses import replace
    cfg = replace(c_eng, candidate_topk_blocks=cand_topk_blocks, index_topk=index_topk)
    lm = L.LanguageModel(cfg)
    lm.set_dtype(mx.bfloat16)
    lm.set_token_map(tok_map)
    lm.embed.weight = (mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.1).astype(mx.bfloat16)
    lm.head.weight = (mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.05).astype(mx.bfloat16)
    for lid, blk in enumerate(lm.layers):
        for kind in ('attn', 'ffn'):
            blk[f'hc_{kind}_fn'] = (mx.random.normal((24, 4 * cfg.dim)) * 0.02).astype(mx.float32)
            blk[f'hc_{kind}_base'] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
            blk[f'hc_{kind}_scale'] = mx.full((3,), 0.5, mx.float32)
        blk.attn.attn_sink = (mx.random.normal((cfg.n_heads,)) * 0.2).astype(mx.float32)
        blk.attn.wq_a = qproj_mxfp8(cfg.q_lora_rank, cfg.dim)
        blk.attn.wkv = qproj_mxfp8(cfg.head_dim, cfg.dim)
        blk.attn.wq_b = qproj_mxfp8(cfg.n_heads * cfg.head_dim, cfg.q_lora_rank)
        blk.attn.wo_b = qproj_mxfp8(cfg.dim, cfg.o_groups * cfg.o_lora_rank)
        woa_raw = (mx.random.normal((cfg.o_groups * cfg.o_lora_rank, cfg.n_heads * cfg.head_dim // cfg.o_groups)) * 0.05).astype(mx.bfloat16)
        wqa, sca = mx.quantize(woa_raw, group_size=32, bits=8, mode='mxfp8')[:2]
        blk.attn.wo_a.weight = mx.dequantize(wqa, sca, None, group_size=32, bits=8, mode='mxfp8', dtype=mx.bfloat16)
        if hasattr(blk.attn, 'compressor'):
            blk.attn.compressor.wkv = qproj_mxfp8(cfg.head_dim, cfg.dim)
            if blk.attn.compressor.ratio > 1:
                blk.attn.compressor.wgate = qproj_mxfp8(cfg.head_dim, cfg.dim)
        if hasattr(blk.attn, 'indexer'):
            blk.attn.indexer.wq_b = qproj_mxfp8(cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank)
            blk.attn.indexer.weights_proj = qproj_mxfp8(cfg.index_n_heads, cfg.dim)
            if hasattr(blk.attn.indexer, 'wk'):
                blk.attn.indexer.wk = qproj_mxfp8(cfg.index_head_dim, cfg.head_dim)
        if 'engram' in blk:
            blk.engram.embed.weight = (mx.random.normal(blk.engram.embed.weight.shape) * 0.05).astype(mx.bfloat16)
            blk.engram.wkv = qproj_mxfp8(cfg.dim * (cfg.hc_mult + 1), blk.engram.wkv.weight.shape[1])
        blk.ffn.gate.weight = (mx.random.normal((cfg.n_routed_experts, cfg.dim)) * 0.05).astype(mx.bfloat16)
        blk.ffn.gate.bias = (mx.random.normal((cfg.n_routed_experts,)) * 0.05).astype(mx.float32)
        for n, od, id_ in (('w1', cfg.moe_inter_dim, cfg.dim),
                           ('w3', cfg.moe_inter_dim, cfg.dim),
                           ('w2', cfg.dim, cfg.moe_inter_dim)):
            setattr(blk.ffn.experts, n, qproj_mxfp4_3d(cfg.n_routed_experts, od, id_))
            setattr(blk.ffn.shared_experts, n, qproj_mxfp8(od, id_))
    # Randomize DSpark MTP weights so MarkovHead + ConfidenceHead produce varied probabilities
    for st in lm.mtp:
        for kind in ('attn', 'ffn'):
            st[f'hc_{kind}_fn'] = (mx.random.normal((24, 4 * cfg.dim)) * 0.02).astype(mx.float32)
            st[f'hc_{kind}_base'] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
            st[f'hc_{kind}_scale'] = mx.full((3,), 0.5, mx.float32)
        st.attn.attn_sink = (mx.random.normal((cfg.n_heads,)) * 0.2).astype(mx.float32)
    lm.mtp[-1].markov_head.embed.weight = (mx.random.normal((cfg.vocab_size, cfg.dspark_markov_rank)) * 0.2).astype(mx.bfloat16)
    lm.mtp[-1].markov_head.head.weight = (mx.random.normal((cfg.vocab_size, cfg.dspark_markov_rank)) * 0.2).astype(mx.bfloat16)
    lm.mtp[-1].confidence_head.proj.weight = (mx.random.normal((1, cfg.dim + cfg.dspark_markov_rank)) * 0.05).astype(mx.bfloat16)
    lm.configure_mtp(True, 5, confidence_cost_curve=cost8[:6], confidence_min_depth=0, markov_tree=True, tree_cost_curve=cost8)
    mx.eval(lm.parameters())
    assert DF._flash_blk_ok(cfg), 'Expected _flash_blk_ok=True (WIN_MODE=3!)'
    assert all(DF.supported(blk, cfg) for blk in lm.layers), 'Expected all layers decode_fused.supported'
    return lm

def seed_cache(lm, start):
    cfg = lm._config
    caches = lm.make_cache()
    mx.random.seed(7700 + start)
    for lid, item in enumerate(caches):
        item[0] = mx.array([start], mx.int32)
        item[1] = pack_activation((mx.random.normal((1, cfg.window_size, cfg.head_dim)) * 0.2).astype(mx.bfloat16))
        ratio = item.compress_ratio
        if ratio:
            n_comp = start // ratio
            item[2] = pack_activation((mx.random.normal((1, n_comp, cfg.head_dim)) * 0.2).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation((mx.random.normal((1, n_comp, cfg.index_head_dim)) * 0.2).astype(mx.bfloat16), bits=4)
            rem = start % ratio
            item[4] = (mx.random.normal((1, rem, cfg.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, cfg.head_dim), mx.float32)
            item[5] = (mx.random.normal((1, rem, cfg.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, cfg.head_dim), mx.float32)
        else:
            item[2] = pack_activation(mx.zeros((1, 0, cfg.head_dim), mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation(mx.zeros((1, 0, cfg.index_head_dim), mx.bfloat16), bits=4)
            item[4] = mx.zeros((1, 0, cfg.head_dim), mx.bfloat16)
            item[5] = mx.zeros((1, 0, cfg.head_dim), mx.bfloat16)
        item[6] = mx.array([[3, 7]], mx.int64) if lid == 0 else mx.zeros((1, 0), mx.int64)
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
    assert len(a) == len(b)
    for lid, (ca, cb) in enumerate(zip(a, b)):
        assert ca.size() == cb.size(), f'{tag} layer {lid} size {ca.size()} != {cb.size()}'
        for slot in range(7):
            va, vb = ca[slot], cb[slot]
            assert (va is None) == (vb is None), f'{tag} layer {lid} slot {slot} None mismatch'
            if va is not None:
                mx.eval(va, vb)
                assert va.shape == vb.shape, f'{tag} layer {lid} slot {slot} shape {va.shape} != {vb.shape}'
                assert bool(mx.array_equal(va, vb).item()), f'{tag} layer {lid} slot {slot} BIT DIFF'

tree_tok_arr = mx.array([[5, 11, 17, 23, 29, 41, 47, 53]], dtype=mx.uint32)
next_tok_arr = mx.array([[19]], dtype=mx.uint32)

# Test ALL 3 indexing regimes with 0-bit exactness:
#   - (64, 192, (128, 129, 134)): short+short (both r=1 and r=2 <= index_topk, incl. downstream lead_pad!)
#   - (64, 192, (256, 257)):      mixed short+full (r=1 full top-k, r=2 short all-visible!)
#   - (64,  64, (256, 257, 261, 262)): full+full with b_full < candidate_topk_blocks
#   - (24,  64, (256, 257, 261, 262)): full+full with b_full > candidate_topk_blocks
for cand_blks, idx_topk, starts_to_test in (
    (64, 192, (128, 129, 134, 256, 257)),
    (64, 64, (256, 257, 261, 262)),
    (24, 64, (256, 257, 261, 262)),
):
    lm = make_quantized_lm(cand_blks, index_topk=idx_topk)
    for start in starts_to_test:
        assert lm.mtp_tree_verify_supported(start), (cand_blks, idx_topk, start)
        base = seed_cache(lm, start)

        # Run single tree verify forward over all 8 nodes
        c_tree = clone_caches(base)
        tree_logits = lm(tree_tok_arr, cache=c_tree, n_confirmed=1, verify_tree_parents=parents_8)
        mx.eval(tree_logits)

        # Compare EVERY node 0..7 against sequential R=1 decode along its true ancestor chain!
        spec = DF.build_tree_spec(parents_8, start, lm._config.window_size)
        seq_caches_by_node = {}
        for node_i in range(8):
            anc = list(spec['ancestors'][node_i])
            c_ref = clone_caches(base)
            last_logits = None
            for a_idx in anc:
                last_logits = lm(tree_tok_arr[:, a_idx : a_idx + 1], cache=c_ref)
            mx.eval(last_logits)
            assert bool(mx.array_equal(tree_logits[:, node_i : node_i + 1], last_logits).item()), (
                f'BIT DIFF on tree logits! cand_blks={cand_blks} start={start} node={node_i} anc={anc}'
            )
            seq_caches_by_node[node_i] = c_ref

        # Now test mtp_partial_rollback_tree on ALL 4 path archetypes:
        #   - [0, 1, 2, 3] (trunk linear prefix)
        #   - [0, 1, 5, 6] (primary alt branch -> O(1) ping-pong append!)
        #   - [0, 7]       (secondary leaf branch -> non-contiguous 2-node path!)
        #   - [0]          (root-only reject!)
        for path in ([0, 1, 2, 3], [0, 1, 5, 6], [0, 7], [0]):
            c_rb = clone_caches(base)
            _ = lm(tree_tok_arr, cache=c_rb, n_confirmed=1, verify_tree_parents=parents_8)
            ok = lm.mtp_partial_rollback_tree(c_rb, path)
            assert ok, f'rollback_tree returned False for {path}'
            c_ref = clone_caches(seq_caches_by_node[path[-1]])
            assert_caches_bit_exact(c_rb, c_ref, f'cand={cand_blks} start={start} path={path}')
            # Run one MORE decode step after rollback to prove growth._ds41_buffers ping-pong is intact!
            lg_rb_next = lm(next_tok_arr, cache=c_rb)
            lg_ref_next = lm(next_tok_arr, cache=c_ref)
            mx.eval(lg_rb_next, lg_ref_next)
            assert bool(mx.array_equal(lg_rb_next, lg_ref_next).item()), (
                f'POST-ROLLBACK BIT DIFF! cand={cand_blks} start={start} path={path}'
            )
            assert_caches_bit_exact(c_rb, c_ref, f'post-step cand={cand_blks} start={start} path={path}')

print('METAL_TREE_BIT_EXACT_PASS')

# =========================================================================
# 6. End-to-End BatchGenerator greedy bit-exactness with forced tree cycles
# =========================================================================
from mlx_lm.generate import BatchGenerator

bg.apply()
cr.apply()
cc_mod.ENABLED = False

lm_e2e = make_quantized_lm(64)
# Bias ConfidenceHead gently toward ~0.55 so Markov-Tree triggers frequently during E2E decode
lm_e2e.mtp[-1].confidence_head.proj.weight = mx.zeros_like(lm_e2e.mtp[-1].confidence_head.proj.weight)
# Keep MarkovHead small so margin is small -> p2 is large -> _plan_markov_tree definitely chooses trees!
lm_e2e.mtp[-1].markov_head.head.weight = (mx.random.normal(lm_e2e.mtp[-1].markov_head.head.weight.shape) * 0.01).astype(mx.bfloat16)
mx.eval(lm_e2e.parameters())

base_e2e = seed_cache(lm_e2e, 256)
# Build primed DSpark rings at offset 256 matching base_e2e
def make_primed_rings(lm, offset):
    rings = lm.make_dspark_cache()
    for r in rings:
        r.keys = (mx.random.normal((1, 1, lm._config.window_size, lm._config.head_dim)) * 0.1).astype(mx.bfloat16)
        r.offset = offset
    mx.eval([r.keys for r in rings])
    return rings

mx.random.seed(9999)
rings_base = make_primed_rings(lm_e2e, 256)
def clone_rings(rings):
    out = lm_e2e.make_dspark_cache()
    for dst, src in zip(out, rings):
        dst.keys = mx.array(src.keys)
        dst.offset = src.offset
    mx.eval([r.keys for r in out])
    return out

def run_e2e(mode):
    c_run = clone_caches(base_e2e)
    r_run = clone_rings(rings_base)
    if mode == 'r1':
        # Verify-exact R=1 baseline (same mma8 kernels as MTP, zero speculation)
        lm_e2e.configure_mtp(True, 5, confidence_cost_curve=(1.0, 1000.0), confidence_min_depth=0, markov_tree=False)
        lm_e2e.mtp_install_committed_context(c_run, r_run)
    elif mode == 'linear':
        lm_e2e.configure_mtp(True, 5, confidence_cost_curve=cost8[:6], confidence_min_depth=0, markov_tree=False)
        lm_e2e.mtp_install_committed_context(c_run, r_run)
    elif mode == 'tree':
        lm_e2e.configure_mtp(True, 5, confidence_cost_curve=cost8[:6], confidence_min_depth=0, markov_tree=True, tree_cost_curve=cost8)
        lm_e2e.mtp_install_committed_context(c_run, r_run)
    gen = BatchGenerator(
        lm_e2e,
        sampler=lambda lp: mx.argmax(lp, axis=-1),
        max_tokens=24,
        prefill_batch_size=1,
        completion_batch_size=1,
    )
    gen.insert([[12]], max_tokens=[24], caches=[c_run], all_tokens=[[i % 64 for i in range(256)]])
    toks = []
    tree_cycles = 0
    try:
        for _ in range(120):
            _, responses = gen.next()
            gb = gen._generation_batch
            st = getattr(gb, '_omlx_mtp_state', None)
            if st is not None:
                tree_cycles = max(tree_cycles, st.stats.tree_cycles)
            for r in responses:
                toks.append(int(r.token))
                if r.finish_reason:
                    return toks, tree_cycles
        raise AssertionError(f'mode={mode} did not finish')
    finally:
        gen.close()

toks_r1, _ = run_e2e('r1')
toks_lin, tc_lin = run_e2e('linear')
toks_tree, tc_tree = run_e2e('tree')
assert toks_r1 == toks_lin == toks_tree, f'E2E greedy mismatch!\nr1={toks_r1}\nlin={toks_lin}\ntree={toks_tree}'
assert tc_lin == 0, tc_lin
assert tc_tree > 0, f'Expected tree_cycles > 0 in E2E tree mode, got {tc_tree}'
print(f'E2E_TREE_PASS tree_cycles={tc_tree} toks={len(toks_tree)}')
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
    assert 'METAL_TREE_BIT_EXACT_PASS' in proc.stdout
    assert 'E2E_TREE_PASS' in proc.stdout
