"""Overlay #21 (dspark-holistic-boundary-opt) cross-boundary Metal 0-bit tests."""
from __future__ import annotations

from collections import deque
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
from ds41f_mlx.runtime.parallel_branches import (
    CONTEXT_COST_BUMP_PER_8K_MS,
    RAGGED_BACKBONE_MS_16,
    adjust_verify_cost_curve,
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


def test_overlay_21_receipt_and_chain(tmp_path):
    assert 'dspark-holistic-boundary-opt' in OVERLAYS
    idx = OVERLAYS.index('dspark-holistic-boundary-opt')
    assert idx == OVERLAYS.index('dspark-ragged-batch') + 1

    receipt = json.loads((SOURCES / 'dspark-holistic-boundary-opt.json').read_text())
    patch = SOURCES / 'dspark-holistic-boundary-opt.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'dspark-holistic-boundary-opt':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'dspark-holistic-boundary-opt':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_unified_static_context_cost_curve_and_quiesce():
    # 1. Exact zero bump at <= 24575 tokens
    base = (33.8, 38.3, 43.8, 48.3, 52.4, 55.6)
    assert adjust_verify_cost_curve(base, 0) == base
    assert adjust_verify_cost_curve(base, 16384) == base
    assert adjust_verify_cost_curve(base, 24575) == base

    # 2. Deterministic monotonic per-row bump at 24K, 32K, 64K
    c24 = adjust_verify_cost_curve(base, 24576)
    c32 = adjust_verify_cost_curve(base, 32768)
    c64 = adjust_verify_cost_curve(base, 65536)
    assert c24[0] == pytest.approx(base[0])
    assert c24[5] == pytest.approx(base[5] + 5 * CONTEXT_COST_BUMP_PER_8K_MS)
    assert c32[5] == pytest.approx(base[5] + 5 * 2 * CONTEXT_COST_BUMP_PER_8K_MS)
    assert c64[5] > c32[5] > c24[5] > base[5]
    assert adjust_verify_cost_curve(RAGGED_BACKBONE_MS_16, 32768)[-1] > RAGGED_BACKBONE_MS_16[-1]

    # 3. Quiesce clears Overlay #21 transient host fields
    from test_m29_mtp_lifecycle import FakeCache, FakeLM, FakeRing
    from ds41f_mlx.runtime.mtp_lifecycle import (
        CanonicalTransportHistory,
        canonical_quiesce_native_singleton,
    )

    st = NS(
        mtp_cache=[FakeRing(3) for _ in range(3)],
        queue=deque([(4, None, 'bonus')]),
        hist_offset=3,
        context_copy=object(),
        copy_drafts=False,
        drafts=object(),
        draft_cut_k=mx.array(2, dtype=mx.int32),
        draft_graft_s=mx.array(0.9, dtype=mx.float32),
        draft_tree_bundle=('tree',),
        draft_host_bundle=('host',),
        draft_ids_host=[1, 2, 3],
        next_main=mx.array([4], dtype=mx.uint32),
        next_main_id=4,
    )
    h = CanonicalTransportHistory(prompt_tokens=(1, 2, 3))
    canonical_quiesce_native_singleton(
        language_model=FakeLM(),
        target_cache=[FakeCache(3) for _ in range(40)],
        mtp_state=st,
        history=h,
        mx=mx,
        queue_pop=lambda q: q.popleft(),
    )
    assert st.draft_host_bundle is None
    assert st.draft_ids_host is None
    assert st.draft_tree_bundle is None
    assert st.draft_cut_k is None
    assert st.next_main is None
    assert st.next_main_id == -1


def test_holistic_boundary_opt_metal_bit_exactness(tmp_path):
    """Metal GPU 0-bit verification of all 4 pillars of Overlay #21."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_with_overlays(tmp_path, len(OVERLAYS))
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
import numpy as np
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

from omlx.patches.deepseek_v41 import (
    config as CFG,
    decode_fused as DF,
    dspark as DS,
    engram as EG_MOD,
    head as HEAD,
    language as LANG,
    quantization as Q,
)
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import cache_rollback as cr
from omlx.patches.mlx_lm_mtp import context_copy as cc
from ds41f_mlx.runtime.parallel_branches import (
    PrefixSharedBranchRunner,
    adjust_verify_cost_curve,
)

# ------------------------------------------------------------------
# 1. head.project_argmax 0-bit parity vs mx.argmax(project_logits)
# ------------------------------------------------------------------
mx.random.seed(1234)
for rows in (4096, 4100):
    width = 512
    w = (mx.random.normal((rows, width)) * 0.05).astype(mx.bfloat16)
    mx.eval(w)
    for nq in (1, 2, 5, 8, 9, 12, 16, 17):
        x = (mx.random.normal((1, nq, width)) * 0.3).astype(mx.bfloat16)
        mx.eval(x)
        ref = mx.argmax(HEAD.project_logits(x, w), axis=-1).astype(mx.int32)
        got = HEAD.project_argmax(x, w)
        mx.eval(ref, got)
        assert got.shape == ref.shape and got.dtype == mx.int32
        assert bool(mx.array_equal(got, ref).item()), f"argmax mismatch rows={rows} nq={nq}"

# Tie-breaking test: duplicate identical max rows -> must pick smallest row index!
w_tie = mx.zeros((4096, 256), dtype=mx.bfloat16)
row_pat = mx.ones((1, 256), dtype=mx.bfloat16)
w_tie[17:18] = row_pat
w_tie[19:20] = row_pat
w_tie[3000:3001] = row_pat
x_tie = mx.ones((1, 10, 256), dtype=mx.bfloat16)
mx.eval(w_tie, x_tie)
ref_tie = mx.argmax(HEAD.project_logits(x_tie, w_tie), axis=-1).astype(mx.int32)
got_tie = HEAD.project_argmax(x_tie, w_tie)
mx.eval(ref_tie, got_tie)
assert bool(mx.array_equal(got_tie, ref_tie).item())
assert all(int(v) == 17 for v in got_tie[0].tolist())

# Fallback tests (narrow vocab)
w_small = (mx.random.normal((1024, 256)) * 0.1).astype(mx.bfloat16)
x_small = (mx.random.normal((1, 3, 256)) * 0.1).astype(mx.bfloat16)
assert bool(mx.array_equal(
    HEAD.project_argmax(x_small, w_small),
    mx.argmax(HEAD.project_logits(x_small, w_small), axis=-1).astype(mx.int32),
).item())
print("PASS 1: head.project_argmax 0-bit parity (nq=1..17, non-mult32, ties, fallback)")

# ------------------------------------------------------------------
# 2. DeepseekV41Cache host offset & Engram history identity guards
# ------------------------------------------------------------------
c_item = DeepseekV41Cache(compress_ratio=2)
a0 = mx.array([42], mx.int32)
c_item[0] = a0
assert c_item.size() == 42
assert getattr(c_item, "_ds41_size_host", None) == (a0, 42)
a1 = mx.array([99], mx.int32)
c_item[0] = a1
assert c_item.size() == 99
assert getattr(c_item, "_ds41_size_host", None) == (a1, 99)
h0 = mx.array([[1, 2]], mx.int64)
c_item[6] = h0
assert LANG._engram_history_host(c_item).tolist() == [[1, 2]]
ex = c_item.extract(0)
assert getattr(ex, "_ds41_size_host", None) == (a1, 99)
assert getattr(ex, "_engram_hist_host", None)[0] is h0
mg = DeepseekV41Cache.merge([ex])
assert getattr(mg, "_ds41_size_host", None) == (a1, 99)
assert getattr(mg, "_engram_hist_host", None)[0] is h0
h1 = mx.array([[7, 8]], mx.int64)
c_item[6] = h1
assert LANG._engram_history_host(c_item).tolist() == [[7, 8]]
print("PASS 2: DeepseekV41Cache host offset & Engram history identity guards")

# ------------------------------------------------------------------
# 3. Cross-layer hc_post -> mix_partial 0-bit parity (backbone + DSpark)
# ------------------------------------------------------------------
mx.random.seed(2026)

def qproj_mxfp8(out_d, in_d, scale=0.05):
    w = (mx.random.normal((out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    mx.eval(wq, sc)
    return Q.QuantizedProjection(wq, sc, 8, "mxfp8", quantize_input=True)

def qproj_mxfp4_3d(ne, out_d, in_d, scale=0.05):
    w = (mx.random.normal((ne, out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
    mx.eval(wq, sc)
    return Q.QuantizedProjection(wq, sc, 4, "mxfp4", quantize_input=True)

def make_fused_model():
    # 5 layers: Engram at layer 1, cross-layer fused transitions 1->2, 2->3,
    # DSpark taps at layers 3, 4; 3 DSpark stages (0->1->2 all cross-fused).
    cfg = CFG.ModelConfig(
        vocab_size=4096, dim=1024, moe_inter_dim=256, n_layers=5, n_heads=16,
        q_lora_rank=256, head_dim=512, rope_head_dim=64, o_groups=8, o_lora_rank=64,
        index_n_heads=8, index_head_dim=64, index_topk=64,
        n_routed_experts=8, n_activated_experts=2, window_size=16,
        hc_mult=4, hc_sinkhorn_iters=3,
        candidate_source_layer=3, candidate_block_size=8, candidate_topk_blocks=64,
        kv_source_layers=(1, 3), index_source_layers=(1, 3, 4),
        compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
        engram_layer_ids=(1,), engram_max_ngram_size=3, engram_n_heads=4,
        engram_head_dim=16, engram_vocab_size=100, engram_compressed_vocab_size=32,
        engram_pad_id=0, engram_num_embeddings=(880,),
        preserve_mtp=True, n_mtp_layers=3, dspark_block_size=5,
        dspark_target_layer_ids=(3, 4), dspark_markov_rank=64, dspark_noise_token_id=1,
        dtype="bf16",
    )
    tok_map = [i % 32 for i in range(cfg.vocab_size)]
    primes_seen, ts = set(), []
    for _ in cfg.engram_layer_ids:
        s_p = 0
        for _ in range(cfg.engram_max_ngram_size - 1):
            cur = cfg.engram_vocab_size - 1
            for _ in range(cfg.engram_n_heads):
                cur += 1
                while not EG_MOD._prime(cur) or cur in primes_seen:
                    cur += 1
                primes_seen.add(cur)
                s_p += cur
        ts.append(s_p)
    cfg.engram_num_embeddings = tuple(ts)

    lm = LANG.LanguageModel(cfg)
    lm.set_dtype(mx.bfloat16)
    lm.set_token_map(tok_map)
    lm.embed.weight = (mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.1).astype(mx.bfloat16)
    lm.head.weight = (mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.05).astype(mx.bfloat16)
    for blk in lm.layers:
        for kind in ("attn", "ffn"):
            blk[f"hc_{kind}_fn"] = (mx.random.normal((24, 4 * cfg.dim)) * 0.02).astype(mx.float32)
            blk[f"hc_{kind}_base"] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
            blk[f"hc_{kind}_scale"] = mx.full((3,), 0.5, mx.float32)
        blk.attn.attn_sink = (mx.random.normal((cfg.n_heads,)) * 0.2).astype(mx.float32)
        blk.attn.wq_a = qproj_mxfp8(cfg.q_lora_rank, cfg.dim)
        blk.attn.wkv = qproj_mxfp8(cfg.head_dim, cfg.dim)
        blk.attn.wq_b = qproj_mxfp8(cfg.n_heads * cfg.head_dim, cfg.q_lora_rank)
        blk.attn.wo_b = qproj_mxfp8(cfg.dim, cfg.o_groups * cfg.o_lora_rank)
        woa_raw = (mx.random.normal((cfg.o_groups * cfg.o_lora_rank, cfg.n_heads * cfg.head_dim // cfg.o_groups)) * 0.05).astype(mx.bfloat16)
        wqa, sca = mx.quantize(woa_raw, group_size=32, bits=8, mode="mxfp8")[:2]
        blk.attn.wo_a.weight = mx.dequantize(wqa, sca, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        if hasattr(blk.attn, "compressor"):
            blk.attn.compressor.wkv = qproj_mxfp8(cfg.head_dim, cfg.dim)
            if blk.attn.compressor.ratio > 1:
                blk.attn.compressor.wgate = qproj_mxfp8(cfg.head_dim, cfg.dim)
        if hasattr(blk.attn, "indexer"):
            blk.attn.indexer.wq_b = qproj_mxfp8(cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank)
            blk.attn.indexer.weights_proj = qproj_mxfp8(cfg.index_n_heads, cfg.dim)
            if hasattr(blk.attn.indexer, "wk"):
                blk.attn.indexer.wk = qproj_mxfp8(cfg.index_head_dim, cfg.head_dim)
        if "engram" in blk:
            blk.engram.embed.weight = (mx.random.normal(blk.engram.embed.weight.shape) * 0.05).astype(mx.bfloat16)
            blk.engram.wkv = qproj_mxfp8(cfg.dim * (cfg.hc_mult + 1), blk.engram.wkv.weight.shape[1])
        blk.ffn.gate.weight = (mx.random.normal((cfg.n_routed_experts, cfg.dim)) * 0.05).astype(mx.bfloat16)
        blk.ffn.gate.bias = (mx.random.normal((cfg.n_routed_experts,)) * 0.05).astype(mx.float32)
        for n, od, id_ in (("w1", cfg.moe_inter_dim, cfg.dim),
                           ("w3", cfg.moe_inter_dim, cfg.dim),
                           ("w2", cfg.dim, cfg.moe_inter_dim)):
            setattr(blk.ffn.experts, n, qproj_mxfp4_3d(cfg.n_routed_experts, od, id_))
            setattr(blk.ffn.shared_experts, n, qproj_mxfp8(od, id_))
    for s_idx, st in enumerate(lm.mtp):
        for kind in ("attn", "ffn"):
            st[f"hc_{kind}_fn"] = (mx.random.normal((24, 4 * cfg.dim)) * 0.02).astype(mx.float32)
            st[f"hc_{kind}_base"] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
            st[f"hc_{kind}_scale"] = mx.full((3,), 0.5, mx.float32)
        st.attn.attn_sink = (mx.random.normal((cfg.n_heads,)) * 0.2).astype(mx.float32)
        if s_idx == 0:
            st.main_proj = qproj_mxfp8(cfg.dim, cfg.dim * len(cfg.dspark_target_layer_ids))
        st.attn.wq_a = qproj_mxfp8(cfg.q_lora_rank, cfg.dim)
        st.attn.wkv = qproj_mxfp8(cfg.head_dim, cfg.dim)
        st.attn.wq_b = qproj_mxfp8(cfg.n_heads * cfg.head_dim, cfg.q_lora_rank)
        st.attn.wo_b = qproj_mxfp8(cfg.dim, cfg.o_groups * cfg.o_lora_rank)
        woa_raw = (mx.random.normal((cfg.o_groups * cfg.o_lora_rank, cfg.n_heads * cfg.head_dim // cfg.o_groups)) * 0.05).astype(mx.bfloat16)
        wqa, sca = mx.quantize(woa_raw, group_size=32, bits=8, mode="mxfp8")[:2]
        st.attn.wo_a.weight = mx.dequantize(wqa, sca, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        st.ffn.gate.weight = (mx.random.normal((cfg.n_routed_experts, cfg.dim)) * 0.05).astype(mx.bfloat16)
        st.ffn.gate.bias = (mx.random.normal((cfg.n_routed_experts,)) * 0.05).astype(mx.float32)
        for n, od, id_ in (("w1", cfg.moe_inter_dim, cfg.dim),
                           ("w3", cfg.moe_inter_dim, cfg.dim),
                           ("w2", cfg.dim, cfg.moe_inter_dim)):
            setattr(st.ffn.experts, n, qproj_mxfp4_3d(cfg.n_routed_experts, od, id_))
            setattr(st.ffn.shared_experts, n, qproj_mxfp8(od, id_))
    lm.mtp[-1].markov_head.embed.weight = (mx.random.normal((cfg.vocab_size, cfg.dspark_markov_rank)) * 0.2).astype(mx.bfloat16)
    lm.mtp[-1].markov_head.head.weight = (mx.random.normal((cfg.vocab_size, cfg.dspark_markov_rank)) * 0.2).astype(mx.bfloat16)
    lm.mtp[-1].confidence_head.proj.weight = mx.full((1, cfg.dim + cfg.dspark_markov_rank), 0.01, mx.bfloat16)
    mx.eval(lm.parameters())
    assert all(DF.supported(blk, cfg) for blk in lm.layers)
    assert all(DF.supported(st, st._config) for st in lm.mtp)
    return lm, cfg

lm, cfg = make_fused_model()
lm.configure_mtp(
    True, 5,
    confidence_cost_curve=(33.8, 38.3, 43.8, 48.3, 52.4, 55.6),
    confidence_min_depth=0,
    suffix_graft=True,
    markov_tree=True,
    tree_cost_curve=(33.8, 38.3, 43.8, 48.3, 52.4, 55.6, 60.2, 64.6),
)

# Seed a 20-token prompt (> window_size=16)
prompt_ids = [10 + (i * 13) % 200 for i in range(20)]
prompt_mx = mx.array([prompt_ids], dtype=mx.uint32)
c_base = lm.make_cache()
_, h_pref = lm(prompt_mx, cache=c_base, return_dspark_hidden=True)
r_base = lm.make_dspark_cache()
lm.dspark_append_context(h_pref, r_base)
mx.eval([x for c in c_base for x in c.cache if x is not None], [r.keys for r in r_base if r.keys is not None])

from ds41f_mlx.serving.paired_checkpoint import clone_pair

# 3. Cross-stage DSpark proposal_forward & proposal_forward_branches 0-bit parity
anc = mx.array([[42]], dtype=mx.uint32)
lg_f, hd_f = DS.proposal_forward(lm, anc, r_base, draft_length=5)
ids_u = mx.concatenate([anc, mx.full((1, 4), cfg.dspark_noise_token_id, dtype=anc.dtype)], axis=1)
h_ds = mx.repeat(lm.embed(ids_u)[..., None, :], cfg.hc_mult, -2)
p_ds = mx.broadcast_to((mx.arange(cfg.hc_mult) == 0).astype(mx.float32), h_ds.shape[:-1])
for st, it in zip(lm.mtp, r_base):
    h_ds, p_ds = DS.decode_dspark_block(st, h_ds, p_ds, it, st._config, defer_post=False)
h_ds_out = LANG.hc_pre(h_ds, p_ds)
lg_u = HEAD.project_logits(lm.mtp[-1].norm(h_ds_out), lm.head.weight)
mx.eval(lg_f, hd_f, lg_u, h_ds_out)
assert bool(mx.array_equal(lg_f, lg_u).item()), "cross-stage DSpark logits mismatch"
assert bool(mx.array_equal(hd_f, h_ds_out).item()), "cross-stage DSpark hidden mismatch"

_, rb2 = clone_pair(c_base, r_base, mx)
anc2 = mx.array([[77]], dtype=mx.uint32)
lg_b, hd_b = DS.proposal_forward_branches(lm, [anc, anc2], [r_base, rb2], draft_length=4)
lg_s0, hd_s0 = DS.proposal_forward(lm, anc, r_base, draft_length=4)
lg_s1, hd_s1 = DS.proposal_forward(lm, anc2, rb2, draft_length=4)
mx.eval(lg_b[0], lg_b[1], lg_s0, lg_s1, hd_b[0], hd_b[1], hd_s0, hd_s1)
assert bool(mx.array_equal(lg_b[0], lg_s0).item())
assert bool(mx.array_equal(lg_b[1], lg_s1).item())
assert bool(mx.array_equal(hd_b[0], hd_s0).item())
assert bool(mx.array_equal(hd_b[1], hd_s1).item())
print("PASS 3: Cross-stage DSpark hc_post->mix_partial fusion 0-bit parity (single/multi)")

# ------------------------------------------------------------------
# 4. E2E BatchGenerator (skip_logprobs=True/False, tree & host_bundle)
#    + PrefixSharedBranchRunner 0-bit parity vs plain MTP-OFF decode!
# ------------------------------------------------------------------
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler
bg.apply()
cr.apply()
cc.ENABLED = True

# Reference: BatchGenerator-aligned prefill (prompt[:-1] then decode prompt[-1])
# with MTP verify-exact single-token decode (all_mma=True)
lm.configure_mtp(True, 5)
c_ref = lm.make_cache()
lm(mx.array([prompt_ids[:-1]], dtype=mx.uint32), cache=c_ref)
lg_ref = lm(mx.array([[prompt_ids[-1]]], dtype=mx.uint32), cache=c_ref)
tok = int(mx.argmax(lg_ref[0, -1], axis=-1).item())
ref_tokens = [tok]
for _ in range(23):
    lg_ref = lm(mx.array([[tok]], dtype=mx.uint32), cache=c_ref)
    tok = int(mx.argmax(lg_ref[0, -1], axis=-1).item())
    ref_tokens.append(tok)
mx.eval([x for c in c_ref for x in c.cache if x is not None])

for mode_name, markov_tree, skip_lp in [
    ("tree+skip_lp", True, True),
    ("tree+lazy_lp", True, False),
    ("linear_host_bundle+skip_lp", False, True),
]:
    lm.configure_mtp(
        True, 5,
        confidence_cost_curve=(33.8, 38.3, 43.8, 48.3, 52.4, 55.6),
        confidence_min_depth=0,
        suffix_graft=True,
        markov_tree=markov_tree,
        tree_cost_curve=(33.8, 38.3, 43.8, 48.3, 52.4, 55.6, 60.2, 64.6),
    )
    gen = BatchGenerator(
        lm, max_tokens=24, sampler=make_sampler(temp=0.0),
        stop_tokens=[], completion_batch_size=1, prefill_batch_size=1,
    )
    gen.insert([prompt_ids], max_tokens=[24])
    got_tokens = []
    lp_seen = []
    while True:
        pr, gr = gen.next()
        gb = getattr(gen, "_generation_batch", None)
        if gb is not None and skip_lp:
            gb._omlx_skip_logprobs = True
        for r in gr:
            got_tokens.append(int(r.token))
            lp_seen.append(r.logprobs is not None)
        if len(got_tokens) >= 24 or (not pr and not gr):
            break
    gen.close()
    assert got_tokens == ref_tokens, f"{mode_name} token mismatch: {got_tokens} vs {ref_tokens}"
    if skip_lp:
        assert any(not x for x in lp_seen[2:]), f"{mode_name} did not skip logprobs!"
    else:
        assert all(lp_seen), f"{mode_name} dropped logprobs when skip_lp=False!"
    print(f"PASS 4 ({mode_name}): 24/24 tokens 0-bit exact!")

# 5. PrefixSharedBranchRunner B=4 greedy with Overlay #21 (argmax_only + _branch_ids_host + unified curve)
lm.configure_mtp(
    True, 5,
    confidence_cost_curve=(33.8, 38.3, 43.8, 48.3, 52.4, 55.6),
    confidence_min_depth=0,
    suffix_graft=True,
    markov_tree=True,
)
sufs = [[201, 202], [203, 204], [205, 206], [207, 208]]
runner = PrefixSharedBranchRunner(lm, max_total_rows=16, max_spec_branches=8)
res = runner.run(prompt_ids, sufs, max_tokens=16, temperature=0.0, speculation=True, retain_caches=True)
assert len(res.branches) == 4
for b_idx, suf in enumerate(sufs):
    c_seq, _ = clone_pair(c_base, (), mx)
    if len(suf) > 1:
        lm(mx.array([suf[:-1]], dtype=mx.uint32), cache=c_seq)
    lg_s = lm(mx.array([[suf[-1]]], dtype=mx.uint32), cache=c_seq)
    t = int(mx.argmax(lg_s[0, -1], axis=-1).item())
    seq_toks = [t]
    for _ in range(15):
        lg_s = lm(mx.array([[t]], dtype=mx.uint32), cache=c_seq)
        t = int(mx.argmax(lg_s[0, -1], axis=-1).item())
        seq_toks.append(t)
    assert res.branches[b_idx].generated_tokens == seq_toks, f"branch {b_idx} mismatch"
    b_cache = res.branches[b_idx].target_cache
    assert b_cache[0].size() == len(prompt_ids) + len(suf) + 15
    for li in range(len(lm.layers)):
        for sl in range(7):
            if c_seq[li][sl] is not None:
                assert bool(mx.array_equal(c_seq[li][sl], b_cache[li][sl]).item()), f"b={b_idx} l={li} s={sl}"
print("PASS 5: PrefixSharedBranchRunner B=4 Overlay #21 0-bit exact tokens + 100% cache parity!")

# 6. Parity between batch_generator._adjust_verify_cost_curve and parallel_branches.adjust_verify_cost_curve
for cs in (0, 8192, 16384, 24576, 32768, 65536):
    assert bg._adjust_verify_cost_curve((33.8, 38.3, 43.8), cs) == adjust_verify_cost_curve((33.8, 38.3, 43.8), cs)
print("PASS 6: Unified static context-length cost curve exact parity!")
'''

    env = dict(os.environ)
    env['PYTHONPATH'] = f"{tmp_path}:{repo_root}:{env.get('PYTHONPATH', '')}"
    res = subprocess.run(
        [sys.executable, '-c', script],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "PASS 6:" in res.stdout
