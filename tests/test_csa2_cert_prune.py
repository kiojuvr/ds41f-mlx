"""Overlay #23 (csa2-cert-prune) 0-ULP parity, edge-case, and cache-lifecycle tests."""
from __future__ import annotations

import importlib
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from ds41f_mlx import mtp_setup


@pytest.fixture(scope="module")
def omlx_v23(tmp_path_factory):
    root = tmp_path_factory.mktemp("omlx_v23")
    with tarfile.open(mtp_setup.SOURCES / "omlx-source.tar.gz") as tar:
        tar.extractall(root, filter="data")
    mtp_setup.apply_mtp_patches(root)
    saved_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "omlx" or name.startswith("omlx.")
    }
    root_str = str(root)
    sys.path.insert(0, root_str)
    try:
        kernels = importlib.import_module("omlx.patches.deepseek_v41.kernels")
        growth = importlib.import_module("omlx.patches.deepseek_v41.growth")
        cache_mod = importlib.import_module("omlx.patches.deepseek_v41.cache")
        packed_kv = importlib.import_module("omlx.patches.deepseek_v41.packed_kv")
        yield kernels, growth, cache_mod, packed_kv
    finally:
        if root_str in sys.path:
            sys.path.remove(root_str)
        for name in list(sys.modules):
            if name == "omlx" or name.startswith("omlx."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _reference_topk(K, q, keys, weights, start, ratio, count):
    """Unpruned exhaustive reference top-k via packed_index_scores + index_select."""
    visible = min(keys.shape[1], (start + q.shape[1]) // ratio)
    if visible <= 0 or count <= 0:
        return mx.full((1, q.shape[1], count), -1, mx.int32)
    scores = K.packed_index_scores(q, keys[:, :visible], weights, start, ratio)
    return K.index_select(scores, min(count, keys.shape[1]))


def _make_clustered_keys(packed_kv, n_keys, seed=42, low_scale_frac=0.0):
    rng = np.random.default_rng(seed)
    n_pages = (n_keys + 63) // 64
    d_topic = rng.normal(0.0, 1.0, size=(128,)).astype(np.float32)
    d_topic /= np.linalg.norm(d_topic)
    pg_center = -1.1 * d_topic[None, :] + rng.normal(0.0, 0.25, size=(n_pages, 128)).astype(np.float32)
    amp = np.ones((n_pages, 1, 1), dtype=np.float32)
    if low_scale_frac > 0.0:
        amp[rng.random(n_pages) < low_scale_frac] = 0.015
    k = pg_center[:, None, :] * amp + rng.normal(0.0, 0.025, size=(n_pages, 64, 128)).astype(np.float32)
    k = k.reshape(-1, 128)[:n_keys]
    for pg in np.linspace(0, max(0, n_pages - 1), min(12, max(1, n_pages)), dtype=int):
        if (pg + 1) * 64 <= n_keys:
            k[pg * 64 : (pg + 1) * 64] = (
                3.2 * d_topic[None, :] + rng.normal(0.0, 0.05, size=(64, 128))
            ).astype(np.float32)
    keys = packed_kv.fused_pack_activation(mx.array(k[None, :, :], dtype=mx.bfloat16), bits=4)
    mx.eval(keys)
    return keys, d_topic


def _make_queries(n_q, d_topic, seed=101, all_neg_w=False):
    rng = np.random.default_rng(seed)
    q = (2.0 * d_topic[None, None, None, :] + rng.normal(0.0, 0.1, size=(1, n_q, 32, 128))).astype(np.float32)
    if all_neg_w:
        w = -rng.uniform(0.02, 0.10, size=(1, n_q, 32)).astype(np.float32)
    else:
        w = rng.uniform(0.04, 0.12, size=(1, n_q, 32)).astype(np.float32)
        w[:, :, -3:] = -rng.uniform(0.01, 0.04, size=(1, n_q, 3)).astype(np.float32)
    q_mx, w_mx = mx.array(q, dtype=mx.bfloat16), mx.array(w, dtype=mx.float32)
    mx.eval(q_mx, w_mx)
    return q_mx, w_mx


def test_prefill_ball_pruner_0ulp_exact_and_causal_boundaries(omlx_v23):
    K, _, _, packed_kv = omlx_v23
    # Non-multiple-of-64 key count (tests partial tail page + partial causal boundary!)
    n_keys = 8237
    keys, d_topic = _make_clustered_keys(packed_kv, n_keys, seed=11)
    q, w = _make_queries(64, d_topic, seed=22)

    # Verify ball & scale pruners default OFF (0% prefill overhead unless opted in)
    assert K.csa2_ball_prune_enabled() is False
    assert K.csa2_scale_prune_enabled() is False

    # Case 1a: Default prefill (unpruned radix path) & Case 1b: Opt-in ball pruner
    start = n_keys * 2 - 64
    got_def, blocks_def = K.packed_index_topk(q, keys, w, start, 2, 512)
    got, blocks = K.packed_index_topk(q, keys, w, start, 2, 512, allow_ball_prune=True)
    ref = _reference_topk(K, q, keys, w, start, 2, 512)
    mx.eval(got_def, got, ref)
    assert blocks_def.shape == (1, 64, 0) and blocks.shape == (1, 64, 0)
    assert int(mx.sum(got_def != ref).item()) == 0
    assert int(mx.sum(got != ref).item()) == 0

    # Case 2: Prompt start (queries with causal_limit <= count, including cl == 0!)
    q_early, w_early = _make_queries(32, d_topic, seed=33)
    got_e, _ = K._certified_ball_index_topk(q_early, keys, w_early, 0, 2, 512)
    ref_e = _reference_topk(K, q_early, keys, w_early, 0, 2, 512)
    mx.eval(got_e, ref_e)
    assert int(mx.sum(got_e != ref_e).item()) == 0

    # Case 3: All-negative head weights (tests signed-weight lower/upper bound inversion!)
    q_neg, w_neg = _make_queries(24, d_topic, seed=44, all_neg_w=True)
    got_n, _ = K.packed_index_topk(q_neg, keys, w_neg, start, 2, 512, allow_ball_prune=True)
    ref_n = _reference_topk(K, q_neg, keys, w_neg, start, 2, 512)
    mx.eval(got_n, ref_n)
    assert int(mx.sum(got_n != ref_n).item()) == 0


def test_decode_scale_only_and_cached_ball_0ulp_exact(omlx_v23):
    K, _, _, packed_kv = omlx_v23
    n_keys = 8300
    keys, d_topic = _make_clustered_keys(packed_kv, n_keys, seed=55, low_scale_frac=0.80)
    q6, w6 = _make_queries(6, d_topic, seed=66)
    start = n_keys * 2 - 6

    # Default decode L=1 and L=6 via packed_index_topk (4-query shared decode + index_select)
    ref6 = _reference_topk(K, q6, keys, w6, start, 2, 512)
    got6, _ = K.packed_index_topk(q6, keys, w6, start, 2, 512)
    got1, _ = K.packed_index_topk(q6[:, :1], keys, w6[:, :1], start, 2, 512)
    # Opt-in scale-only certified decode path
    got6_sc, _ = K.packed_index_topk(q6, keys, w6, start, 2, 512, allow_scale_prune=True)
    got1_sc, _ = K.packed_index_topk(q6[:, :1], keys, w6[:, :1], start, 2, 512, allow_scale_prune=True)
    mx.eval(ref6, got6, got1, got6_sc, got1_sc)
    assert int(mx.sum(got6 != ref6).item()) == 0
    assert int(mx.sum(got1 != ref6[:, :1]).item()) == 0
    assert int(mx.sum(got6_sc != ref6).item()) == 0
    assert int(mx.sum(got1_sc != ref6[:, :1]).item()) == 0
    # Verify L=1 vs L=6 token-0 bit-identity (decode_block == decode_block_verify invariant!)
    assert int(mx.sum(got1 != got6[:, :1]).item()) == 0
    assert int(mx.sum(got1_sc != got6_sc[:, :1]).item()) == 0

    # Also verify mid-context (4096 <= visible < 8192) default shared decode path
    k_mid = keys[:, :4200]
    start_mid = 4200 * 2 - 6
    ref_mid = _reference_topk(K, q6, k_mid, w6, start_mid, 2, 512)
    got_mid6, _ = K.packed_index_topk(q6, k_mid, w6, start_mid, 2, 512)
    got_mid1, _ = K.packed_index_topk(q6[:, :1], k_mid, w6[:, :1], start_mid, 2, 512)
    mx.eval(ref_mid, got_mid6, got_mid1)
    assert int(mx.sum(got_mid6 != ref_mid).item()) == 0
    assert int(mx.sum(got_mid1 != got_mid6[:, :1]).item()) == 0

    # Cached-cert ball pruner directly on Decode L=6
    certs = K.build_index_page_certs(keys)
    got_ball, _ = K._certified_ball_index_topk(q6, keys, w6, start, 2, 512, certs=certs)
    mx.eval(got_ball)
    assert int(mx.sum(got_ball != ref6).item()) == 0


def test_adversarial_ties_zeros_and_extreme_scales_0ulp_exact(omlx_v23):
    K, _, _, packed_kv = omlx_v23
    n_keys = 8256
    # All-identical keys -> massive exact ties testing strict `<` & lower-index tie-breaking!
    raw_same = np.ones((1, n_keys, 128), dtype=np.float32) * 0.5
    keys_same = packed_kv.fused_pack_activation(mx.array(raw_same, dtype=mx.bfloat16), bits=4)
    # Inject extreme scale byte 254 on one page to test non-finite/extreme-scale fail-safe guard
    k_np = np.array(keys_same)
    k_np[0, 128:192, 64:68] = 254
    keys_ext = mx.array(k_np, dtype=mx.uint8)
    q = mx.ones((1, 20, 32, 128), dtype=mx.bfloat16) * 0.25
    w = mx.ones((1, 20, 32), dtype=mx.float32) * 0.05
    start = n_keys * 2 - 20

    # All-equal keys (default + opt-in ball pruner)
    got_s, _ = K.packed_index_topk(q, keys_same, w, start, 2, 512)
    got_sb, _ = K.packed_index_topk(q, keys_same, w, start, 2, 512, allow_ball_prune=True)
    ref_s = _reference_topk(K, q, keys_same, w, start, 2, 512)
    mx.eval(got_s, got_sb, ref_s)
    assert int(mx.sum(got_s != ref_s).item()) == 0
    assert int(mx.sum(got_sb != ref_s).item()) == 0

    # Extreme scale byte 254 page must have r_lo == +inf and never be wrongly pruned
    certs = K.build_index_page_certs(keys_ext)
    mx.eval(*certs)
    assert bool(np.isinf(float(certs[1][2].item())))
    got_e, _ = K._certified_ball_index_topk(q[:, :4], keys_ext, w[:, :4], start, 2, 512, certs=certs)
    ref_e = _reference_topk(K, q[:, :4], keys_ext, w[:, :4], start, 2, 512)
    mx.eval(got_e, ref_e)
    assert int(mx.sum(got_e != ref_e).item()) == 0

    # Layer 20 candidate_source_layer (block_count > 0) must bypass pruning & match reference
    got_l20, blocks_l20 = K.packed_index_topk(
        q, keys_same, w, start, 2, 512, block_count=64, block_size=8
    )
    mx.eval(got_l20, blocks_l20)
    assert blocks_l20.shape == (1, 20, 64)
    assert int(mx.sum(got_l20 != ref_s).item()) == 0


def test_incremental_index_certs_growth_truncate_and_invalidation(omlx_v23):
    K, growth, cache_mod, packed_kv = omlx_v23
    keys_all, _ = _make_clustered_keys(packed_kv, 8400, seed=77)
    cache = cache_mod.DeepseekV41Cache(compress_ratio=2)

    # Initial 8200 keys -> 128 finalized pages
    k0 = growth.append(cache, 3, mx.zeros((1, 0, 68), mx.uint8), keys_all[:, :8200], 0)
    cache[3] = k0
    c0 = K.update_index_certs(cache, k0)
    mx.eval(*c0)
    assert c0[0].shape == (128, 128)

    # Incremental append +100 keys -> 8300 keys -> 129 finalized pages (reuses pages 0..127!)
    k1 = growth.append(cache, 3, k0, keys_all[:, 8200:8300], 8200)
    cache[3] = k1
    c1 = K.update_index_certs(cache, k1)
    mx.eval(*c1)
    assert c1[0].shape == (129, 128)
    ref_full = K.build_index_page_certs(k1)
    mx.eval(*ref_full)
    assert int(mx.sum(c1[0] != ref_full[0]).item()) == 0
    assert int(mx.sum(c1[1] != ref_full[1]).item()) == 0
    assert int(mx.sum(c1[2] != ref_full[2]).item()) == 0

    # Speculative rollback via growth.truncate back to 8192 -> auto-trims to 128 pages!
    k2 = growth.truncate(cache, 3, 8192)
    c2 = K.update_index_certs(cache, k2)
    mx.eval(*c2)
    assert c2[0].shape == (128, 128)
    assert cache._ds41_buffers["index_certs"]["keys_ref"] is k2

    # External replacement of cache[3] (e.g. checkpoint restore) invalidates & cleanly rebuilds
    other_keys, _ = _make_clustered_keys(packed_kv, 8256, seed=88)
    cache[3] = other_keys
    c3 = K.update_index_certs(cache, other_keys)
    ref_other = K.build_index_page_certs(other_keys)
    mx.eval(*c3, *ref_other)
    assert c3[0].shape == (129, 128)
    assert int(mx.sum(c3[0] != ref_other[0]).item()) == 0
