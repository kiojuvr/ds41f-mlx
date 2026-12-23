"""Overlay #27 (csa2-layer20-shared) 0-ULP parity and tree-verify tests."""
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


def test_overlay_27_receipt_and_chain(tmp_path):
    assert 'csa2-layer20-shared' in OVERLAYS
    idx = OVERLAYS.index('csa2-layer20-shared')
    assert idx == OVERLAYS.index('lmhead-g16-target') + 1

    receipt = json.loads((SOURCES / 'csa2-layer20-shared.json').read_text())
    patch = SOURCES / 'csa2-layer20-shared.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'csa2-layer20-shared':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'csa2-layer20-shared':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_csa2_layer20_shared_and_tree_verify_0ulp_parity(tmp_path):
    """Verify 0-ULP parity for Layer 20 shared decode + block-max and Layers 2/8/14 tree verify."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    idx = OVERLAYS.index('csa2-layer20-shared')
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import numpy as np
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

from omlx.patches.deepseek_v41 import kernels as K, packed_kv as PKV


def make_keys(n_keys, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 0.7, size=(1, n_keys, 128)).astype(np.float32)
    keys = PKV.fused_pack_activation(mx.array(raw, dtype=mx.bfloat16), bits=4)
    mx.eval(keys)
    return keys


def make_q(lq, seed=2, dtype=mx.bfloat16):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.normal(0.0, 0.5, size=(1, lq, 32, 128)).astype(np.float32), dtype=dtype)
    w = mx.array(rng.normal(0.05, 0.04, size=(1, lq, 32)).astype(np.float32), dtype=mx.float32)
    mx.eval(q, w)
    return q, w


def legacy_reference(q, keys, w, start, ratio, count, block_count=0, block_size=0, force_latest=True, return_scores=False):
    width = keys.shape[1]
    cnt = min(count, width)
    vis = min(width, (start + q.shape[1]) // ratio)
    bc = min(block_count, (width + block_size - 1) // block_size) if block_count else 0
    scores = K.packed_index_scores(q, keys[:, :vis], w, start, ratio)
    rv, ri = K._tile_topk(scores, cnt, offset=0)
    if rv.shape[-1] != cnt:
        init_r = (mx.full((1, q.shape[1], cnt), -float("inf")), mx.full((1, q.shape[1], cnt), 2147483647, mx.int32))
        rv, ri = K._merge_topk(init_r, (rv, ri), cnt)
    if bc:
        rbv, rbi = K._tile_topk(
            scores,
            bc,
            offset=0,
            block_size=block_size,
            force_latest=force_latest,
            start=start,
            ratio=ratio,
        )
        if rbv.shape[-1] != bc:
            init_b = (mx.full((1, q.shape[1], bc), -float("inf")), mx.full((1, q.shape[1], bc), 2147483647, mx.int32))
            rbv, rbi = K._merge_topk(init_b, (rbv, rbi), bc)
    else:
        rbv = mx.zeros((1, q.shape[1], 0), mx.float32)
        rbi = mx.zeros((1, q.shape[1], 0), mx.int32)
    if return_scores:
        return rv, ri, rbv, rbi
    ids = mx.sort(mx.where(rv > -float("inf"), ri, -1), axis=-1)
    bids = mx.sort(mx.where(rbv > -float("inf"), rbi, -1), axis=-1) if bc else rbi
    return ids, bids


def check_return_scores_match(ref, got, *, tail_scores=None, tail_ids=None, k_merge=512, exact_bits=False):
    rv, ri, rbv, rbi = ref
    gv, gi, gbv, gbi = got
    assert gv.shape == rv.shape and gi.shape == ri.shape
    assert gbv.shape == rbv.shape and gbi.shape == rbi.shape
    ri_norm = mx.sort(mx.where(rv > -float("inf"), ri, -1), axis=-1)
    rbi_norm = mx.sort(mx.where(rbv > -float("inf"), rbi, -1), axis=-1)
    mx.eval(ri_norm, rbi_norm, gi, gbi, rv, gv, rbv, gbv)
    assert int(mx.sum(ri_norm != gi).item()) == 0
    assert int(mx.sum(rbi_norm != gbi).item()) == 0
    # Verify exact IDs and 0-ULP (vs shared_score) or <=1e-6 FP32 reduction-order (vs HEAD_SPLIT index_mma) score match
    for qi in range(int(ri.shape[1])):
        ref_map = {
            int(i): float(v)
            for i, v in zip(ri[0, qi].tolist(), rv[0, qi].tolist())
            if v > -float("inf")
        }
        got_map = {
            int(i): float(v)
            for i, v in zip(gi[0, qi].tolist(), gv[0, qi].tolist())
            if v > -float("inf")
        }
        assert set(ref_map.keys()) == set(got_map.keys())
        if exact_bits:
            assert ref_map == got_map
        else:
            for k, v in ref_map.items():
                assert np.isclose(v, got_map[k], rtol=1e-6, atol=1e-6), (k, v, got_map[k])
        if rbv.shape[-1] > 0:
            rb_map = {
                int(i): float(v)
                for i, v in zip(rbi[0, qi].tolist(), rbv[0, qi].tolist())
                if v > -float("inf")
            }
            gb_map = {
                int(i): float(v)
                for i, v in zip(gbi[0, qi].tolist(), gbv[0, qi].tolist())
                if v > -float("inf")
            }
            assert set(rb_map.keys()) == set(gb_map.keys())
            if exact_bits:
                assert rb_map == gb_map
            else:
                for k, v in rb_map.items():
                    if np.isinf(v) or np.isinf(gb_map[k]):
                        assert v == gb_map[k]
                    else:
                        assert np.isclose(v, gb_map[k], rtol=1e-6, atol=1e-6), (k, v, gb_map[k])
    if tail_scores is not None:
        # Simulate decode_fused.py tree merge exactness
        comb_s_ref = mx.concatenate([rv, tail_scores], axis=-1)
        comb_i_ref = mx.concatenate([mx.where(rv > -float("inf"), ri, -1), tail_ids], axis=-1)
        m_ref = mx.sort(K.index_select(comb_s_ref, k_merge, comb_i_ref), axis=-1)
        comb_s_got = mx.concatenate([gv, tail_scores], axis=-1)
        comb_i_got = mx.concatenate([mx.where(gv > -float("inf"), gi, -1), tail_ids], axis=-1)
        m_got = mx.sort(K.index_select(comb_s_got, k_merge, comb_i_got), axis=-1)
        mx.eval(m_ref, m_got)
        assert int(mx.sum(m_ref != m_got).item()) == 0


def shared_score_reference(q, keys, w, start, ratio, count, block_count=0, block_size=0, force_latest=True):
    vis = min(keys.shape[1], (start + q.shape[1]) // ratio)
    lq = q.shape[1]
    scores = K._csa2_cert_kernel("shared_score")(
        inputs=[q, keys[:, :vis], w.astype(mx.float32), mx.array([vis, start, ratio, lq], mx.uint32)],
        template=[("QT", q.dtype)],
        grid=(((vis + 31) // 32) * 128, (lq + 3) // 4, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, lq, vis)],
        output_dtypes=[mx.float32],
    )[0]
    rv, ri = K._tile_topk(scores, min(count, keys.shape[1]), offset=0)
    if block_count:
        bc = min(block_count, (keys.shape[1] + block_size - 1) // block_size)
        rbv, rbi = K._tile_topk(
            scores, bc, offset=0, block_size=block_size, force_latest=force_latest, start=start, ratio=ratio
        )
    else:
        rbv = mx.zeros((1, lq, 0), mx.float32)
        rbi = mx.zeros((1, lq, 0), mx.int32)
    return rv, ri, rbv, rbi


# 1. Layer 20 (block_size=8, block_count=2048, ratio=1): non-multiples of 8/32 & nb < block_count & nb > block_count
for n_keys, seed in ((8192, 10), (8195, 11), (16391, 12), (18000, 13)):
    keys = make_keys(n_keys, seed=seed)
    for lq, dtype in ((1, mx.bfloat16), (4, mx.bfloat16), (6, mx.bfloat16), (8, mx.bfloat16), (12, mx.bfloat16), (16, mx.float32)):
        q, w = make_q(lq, seed=seed * 100 + lq, dtype=dtype)
        start = n_keys - lq
        for force_latest in (True, False):
            # return_scores=False
            ref = legacy_reference(q, keys, w, start, 1, 512, 2048, 8, force_latest=force_latest, return_scores=False)
            got = K.packed_index_topk(
                q, keys, w, start, 1, 512, block_count=2048, block_size=8, force_latest=force_latest
            )
            mx.eval(*ref, *got)
            assert int(mx.sum(ref[0] != got[0]).item()) == 0, f"ids mismatch n={n_keys} L={lq} fl={force_latest}"
            assert int(mx.sum(ref[1] != got[1]).item()) == 0, f"blocks mismatch n={n_keys} L={lq} fl={force_latest}"
            # return_scores=True (tree verify)
            ref_rs = legacy_reference(q, keys, w, start, 1, 512, 2048, 8, force_latest=force_latest, return_scores=True)
            ref_sh = shared_score_reference(q, keys, w, start, 1, 512, 2048, 8, force_latest=force_latest)
            got_rs = K.packed_index_topk(
                q, keys, w, start, 1, 512, block_count=2048, block_size=8, force_latest=force_latest, return_scores=True
            )
            check_return_scores_match(ref_rs, got_rs, exact_bits=False)
            check_return_scores_match(ref_sh, got_rs, exact_bits=True)

# 2. Layer 20 mid-block causal boundary (visible < width, start splits inside an 8-key block)
keys_20k = make_keys(20000, seed=21)
q6, w6 = make_q(6, seed=22)
start_mid = 12341
ref_m = legacy_reference(q6, keys_20k, w6, start_mid, 1, 512, 2048, 8, force_latest=True)
got_m = K.packed_index_topk(q6, keys_20k, w6, start_mid, 1, 512, block_count=2048, block_size=8, force_latest=True)
got_m1 = K.packed_index_topk(q6[:, :1], keys_20k, w6[:, :1], start_mid, 1, 512, block_count=2048, block_size=8, force_latest=True)
mx.eval(*ref_m, *got_m, *got_m1)
assert int(mx.sum(ref_m[0] != got_m[0]).item()) == 0
assert int(mx.sum(ref_m[1] != got_m[1]).item()) == 0
# decode_block == decode_block_verify invariant
assert int(mx.sum(got_m1[0] != got_m[0][:, :1]).item()) == 0
assert int(mx.sum(got_m1[1] != got_m[1][:, :1]).item()) == 0

# 3. Massive exact ties on Layer 20 (all-equal keys, both return_scores=False/True, force_latest=True/False)
keys_tie = PKV.fused_pack_activation(mx.full((1, 8227, 128), 0.5, dtype=mx.bfloat16), bits=4)
q_tie = mx.full((1, 6, 32, 128), 0.25, dtype=mx.bfloat16)
w_tie = mx.full((1, 6, 32), 0.05, dtype=mx.float32)
mx.eval(keys_tie, q_tie, w_tie)
for fl in (True, False):
    ref_t = legacy_reference(q_tie, keys_tie, w_tie, 8220, 1, 512, 2048, 8, force_latest=fl)
    got_t = K.packed_index_topk(q_tie, keys_tie, w_tie, 8220, 1, 512, block_count=2048, block_size=8, force_latest=fl)
    mx.eval(*ref_t, *got_t)
    assert int(mx.sum(ref_t[0] != got_t[0]).item()) == 0
    assert int(mx.sum(ref_t[1] != got_t[1]).item()) == 0
    ref_trs = legacy_reference(q_tie, keys_tie, w_tie, 8220, 1, 512, 2048, 8, force_latest=fl, return_scores=True)
    got_trs = K.packed_index_topk(q_tie, keys_tie, w_tie, 8220, 1, 512, block_count=2048, block_size=8, force_latest=fl, return_scores=True)
    check_return_scores_match(ref_trs, got_trs)

print("PASS 1: Layer 20 shared decode + block-max (0-ULP exact across shapes, causal bounds, ties)")

# 4. Layers 2/8/14 tree verify (block_count=0, return_scores=True, ratio=2, visible>=4096) + tail merge
for n_old, seed in ((4096, 30), (4103, 31), (8237, 32)):
    keys_r2 = make_keys(n_old + 4, seed=seed)
    for lq in (4, 6, 8):
        q, w = make_q(lq, seed=seed * 50 + lq)
        ref_r2 = legacy_reference(q, keys_r2[:, :n_old], w, n_old * 2, 2, 512, 0, 0, force_latest=False, return_scores=True)
        ref_r2_sh = shared_score_reference(q, keys_r2[:, :n_old], w, n_old * 2, 2, 512, 0, 0, force_latest=False)
        got_r2 = K.packed_index_topk(
            q, keys_r2[:, :n_old], w, n_old * 2, 2, 512, force_latest=False, return_scores=True
        )
        tail_phys = mx.broadcast_to(mx.arange(n_old, n_old + 3, dtype=mx.int32)[None, None, :], (1, lq, 3))
        tail_scores = K.packed_index_scores(q, keys_r2, w, (n_old + 3) * 2, 2, candidates=tail_phys)
        check_return_scores_match(ref_r2, got_r2, tail_scores=tail_scores, tail_ids=tail_phys, k_merge=512, exact_bits=False)
        check_return_scores_match(ref_r2_sh, got_r2, tail_scores=tail_scores, tail_ids=tail_phys, k_merge=512, exact_bits=True)

print("PASS 2: Layers 2/8/14 tree verify return_scores=True 0-ULP parity + tail merge exactness")
'''
    env = dict(os.environ, PYTHONPATH=f'{tmp_path}:{repo_root}')
    res = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f'STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'PASS 2:' in res.stdout
