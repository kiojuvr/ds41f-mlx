"""Overlay #28 (prefix-resume-guard) 28-overlay chain and write-time redirect tests."""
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


def test_overlay_28_receipt_and_full_chain(tmp_path):
    assert 'prefix-resume-guard' in OVERLAYS
    idx = OVERLAYS.index('prefix-resume-guard')
    assert idx == OVERLAYS.index('csa2-layer20-shared') + 1
    assert idx == len(OVERLAYS) - 1

    receipt = json.loads((SOURCES / 'prefix-resume-guard.json').read_text())
    patch = SOURCES / 'prefix-resume-guard.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'prefix-resume-guard':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'prefix-resume-guard':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_overlay_28_write_time_redirect_preserves_donor_entries(tmp_path):
    """Verify _ds41_resume_guard preserves donor [0, keep_ent) in Attention, Indexer, and publish_full_source."""
    idx = OVERLAYS.index('prefix-resume-guard')
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

from omlx.patches.deepseek_v41 import config as CFG, language as LANG
from ds41f_mlx.prefill_fp8_mlx.omlx_suffix_math import OmlxV41SuffixMath

mx.random.seed(2801)
cfg = CFG.ModelConfig(
    vocab_size=256, dim=128, moe_inter_dim=64, n_layers=3, n_heads=4,
    q_lora_rank=64, head_dim=128, rope_head_dim=64, o_groups=2, o_lora_rank=32,
    index_n_heads=4, index_head_dim=64, index_topk=8,
    n_routed_experts=4, n_activated_experts=2, window_size=16,
    hc_mult=4, hc_sinkhorn_iters=2,
    candidate_source_layer=2, candidate_block_size=4, candidate_topk_blocks=8,
    kv_source_layers=(1, 2), index_source_layers=(1, 2), compress_ratios=(0, 2, 1, 0),
    engram_layer_ids=(), engram_num_embeddings=(),
    preserve_mtp=True, n_mtp_layers=1, dspark_block_size=5, dspark_markov_rank=32,
    dspark_target_layer_ids=(2,), dspark_n_routed_experts=4, dspark_n_activated_experts=2,
)
lm = LANG.LanguageModel(cfg)
lm.set_dtype(mx.bfloat16)
caches = lm.make_cache()

# 1. Run clean donor forward on 32 tokens so layer 1 (ratio=2 -> 16 entries) and layer 2 (ratio=1 -> 32 entries) populate
ids_donor = mx.arange(32, dtype=mx.int32)[None]
_ = lm(ids_donor, cache=caches)
mx.eval(*[s for c in caches for s in c.cache if s is not None])

# Snapshot exact donor compressed KV and index_k up to keep_len=24 (layer 1: 12 entries; layer 2: 24 entries)
d_kv_l1 = mx.array(caches[1][2][:, :12])
d_ik_l1 = mx.array(caches[1][3][:, :12])
d_kv_l2 = mx.array(caches[2][2][:, :24])
d_ik_l2 = mx.array(caches[2][3][:, :24])
mx.eval(d_kv_l1, d_ik_l1, d_kv_l2, d_ik_l2)

# 2. Case A: pos_end <= keep_ent (chunk [16, 24) on layer 1, ratio=2 -> entries [8, 12) <= 12)
c_a = lm.make_cache()
c_a[1][2] = d_kv_l1
c_a[1][3] = d_ik_l1
c_a[1]._ds41_resume_guard = (24, 12, d_kv_l1, d_ik_l1)
c_a[1]._ds41_buffers = {2: "stale", 3: "stale", "index_certs": "stale"}
x_garbage = mx.random.normal((1, 8, cfg.dim)).astype(mx.bfloat16) * 5.0
shared_a = {}
_ = lm.layers[1].attn(x_garbage, c_a[1], shared_a, start=16)
mx.eval(c_a[1][2], c_a[1][3], shared_a["kv"], shared_a["index_k"])
assert bool(mx.array_equal(c_a[1][2], d_kv_l1).item())
assert bool(mx.array_equal(c_a[1][3], d_ik_l1).item())
assert bool(mx.array_equal(shared_a["kv"], d_kv_l1).item())
assert bool(mx.array_equal(shared_a["index_k"], d_ik_l1).item())
assert 2 not in c_a[1]._ds41_buffers and 3 not in c_a[1]._ds41_buffers and "index_certs" not in c_a[1]._ds41_buffers

# 3. Case B: pos_start < keep_ent < pos_end (chunk [16, 32) -> entries [8, 16), keeps [0, 12) donor + appends [12, 16) new!)
c_b = lm.make_cache()
c_b[1][2] = d_kv_l1
c_b[1][3] = d_ik_l1
c_b[1]._ds41_resume_guard = (24, 12, d_kv_l1, d_ik_l1)
x_span = mx.random.normal((1, 16, cfg.dim)).astype(mx.bfloat16)
shared_b = {}
_ = lm.layers[1].attn(x_span, c_b[1], shared_b, start=16)
mx.eval(c_b[1][2], c_b[1][3], shared_b["kv"], shared_b["index_k"])
assert c_b[1][2].shape[1] == 16 and c_b[1][3].shape[1] == 16
assert bool(mx.array_equal(c_b[1][2][:, :12], d_kv_l1).item())
assert bool(mx.array_equal(c_b[1][3][:, :12], d_ik_l1).item())
assert bool(mx.array_equal(shared_b["kv"], c_b[1][2]).item())
assert bool(mx.array_equal(shared_b["index_k"], c_b[1][3]).item())
# Verify tail [12, 16) matches unguarded computation on the exact same x_span!
c_ref = lm.make_cache()
c_ref[1][2] = d_kv_l1[:, :8]
c_ref[1][3] = d_ik_l1[:, :8]
_ = lm.layers[1].attn(x_span, c_ref[1], {}, start=16)
mx.eval(c_ref[1][2], c_ref[1][3])
assert bool(mx.array_equal(c_b[1][2][:, 12:], c_ref[1][2][:, 12:]).item())
assert bool(mx.array_equal(c_b[1][3][:, 12:], c_ref[1][3][:, 12:]).item())

# 4. Case C: OmlxV41SuffixMath.publish_full_source at layer 2 (ratio=1) with _ds41_resume_guard
math = OmlxV41SuffixMath(lm)
c_s = lm.make_cache()
c_s[2][2] = d_kv_l2
c_s[2][3] = d_ik_l2
c_s[2]._ds41_resume_guard = (24, 24, d_kv_l2, d_ik_l2)
h_full = mx.random.normal((1, 16, cfg.hc_mult, cfg.dim)).astype(mx.bfloat16)
pre_full = mx.ones((1, 16, cfg.hc_mult), dtype=mx.float32) * 0.25
sh_s = {}
math.publish_full_source(layer_id=2, h_full=h_full, pre_full=pre_full, cache=c_s[2], shared=sh_s, absolute_start=16, rows=16)
mx.eval(c_s[2][2], c_s[2][3], sh_s["kv"], sh_s["index_k"])
assert c_s[2][2].shape[1] == 32 and c_s[2][3].shape[1] == 32
assert bool(mx.array_equal(c_s[2][2][:, :24], d_kv_l2).item())
assert bool(mx.array_equal(c_s[2][3][:, :24], d_ik_l2).item())
assert bool(mx.array_equal(sh_s["kv"], c_s[2][2]).item())
assert bool(mx.array_equal(sh_s["index_k"], c_s[2][3]).item())

# Also test pos_end <= keep_ent in publish_full_source (entries [16, 24) <= 24)
c_s2 = lm.make_cache()
c_s2[2][2] = d_kv_l2
c_s2[2][3] = d_ik_l2
c_s2[2]._ds41_resume_guard = (24, 24, d_kv_l2, d_ik_l2)
sh_s2 = {}
math.publish_full_source(layer_id=2, h_full=h_full[:, :8], pre_full=pre_full[:, :8], cache=c_s2[2], shared=sh_s2, absolute_start=16, rows=8)
mx.eval(c_s2[2][2], c_s2[2][3])
assert bool(mx.array_equal(c_s2[2][2], d_kv_l2).item())
assert bool(mx.array_equal(c_s2[2][3], d_ik_l2).item())

print("PASS: Overlay #28 write-time redirect exact across Attention, Indexer, and publish_full_source")
'''
    env = dict(os.environ, PYTHONPATH=f'{tmp_path}:{repo_root}')
    res = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f'STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'PASS:' in res.stdout
