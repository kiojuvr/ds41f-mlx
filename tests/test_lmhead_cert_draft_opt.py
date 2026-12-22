"""Overlay #22 (lmhead-cert-draft-opt) Metal 0-bit parity and drafter LM head tests."""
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


def test_overlay_22_receipt_and_chain(tmp_path):
    assert 'lmhead-cert-draft-opt' in OVERLAYS
    idx = OVERLAYS.index('lmhead-cert-draft-opt')
    assert idx == OVERLAYS.index('dspark-holistic-boundary-opt') + 1

    receipt = json.loads((SOURCES / 'lmhead-cert-draft-opt.json').read_text())
    patch = SOURCES / 'lmhead-cert-draft-opt.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'lmhead-cert-draft-opt':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'lmhead-cert-draft-opt':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_lmhead_cert_draft_opt_metal_bit_exactness(tmp_path):
    """Verify 0-bit exact Target CertINT8 argmax (nq=1..16) and DSpark Q4/INT8 drafter head."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    idx = OVERLAYS.index('lmhead-cert-draft-opt')
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import numpy as np
import mlx.core as mx
import mlx.nn as nn

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

from omlx.patches.deepseek_v41 import (
    config as CFG,
    dspark as DS,
    head as HEAD,
    language as LANG,
    quantization as Q,
)

# 1. Target CertINT8 project_argmax: 0-bit exact across rows=(4096, 4100), nq=1..16, BF16 & FP32
mx.random.seed(2201)
for rows in (4096, 4100):
    width = 512
    w = (mx.random.normal((rows, width)) * 0.05).astype(mx.bfloat16)
    mx.eval(w)
    cert = HEAD.build_cert_int8_head(w)
    assert cert is not None
    for nq in (1, 2, 5, 8, 9, 12, 16):
        # Test both BF16 (production) and FP32 inputs
        for dtype in (mx.bfloat16, mx.float32):
            t_idx = mx.array([(37 + 193 * i) % rows for i in range(nq)], dtype=mx.int32)
            x = (w[t_idx].astype(mx.float32) * 2.5 + mx.random.normal((nq, width)) * 0.3).astype(dtype).reshape(1, nq, width)
            mx.eval(x)
            ref = mx.argmax(HEAD.project_logits(x, w), axis=-1).astype(mx.int32)
            got = HEAD.project_argmax(x, w, cert=cert)
            mx.eval(ref, got)
            assert got.shape == ref.shape and got.dtype == mx.int32
            assert bool(mx.array_equal(got, ref).item()), f"CertINT8 mismatch rows={rows} nq={nq} dtype={dtype}"

# 2. Smallest-index tie-breaking, near-ties, all-zero overflow fallback, and tiny-subnormal weights
for rows in (4096, 4100):
    width = 256
    w_tie = mx.zeros((rows, width), dtype=mx.bfloat16)
    row_pat = mx.ones((1, width), dtype=mx.bfloat16)
    w_tie[17:18] = row_pat
    w_tie[19:20] = row_pat
    w_tie[3000:3001] = row_pat
    mx.eval(w_tie)
    cert_tie = HEAD.build_cert_int8_head(w_tie)
    x_tie = mx.ones((1, 10, width), dtype=mx.bfloat16)
    mx.eval(x_tie)
    ref_t = mx.argmax(HEAD.project_logits(x_tie, w_tie), axis=-1).astype(mx.int32)
    got_t = HEAD.project_argmax(x_tie, w_tie, cert=cert_tie)
    mx.eval(ref_t, got_t)
    assert bool(mx.array_equal(got_t, ref_t).item())
    assert all(int(v) == 17 for v in got_t[0].tolist())

    # All-zero query -> triggers MAX_SURV overflow -> zero-host-sync full-vocab exact fallback -> index 0
    x_zero = mx.zeros((1, 9, width), dtype=mx.bfloat16)
    mx.eval(x_zero)
    ref_z = mx.argmax(HEAD.project_logits(x_zero, w_tie), axis=-1).astype(mx.int32)
    got_z = HEAD.project_argmax(x_zero, w_tie, cert=cert_tie)
    mx.eval(ref_z, got_z)
    assert bool(mx.array_equal(got_z, ref_z).item())

    # Tiny subnormal-scale weights
    w_tiny = (mx.random.normal((rows, width)) * 1e-20).astype(mx.bfloat16)
    mx.eval(w_tiny)
    cert_tiny = HEAD.build_cert_int8_head(w_tiny)
    x_tiny = (mx.random.normal((1, 4, width)) * 1.0).astype(mx.bfloat16)
    mx.eval(x_tiny)
    ref_tn = mx.argmax(HEAD.project_logits(x_tiny, w_tiny), axis=-1).astype(mx.int32)
    got_tn = HEAD.project_argmax(x_tiny, w_tiny, cert=cert_tiny)
    mx.eval(ref_tn, got_tn)
    assert bool(mx.array_equal(got_tn, ref_tn).item())

print("PASS 1: CertINT8 project_argmax 0-bit parity (nq=1..16, BF16/FP32, ties, overflow, tiny)")

# 3. DSpark drafter Q4 (gs=64) & INT8 projection accuracy + shape parity across nq=1..17
mx.random.seed(2202)
rows, width = 4100, 512
w = (mx.random.normal((rows, width)) * 0.05).astype(mx.bfloat16)
mx.eval(w)
q4 = HEAD.build_draft_q4_head(w)
cert = HEAD.build_cert_int8_head(w)
assert q4 is not None and cert is not None
for nq in (1, 5, 8, 9, 16, 17):
    t_idx = mx.array([(11 + 211 * i) % rows for i in range(nq)], dtype=mx.int32)
    x = (w[t_idx].astype(mx.float32) * 3.0 + mx.random.normal((nq, width)) * 0.2).astype(mx.bfloat16).reshape(1, nq, width)
    mx.eval(x)
    ref = HEAD.project_logits(x, w)
    out_q4 = HEAD.draft_project_logits(x, w, draft_q4=q4)
    out_i8 = HEAD.draft_project_logits(x, w, cert_int8=cert)
    mx.eval(ref, out_q4, out_i8)
    assert out_q4.shape == ref.shape and out_q4.dtype == mx.float32
    assert out_i8.shape == ref.shape and out_i8.dtype == mx.float32
    assert bool(mx.array_equal(mx.argmax(out_q4, -1), mx.argmax(ref, -1)).item())
    assert bool(mx.array_equal(mx.argmax(out_i8, -1), mx.argmax(ref, -1)).item())
    rmse_q4 = float(mx.sqrt(mx.mean((out_q4 - ref) ** 2)).item())
    rmse_i8 = float(mx.sqrt(mx.mean((out_i8 - ref) ** 2)).item())
    assert rmse_q4 < 0.08, f"Q4 RMSE too high: {rmse_q4}"
    assert rmse_i8 < 0.01, f"INT8 RMSE too high: {rmse_i8}"

print("PASS 2: DSpark Q4 & INT8 drafter head parity (nq=1..17, 100% top-1, low RMSE)")

# 4. LanguageModel cache invalidation on head.weight replacement & configure_mtp draft_head_mode wiring
cfg = CFG.ModelConfig(
    vocab_size=4096, dim=512, moe_inter_dim=128, n_layers=2, n_heads=8,
    q_lora_rank=128, head_dim=256, rope_head_dim=64, o_groups=4, o_lora_rank=32,
    index_n_heads=4, index_head_dim=64, index_topk=32,
    n_routed_experts=4, n_activated_experts=2, window_size=16,
    hc_mult=4, hc_sinkhorn_iters=2,
    candidate_source_layer=1, candidate_block_size=8, candidate_topk_blocks=16,
    kv_source_layers=(1,), index_source_layers=(1,), compress_ratios=(0, 1, 0),
    engram_layer_ids=(), engram_num_embeddings=(),
    preserve_mtp=True, n_mtp_layers=1, dspark_block_size=5, dspark_markov_rank=64,
    dspark_target_layer_ids=(1,), dspark_n_routed_experts=4, dspark_n_activated_experts=2,
)
lm = LANG.LanguageModel(cfg)
lm.head.weight = (mx.random.normal((4096, 512)) * 0.05).astype(mx.bfloat16)
mx.eval(lm.head.weight)
c1 = lm._get_cert_int8_head()
assert c1 is not None and lm._get_cert_int8_head() is c1
lm.head.weight = (mx.random.normal((4096, 512)) * 0.05).astype(mx.bfloat16)
mx.eval(lm.head.weight)
c2 = lm._get_cert_int8_head()
assert c2 is not None and c2 is not c1

# configure_mtp eagerly pre-builds Target CertINT8 when enabled=True (eliminating
# lazy first-request warmup build spikes) while keeping draft_head_mode=None default.
lm.head.weight = (mx.random.normal((4096, 512)) * 0.05).astype(mx.bfloat16)
mx.eval(lm.head.weight)
lm.configure_mtp(True, 5)
assert lm._omlx_dspark_draft_head_mode is None
eager_cached = getattr(lm.head, "_ds41_cert_int8_cache", None)
assert eager_cached is not None and eager_cached[0] is lm.head.weight and eager_cached[1] is not None
c3 = eager_cached[1]
lm.configure_mtp(True, 5, draft_head_mode="q4")
assert lm._omlx_dspark_draft_head_mode == "q4"
kind_q4, pay_q4 = lm._prepare_dspark_draft_head("q4")
assert kind_q4 == "q4" and pay_q4 is not None
lm.configure_mtp(True, 5, draft_head_mode="int8")
assert lm._omlx_dspark_draft_head_mode == "int8"
kind_i8, pay_i8 = lm._prepare_dspark_draft_head("int8")
assert kind_i8 == "int8" and pay_i8 is c3

print("PASS 3: LanguageModel CertINT8 cache invalidation & configure_mtp draft_head_mode")
'''
    env = dict(os.environ, PYTHONPATH=f'{tmp_path}:{repo_root}')
    res = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f'STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'PASS 3:' in res.stdout
