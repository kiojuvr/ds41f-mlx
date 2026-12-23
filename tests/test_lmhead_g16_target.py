"""Overlay #26 (lmhead-g16-target) Metal 0-bit parity and target_head_mode tests."""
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


def test_overlay_26_receipt_and_chain(tmp_path):
    assert 'lmhead-g16-target' in OVERLAYS
    idx = OVERLAYS.index('lmhead-g16-target')
    assert idx == OVERLAYS.index('dspark-stochastic-opt') + 1

    receipt = json.loads((SOURCES / 'lmhead-g16-target.json').read_text())
    patch = SOURCES / 'lmhead-g16-target.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'lmhead-g16-target':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before'], rel
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'lmhead-g16-target':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_lmhead_g16_target_metal_bit_exactness(tmp_path):
    """Verify 0-bit exact Target CertG16 argmax (nq=1..16) and configure_mtp coexistence."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    idx = OVERLAYS.index('lmhead-g16-target')
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

from omlx.patches.deepseek_v41 import (
    config as CFG,
    head as HEAD,
    language as LANG,
)

# 1. Target CertG16 project_argmax: 0-bit exact across rows=(4096, 4100), width=(256, 512), nq=1..16
mx.random.seed(2601)
for rows in (4096, 4100):
    for width in (256, 512):
        w = (mx.random.normal((rows, width)) * 0.05).astype(mx.bfloat16)
        mx.eval(w)
        cert_g16 = HEAD.build_cert_g16_head(w)
        assert cert_g16 is not None and len(cert_g16) == 6
        for nq in (1, 2, 4, 5, 8, 9, 12, 16):
            for dtype in (mx.bfloat16, mx.float32):
                t_idx = mx.array([(37 + 193 * i) % rows for i in range(nq)], dtype=mx.int32)
                x = (
                    w[t_idx].astype(mx.float32) * 2.5 + mx.random.normal((nq, width)) * 0.3
                ).astype(dtype).reshape(1, nq, width)
                mx.eval(x)
                ref = mx.argmax(HEAD.project_logits(x, w), axis=-1).astype(mx.int32)
                got = HEAD.project_argmax(x, w, cert_g16=cert_g16)
                mx.eval(ref, got)
                assert got.shape == ref.shape and got.dtype == mx.int32
                assert bool(mx.array_equal(got, ref).item()), (
                    f"CertG16 mismatch rows={rows} width={width} nq={nq} dtype={dtype}"
                )

# 2. Divisibility guard: width=384 (not % 256) returns None cleanly
w_384 = (mx.random.normal((4096, 384)) * 0.05).astype(mx.bfloat16)
mx.eval(w_384)
assert HEAD.build_cert_g16_head(w_384) is None

# 3. Ties, all-zero overflow fallback, subnormal weights, large outliers, and NaN inputs
for rows in (4096, 4100):
    width = 256
    w_tie = mx.zeros((rows, width), dtype=mx.bfloat16)
    row_pat = mx.ones((1, width), dtype=mx.bfloat16)
    w_tie[17:18] = row_pat
    w_tie[19:20] = row_pat
    w_tie[3000:3001] = row_pat
    mx.eval(w_tie)
    cert_tie = HEAD.build_cert_g16_head(w_tie)
    x_tie = mx.ones((1, 10, width), dtype=mx.bfloat16)
    mx.eval(x_tie)
    ref_t = mx.argmax(HEAD.project_logits(x_tie, w_tie), axis=-1).astype(mx.int32)
    got_t = HEAD.project_argmax(x_tie, w_tie, cert_g16=cert_tie)
    mx.eval(ref_t, got_t)
    assert bool(mx.array_equal(got_t, ref_t).item())
    assert all(int(v) == 17 for v in got_t[0].tolist())

    # All-zero query -> triggers Stage 1 overflow -> full-vocab exact BF16 fallback -> index 0
    x_zero = mx.zeros((1, 9, width), dtype=mx.bfloat16)
    mx.eval(x_zero)
    ref_z = mx.argmax(HEAD.project_logits(x_zero, w_tie), axis=-1).astype(mx.int32)
    got_z = HEAD.project_argmax(x_zero, w_tie, cert_g16=cert_tie)
    mx.eval(ref_z, got_z)
    assert bool(mx.array_equal(got_z, ref_z).item())

    # Tiny subnormal-scale weights
    w_tiny = (mx.random.normal((rows, width)) * 1e-20).astype(mx.bfloat16)
    mx.eval(w_tiny)
    cert_tiny = HEAD.build_cert_g16_head(w_tiny)
    x_tiny = (mx.random.normal((1, 4, width)) * 1.0).astype(mx.bfloat16)
    mx.eval(x_tiny)
    ref_tn = mx.argmax(HEAD.project_logits(x_tiny, w_tiny), axis=-1).astype(mx.int32)
    got_tn = HEAD.project_argmax(x_tiny, w_tiny, cert_g16=cert_tiny)
    mx.eval(ref_tn, got_tn)
    assert bool(mx.array_equal(got_tn, ref_tn).item())

    # Large outlier weights (|w| ~ 50)
    w_out = (mx.random.normal((rows, width)) * 0.05).astype(mx.bfloat16)
    w_out[123:124, 0:16] = mx.full((1, 16), 50.0, dtype=mx.bfloat16)
    w_out[999:1000, 16:32] = mx.full((1, 16), -50.0, dtype=mx.bfloat16)
    mx.eval(w_out)
    cert_out = HEAD.build_cert_g16_head(w_out)
    x_out = (mx.random.normal((1, 8, width)) * 0.5).astype(mx.bfloat16)
    mx.eval(x_out)
    ref_o = mx.argmax(HEAD.project_logits(x_out, w_out), axis=-1).astype(mx.int32)
    got_o = HEAD.project_argmax(x_out, w_out, cert_g16=cert_out)
    mx.eval(ref_o, got_o)
    assert bool(mx.array_equal(got_o, ref_o).item())

    # Non-finite NaN input -> full fallback, returns valid in-range index 0
    x_nan = mx.full((1, 2, width), float("nan"), dtype=mx.bfloat16)
    mx.eval(x_nan)
    got_nan = HEAD.project_argmax(x_nan, w_tie, cert_g16=cert_tie)
    mx.eval(got_nan)
    assert got_nan.shape == (1, 2) and all(0 <= int(v) < rows for v in got_nan[0].tolist())

print("PASS 1: CertG16 project_argmax 0-bit parity (nq=1..16, BF16/FP32, ties, overflow, tiny, outliers, NaN)")

# 4. LanguageModel cache invalidation & configure_mtp(target_head_mode="g16", draft_head_mode="int8") coexistence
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

# Default target_head_mode remains "int8" for backwards compatibility
lm.configure_mtp(True, 5)
assert lm._omlx_target_head_mode == "int8"
ci8, cg16 = lm._target_argmax_certs()
assert ci8 is not None and cg16 is None

# Opt-in target_head_mode="g16" + draft_head_mode="int8" coexistence
lm.head.weight = (mx.random.normal((4096, 512)) * 0.05).astype(mx.bfloat16)
mx.eval(lm.head.weight)
lm.configure_mtp(True, 5, draft_head_mode="int8", target_head_mode="g16")
assert lm._omlx_target_head_mode == "g16"
assert lm._omlx_dspark_draft_head_mode == "int8"
g16_cached = getattr(lm.head, "_ds41_cert_g16_cache", None)
assert g16_cached is not None and g16_cached[0] is lm.head.weight and g16_cached[1] is not None
ci8_2, cg16_2 = lm._target_argmax_certs()
assert ci8_2 is None and cg16_2 is g16_cached[1]
dkind, dpay = lm._prepare_dspark_draft_head("int8")
assert dkind == "int8" and dpay is not None

# Weight replacement invalidates _ds41_cert_g16_cache
lm.head.weight = (mx.random.normal((4096, 512)) * 0.05).astype(mx.bfloat16)
mx.eval(lm.head.weight)
cg16_3 = lm._get_cert_g16_head()
assert cg16_3 is not None and cg16_3 is not cg16_2

# target_head_mode="bf16" disables both certificates
lm.configure_mtp(True, 5, target_head_mode="bf16")
assert lm._target_argmax_certs() == (None, None)

# Unsupported target_head_mode raises ValueError
try:
    lm.configure_mtp(True, 5, target_head_mode="invalid")
    raise AssertionError("expected ValueError")
except ValueError:
    pass

print("PASS 2: LanguageModel CertG16 cache invalidation & configure_mtp coexistence")
'''
    env = dict(os.environ, PYTHONPATH=f'{tmp_path}:{repo_root}')
    res = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f'STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'PASS 2:' in res.stdout
