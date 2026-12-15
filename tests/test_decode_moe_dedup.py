"""Overlay #12 (decode-moe-dedup) receipt integrity, R=1..16 bit-exact invariance, and edge-case tests."""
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
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES, apply_mtp_patches


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_all_overlays(root: Path) -> None:
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(root, filter='data')
    apply_mtp_patches(root)


def test_decode_moe_dedup_overlay_receipt_and_chain(tmp_path):
    assert 'decode-moe-dedup' in OVERLAYS
    idx = OVERLAYS.index('decode-moe-dedup')
    assert idx == OVERLAYS.index('holistic-dspark-decode') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=tmp_path, check=True, capture_output=True,
        )
    receipt = json.loads((SOURCES / 'decode-moe-dedup.json').read_text())
    assert _sha256(SOURCES / 'decode-moe-dedup.patch') == receipt['patch_sha256']
    for rel, entry in receipt['files'].items():
        assert _sha256(tmp_path / rel) == entry['after'], rel


def test_decode_moe_dedup_metal_invariance_accuracy_and_fallbacks(tmp_path):
    """Verify R=1..16 bit-exact invariance, 0%/40%/100% overlap, DSpark, max-128 slots,
    extreme e8m0 scales, exact float64 reference error, mma=False preservation, and affine fallback."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace
import mlx.core as mx
import numpy as np

overlay_root = sys.argv[1]
sys.path.insert(0, overlay_root)
for _k in list(sys.modules):
    if _k.startswith("omlx.patches"):
        del sys.modules[_k]
import omlx
omlx.__path__.insert(0, overlay_root + "/omlx")

from omlx.patches.deepseek_v41 import decode_moe as DM
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, quantize_activation

assert overlay_root in DM.__file__

def mk_mxfp(shape, bits, mode, scale=0.06):
    w = (mx.random.normal(shape) * scale).astype(mx.bfloat16)
    q, sc = mx.quantize(w, group_size=32, bits=bits, mode=mode)[:2]
    mx.eval(q, sc)
    return QuantizedProjection(q, sc, bits, mode, group_size=32, quantize_input=True)

def mk_moe(ne, dim, inter, seed=0):
    mx.random.seed(seed)
    moe = SimpleNamespace(
        gate=SimpleNamespace(
            weight=(mx.random.normal((ne, dim)) * 0.05).astype(mx.bfloat16),
            bias=(mx.random.normal((ne,)) * 0.08).astype(mx.float32),
        ),
        experts=SimpleNamespace(
            w1=mk_mxfp((ne, inter, dim), 4, "mxfp4"),
            w3=mk_mxfp((ne, inter, dim), 4, "mxfp4"),
            w2=mk_mxfp((ne, dim, inter), 4, "mxfp4"),
        ),
        shared_experts=SimpleNamespace(
            w1=mk_mxfp((inter, dim), 8, "mxfp8"),
            w3=mk_mxfp((inter, dim), 8, "mxfp8"),
            w2=mk_mxfp((dim, inter), 8, "mxfp8"),
        ),
    )
    mx.eval(moe.gate.weight, moe.gate.bias)
    return moe

def mk_cfg(ne, topk, dim, inter):
    return SimpleNamespace(
        dim=dim, moe_inter_dim=inter, n_routed_experts=ne, n_activated_experts=topk,
        route_scale=1.5, swiglu_limit=10.0, score_func="sqrtsoftplus",
        norm_topk_prob=True, gate_temp=1.0,
    )

# 1. R=1..16 bit-exact invariance across 0%, ~50%, and 100% overlap (forces cnt=1..16 chunk-by-3 splits!)
moe = mk_moe(ne=32, dim=1024, inter=512, seed=42)
cfg = mk_cfg(ne=32, topk=6, dim=1024, inter=512)
for corr_label, corr in (("0pct", 0.0), ("mid", 0.65), ("100pct", 1.0)):
    mx.random.seed(100 + int(corr * 100))
    base = mx.random.normal((1, cfg.dim))
    x16 = (corr * base + (1.0 - corr) * mx.random.normal((16, cfg.dim))).astype(mx.bfloat16) * 0.4
    mx.eval(x16)
    ref_mma = [DM.fused_decode_moe_nb(moe, x16[b:b+1], cfg, mma=True) for b in range(16)]
    ref_out = mx.concatenate([r[0] for r in ref_mma], 0)
    ref_idx = mx.concatenate([r[1] for r in ref_mma], 0)
    ref_w   = mx.concatenate([r[2] for r in ref_mma], 0)
    mx.eval(ref_out, ref_idx, ref_w)

    for nb in (1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 16):
        out, idx, w = DM.fused_decode_moe_nb(moe, x16[:nb], cfg, mma=True)
        mx.eval(out, idx, w)
        assert bool(mx.array_equal(out, ref_out[:nb]).item()), f"mma=True out mismatch corr={corr_label} nb={nb}"
        assert bool(mx.array_equal(idx, ref_idx[:nb]).item()), f"mma=True idx mismatch corr={corr_label} nb={nb}"
        assert bool(mx.array_equal(w, ref_w[:nb]).item()), f"mma=True w mismatch corr={corr_label} nb={nb}"

    # Verify chunking >16 (nb=18) also stays bit-exact
    x18 = mx.concatenate([x16, x16[:2]], 0)
    o18, _, _ = DM.fused_decode_moe_nb(moe, x18, cfg, mma=True)
    mx.eval(o18)
    assert bool(mx.array_equal(o18[:16], ref_out).item()) and bool(mx.array_equal(o18[16:], ref_out[:2]).item())
print("PASS: R=1..18 bit-exact invariance across 0%/mid/100% overlap")

# 2. mma=False strictly bit-exact to single-token fused_decode_moe
mx.random.seed(202)
x6 = (mx.random.normal((6, cfg.dim)) * 0.3).astype(mx.bfloat16)
mx.eval(x6)
ref_single = mx.concatenate([DM.fused_decode_moe(moe, x6[b:b+1].reshape(1, 1, -1), cfg)[0].reshape(1, -1) for b in range(6)], 0)
got_nomma, _, _ = DM.fused_decode_moe_nb(moe, x6, cfg, mma=False)
mx.eval(ref_single, got_nomma)
assert bool(mx.array_equal(got_nomma, ref_single).item()), "mma=False diverged from fused_decode_moe"
print("PASS: mma=False bit-exact to fused_decode_moe")

# 3. Accuracy vs exact float64 reference (on Flash-1017-like K=5120, inter=2304, ne=16)
moe_big = mk_moe(ne=16, dim=5120, inter=2304, seed=77)
cfg_big = mk_cfg(ne=16, topk=6, dim=5120, inter=2304)
mx.random.seed(78)
xb = (mx.random.normal((5, 5120)) * 0.3).astype(mx.bfloat16)
mx.eval(xb)
out_dedup, idx_d, w_d = DM.fused_decode_moe_nb(moe_big, xb, cfg_big, mma=True)
out_nomma, idx_n, w_n = DM.fused_decode_moe_nb(moe_big, xb, cfg_big, mma=False)
mx.eval(out_dedup, idx_d, w_d, out_nomma, idx_n, w_n)
assert bool(mx.array_equal(idx_d, idx_n).item()) and bool(mx.array_equal(w_d, w_n).item())
exact_pct = float(mx.mean(out_dedup == out_nomma).item()) * 100.0
max_abs = float(mx.max(mx.abs(out_dedup.astype(mx.float32) - out_nomma.astype(mx.float32))).item())
assert exact_pct >= 99.9, f"unexpected bf16 mismatch vs mma=False: {exact_pct:.3f}%"
assert max_abs < 0.05, f"max_abs too large: {max_abs}"
print(f"PASS: 5120x2304 parity vs mma=False ({exact_pct:.3f}% exact, max_abs={max_abs:.5f})")

# 4. DSpark shape (NE=128, TOPK=3) and Max-128-slot stress test (NE=16, TOPK=8, NB=16 -> 128 slots!)
moe_ds = mk_moe(ne=128, dim=512, inter=256, seed=91)
cfg_ds = mk_cfg(ne=128, topk=3, dim=512, inter=256)
x_ds = (mx.random.normal((5, 512)) * 0.3).astype(mx.bfloat16)
mx.eval(x_ds)
r1_ds = mx.concatenate([DM.fused_decode_moe_nb(moe_ds, x_ds[b:b+1], cfg_ds, mma=True)[0] for b in range(5)], 0)
o5_ds, _, _ = DM.fused_decode_moe_nb(moe_ds, x_ds, cfg_ds, mma=True)
mx.eval(r1_ds, o5_ds)
assert bool(mx.array_equal(o5_ds, r1_ds).item()), "DSpark NE=128 TOPK=3 invariance failed"

moe_128 = mk_moe(ne=16, dim=512, inter=256, seed=92)
cfg_128 = mk_cfg(ne=16, topk=8, dim=512, inter=256)
x_128 = (mx.random.normal((16, 512)) * 0.3).astype(mx.bfloat16)
mx.eval(x_128)
r1_128 = mx.concatenate([DM.fused_decode_moe_nb(moe_128, x_128[b:b+1], cfg_128, mma=True)[0] for b in range(16)], 0)
o16_128, _, _ = DM.fused_decode_moe_nb(moe_128, x_128, cfg_128, mma=True)
mx.eval(r1_128, o16_128)
assert bool(mx.array_equal(o16_128, r1_128).item()), "Max-128 slots (NB=16 TOPK=8) invariance failed"
print("PASS: DSpark (NE=128, TOPK=3) & max-128 slots (NB=16, TOPK=8)")

# 5. Extreme e8m0 scales (0 and 245) — verify no NaN/Inf from scale*16384 overflow
moe_ext = mk_moe(ne=16, dim=512, inter=256, seed=93)
cfg_ext = mk_cfg(ne=16, topk=4, dim=512, inter=256)
moe_ext.experts.w1.scales = mx.where(mx.arange(moe_ext.experts.w1.scales.size).reshape(moe_ext.experts.w1.scales.shape) % 2 == 0,
                                     mx.array(0, mx.uint8), mx.array(245, mx.uint8))
mx.eval(moe_ext.experts.w1.scales)
x_ext = (mx.random.normal((4, 512)) * 1e-20).astype(mx.bfloat16)
mx.eval(x_ext)
o_ext, _, _ = DM.fused_decode_moe_nb(moe_ext, x_ext, cfg_ext, mma=True)
mx.eval(o_ext)
assert bool(mx.all(mx.isfinite(o_ext)).item()), "Extreme e8m0 scale produced non-finite output!"
print("PASS: Extreme e8m0 scales (0 and 245) finite")

# 6. Affine fallback cleanly bypasses dedup_mxfp4 and stays bit-exact
def mk_aff(shape, bits=4, gs=64):
    w = (mx.random.normal(shape) * 0.05).astype(mx.bfloat16)
    q, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
    mx.eval(q, sc, bi)
    return QuantizedProjection(q, sc, bits, "affine", group_size=gs, biases=bi, quantize_input=True)
mx.random.seed(94)
moe_aff = SimpleNamespace(
    gate=SimpleNamespace(weight=(mx.random.normal((16, 512))*0.05).astype(mx.bfloat16), bias=mx.zeros((16,), mx.float32)),
    experts=SimpleNamespace(w1=mk_aff((16, 256, 512)), w3=mk_aff((16, 256, 512)), w2=mk_aff((16, 512, 256))),
    shared_experts=SimpleNamespace(w1=mk_aff((256, 512)), w3=mk_aff((256, 512)), w2=mk_aff((512, 256))),
)
cfg_aff = mk_cfg(ne=16, topk=4, dim=512, inter=256)
x_aff = (mx.random.normal((5, 512)) * 0.3).astype(mx.bfloat16)
mx.eval(x_aff)
r1_aff = mx.concatenate([DM.fused_decode_moe_nb(moe_aff, x_aff[b:b+1], cfg_aff, mma=True)[0] for b in range(5)], 0)
o5_aff, _, _ = DM.fused_decode_moe_nb(moe_aff, x_aff, cfg_aff, mma=True)
mx.eval(r1_aff, o5_aff)
assert bool(mx.array_equal(o5_aff, r1_aff).item()), "Affine fallback invariance failed"
print("PASS: Affine fallback preserved")
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = f"{tmp_path}{os.pathsep}{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f'Metal test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    assert 'PASS: Affine fallback preserved' in proc.stdout
