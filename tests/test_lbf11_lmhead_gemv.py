"""Overlay #36 (lbf11-lmhead-gemv) & W2-1 5-gate kernel contract tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
import pytest

from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES
from tests._kernel_contract import (
    gate_batch_invariance,
    gate_fp32_accumulation,
    gate_nonfinite,
    gate_repeat_and_aliasing,
    gate_tile_edges,
    tile_edge_sizes,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_with_overlays(root: Path, count: int) -> None:
    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(root, filter="data")
    for label in OVERLAYS[:count]:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(SOURCES / f"{label}.patch")],
            cwd=root,
            check=True,
            capture_output=True,
        )


def _load_head_module(root: Path, alias: str):
    spec = importlib.util.spec_from_file_location(alias, root / "omlx/patches/deepseek_v41/head.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_overlay_36_receipt_and_chain(tmp_path):
    assert "lbf11-lmhead-gemv" in OVERLAYS
    idx = OVERLAYS.index("lbf11-lmhead-gemv")
    assert idx == OVERLAYS.index("parallel-readonly-load") + 1

    receipt = json.loads((SOURCES / "lbf11-lmhead-gemv.json").read_text())
    patch = SOURCES / "lbf11-lmhead-gemv.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "lbf11-lmhead-gemv":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "lbf11-lmhead-gemv":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_w2_1_lbf11_exhaustive_roundtrip_and_five_contract_gates(tmp_path):
    mx = pytest.importorskip("mlx.core")
    idx = OVERLAYS.index("lbf11-lmhead-gemv")
    _extract_with_overlays(tmp_path, idx + 1)
    head = _load_head_module(tmp_path, "_test_head_v36")

    # 1. Exhaustive 65,536 BF16 bit patterns + adversarial high-exponent tensor (e_base=248 cap)
    all_u16 = mx.arange(65536, dtype=mx.uint16).reshape(256, 256)
    bundle_all = head.build_lbf11_head(all_u16.view(mx.bfloat16), verify=True, min_rows=1)
    assert bundle_all is not None

    # Adversarial tensor dominated by exponent 255 (NaN/Inf) + exponent 0 -> tests e_base <= 248 cap!
    adv = np.full((16, 64), 0x7F80, dtype=np.uint16)  # +Inf (exp=255)
    adv[:, 0] = 0x0000  # +0 (exp=0, escaped!)
    adv[:, 1] = 0x8000  # -0 (exp=0, escaped!)
    adv[:, 2] = 0x7FC1  # qNaN (exp=255)
    bundle_adv = head.build_lbf11_head(mx.array(adv).view(mx.bfloat16), verify=True, min_rows=1)
    assert bundle_adv is not None
    assert int(bundle_adv[3][0].item()) <= 248

    # Zero-escape uniform tensor (total_esc == 0 edge case)
    uniform = mx.ones((8, 64), dtype=mx.bfloat16)
    bundle_zero_esc = head.build_lbf11_head(uniform, verify=True, min_rows=1)
    assert bundle_zero_esc is not None
    assert int(bundle_zero_esc[3][2].item()) == 0

    # Helper to build a Gaussian BF16 weight matrix + FP64 reference view
    rng = np.random.default_rng(20261227)

    def make_w(n: int, k: int):
        w_np = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
        w_bf = mx.array(w_np).astype(mx.bfloat16)
        w_f64 = np.array(w_bf.astype(mx.float32), dtype=np.float64)
        packed = head.build_lbf11_head(w_bf, verify=True, min_rows=1)
        assert packed is not None
        return w_bf, w_f64, packed

    # Gate 1: Non-finite IEEE class parity (NaN / +Inf / -Inf in activations)
    # Use strictly positive weights so +Inf/-Inf rows don't cancel into NaN unless mixed.
    w_pos_bf = mx.full((16, 128), 0.5, dtype=mx.bfloat16)
    w_pos_f64 = np.full((16, 128), 0.5, dtype=np.float64)
    p_pos = head.build_lbf11_head(w_pos_bf, verify=True, min_rows=1)
    gate_nonfinite(
        lambda x: np.array(head.lbf11_project_logits(mx.array(x), p_pos)),
        lambda x: x @ w_pos_f64.T,
        width=128,
    )

    # Gate 2: Repeatability (5 runs bit-for-bit) and zero input aliasing/mutation
    _, w_f64_g2, p_g2 = make_w(37, 264)
    x_g2 = rng.standard_normal((5, 264)).astype(np.float32)
    out_g2 = gate_repeat_and_aliasing(
        lambda x: np.array(head.lbf11_project_logits(mx.array(x), p_g2)),
        (x_g2,),
        repeats=5,
    )
    np.testing.assert_allclose(out_g2, x_g2.astype(np.float64) @ w_f64_g2.T, rtol=1e-4, atol=1e-4)

    # Gate 3: Tile-edge shapes on both K (around wave=256) and N (around 8-SG tile=8)
    for k_size in tile_edge_sizes(8, 256, 8, 520):
        _, wf64, pk = make_w(19, k_size)
        gate_tile_edges(
            lambda x, _pk=pk: np.array(head.lbf11_project_logits(mx.array(x), _pk)),
            lambda x, _w=wf64: x @ _w.T,
            sizes=[k_size],
            rows=3,
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
    for n_size in (1, 7, 8, 9, 15, 16, 17):
        _, wf64, pk = make_w(n_size, 264)
        x_n = rng.standard_normal((4, 264)).astype(np.float32)
        got_n = np.array(head.lbf11_project_logits(mx.array(x_n), pk))
        np.testing.assert_allclose(got_n, x_n.astype(np.float64) @ wf64.T, rtol=1e-4, atol=1e-4)

    # Gate 4: FP32 accumulation proof (2^20 exact integer cancellation where FP16/BF16 fail >=100x)
    def lbf11_dot(a: np.ndarray, b: np.ndarray) -> float:
        # b is exact integers representable in BF16 (multiples of 64, plus small residual in row 0 -> put residual in a!)
        # Here a is exact ones (BF16-exact), b is FP32 activation vector!
        w_bf = mx.array(a.reshape(1, -1)).astype(mx.bfloat16)
        pk = head.build_lbf11_head(w_bf, verify=True, min_rows=1)
        out = head.lbf11_project_logits(mx.array(b.reshape(1, -1), dtype=mx.float32), pk)
        mx.eval(out)
        return float(out[0, 0].item())

    gate_fp32_accumulation(lbf11_dot, length=512)

    # Gate 5: 0-bit batch invariance across R = 1..16 (crossing RB=1,2,4,6,8 and chunking at 9..16)
    _, _, p_g5 = make_w(73, 512)
    gate_batch_invariance(
        lambda x: np.array(head.lbf11_project_logits(mx.array(x), p_g5)),
        width=512,
        batch_sizes=(1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16),
    )


def test_w2_1_lbf11_compression_ratio_and_project_logits_dispatch(tmp_path):
    mx = pytest.importorskip("mlx.core")
    idx = OVERLAYS.index("lbf11-lmhead-gemv")
    _extract_with_overlays(tmp_path, idx + 1)
    head = _load_head_module(tmp_path, "_test_head_v36_ratio")

    # Realistic LM head slice [8192, 2560] BF16 (typical Gaussian weight distribution std=0.02)
    rng = np.random.default_rng(42)
    w_bf = mx.array((rng.standard_normal((8192, 2560)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(w_bf)
    lbf11 = head.build_lbf11_head(w_bf, verify=True, min_rows=4096)
    assert lbf11 is not None
    data, esc, row_esc4, _meta, rows, width, _ = lbf11
    raw_bytes = w_bf.nbytes
    packed_bytes = data.nbytes + esc.nbytes + row_esc4.nbytes
    ratio = packed_bytes / raw_bytes
    assert ratio < 0.72, f"Expected ~0.69-0.70 compression ratio, got {ratio:.3f}"

    for r in (1, 4, 6):
        x_bf = mx.array((rng.standard_normal((1, r, 2560)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        out_lbf = head.project_logits(x_bf, w_bf, lbf11=lbf11)
        out_bf16 = head.project_logits(x_bf, w_bf)
        mx.eval(out_lbf, out_bf16)
        np.testing.assert_allclose(np.array(out_lbf), np.array(out_bf16), rtol=1e-4, atol=1e-4)
