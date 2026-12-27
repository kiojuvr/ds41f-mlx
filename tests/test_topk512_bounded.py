"""Overlay #39 (topk512-bounded) & W3-2 0-bit exact Top-512 verification tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import types

import numpy as np
import pytest

from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES
from tests._kernel_contract import gate_batch_invariance, gate_repeat_and_aliasing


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


def _load_kernels_module(root: Path, pkg_alias: str):
    pkg_dir = root / "omlx/patches/deepseek_v41"
    pkg = types.ModuleType(pkg_alias)
    pkg.__path__ = [str(pkg_dir)]
    sys.modules[pkg_alias] = pkg
    pa = types.ModuleType(f"{pkg_alias}.packed_attention")
    pa.rounded_packed_attention = lambda *a, **kw: None
    sys.modules[f"{pkg_alias}.packed_attention"] = pa
    full = f"{pkg_alias}.kernels"
    spec = importlib.util.spec_from_file_location(full, pkg_dir / "kernels.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


def test_overlay_39_receipt_and_chain(tmp_path):
    assert "topk512-bounded" in OVERLAYS
    idx = OVERLAYS.index("topk512-bounded")
    assert idx == OVERLAYS.index("engram-stage3a-lut-cache") + 1

    receipt = json.loads((SOURCES / "topk512-bounded.json").read_text())
    patch = SOURCES / "topk512-bounded.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "topk512-bounded":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "topk512-bounded":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_w3_2_topk512_bounded_zero_bit_parity_vs_v38_and_contract_gates(tmp_path):
    mx = pytest.importorskip("mlx.core")
    idx = OVERLAYS.index("topk512-bounded")
    v38_dir = tmp_path / "omlx_v38"
    v39_dir = tmp_path / "omlx_v39"
    _extract_with_overlays(v38_dir, idx)
    _extract_with_overlays(v39_dir, idx + 1)
    k38 = _load_kernels_module(v38_dir, "_test_kernels_v38")
    k39 = _load_kernels_module(v39_dir, "_test_kernels_v39")

    rng = np.random.default_rng(20261227)

    # 1. Tile-edge & long-context lengths (including exact 65536 crossover, chunk=32 edges, 131K, 200K)
    for n in (1, 511, 512, 513, 16384, 65504, 65536, 65537, 65567, 65568, 65569, 131072, 200000):
        rows = 3 if n <= 65537 else 2
        scores_np = rng.standard_normal((1, rows, n)).astype(np.float32)
        # Inject causal -INFINITY tail on row 1
        if n > 100:
            scores_np[0, 1, n // 2 :] = -np.inf
        s_mx = mx.array(scores_np)
        ref = k38.index_select(s_mx, 512)
        got = k39.index_select(s_mx, 512)
        mx.eval(ref, got)
        assert np.array_equal(np.array(got), np.array(ref)), f"0-bit mismatch at n={n}"

    # 2. Adversarial distributions at n = 70000 (> 65536 -> exercises 2-pass bounded path + CAP fallback):
    n_adv = 70000
    adv = np.zeros((8, n_adv), dtype=np.float32)
    # Row 0: normal Gaussian
    adv[0] = rng.standard_normal(n_adv).astype(np.float32)
    # Row 1: ALL zeros with mixed -0.0 and +0.0 (forces run > CAP=2048 fallback + exact lowest-id ties!)
    adv[1, 1::2] = np.float32(-0.0)
    # Row 2: 400 strict winners + 3000 exact ties at threshold 1.5 (forces CAP fallback + partial ties!)
    adv[2] = np.float32(-10.0)
    adv[2, 100:500] = np.float32(5.0)
    adv[2, 1000:4000] = np.float32(1.5)
    # Row 3: 400 strict winners + 800 exact ties at threshold 1.5 (stays inside CAP<=2048 fast path!)
    adv[3] = np.float32(-10.0)
    adv[3, 100:500] = np.float32(5.0)
    adv[3, 1000:1800] = np.float32(1.5)
    # Row 4: fewer than 512 finite keys (only 173 finite, rest -INFINITY -> 339 leading -1s!)
    adv[4] = np.float32(-np.inf)
    adv[4, rng.choice(n_adv, size=173, replace=False)] = rng.standard_normal(173).astype(np.float32)
    # Row 5: ALL -INFINITY (512 leading -1s!)
    adv[5] = np.float32(-np.inf)
    # Row 6: +INFINITY, -INFINITY, +NaN, -NaN, and 0xFFFFFFFF negative NaN!
    adv[6] = rng.standard_normal(n_adv).astype(np.float32)
    adv[6, [5, 777, 25000]] = np.inf
    adv[6, [11, 888]] = np.nan
    adv[6, [13, 999]] = np.uint32(0xFFFFFFFF).view(np.float32)
    # Row 7: ALL 0xFFFFFFFF negative NaNs (tests v41_score_key == 0u boundary!)
    adv[7] = np.uint32(0xFFFFFFFF).view(np.float32)

    adv_mx = mx.array(adv[None, :, :])
    ref_adv = k38.index_select(adv_mx, 512)
    got_adv = k39.index_select(adv_mx, 512)
    mx.eval(ref_adv, got_adv)
    for r in range(8):
        assert np.array_equal(np.array(got_adv)[0, r], np.array(ref_adv)[0, r]), f"Adversarial row {r} mismatch"

    # 3. Explicit candidates array (CAND=True) at n=70000 (> 65536 bounded path!)
    c_scores = rng.standard_normal((1, 2, 70000)).astype(np.float32)
    c_ids = np.broadcast_to((np.arange(70000, dtype=np.int32) * 3 + 7)[None, None, :], (1, 2, 70000)).copy()
    ref_c = k38.index_select(mx.array(c_scores), 512, candidates=mx.array(c_ids))
    got_c = k39.index_select(mx.array(c_scores), 512, candidates=mx.array(c_ids))
    mx.eval(ref_c, got_c)
    assert np.array_equal(np.array(got_c), np.array(ref_c))

    # 4. Gate 2: Repeatability (5 runs bit-for-bit) & zero input mutation at n=70000
    g2 = rng.standard_normal((1, 3, 70000)).astype(np.float32)
    gate_repeat_and_aliasing(
        lambda x: np.array(k39.index_select(mx.array(x), 512)),
        (g2,),
        repeats=5,
    )

    # 5. Gate 5: 0-bit batch invariance across R = 1..16 at n = 70000
    gate_batch_invariance(
        lambda x: np.array(k39.index_select(mx.array(x[None, :, :]), 512))[0],
        width=70000,
        batch_sizes=(1, 2, 3, 5, 8, 12, 16),
    )
