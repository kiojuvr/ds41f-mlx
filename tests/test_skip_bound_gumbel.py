"""Overlay #37 (skip-bound-gumbel) & W2-2 0-bit exact Shared-Gumbel verification tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES
from tests._kernel_contract import (
    gate_batch_invariance,
    gate_repeat_and_aliasing,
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


def _load_stoch_module(root: Path, alias: str):
    spec = importlib.util.spec_from_file_location(
        alias, root / "omlx/patches/mlx_lm_mtp/stochastic_spec.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def test_overlay_37_receipt_and_chain(tmp_path):
    assert "skip-bound-gumbel" in OVERLAYS
    idx = OVERLAYS.index("skip-bound-gumbel")
    assert idx == OVERLAYS.index("lbf11-lmhead-gemv") + 1

    receipt = json.loads((SOURCES / "skip-bound-gumbel.json").read_text())
    patch = SOURCES / "skip-bound-gumbel.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "skip-bound-gumbel":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "skip-bound-gumbel":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_w2_2_skip_bound_gumbel_zero_bit_parity_vs_v36_and_contract_gates(tmp_path):
    mx = pytest.importorskip("mlx.core")
    idx = OVERLAYS.index("skip-bound-gumbel")
    v36_dir = tmp_path / "omlx_v36"
    v37_dir = tmp_path / "omlx_v37"
    _extract_with_overlays(v36_dir, idx)
    _extract_with_overlays(v37_dir, idx + 1)
    st36 = _load_stoch_module(v36_dir, "_test_stoch_v36")
    st37 = _load_stoch_module(v37_dir, "_test_stoch_v37")

    rng = np.random.default_rng(20261227)

    # 1. Exact 0-bit parity across realistic DeepSeek vocab (V=129280) under diverse regimes:
    #    peaked T=1.0, sharp T=0.2, flat uniform, sparse top_p/top_k (-inf), extreme +/-2e5,
    #    exact ties, +Inf, NaN, and all -Inf.
    V = 129280
    base_logits = (rng.standard_normal((8, V)) * 2.5).astype(np.float32)
    base_logits[0, 42] = 18.0                     # strongly peaked
    base_logits[1] *= 5.0                         # sharp T=0.2
    base_logits[2] = np.float32(0.0)              # completely flat tie across all 129,280 tokens
    base_logits[3] = np.float32(-np.inf)
    base_logits[3, [17, 4040, 80000, 129279]] = np.array([1.2, 1.5, 1.5, 0.9], dtype=np.float32)  # sparse top_p
    base_logits[4] = np.float32(2.0e5)            # exceeds 1e5 fast-bound guard -> exact fallback
    base_logits[4, 777] = np.float32(2.0e5 + 3.0)
    base_logits[5, [10, 50000]] = np.inf          # +Inf tie -> lowest token id (10) must win
    base_logits[6, [0, 100, 99999]] = np.nan      # NaNs ignored cleanly
    base_logits[7] = np.float32(-np.inf)          # all -Inf -> canonical 0

    arr_mx = mx.array(base_logits)
    for seed in (0, 1, 42, 0xDEADBEEF12345678, (1 << 63) + 999):
        for pos in (0, 17, 0xFFFFFFFD):  # includes 32-bit pos_lo wraparound into pos_hi!
            ref = st36.shared_gumbel_argmax(arr_mx, seed=seed, pos_base=pos)
            got = st37.shared_gumbel_argmax(arr_mx, seed=seed, pos_base=pos)
            mx.eval(ref, got)
            assert np.array_equal(np.array(got), np.array(ref)), f"Mismatch for seed={seed}, pos={pos}"

    # 2. Boundary / stress test specifically targeting the d = 0.5, 4.0, 8.0, 16.0, 38.0 skip thresholds
    stress = np.full((6, 16384), -50.0, dtype=np.float32)
    for r, gap in enumerate((0.49, 0.51, 3.99, 7.99, 15.99, 36.7)):
        stress[r, 0] = 0.0
        stress[r, 1:] = np.float32(-gap)
    stress_mx = mx.array(stress)
    for seed in range(10):
        ref = st36.shared_gumbel_argmax(stress_mx, seed=1000 + seed, pos_base=100)
        got = st37.shared_gumbel_argmax(stress_mx, seed=1000 + seed, pos_base=100)
        mx.eval(ref, got)
        assert np.array_equal(np.array(got), np.array(ref)), f"Threshold stress mismatch seed={seed}"

    # 3. Gate 2: Repeatability (5 runs) & zero input mutation
    g2_in = rng.standard_normal((4, 4096)).astype(np.float32)
    gate_repeat_and_aliasing(
        lambda x: np.array(st37.shared_gumbel_argmax(mx.array(x), seed=77, pos_base=5)),
        (g2_in,),
        repeats=5,
    )

    # 4. Gate 3: Tile-edge vocab sizes (non-multiples of 4, split=32, TG=256)
    for v_edge in sorted(set(tile_edge_sizes(1, 256, 1, 1025) + [3, 4, 5, 127, 128, 129, 4093, 4096, 4099])):
        x_edge = rng.standard_normal((3, v_edge)).astype(np.float32)
        ref = st36.shared_gumbel_argmax(mx.array(x_edge), seed=31415, pos_base=7)
        got = st37.shared_gumbel_argmax(mx.array(x_edge), seed=31415, pos_base=7)
        mx.eval(ref, got)
        assert np.array_equal(np.array(got), np.array(ref)), f"Tile edge mismatch at V={v_edge}"

    # 5. Gate 5: 0-bit batch invariance across R = 1..16 (at fixed per-row pos = 0)
    # Note: shared_gumbel_argmax uses pos_base + row, so pass each row i with pos_base=i for R=1 comparison.
    pool = rng.standard_normal((16, 4096)).astype(np.float32)
    ref_single = [
        int(st37.shared_gumbel_argmax(mx.array(pool[i : i + 1]), seed=99, pos_base=10 + i)[0].item())
        for i in range(16)
    ]
    for r in (1, 2, 3, 5, 8, 12, 16):
        got_b = np.array(st37.shared_gumbel_argmax(mx.array(pool[:r]), seed=99, pos_base=10))
        assert list(got_b) == ref_single[:r], f"Batch invariance violation at R={r}"
