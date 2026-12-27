"""Overlay #38 (engram-stage3a-lut-cache) & W3-1 Stage 3a Engram verification tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES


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


def _load_storage_module(root: Path, alias: str):
    spec = importlib.util.spec_from_file_location(
        alias, root / "omlx/patches/deepseek_v41/storage.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_engram_shard(path: Path, weights: np.ndarray, scales: np.ndarray) -> None:
    w_raw = np.ascontiguousarray(weights, dtype=np.uint8).tobytes()
    s_raw = np.ascontiguousarray(scales, dtype=np.uint8).tobytes()
    header = {
        "layers.1.engram.embed.weight": {
            "dtype": "F8_E4M3",
            "shape": list(weights.shape),
            "data_offsets": [0, len(w_raw)],
        },
        "layers.1.engram.embed.scale": {
            "dtype": "F8_E8M0",
            "shape": list(scales.shape),
            "data_offsets": [len(w_raw), len(w_raw) + len(s_raw)],
        },
    }
    h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(h_bytes)))
        fh.write(h_bytes)
        fh.write(w_raw)
        fh.write(s_raw)


def test_overlay_38_receipt_and_chain(tmp_path):
    assert "engram-stage3a-lut-cache" in OVERLAYS
    idx = OVERLAYS.index("engram-stage3a-lut-cache")
    assert idx == OVERLAYS.index("skip-bound-gumbel") + 1

    receipt = json.loads((SOURCES / "engram-stage3a-lut-cache.json").read_text())
    patch = SOURCES / "engram-stage3a-lut-cache.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "engram-stage3a-lut-cache":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "engram-stage3a-lut-cache":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_w3_1_stage3a_engram_65k_lut_cache_coalesced_pread_and_parity(tmp_path):
    mx = pytest.importorskip("mlx.core")
    idx = OVERLAYS.index("engram-stage3a-lut-cache")
    v37_dir = tmp_path / "omlx_v37"
    v38_dir = tmp_path / "omlx_v38"
    _extract_with_overlays(v37_dir, idx)
    _extract_with_overlays(v38_dir, idx + 1)
    st37 = _load_storage_module(v37_dir, "_test_storage_v37")
    st38 = _load_storage_module(v38_dir, "_test_storage_v38")

    # 1. Exhaustive 65,280-entry (scale in 0..254, byte in 0..255) 0-bit LUT parity vs live MLX GPU!
    lut = st38._fp8_e8m0_bf16_lut()
    assert lut.shape == (256, 256) and lut.dtype == np.uint16
    all_b = mx.arange(256, dtype=mx.uint8)
    e4m3_gpu = mx.from_fp8(all_b, dtype=mx.float32)
    scales_gpu = mx.array(np.exp2(np.arange(255, dtype=np.float32) - np.float32(127.0)))
    ref_bf16 = (scales_gpu[:, None] * e4m3_gpu[None, :]).astype(mx.bfloat16)
    mx.eval(ref_bf16)
    ref_u16 = np.array(ref_bf16.view(mx.uint16))
    # Compare ALL 65,280 (scale in 0..254, byte in 0..255) entries 0-bit exact!
    assert np.array_equal(lut[:255, :], ref_u16)

    # 2. Build synthetic FP8+E8M0 Engram shard (512 rows x 256 dim, valid E4M3 codes without NaNs)
    rng = np.random.default_rng(20261227)
    valid_bytes = np.array([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=np.uint8)
    n_rows, dim = 512, 256
    w_arr = rng.choice(valid_bytes, size=(n_rows, dim))
    s_arr = rng.integers(100, 140, size=(n_rows, dim // 32), dtype=np.uint8)
    shard = tmp_path / "engram-layer1.safetensors"
    _write_engram_shard(shard, w_arr, s_arr)
    before_stat = (shard.stat().st_size, shard.stat().st_mtime_ns)

    emb37 = st37.DiskEngramEmbedding(shard, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale")
    # Small bounded hot cache (64 slots) to force heavy same-batch hash collisions!
    emb38 = st38.DiskEngramEmbedding(
        shard,
        "layers.1.engram.embed.weight",
        "layers.1.engram.embed.scale",
        hot_cache_slots=64,
    )
    prefetch = st38.EngramPrefetch()
    try:
        # Strictly Stage 3a: SSD-backed (_resident is None) and strictly bounded hot cache!
        assert emb38._resident is None
        assert emb38._hot_slots == 64
        assert emb38.hot_cache_bytes() == 64 * (256 + 8 + 8)

        # Cold decode small batches (rows=1, 4, 16, 48 with clustered & scattered rows -> coalescing)
        for query in (
            np.array([[7]], dtype=np.int64),
            np.array([[0, 1, 2, 3, 500, 501]], dtype=np.int64),
            rng.integers(0, n_rows, size=(1, 6, 8), dtype=np.int64),
            # Adversarial 256-row query against 64-slot cache (4x hash collisions + hits mixed with misses!)
            np.concatenate([np.arange(0, 128), np.arange(0, 64), np.arange(128, 256)]).reshape(1, -1),
        ):
            ref = emb37(mx.array(query))
            got = emb38(mx.array(query))
            mx.eval(ref, got)
            assert np.array_equal(
                np.array(got.view(mx.uint16)), np.array(ref.view(mx.uint16))
            ), f"0-bit mismatch on shape {query.shape}"

        # Repeat small hot query -> 100% cache hit, zero extra pread syscalls!
        hot_q = np.array([[10, 11, 12, 13]], dtype=np.int64)
        _ = emb38(mx.array(hot_q))
        preads_before = emb38._hot_pread_calls
        hits_before = emb38._hot_hits
        got_hot = emb38(mx.array(hot_q))
        ref_hot = emb37(mx.array(hot_q))
        mx.eval(got_hot, ref_hot)
        assert emb38._hot_pread_calls == preads_before
        assert emb38._hot_hits == hits_before + 4
        assert np.array_equal(np.array(got_hot.view(mx.uint16)), np.array(ref_hot.view(mx.uint16)))

        # Two-tier EngramPrefetch: submit + preissue_warm + drain + _pending is None invariant
        q_pref = np.arange(300, 332, dtype=np.int64).reshape(1, 32)
        q_warm = np.arange(332, 396, dtype=np.int64).reshape(1, 64)
        prefetch.submit(emb38, q_pref)
        prefetch.preissue_warm(emb38, q_warm)
        got_pref = emb38(mx.array(q_pref))
        ref_pref = emb37(mx.array(q_pref))
        mx.eval(got_pref, ref_pref)
        assert np.array_equal(np.array(got_pref.view(mx.uint16)), np.array(ref_pref.view(mx.uint16)))
        prefetch.drain()
        assert prefetch._pending is None
        assert prefetch._bg_pending is None

        # Out-of-bounds index fails closed with IndexError
        with pytest.raises(IndexError, match="Engram row outside table"):
            emb38(mx.array([[n_rows]], dtype=mx.int64))
        with pytest.raises(IndexError, match="Engram row outside table"):
            emb38(mx.array([[-1]], dtype=mx.int64))

        # Large prefill query (> ENGRAM_LUT_MAX_ROWS) bypasses pread future storm via mmap, 0-bit exact
        preads_pre_large = emb38._hot_pread_calls
        big_q = rng.integers(0, n_rows, size=(1, 256), dtype=np.int64)
        got_big = emb38(mx.array(big_q))
        ref_big = emb37(mx.array(big_q))
        mx.eval(got_big, ref_big)
        assert emb38._hot_pread_calls == preads_pre_large
        assert np.array_equal(np.array(got_big.view(mx.uint16)), np.array(ref_big.view(mx.uint16)))

        # Zero SSD writes
        assert (shard.stat().st_size, shard.stat().st_mtime_ns) == before_stat
    finally:
        prefetch.close()
        emb37.close()
        emb38.close()

    # 3. NaN E8M0 scale (255) fails closed with ValueError
    s_bad = s_arr.copy()
    s_bad[5, 0] = 255
    bad_shard = tmp_path / "engram-nan-scale.safetensors"
    _write_engram_shard(bad_shard, w_arr, s_bad)
    emb_bad = st38.DiskEngramEmbedding(bad_shard, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale")
    try:
        with pytest.raises(ValueError, match="NaN E8M0 scale"):
            emb_bad(mx.array([[5]], dtype=mx.int64))
    finally:
        emb_bad.close()
