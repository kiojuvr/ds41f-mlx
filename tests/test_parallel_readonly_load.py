"""Overlay #35 (parallel-readonly-load) & W1-2 startup CertG16 tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import types

import numpy as np
import pytest

from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES
from ds41f_mlx.runtime.mtp_lifecycle import (
    DSPARK_DRAFT_HEAD_MODE,
    DSPARK_TARGET_HEAD_MODE,
    configure_mtp_production_defaults,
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


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a minimal valid safetensors shard from {name: (dtype_tag, np.ndarray)}."""
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype_tag, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)


def _load_omlx_module(root: Path, pkg_alias: str):
    """Load `storage` and `convert` from an extracted omlx tree under a unique package alias."""
    pkg_dir = root / "omlx/patches/deepseek_v41"
    pkg = types.ModuleType(pkg_alias)
    pkg.__path__ = [str(pkg_dir)]
    sys.modules[pkg_alias] = pkg

    # Minimal sharding stub so convert.py imports cleanly without full omlx package install.
    sharding_mod = types.ModuleType(f"{pkg_alias}.sharding")
    sharding_mod.ShardWriter = object
    sys.modules[f"{pkg_alias}.sharding"] = sharding_mod

    loaded = {}
    for mod_name in ("storage", "convert"):
        full = f"{pkg_alias}.{mod_name}"
        spec = importlib.util.spec_from_file_location(full, pkg_dir / f"{mod_name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        loaded[mod_name] = mod
    return loaded["storage"], loaded["convert"]


def test_overlay_35_receipt_and_chain(tmp_path):
    assert "parallel-readonly-load" in OVERLAYS
    idx = OVERLAYS.index("parallel-readonly-load")
    assert idx == OVERLAYS.index("decode-attn-index-bf16-opt") + 1

    receipt = json.loads((SOURCES / "parallel-readonly-load.json").read_text())
    patch = SOURCES / "parallel-readonly-load.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "parallel-readonly-load":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "parallel-readonly-load":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_w1_2_configure_mtp_production_defaults_sets_cert_g16_and_handles_stub():
    calls = []

    class FullLM:
        _config = types.SimpleNamespace(dspark_block_size=5)

        def configure_mtp(self, enabled, depth=5, **kwargs):
            calls.append((enabled, depth, kwargs))

    lm = FullLM()
    configure_mtp_production_defaults(lm)
    assert len(calls) == 1
    enabled, depth, kwargs = calls[0]
    assert enabled is True and depth == 5
    assert kwargs["target_head_mode"] == DSPARK_TARGET_HEAD_MODE == "g16"
    assert kwargs["draft_head_mode"] == DSPARK_DRAFT_HEAD_MODE == "int8"
    assert kwargs["shared_gumbel"] is True
    assert kwargs["markov_tree"] is True

    # Older/stub signature accepting only (enabled, depth) falls back cleanly.
    stub_calls = []

    class LegacyLM:
        def configure_mtp(self, enabled, depth):
            stub_calls.append((enabled, depth))

    configure_mtp_production_defaults(LegacyLM())
    assert stub_calls == [(True, 5)]


def _build_synthetic_checkpoint(ckpt_dir: Path, *, nan_scale_expert: int | None = None, mixed_format: bool = False):
    rng = np.random.default_rng(20261227)
    n_experts = 12
    config = {
        "model_type": "deepseek_v41",
        "text_config": {
            "n_routed_experts": n_experts,
            "dspark_n_routed_experts": 4,
        },
    }
    shards: dict[str, dict[str, tuple[str, np.ndarray]]] = {
        "shard-00001.safetensors": {},
        "shard-00002.safetensors": {},
        "shard-00003.safetensors": {},
    }
    shard_names = list(shards.keys())
    weight_map: dict[str, str] = {}

    def put(shard_idx: int, name: str, dtype_tag: str, arr: np.ndarray) -> None:
        fname = shard_names[shard_idx % len(shard_names)]
        shards[fname][name] = (dtype_tag, arr)
        weight_map[name] = fname

    # 1. Layer 0 MXFP4 MoE experts (U8 + F8_E8M0, rows=32, cols_bytes=64 -> width=128 -> scale=(32, 4))
    for e in range(n_experts):
        w = rng.integers(0, 256, size=(32, 64), dtype=np.uint8)
        s = rng.integers(100, 140, size=(32, 4), dtype=np.uint8)
        if nan_scale_expert is not None and e == nan_scale_expert:
            s[0, 0] = 255
        if mixed_format and e == 5:
            # Make expert 5 MXFP8 instead of MXFP4!
            put(e, f"layers.0.ffn.experts.{e}.w1.weight", "F8_E4M3", w)
            put(e, f"layers.0.ffn.experts.{e}.w1.scale", "F8_E8M0", rng.integers(100, 140, size=(1, 2), dtype=np.uint8))
        else:
            put(e, f"layers.0.ffn.experts.{e}.w1.weight", "U8", w)
            put(e, f"layers.0.ffn.experts.{e}.w1.scale", "F8_E8M0", s)

    # 2. Layer 1 MXFP8 MoE experts with non-multiple-of-32 rows (rows=50, cols_bytes=64 -> scale=(2, 2))
    for e in range(n_experts):
        w = rng.integers(0, 256, size=(50, 64), dtype=np.uint8)
        s = rng.integers(100, 140, size=(2, 2), dtype=np.uint8)
        put(e + 1, f"layers.1.ffn.experts.{e}.w2.weight", "F8_E4M3", w)
        put(e + 1, f"layers.1.ffn.experts.{e}.w2.scale", "F8_E8M0", s)

    # 3. MTP MXFP4 MoE experts (I8 + F8_E8M0, count=4)
    for e in range(4):
        w = rng.integers(-128, 127, size=(16, 32), dtype=np.int8)
        s = rng.integers(110, 135, size=(16, 2), dtype=np.uint8)
        put(e + 2, f"mtp.0.ffn.experts.{e}.w3.weight", "I8", w)
        put(e + 2, f"mtp.0.ffn.experts.{e}.w3.scale", "F8_E8M0", s)

    # 4. Dense BF16 projection + 1D norm
    put(0, "head.weight", "BF16", rng.integers(0, 65535, size=(16, 32), dtype=np.uint16))
    put(1, "layers.0.norm", "BF16", rng.integers(0, 65535, size=(32,), dtype=np.uint16))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname, tensors in shards.items():
        _write_safetensors(ckpt_dir / fname, tensors)
    (ckpt_dir / "config.json").write_text(json.dumps(config))
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return config, weight_map


def test_overlay_35_parallel_loader_bit_exact_vs_v34_and_zero_disk_writes(tmp_path):
    mx = pytest.importorskip("mlx.core")
    idx_35 = OVERLAYS.index("parallel-readonly-load")
    v34_dir = tmp_path / "omlx_v34"
    v35_dir = tmp_path / "omlx_v35"
    _extract_with_overlays(v34_dir, idx_35)
    _extract_with_overlays(v35_dir, idx_35 + 1)

    _, conv_v34 = _load_omlx_module(v34_dir, "_test_omlx_v34_dsv41")
    stor_v35, conv_v35 = _load_omlx_module(v35_dir, "_test_omlx_v35_dsv41")

    ckpt = tmp_path / "ckpt"
    config, weight_map = _build_synthetic_checkpoint(ckpt)

    def snapshot_dir(d: Path):
        return {
            p.name: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(d.iterdir())
        }

    before_fs = snapshot_dir(ckpt)

    def collect(fn, **kwargs):
        tensors_out = {}
        specs_out = {}
        for tensors, specs in fn(ckpt, config, weight_map, preserve_mtp=True, **kwargs):
            for k, v in tensors.items():
                mx.eval(v)
                arr = np.array(v.view(mx.uint16) if v.dtype == mx.bfloat16 else v)
                tensors_out[k] = (str(v.dtype), arr)
            specs_out.update(specs)
        return tensors_out, specs_out

    ref_tensors, ref_specs = collect(conv_v34.iter_source_weights)
    ser_tensors, ser_specs = collect(conv_v35.iter_source_weights, io_workers=1)
    par_tensors, par_specs = collect(conv_v35.iter_source_weights, io_workers=8)

    # Zero SSD writes: checkpoint directory untouched
    assert snapshot_dir(ckpt) == before_fs

    # Exact keys, specs, shapes, dtypes, and 0-bit identical raw bytes across all loaders
    assert ser_specs == ref_specs
    assert par_specs == ref_specs
    assert set(ser_tensors) == set(ref_tensors)
    assert set(par_tensors) == set(ref_tensors)
    for key in sorted(ref_tensors):
        ref_dt, ref = ref_tensors[key]
        for label, (got_dt, got) in (("io_workers=1", ser_tensors[key]), ("io_workers=8", par_tensors[key])):
            assert got_dt == ref_dt, (key, label)
            assert got.shape == ref.shape, (key, label)
            assert got.dtype == ref.dtype, (key, label)
            assert got.tobytes() == ref.tobytes(), f"0-bit mismatch on {key} ({label})"

    # Fail-closed check 1: NaN E8M0 scale (255) raises ValueError
    bad_nan = tmp_path / "ckpt_nan"
    cfg_nan, wm_nan = _build_synthetic_checkpoint(bad_nan, nan_scale_expert=7)
    with pytest.raises(ValueError, match="NaN E8M0 scale"):
        list(conv_v35.iter_source_weights(bad_nan, cfg_nan, wm_nan, preserve_mtp=True, io_workers=4))

    # Fail-closed check 2: Mixed expert formats raise ValueError
    bad_mix = tmp_path / "ckpt_mix"
    cfg_mix, wm_mix = _build_synthetic_checkpoint(bad_mix, mixed_format=True)
    with pytest.raises(ValueError, match="Mixed expert formats"):
        list(conv_v35.iter_source_weights(bad_mix, cfg_mix, wm_mix, preserve_mtp=True, io_workers=4))

    # Fail-closed check 3: TensorFile.verify_unchanged detects mtime/replacement tampering
    shard_path = ckpt / "shard-00001.safetensors"
    tf = stor_v35.TensorFile(shard_path, use_mmap=False)
    try:
        tf.verify_unchanged()
        st = shard_path.stat()
        os.utime(shard_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        with pytest.raises(RuntimeError, match="changed during load"):
            tf.verify_unchanged()
    finally:
        tf.close()

    # 0-bit exactness of _to_gpu_owned across all 65,536 BF16 patterns + uint32/uint8/fp32
    orig_min = conv_v35._GPU_TRANSFER_MIN_BYTES
    conv_v35._GPU_TRANSFER_MIN_BYTES = 1
    try:
        all_u16 = np.arange(65536, dtype=np.uint16)
        bf16_in = mx.array(all_u16).view(mx.bfloat16)
        bf16_out = conv_v35._to_gpu_owned(bf16_in)
        assert np.array(bf16_out.view(mx.uint16)).tobytes() == all_u16.tobytes()

        f32_bits = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC01234, 0xFFC0BEEF, 0x00000001, 0x3F800000], dtype=np.uint32)
        f32_out = conv_v35._to_gpu_owned(mx.array(f32_bits).view(mx.float32))
        assert np.array(f32_out.view(mx.uint32)).tobytes() == f32_bits.tobytes()

        u32_in = np.array([0, 1, 0xDEADBEEF, 0xFFFFFFFF], dtype=np.uint32)
        assert np.array(conv_v35._to_gpu_owned(mx.array(u32_in))).tobytes() == u32_in.tobytes()

        u8_in = np.arange(256, dtype=np.uint8)
        assert np.array(conv_v35._to_gpu_owned(mx.array(u8_in))).tobytes() == u8_in.tobytes()
    finally:
        conv_v35._GPU_TRANSFER_MIN_BYTES = orig_min
