"""Overlay #31 (moe-bf16-c6-mma) receipt, 0-bit parity vs v30, C=1..6 dedup & s8 tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

mx = pytest.importorskip("mlx.core")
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


def test_overlay_31_receipt_and_chain(tmp_path):
    assert "moe-bf16-c6-mma" in OVERLAYS
    idx = OVERLAYS.index("moe-bf16-c6-mma")
    assert idx == OVERLAYS.index("hc-cross-layer-fused") + 1

    receipt = json.loads((SOURCES / "moe-bf16-c6-mma.json").read_text())
    patch = SOURCES / "moe-bf16-c6-mma.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "moe-bf16-c6-mma":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "moe-bf16-c6-mma":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_moe_bf16_c6_mma_0bit_parity(tmp_path):
    """Verify 100% 0-bit parity of v31 vs v30 for _gate_bf16, C<=6 routed MXFP4 dedup
    (including forced C=4,5,6 collisions and multi-chunk 6+6+4 splits at NB=16),
    bfloat16_t fp8_mma8/fp8_mma16 across decode_layer + decode_moe, R=1..16 invariance,
    and opt-in pack_moe_ue8m0_scales (s8) full & partial packing."""
    if not mx.metal.is_available():
        pytest.skip("Metal device required")
    idx = OVERLAYS.index("moe-bf16-c6-mma")
    v30_root = tmp_path / "omlx_v30"
    v31_root = tmp_path / "omlx_v31"
    v30_root.mkdir()
    v31_root.mkdir()
    _extract_with_overlays(v30_root, idx)
    _extract_with_overlays(v31_root, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import importlib
import sys
from types import SimpleNamespace
import numpy as np
import mlx.core as mx

v30_root, v31_root = sys.argv[1], sys.argv[2]

def load_tree(path):
    for k in list(sys.modules):
        if k == "omlx" or k.startswith("omlx."):
            sys.modules.pop(k, None)
    sys.path.insert(0, path)
    dm = importlib.import_module("omlx.patches.deepseek_v41.decode_moe")
    df = importlib.import_module("omlx.patches.deepseek_v41.decode_fused")
    sys.path.remove(path)
    assert path in dm.__file__, dm.__file__
    assert path in df.__file__, df.__file__
    return dm, df

class _Proj:
    def __init__(self, weight, scales, mode, input_dims, group_size=32):
        self.weight = weight
        self.scales = scales
        self.mode = mode
        self.input_dims = input_dims
        self.group_size = group_size
        self.quantize_input = True
    def __contains__(self, key):
        return hasattr(self, key)

rng = np.random.default_rng(20261231)
dim, inter, ne, topk = 1024, 512, 32, 6

def mxfp4(rows, k, inject_raw=False):
    w = mx.array(rng.integers(0, 2**32, size=(ne, rows, k // 8), dtype=np.uint32))
    base = rng.integers(118, 125, size=(ne, rows, 1), dtype=np.uint8)
    s = (base + rng.integers(0, 3, size=(ne, rows, k // 32), dtype=np.uint8)).astype(np.uint8)
    if inject_raw:
        s[0, 0, 0] = 0
        s[0, 0, 1] = 138
    return _Proj(w, mx.array(s), "mxfp4", k, 32)

def mxfp8(rows, k):
    w = mx.array(rng.integers(0, 2**32, size=(rows, k // 4), dtype=np.uint32))
    s = mx.array(rng.integers(118, 126, size=(rows, k // 32), dtype=np.uint8))
    return _Proj(w, s, "mxfp8", k, 32)

moe = SimpleNamespace(
    gate=SimpleNamespace(
        weight=mx.array(rng.normal(0.0, 0.15, size=(ne, dim)).astype(np.float32), dtype=mx.bfloat16),
        bias=mx.array(rng.normal(0.0, 0.05, size=(ne,)).astype(np.float32), dtype=mx.float32),
    ),
    experts=SimpleNamespace(
        w1=mxfp4(inter, dim, inject_raw=True),
        w3=mxfp4(inter, dim),
        w2=mxfp4(dim, inter),
    ),
    shared_experts=SimpleNamespace(w1=mxfp8(inter, dim), w3=mxfp8(inter, dim), w2=mxfp8(dim, inter)),
)
cfg = SimpleNamespace(
    dim=dim, moe_inter_dim=inter, n_routed_experts=ne, n_activated_experts=topk,
    gate_temp=1.0, route_scale=1.5, swiglu_limit=7.0, score_func="sqrtsoftplus",
    norm_topk_prob=True,
)
x_rand = mx.array(rng.normal(0.0, 0.5, size=(16, dim)).astype(np.float32), dtype=mx.bfloat16)
x_same = mx.repeat(x_rand[:1], 16, axis=0)
# Mixed collisions: 6 + 5 + 4 + 1 = 16 -> exercises C=6, C=5, C=4, C=1 simultaneously
x_mix = mx.concatenate([
    mx.repeat(x_rand[0:1], 6, 0),
    mx.repeat(x_rand[1:2], 5, 0),
    mx.repeat(x_rand[2:3], 4, 0),
    x_rand[3:4],
], 0)
p_a = mxfp8(512, dim)
p_b = mxfp8(256, dim)
mx.eval(x_rand, x_same, x_mix, p_a.weight, p_a.scales, p_b.weight, p_b.scales)

# Baseline v30 outputs
dm30, df30 = load_tree(v30_root)
v30_moe = {}
for label, xin in (("rand", x_rand), ("same", x_same), ("mix", x_mix)):
    for nb in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16):
        o, idx, w = dm30.fused_decode_moe_nb(moe, xin[:nb], cfg, mma=True)
        mx.eval(o, idx, w)
        v30_moe[(label, nb)] = (o, idx, w)
_, xq30 = dm30._gate(moe, x_rand, cfg)
xq30_2d = xq30.reshape(16, dim)
v30_gemv = {}
for nb in (1, 4, 6, 8, 9, 12, 16):
    ya, yb = df30.gemv_fp8_nb(xq30_2d[:nb], p_a, p_b, mma=True)
    mx.eval(ya, yb)
    v30_gemv[nb] = (ya, yb)

# Overlay #31 verification
dm31, df31 = load_tree(v31_root)
for nb in (1, 2, 3, 4, 6, 8, 9, 12, 16):
    sc_ref, xq_ref = dm31._gate(moe, x_rand[:nb], cfg)
    sc_new, xq_new = dm31._gate_bf16(moe, x_rand[:nb], cfg)
    mx.eval(sc_ref, xq_ref, sc_new, xq_new)
    assert xq_new.dtype == mx.bfloat16
    assert bool(mx.array_equal(sc_ref, sc_new).item()), f"gate scores mismatch nb={nb}"
    assert bool(mx.array_equal(xq_ref, xq_new.astype(mx.float32)).item()), f"gate xq mismatch nb={nb}"

# Verify R=1 reference for rand tokens
r1_rand = []
for i in range(16):
    o1, _, _ = dm31.fused_decode_moe_nb(moe, x_rand[i : i + 1], cfg, mma=True)
    mx.eval(o1)
    r1_rand.append(o1)
r1_rand_all = mx.concatenate(r1_rand, 0)

for label, xin in (("rand", x_rand), ("same", x_same), ("mix", x_mix)):
    for nb in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16):
        o, idx, w = dm31.fused_decode_moe_nb(moe, xin[:nb], cfg, mma=True)
        mx.eval(o, idx, w)
        o30, idx30, w30 = v30_moe[(label, nb)]
        assert bool(mx.array_equal(o, o30).item()), f"v31 vs v30 MoE mismatch {label} nb={nb}"
        assert bool(mx.array_equal(idx, idx30).item()), f"v31 vs v30 idx mismatch {label} nb={nb}"
        assert bool(mx.array_equal(w, w30).item()), f"v31 vs v30 w mismatch {label} nb={nb}"
        if label == "rand":
            assert bool(mx.array_equal(o, r1_rand_all[:nb]).item()), f"R-inv mismatch rand nb={nb}"
        elif label == "same":
            assert bool(mx.array_equal(o, mx.repeat(r1_rand_all[:1], nb, 0)).item()), f"R-inv mismatch same nb={nb}"

# fp8_mma8 / fp8_mma16 0-bit parity on both float32 and bfloat16 activations
_, xq31 = dm31._gate_bf16(moe, x_rand, cfg)
xq31_2d = xq31.reshape(16, dim)
for nb in (1, 4, 6, 8, 9, 12, 16):
    ya_f, yb_f = df31.gemv_fp8_nb(xq30_2d[:nb], p_a, p_b, mma=True)
    ya_b, yb_b = df31.gemv_fp8_nb(xq31_2d[:nb], p_a, p_b, mma=True)
    mx.eval(ya_f, yb_f, ya_b, yb_b)
    assert bool(mx.array_equal(ya_f, v30_gemv[nb][0]).item()), f"fp8_mma f32 ya mismatch nb={nb}"
    assert bool(mx.array_equal(yb_f, v30_gemv[nb][1]).item()), f"fp8_mma f32 yb mismatch nb={nb}"
    assert bool(mx.array_equal(ya_b, v30_gemv[nb][0]).item()), f"fp8_mma bf16 ya mismatch nb={nb}"
    assert bool(mx.array_equal(yb_b, v30_gemv[nb][1]).item()), f"fp8_mma bf16 yb mismatch nb={nb}"

# Opt-in pack_moe_ue8m0_scales (partial w2-only and full w1+w3+w2) 0-bit parity
ps2 = dm31.pack_ue8m0_scales(moe.experts.w2.scales, inter, force=True)
assert ps2 is not None
object.__setattr__(moe.experts.w2, "_ds41_s8_scales", ps2)
for nb in (1, 4, 6, 12, 16):
    o, _, _ = dm31.fused_decode_moe_nb(moe, x_same[:nb], cfg, mma=True)
    mx.eval(o)
    assert bool(mx.array_equal(o, v30_moe[("same", nb)][0]).item()), f"partial s8 mismatch nb={nb}"

n_packed = dm31.pack_moe_ue8m0_scales(moe, force=True)
assert n_packed == 3
for label, xin in (("rand", x_rand), ("same", x_same), ("mix", x_mix)):
    for nb in (1, 3, 4, 6, 8, 12, 16):
        o, _, _ = dm31.fused_decode_moe_nb(moe, xin[:nb], cfg, mma=True)
        mx.eval(o)
        assert bool(mx.array_equal(o, v30_moe[(label, nb)][0]).item()), f"full s8 mismatch {label} nb={nb}"

print("OVERLAY_31_ALL_0BIT_PARITY_OK")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}"
    proc = subprocess.run(
        [sys.executable, "-c", script, str(v30_root), str(v31_root)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OVERLAY_31_ALL_0BIT_PARITY_OK" in proc.stdout
