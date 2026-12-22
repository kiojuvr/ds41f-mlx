"""Overlay #24 (moe-ue8m0-scale-pack) 0-bit parity tests across 1b/2b/raw-fallback & NB=1..12."""
from __future__ import annotations

import importlib
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from ds41f_mlx import mtp_setup


@pytest.fixture(scope="module")
def omlx_v24(tmp_path_factory):
    root = tmp_path_factory.mktemp("omlx_v24")
    with tarfile.open(mtp_setup.SOURCES / "omlx-source.tar.gz") as tar:
        tar.extractall(root, filter="data")
    mtp_setup.apply_mtp_patches(root)
    saved_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "omlx" or name.startswith("omlx.")
    }
    root_str = str(root)
    sys.path.insert(0, root_str)
    try:
        dm = importlib.import_module("omlx.patches.deepseek_v41.decode_moe")
        yield dm
    finally:
        if root_str in sys.path:
            sys.path.remove(root_str)
        for name in list(sys.modules):
            if name == "omlx" or name.startswith("omlx."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


class _Proj:
    def __init__(self, weight, scales, mode, group_size=32):
        self.weight = weight
        self.scales = scales
        self.mode = mode
        self.group_size = group_size
        self.quantize_input = True

    def __contains__(self, key):
        return hasattr(self, key)


def _make_moe(rng, *, dim=512, inter=256, ne=16, topk=4, span_w1=1, span_w3=3, span_w2=3, inject_raw=False):
    def mxfp4_proj(rows, k, span):
        w = mx.array(rng.integers(0, 2**31, size=(ne, rows, k // 8), dtype=np.uint32))
        base = rng.integers(118, 126, size=(ne, rows, 1), dtype=np.uint8)
        delta = rng.integers(0, span + 1, size=(ne, rows, k // 32), dtype=np.uint8)
        s = (base + delta).astype(np.uint8)
        if inject_raw:
            s[0, 0, 0] = 0      # subnormal 2^-127 edge case!
            s[0, 0, 1] = 138    # wide span > 3!
            s[0, 1, 0] = 105
            s[0, 1, 2] = 135
        return _Proj(w, mx.array(s), "mxfp4", 32)

    def mxfp8_proj(rows, k):
        w = mx.array(rng.integers(0, 2**31, size=(rows, k // 4), dtype=np.uint32))
        s = mx.array(rng.integers(118, 127, size=(rows, k // 32), dtype=np.uint8))
        return _Proj(w, s, "mxfp8", 32)

    gate = SimpleNamespace(
        weight=mx.array(rng.normal(0.0, 0.2, size=(ne, dim)).astype(np.float32), dtype=mx.bfloat16),
        bias=mx.array(rng.normal(0.0, 0.05, size=(ne,)).astype(np.float32), dtype=mx.float32),
    )
    experts = SimpleNamespace(
        w1=mxfp4_proj(inter, dim, span_w1),
        w3=mxfp4_proj(inter, dim, span_w3),
        w2=mxfp4_proj(dim, inter, span_w2),
    )
    shared = SimpleNamespace(
        w1=mxfp8_proj(inter, dim),
        w3=mxfp8_proj(inter, dim),
        w2=mxfp8_proj(dim, inter),
    )
    moe = SimpleNamespace(gate=gate, experts=experts, shared_experts=shared)
    cfg = SimpleNamespace(
        dim=dim,
        moe_inter_dim=inter,
        n_routed_experts=ne,
        n_activated_experts=topk,
        gate_temp=1.0,
        route_scale=1.0,
        swiglu_limit=7.0,
        score_func="sqrtsoftplus",
        norm_topk_prob=True,
    )
    return moe, cfg


@pytest.mark.parametrize(
    "span_w1,span_w3,span_w2,inject_raw,exp_bits",
    [
        (1, 1, 1, False, (1, 1, 1)),
        (1, 3, 3, False, (1, 2, 2)),
        (3, 3, 1, True, (2, 2, 2)),
    ],
)
def test_moe_packed_ue8m0_0bit_exact_across_batches(omlx_v24, span_w1, span_w3, span_w2, inject_raw, exp_bits):
    DM = omlx_v24
    rng = np.random.default_rng(1234 + span_w1 * 10 + span_w3)
    # Test K=5120 / INTER=2304 geometry style (STEPS=20 > 11 and STEPS=9 <= 11!)
    # Use dim=3072 (STEPS=12 > 11, hits 2-word 2-bit path!) and inter=256 (STEPS=1 <= 11, hits 1-word path!)
    moe, cfg = _make_moe(
        rng,
        dim=3072,
        inter=256,
        ne=16,
        topk=4,
        span_w1=span_w1,
        span_w3=span_w3,
        span_w2=span_w2,
        inject_raw=inject_raw,
    )
    if inject_raw:
        # Bias gate strongly toward expert 0 so raw-fallback rows are guaranteed to execute!
        b = np.array(moe.gate.bias)
        b[0] = 20.0
        moe.gate.bias = mx.array(b, dtype=mx.float32)

    xs = {
        nb: mx.array(rng.normal(0.0, 0.5, size=(nb, cfg.dim)).astype(np.float32), dtype=mx.bfloat16)
        for nb in (1, 4, 6, 8, 12)
    }
    refs = {}
    for nb, x in xs.items():
        out, idx, w = DM.fused_decode_moe_nb(moe, x, cfg, mma=True)
        mx.eval(out, idx, w)
        refs[nb] = (out, idx, w)

    # Pack scales in memory (unmodified raw scales preserved!)
    raw_s1, raw_s3, raw_s2 = moe.experts.w1.scales, moe.experts.w3.scales, moe.experts.w2.scales
    count = DM.pack_moe_ue8m0_scales(moe, force=True)
    assert count == 3
    assert moe.experts.w1.scales is raw_s1
    assert moe.experts.w3.scales is raw_s3
    assert moe.experts.w2.scales is raw_s2
    p1 = moe.experts.w1._ds41_s8_scales
    p3 = moe.experts.w3._ds41_s8_scales
    p2 = moe.experts.w2._ds41_s8_scales
    assert (p1.bits, p3.bits, p2.bits) == exp_bits
    assert (p1.has_raw, p3.has_raw, p2.has_raw) == (inject_raw, inject_raw, inject_raw)

    # Verify 0-bit exactness across NB = 1, 4, 6, 8, 12 (both group_major False & True!)
    for nb, x in xs.items():
        out, idx, w = DM.fused_decode_moe_nb(moe, x, cfg, mma=True)
        mx.eval(out, idx, w)
        ref_out, ref_idx, ref_w = refs[nb]
        assert int(mx.sum(out.view(mx.uint16) != ref_out.view(mx.uint16)).item()) == 0
        assert int(mx.sum(idx != ref_idx).item()) == 0
        assert int(mx.sum(w.view(mx.uint32) != ref_w.view(mx.uint32)).item()) == 0

    # Verify stale-cache safety: replacing proj.scales invalidates _ds41_s8_scales automatically!
    moe.experts.w1.scales = mx.full(raw_s1.shape, 127, dtype=mx.uint8)
    assert DM._get_packed_s8(moe.experts.w1) is None
