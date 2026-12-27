"""W0-3: Reusable 5-gate kernel contract helpers for ds41f-mlx Metal kernels.

Modeled after TensorFold's planted-control kernel contract (docs/kernel-contract.md):
  Gate 1 (Non-finite):  NaN / +Inf / -Inf IEEE class parity vs float64 reference.
  Gate 2 (Repeat/Alias): 5 identical runs bit-for-bit + zero mutation of input arrays.
  Gate 3 (Tile edges):  min, tile-step, tile, tile+step, max shapes vs float64 ref.
  Gate 4 (FP32 sums):   exact integer cancellation reaching ~2^20 (< 2^24) where FP16
                        overflows and BF16 loses >= 100x tolerance, proving true FP32
                        accumulation inside the kernel.
  Gate 5 (Batch inv.):  R=1..16 (or configured batch widths) produce 0-bit identical
                        per-row outputs compared against R=1 single-row execution.

Each gate accepts plain callables returning numpy arrays (callers wrap MLX kernels
with `np.asarray(mx_out)`) so both CPU planted-control self-tests and live Metal GPU
kernel tests share the exact same verification logic.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np


def _to_np(x) -> np.ndarray:
    arr = np.asarray(x)
    return arr


def _raw_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr).tobytes()


def gate_nonfinite(
    candidate_fn: Callable[[np.ndarray], np.ndarray],
    reference_f64_fn: Callable[[np.ndarray], np.ndarray],
    *,
    width: int = 128,
    dtype=np.float32,
    custom_class_check: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> None:
    """Gate 1: Verify NaN, +Inf, -Inf, and mixed (+Inf/-Inf) class parity."""
    rng = np.random.default_rng(20261227)
    base = rng.standard_normal((5, width)).astype(np.float64) * 0.25
    # Row 0: finite control; Row 1: NaN; Row 2: +Inf; Row 3: -Inf; Row 4: +Inf & -Inf
    base[1, width // 3] = np.nan
    base[2, width // 2] = np.inf
    base[3, width // 4] = -np.inf
    base[4, 0] = np.inf
    base[4, -1] = -np.inf

    inp = base.astype(dtype)
    ref = _to_np(reference_f64_fn(inp.astype(np.float64)))
    got = _to_np(candidate_fn(inp.copy()))

    assert got.shape == ref.shape, f"Gate 1 shape mismatch: {got.shape} != {ref.shape}"
    if custom_class_check is not None:
        custom_class_check(got, ref)
        return

    assert np.array_equal(np.isnan(got), np.isnan(ref)), "Gate 1 NaN mask mismatch"
    assert np.array_equal(np.isposinf(got), np.isposinf(ref)), "Gate 1 +Inf mask mismatch"
    assert np.array_equal(np.isneginf(got), np.isneginf(ref)), "Gate 1 -Inf mask mismatch"
    assert np.array_equal(np.isfinite(got), np.isfinite(ref)), "Gate 1 finite mask mismatch"


def gate_repeat_and_aliasing(
    candidate_fn: Callable[..., np.ndarray],
    inputs: Sequence[np.ndarray],
    *,
    repeats: int = 5,
) -> np.ndarray:
    """Gate 2: 5 runs produce identical raw bytes and never mutate any input buffer."""
    if repeats < 2:
        raise ValueError("repeats must be >= 2")
    snapshots = [(_raw_bytes(x), x.shape, x.dtype) for x in inputs]
    first_out: np.ndarray | None = None
    first_bytes: bytes | None = None
    for run in range(repeats):
        out = _to_np(candidate_fn(*inputs))
        out_bytes = _raw_bytes(out)
        for idx, (x, (orig_bytes, orig_shape, orig_dtype)) in enumerate(zip(inputs, snapshots)):
            assert x.shape == orig_shape and x.dtype == orig_dtype, f"Gate 2 input[{idx}] metadata mutated"
            assert _raw_bytes(x) == orig_bytes, f"Gate 2 input[{idx}] buffer mutated on run {run}"
        if first_bytes is None:
            first_out = out
            first_bytes = out_bytes
        else:
            assert out_bytes == first_bytes, f"Gate 2 nondeterministic output bytes on run {run}"
    assert first_out is not None
    return first_out


def tile_edge_sizes(min_size: int, tile: int, step: int, max_size: int) -> list[int]:
    """Generate canonical tile-edge lengths: min, tile-step, tile, tile+step, max."""
    raw = [min_size, tile - step, tile, tile + step, max_size]
    valid = sorted({s for s in raw if min_size <= s <= max_size and (s - min_size) % step == 0})
    return valid


def gate_tile_edges(
    candidate_fn: Callable[[np.ndarray], np.ndarray],
    reference_f64_fn: Callable[[np.ndarray], np.ndarray],
    *,
    sizes: Iterable[int],
    rows: int = 3,
    abs_tol: float = 1e-4,
    rel_tol: float = 1e-4,
    bit_exact: bool = False,
    dtype=np.float32,
) -> None:
    """Gate 3: Verify tile-edge dimensions against float64 reference (or 0-bit exact)."""
    rng = np.random.default_rng(20261228)
    for size in sizes:
        inp = rng.standard_normal((rows, int(size))).astype(dtype)
        ref = _to_np(reference_f64_fn(inp.astype(np.float64)))
        got = _to_np(candidate_fn(inp.copy()))
        assert got.shape == ref.shape, f"Gate 3 shape mismatch at size={size}: {got.shape} != {ref.shape}"
        if bit_exact:
            ref_cast = ref.astype(got.dtype)
            assert _raw_bytes(got) == _raw_bytes(ref_cast), f"Gate 3 bit-exact mismatch at size={size}"
        else:
            np.testing.assert_allclose(
                got.astype(np.float64),
                ref.astype(np.float64),
                rtol=rel_tol,
                atol=abs_tol,
                err_msg=f"Gate 3 numeric mismatch at size={size}",
            )


def _round_bf16_f32(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def _bf16_chain_sum(vec: np.ndarray) -> float:
    acc = np.float32(0.0)
    for v in np.asarray(vec, dtype=np.float32):
        acc = _round_bf16_f32(np.float32(acc + v))
    return float(acc)


def _fp16_chain_sum(vec: np.ndarray) -> float:
    acc = np.float16(0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        for v in np.asarray(vec, dtype=np.float16):
            acc = np.float16(acc + v)
    return float(acc)


def make_fp32_cancellation_pair(
    length: int = 512,
    *,
    peak_magnitude: int = 1 << 20,
    residual: int = 13,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build exact-integer dot-product vectors whose partial sum reaches ~2^20 then cancels.

    In FP32 (24-bit significand), every partial sum <= 2^20 + 2^12 < 2^24 is exact in ANY
    accumulation order. In FP16 (max 65504), it overflows; in BF16 (8-bit significand),
    the cancellation error is >= 1000.
    """
    if length < 64 or length % 4 != 0:
        raise ValueError("length must be >= 64 and divisible by 4")
    half = length // 2
    per_elem = max(1, peak_magnitude // half)
    # Round per_elem to a clean integer representable in BF16/FP16 so inputs are exact.
    per_elem = int(round(per_elem / 64.0) * 64) or 64
    a = np.ones(length, dtype=np.float32)
    b = np.empty(length, dtype=np.float32)
    b[:half] = float(per_elem)
    b[half:] = -float(per_elem)
    b[0] += float(residual)
    expected = float(residual)
    return a, b, expected


def gate_fp32_accumulation(
    dot_fn: Callable[[np.ndarray, np.ndarray], float | np.ndarray],
    *,
    length: int = 512,
    exact_tol: float = 1e-3,
    min_narrow_fail_factor: float = 100.0,
) -> None:
    """Gate 4: Prove FP16/BF16 accumulators fail by >=100x while candidate hits exact FP32 sum."""
    a, b, expected = make_fp32_cancellation_pair(length=length)
    prod = a * b
    fp16_val = _fp16_chain_sum(prod)
    bf16_val = _bf16_chain_sum(prod)
    fp16_fails = (not np.isfinite(fp16_val)) or abs(fp16_val - expected) >= exact_tol * min_narrow_fail_factor
    bf16_fails = (not np.isfinite(bf16_val)) or abs(bf16_val - expected) >= exact_tol * min_narrow_fail_factor
    assert fp16_fails and bf16_fails, (
        f"Gate 4 fixture did not separate narrow accumulators: fp16={fp16_val}, bf16={bf16_val}, expected={expected}"
    )

    got = float(np.asarray(dot_fn(a.copy(), b.copy())).reshape(-1)[0])
    assert np.isfinite(got), f"Gate 4 candidate returned non-finite {got}"
    assert abs(got - expected) <= exact_tol, (
        f"Gate 4 FP32 accumulation failed: got={got}, expected={expected} (tol={exact_tol})"
    )


def gate_batch_invariance(
    batch_fn: Callable[[np.ndarray], np.ndarray],
    *,
    width: int = 128,
    batch_sizes: Sequence[int] = (1, 2, 3, 5, 8, 12, 16),
    dtype=np.float32,
) -> None:
    """Gate 5: Verify every row in R=1..16 batches matches R=1 output bit-for-bit."""
    max_r = max(batch_sizes)
    rng = np.random.default_rng(20261229)
    pool = rng.standard_normal((max_r, width)).astype(dtype)
    ref_rows = [_to_np(batch_fn(pool[i : i + 1].copy()))[0] for i in range(max_r)]
    ref_bytes = [_raw_bytes(r) for r in ref_rows]

    for r in batch_sizes:
        got = _to_np(batch_fn(pool[:r].copy()))
        assert got.shape[0] == r, f"Gate 5 batch size mismatch for R={r}: {got.shape}"
        for i in range(r):
            assert _raw_bytes(got[i]) == ref_bytes[i], (
                f"Gate 5 batch-invariance violation at R={r}, row={i}"
            )
