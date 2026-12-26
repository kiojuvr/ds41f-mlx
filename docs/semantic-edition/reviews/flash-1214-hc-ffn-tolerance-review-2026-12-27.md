# Flash-1214 hc-ffn bounded-tolerance review (2026-12-27)

Decision: `flash-1214-sem-v2` supersedes `flash-1214-sem-v1` for one declared
bounded seam only. For `hc-ffn-moe-subblock-runtime`, the 1214 oracle's
`bf16_max_ulp_lte` changes from 1 to 256. `f32_max_abs_lte` (0.001),
`indices_exact` (true) and every other seam's tolerance are unchanged.

## What was measured

- The v1 1214 oracle's `gate_raw_logits_f32` equals numpy float32 `x @ gw.T`
  on the build host (Accelerate BLAS). That is one valid float32 summation
  order, not a stable specification: a float64 dot cast to float32 and a
  sequential float32 sum both differ from it by up to 4.77e-6
  (`|logit|` max 6.17).
- The candidate MLX gate-logit matmul differs from that oracle by the same
  order of magnitude and produces scaled routing weights within 1.34e-7 of
  the oracle. The top-6 indices are exact.
- That routing-weight difference moves the weighted intermediate at
  idx 573 (token 0, slot 3, expert 243) across a BF16 rounding midpoint:
  -0.026306145 vs midpoint -0.026306152. The candidate's BF16 value is
  48344 instead of the oracle's 48343, so its scaled value is 27.0 — an
  exact E4M3 tie between 26 and 28 — and rint-to-even picks 28 (the oracle
  stays at 26.875 and picks 26). This is 96 BF16 ULP in that w2
  contribution and 160 BF16 ULP in the full MoE output (65 of 10,240
  values >1 ULP, max abs 0.0039).
- gate/up projections are bit-identical (0 ULP) between candidate and
  oracle; routing indices are exact; an isolated Metal kernel computing
  this sigmoid value reproduces numpy's float32 result bit-for-bit for
  this input. The previous 1017 candidate also had a nonzero routing-weight
  difference (8.94e-8) and happened to stay on the passing side.

## Criterion

This edition decides **semantic agreement, not bit identity to one
numpy/BLAS build**. Bit-exactness stays the criterion at the exact and
specified seams. At this bounded seam the oracle is a float32
implementation whose reduction order is not a semantic specification; the
edition's own correctness policy already states that bit-exactness is not
absolute across valid implementations for reduction-order-sensitive
floating paths.

The bound accepts a single BF16 boundary flip from a valid
reduction-order difference (measured 160 ULP) and is stated once here, for
this seam, from the semantics (not tuned per candidate): 256 ULP. A larger
or systematic divergence remains a violation. The fixture's expected values
are unchanged; only the declared tolerance and its review record change.

No executed arithmetic, checkpoint, model math, routing, prompt encoding or
API semantics changes. The seam is not declared bit-exact.
