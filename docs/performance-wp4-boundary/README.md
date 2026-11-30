# WP-4 step 0 — the 8,322-token cliff, measured on the production path

**Measured 2026-11-30, diagnostic only.** This is step 0 of
[WP-4](../performance-optimization-roadmap.md) (decoder cone below the 8,192-row
gate): it decides whether the planner's first-append mode switch actually shows
up as prefill time before anyone studies lowering the gate. No `ds41f_mlx/`,
installed-oMLX, checkpoint, configuration or API file was modified; the app ran
in-process through `TestClient` and the model went away with the process.

Evidence: `boundary.json` (compact, this directory), the driver
`wp4_boundary.py`, and the raw run under `artifacts/wp4-boundary/` (untracked,
hashes in `boundary.json`).

## Question

The planner switches the **first** append at exactly `n = 8,322` prompt tokens:
below it, `ORDINARY_COMPLETE_RANGE` runs all 40 layers over every row; above it,
`FINAL_ENCODER_DECODER` runs 20 encoder layers plus the layer 20–39 cone. That
derivation is planner-only arithmetic. Does prefill time follow it?

## Method

- **Exact lengths.** The cliff is one token wide, so each prompt is bisected to
  the *exact* prepared token count (8,320 / 8,321 / 8,322 / 8,324) rather than
  landing within a tolerance.
- **Genuinely cold.** Every prompt begins with a unique nonce, so the paired
  prefix cache cannot serve any of it. All 8 measured requests report
  `cached_tokens = 0`.
- **Prefill isolated.** `generation = 1`, so wall time is prefill plus one decode
  step; `prefill_proxy = wall − decode_s` (decode is 0.065 s, i.e. 0.4 %).
- **Order**: two consecutive repeats per length, in the sequence 8,320 → 8,321 →
  8,322 → 8,324, one process, after a 303-token warm-up that also pays the
  97.5 s compile cost. The repeats are *not* interleaved.

## Results

Cold prefill, medians of 2 repeats:

| Prepared prompt tokens | Prefill (s) | Prefill tok/s | cached |
| ---: | ---: | ---: | :---: |
| 8,320 | 18.24 | 456.6 | 0 |
| **8,321** | **17.74** | **469.1** | 0 |
| **8,322** | **13.01** | **639.9** | 0 |
| 8,324 | 12.99 | 640.7 | 0 |

**One extra prepared token: 17.74 s → 13.01 s (−26.7 %, 1.36×), +36 % tok/s.**
8,324 is indistinguishable from 8,322 (12.99 s), and 8,320/8,321 are
indistinguishable from each other, so this is a step and not a trend. Repeat
spreads differ by length: 8,320 = 1.05 s, 8,321 = 0.11 s, 8,322 = 0.23 s,
8,324 = 0.01 s. The 8,320 spread is the largest, and both its runs are still well
above both 8,321 runs, so the step does not depend on it.

## What it establishes, and what it corrects

1. **The mechanism is real end-to-end.** The plan change is not a planner
   artifact: the same prompt text, one extra token, 4.7 s of cold prefill.
2. **The benefit is 1.36×, not the 1.5–1.7× the roadmap estimated.** The row-layer
   ratio (40 → ~23) is 1.74×, but only layers 20–39 take the cone; attention,
   the indexer, engram and the 128-row tap tail keep their cost. Row-layer
   arithmetic is therefore an **upper bound** on the time ratio, and the honest
   number for "give a short prompt the cone" is the measured **1.36× at 8.3K**.
3. **It still dwarfs the decode levers.** 26.7 % of cold prefill on a one-token
   change, against 5.2 % for submission scheduling and 3.5–7 % for depth tuning.
   By the project's end-to-end criterion, elimination stays first — with a
   corrected magnitude.
4. **4K is an extrapolation, not a measurement.** The same mechanism should apply
   (the cone's detach start, `count − 2,541`, is positive at 4,000), and the
   fixed-overhead share is similar, so ~1.3–1.4× is the current guess. It is not
   measured, and the roadmap says so.

## What this does not answer

- **Whether a cone can be emitted below `count = 8,192` at all.** That is the
  step-1 question (an architectural property of the layer-20 detach cone), and it
  is untouched here — this only prices what would be gained if it can.
- **2K prompts.** At ~2.3K rows the existing cone's detach start is negative, so
  lowering the gate alone cannot serve that length.
- **Exactness.** Nothing here says a sub-gate cone would reproduce cache-slot
  bytes; that is the qualification question for any implementation.

## Reproduction

```sh
cd docs/performance-wp4-boundary
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I wp4_boundary.py \
  --output /tmp/wp4-boundary.json --targets 8320,8321,8322,8324 --repeats 2 --generation 1
```

`inspect()` must run **before** importing the serving modules: it validates that
executable packages resolve to the installed payload by comparing strings against
the import spec, and an already-imported `transformers` reports `PosixPath`
entries, which fails the comparison. The driver comments this ordering.

One model instance at a time; the process exits with the model.
