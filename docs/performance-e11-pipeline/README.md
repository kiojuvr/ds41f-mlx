# E11 acceptance matrix — paired async_eval scheduling at 2K / 8K / 32K / 128K

**Measured 2026-12-01.** E11 is the pipeline change: evaluate the lazy graph every
8 layers so graph submission/encode overlaps the GPU wait instead of preceding it.
It changes scheduling only, so its gate is that the token stream is unchanged
while `decode_s` per token falls. This run applies the same paired comparison at
the four serving contexts: **all 12 pairs are eligible and the change is
−4.98 % to −5.82 % per token**, with an identical canonical sequence and verify
cycle count in every pair, and the published checkpoints of the two arms are
bit-identical in every slot at all four contexts.

Evidence: `results.json` (derived from the raw receipts by
`run_e11.py --summarise-only`), the WP-1 driver
`../performance-wp1-decode-step/wp1_depth_sweep.py` (paired mode, unchanged), and
the raw receipts `artifacts/wp-e11/{2k,8k,32k,128k}.json` (untracked; hashes in
`results.json`), and the slot/ring gate `slots.json` (raw checkpoint dumps under
`artifacts/wp-e11-slots/`; hashes in `slots.json`).

## Method

- One fresh process per context; one warm-up request publishes the paired
  frontier, then **3 pairs** of (no intervention, `async_eval` every 8 layers).
  Within a pair both arms restore the same frontier and decode the same 64 greedy
  tokens at temperature 0.
- The intervention is the driver's `make_async_installer(8)`: it wraps
  `Block.__call__` and calls `mx.async_eval` on the block output every 8 layers,
  counting attempts and failures. Every on arm attempted 145–170 evals with **0
  failures**.
- Eligibility of a pair: both arms present; the on arm attempted the
  intervention and had no failure; both arms report the same `cached_tokens`;
  the canonical sequence and the verify-cycle count match across the pair. All
  12 pairs pass, and the run metadata shows exit 0 with no timeout.
- Metric: delta per pair = `(on − off) / off` on `decode_ms_per_token`
  (medians over repeats inside the driver); the context value is the median of
  its three pair deltas. Cycles and widths are explanation metrics.

## Result

| Context | Prompt tokens | off ms/token | on ms/token | Δ median | Pairs eligible | Cycles off/on | Rows off/on | Outside-capture off→on |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| 2K | 2,040 | 39.961 | 37.632 | **−5.823 %** | 3/3 | 30 / 30 | 2.967 / 2.967 | 45.18 → 10.81 ms |
| 8K | 8,182 | 36.414 | 34.508 | **−5.174 %** | 3/3 | 25 / 25 | 3.360 / 3.360 | 49.34 → 11.98 ms |
| 32K | 32,877 | 39.946 | 37.639 | **−5.671 %** | 3/3 | 28 / 28 | 3.179 / 3.179 | 47.78 → 11.41 ms |
| 128K | 132,864 | 42.825 | 40.608 | **−4.976 %** | 3/3 | 28 / 28 | 3.143 / 3.143 | 47.84 → 11.32 ms |

Per-pair deltas (median → context value):

| Context | pair 0 | pair 1 | pair 2 | median |
| --- | ---: | ---: | ---: | ---: |
| 2K | −5.563 | −5.823 | −5.828 | **−5.823** |
| 8K | −5.874 | −5.174 | −5.160 | **−5.174** |
| 32K | −6.082 | −5.645 | −5.671 | **−5.671** |
| 128K | −4.976 | −5.526 | −4.750 | **−4.976** |

- The earlier single-context paired run at 8K (64 tokens, different prompt)
  measured −5.25 %; this matrix reproduces **−5.17 %** at 8K and shows the effect
  is not context-specific (−5.0 % to −5.8 %).
- **Measured:** the outside-capture wall time falls from ≈47–49 ms to ≈11–12 ms
  and the pass total (`backbone_ms` per chain) falls 73.5→69.0 / 79.9→74.9 /
  77.6→72.5 / 78.0→73.5 ms, while the token stream is unchanged.
- **Off/on phase split (separate-process comparison):** two separate processes,
  one per arm, same 8,182-token prompt, `--time-phases`, 150 captures each; the on
  arm runs with `--layer-async-every 8` from before its warm-up. This is a
  mechanism check, not the within-process paired measurement above.

  | Phase (ms/cycle) | off | on |
  | --- | ---: | ---: |
  | capture inside `_call_backbone_captured` | 30.49 | 62.76 |
  | Block (cumulative) | 10.28 | 49.38 |
  | — intervention `async_eval` inside Block | 0 | 38.57 |
  | — Block exclusive | 10.28 | 10.81 |
  | model engram `async_eval` (outside Block) | 18.83 | 11.86 |
  | outside-capture time (row mean) | 49.11 | 11.97 |
  | pass total (`backbone_ms`/chain) | 79.60 | 74.73 |
  | `decode_ms_per_token` | 35.77 | 33.81 |

  **What it shows:** the win is not "less Engram work". The intervention *adds*
  38.57 ms of evals inside the capture, the model's own engram eval *falls* from
  18.83 to 11.86 ms, the outside wait falls 49.11→11.97 ms, and the pass total
  still falls 79.60→74.73 ms (−6.1 %; decode −5.5 % in this check). The direction
  is consistent with the added evals absorbing/overlapping encode work the path
  already pays, not with removing it.
  **What it does not show:** GPU overlap (the host `perf_counter` cannot observe
  GPU execution), the host-encoding versus GPU-backpressure split inside those
  evals, or that the two separate processes are otherwise identical — the on arm
  is active from warm-up, so compile/cache warmth differs. The speed claim rests
  on the within-process paired matrix, not on this split.

## Gate status

- **Canonical tokens: identical in 12/12 pairs at all four contexts.**
- **Verify-cycle count and rows/pass: identical in 12/12 pairs**, so the change
  is not buying time by settling fewer tokens.
- **Slot/ring state at the common frontier is NOT compared.** The change is
  scheduling-only, which lowers the expected numerical risk (the op graph is
  unchanged), but the runtime's depth experiments show that an apparently
  benign scheduling change can still coincide with a state difference, so this
  remains an open acceptance item before shipping.

## Slot/ring identity gate

Two fresh processes per context — the checkpoint authority reuses a block for the
same frontier, so a second publish in one process is skipped — each decoding the
same 64 greedy tokens from the same paired frontier: one with no intervention and
one with `async_eval` every 8 layers. The measured request's **final checkpoint is
captured inside `publish()` before the block-reuse check** (the warm-up has
already published a block for the same token sequence, so the measured request's
publish itself is skipped); the dump records the request label (`adaptive-1`),
the prompt length, the frontier length, the target/ring geometry and every
per-slot hash (raw bytes in each array's own dtype, None slots included). The two
dumps are compared bit for bit after validating their structure (283 unique keys,
shape/dtype/sha256 on every non-None slot). Both arms' run metadata
(`running`/`finished`) is written to `run-meta.json` after every arm, so
`--summarise-only` reproduces `slots.json` from disk.

| Context | Prompt tokens | Frontier tokens | Slots compared | Differing | On-arm attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2K | 2,040 | 2,104 | 283 | **0** | 345, 0 failures |
| 8K | 8,182 | 8,246 | 283 | **0** | 295, 0 failures |
| 32K | 32,877 | 32,941 | 283 | **0** | 340, 0 failures |
| 128K | 132,864 | 132,928 | 283 | **0** | 370, 0 failures |

**All four contexts are identical**: same frontier length, same slot set, and the
same None flag, shape, dtype and sha256 in every slot. Both dumps record
`request = adaptive-1`, the measured request (not the warm-up), and the summary
records that label plus the request's prompt length (`slots.json`). (An earlier
version selected the newest *published* payload, which was the warm-up's
checkpoint; that dump was discarded and the gate re-ran with the measured
request's capture.) Together with the
canonical-sequence and cycle-count identity in the paired matrix, the acceptance
items for E11 at 64 decoded tokens are met. This comparison is cross-process (by
construction) and one prompt; continuation and longer generations remain
unverified.

## Live-session check (two turns, off/on)

The matrix covers single requests. This runs the stateful session API: create a
session, turn 1 (8,192-token code prompt, 64 greedy tokens), then turn 2 in the same
session with the assistant's turn-1 content and a follow-up, also 64 tokens. Each
arm is a fresh process; the on arm runs `async_eval` every 8 layers for the whole
session (287 attempts, 0 failures).

| Turn | off ms/token | on ms/token | Δ | Canonical tokens | Cached tokens |
| --- | ---: | ---: | ---: | :---: | ---: |
| 1 (cold) | 38.305 | 35.831 | **−6.459 %** | identical | 0 |
| 2 (continuation) | 31.888 | 29.609 | **−7.147 %** | identical | 9,005 |

The turn-2 published checkpoint is bit-identical: 283 slots at frontier 9,081 with
the same None/shape/dtype/sha256. The effect therefore also holds on a real
continuation turn, not only on the single-request matrix; each turn is still only
64 tokens. Evidence: `sessions.json` (raw arm receipts under
`artifacts/wp-e11-session/`; hashes in the summary).

## Longer generation (256 tokens)

The matrix and the live session use 64 tokens per generation. One measured
request per arm at 8K with `--generation 256`, a fresh process per arm:

| Arm | 256-token decode | Canonical | Checkpoint |
| --- | ---: | :---: | :---: |
| off | 36.986 ms/token | reference | reference |
| on | 35.102 ms/token | identical | identical |

Δ = **−5.094 %**; both arms have 107 verify cycles, the on arm attempted 1,115
`async_eval` calls with 0 failures, and the published checkpoint is bit-identical
in all 283 slots at frontier 8,438. Evidence: `long-generation.json` (raw receipts
under `artifacts/wp-e11-long/`; hashes in the summary).

## What it does not establish

- Continuation turns, other prompts, or a generation longer than 64 tokens from
  the changed checkpoint.
- Other prompts or a generation longer than 64 tokens; only the four code-corpus
  prompts at temperature 0 were run.
- The absolute gain on a real agent turn: the per-token effect is measured on
  64-token generations, and the first cycle/turn costs are not included.

## Reproduction

```sh
cd docs/performance-e11-pipeline
python3 run_e11.py            # fresh artifacts/wp-e11-runs/<UTC>/ directory, ~13 min
python3 run_e11.py --summarise-only --raw-dir ../../artifacts/wp-e11 --out results.json
python3 test_e11_summary.py   # 6 summary cases, no model
```

One model instance at a time. The tracked summary is derived from the raw
receipts; `sha256` of each receipt is in `results.json`.
