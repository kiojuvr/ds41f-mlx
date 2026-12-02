# E11 acceptance matrix — paired async_eval scheduling at 2K / 8K / 32K / 128K

**Measured 2026-12-01; implementation trial 2026-12-02.** E11 is the pipeline
change: evaluate the lazy graph every 8 layers so graph submission/encode
overlaps the GPU wait instead of preceding it. It changes scheduling only, so
its gate is that the token stream is unchanged while `decode_s` per token falls.
The paired matrix is **−4.98 % to −5.82 % per token** across 12/12 eligible
pairs, with identical canonical sequences, cycle counts and bit-identical
published checkpoints at all four contexts. The implementation trial then runs
the shipped code path — an injected `DecodePipeline` served through the
production application — and reproduces the effect end-to-end on the client
(−7.7 % per token, −6.6 % end-to-end on warm turns versus an A/B/A control).

Evidence: `results.json` (derived from the raw receipts by
`run_e11.py --summarise-only`), `trial.json` (the implementation trial, derived
by `trial.py --summarise-only`), the WP-1 driver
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
- **Slot/ring state at the common frontier: bit-identical at all four contexts**
  (283 slots each; see the next section), so the depth experiments' warning — a
  benign-looking scheduling change can still coincide with a state difference —
  is answered for this change at this coverage.
- **Live session and a longer generation: confirmed** (two turns, −6.46 % /
  −7.15 %; 256 tokens, −5.09 %; canonical and slots identical).
- **Implementation trial: the shipped code path is validated below** (production
  application, three arms, all 14 checks pass).
- **Production: enabled by default and deployed on 2026-12-02** (`0af0910`); the
  health snapshot after two real requests shows 315 evals with 0 failures.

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
construction) and one prompt; the continuation and 256-token checks below use
the same identity tools.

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

## Implementation trial (production path)

The matrix, session and generation checks above used the driver's in-process
intervention. This trial runs the change that would ship: `ds41f_mlx/serving/
decode_pipeline.py` plus one explicit injection point in `ProductionMTPBackend`.
`ds41f-serve` still constructs no pipeline, so Production's default is unchanged.

- **Candidate payload.** The working-tree wheel (built with
  `tools/build_execution_package.py`) installed into a copy of the production
  venv (`/Volumes/SDXC-512/ds41f-1017-e11`).
  `mtp_identity.inspect` passes with the same dependency identity as Production
  (`1c2c5c38…`) because the MTP manifest pins native payloads and dependency
  versions, not Python source; the two changed files' sha256 are recorded in
  `trial.json.candidate` and match the working tree.
- **Arms, one fresh process each (one model at a time):** off
  (`ProductionMTPBackend(runtime_config=cfg)`), on
  (`..., decode_pipeline=DecodePipeline(8)`), and control (the unchanged payload
  again, after on) — A/B/A, so order/page-cache/thermal drift is bounded instead
  of being read as an effect.
- **Requests per arm** (temperature 0): one first request of 64 tokens at
  2K/8K/32K/128K, the byte-identical request repeated (paired-prefix hit,
  `cached = prompt − 2`), one 256-token request from the warm 8K prefix, and a
  live two-turn stateful session at 8K. Client timings are the HTTP/SSE view;
  canonical tokens, cached tokens, verify cycles and server timings come from
  the settled serving trace.
- **Eligibility** is checked before any comparison: target prompt length ±2 %,
  `generated == requested`, warm requests cached `prompt − 2`, the 2K first
  request cached 0 (deeper first requests may reuse a 2,038-token corpus prefix
  published by the 2K request — the paired cache is real production behaviour),
  positive verify cycles, identical prompt tokens, canonical tokens, cached
  tokens and cycle counts across arms, the on arm's `async_eval` attempts > 0
  with 0 failures, and the off/control arms' attempts = 0.

| Label | prompt | cached | cycles | off ms/tok | control ms/tok | on ms/tok | on−off | on−control | control drift | off e2e s | on e2e s | e2e on−off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold-2k | 2,040 | 0 | 30 | 41.02 | 40.65 | 37.24 | −9.22 % | −8.38 % | −0.92 % | 10.55 | 10.02 | −5.04 % |
| warm-2k | 2,040 | 2,038 | 30 | 39.94 | 40.33 | 36.95 | −7.48 % | −8.37 % | +0.97 % | 2.77 | 2.56 | −7.80 % |
| cold-8k | 8,182 | 2,038 | 27 | 38.79 | 39.07 | 35.91 | −7.44 % | −8.11 % | +0.73 % | 17.07 | 16.51 | −3.28 % |
| warm-8k | 8,182 | 8,180 | 27 | 38.57 | 38.99 | 35.92 | −6.87 % | −7.89 % | +1.11 % | 2.68 | 2.50 | −6.82 % |
| cold-32k | 32,877 | 2,038 | 27 | 39.63 | 39.69 | 36.53 | −7.81 % | −7.95 % | +0.15 % | 46.56 | 44.86 | −3.65 % |
| warm-32k | 32,877 | 32,875 | 27 | 39.16 | 39.50 | 36.47 | −6.87 % | −7.68 % | +0.88 % | 2.79 | 2.62 | −6.13 % |
| cold-128k | 132,864 | 2,038 | 27 | 41.05 | 42.18 | 39.75 | −3.17 % | −5.76 % | +2.75 % | 170.11 | 168.75 | −0.80 % |
| warm-128k | 132,864 | 132,862 | 27 | 40.08 | 41.83 | 39.70 | −0.94 % | −5.09 % | +4.38 % | 2.98 | 2.93 | −1.62 % |
| warm-8k-long (256 tokens) | 8,182 | 8,180 | 97 | 34.05 | 34.91 | 32.79 | −3.71 % | −6.08 % | +2.52 % | 8.96 | 8.64 | −3.65 % |
| session-turn1 | 8,182 | 8,180 | 27 | 38.13 | 39.24 | 36.71 | −3.73 % | −6.45 % | +2.91 % | 2.67 | 2.56 | −3.91 % |
| session-turn2 (continuation) | 8,258 | 8,246 | 23 | 34.27 | 34.69 | 32.50 | −5.18 % | −6.31 % | +1.21 % | 2.58 | 2.46 | −4.77 % |

Drift = `(control − off) / off`; `on−off` and `on−control` use the same
convention. `on−control` is reported because the later run was the slower one.

- **Medians:** warm 64-token turns are **−6.87 % per token off→on and −7.68 %
  against the control**, and **−6.13 % / −6.59 % end-to-end**; the 256-token
  warm turn is −3.71 % / −6.08 %
  per token; the continuation turn is −5.18 % / −6.31 %. The verify-pass total
  (`backbone_ms` per chain) falls from 73.7–82.0 ms to 68.2–76.8 ms, i.e. −2.8 to
  −8.5 %, at every context, including 128K (−2.8 %) where the token-level
  `off → on` delta is masked by drift.
- **The control is why the trial does not read its own 128K outlier as a
  regression:** the control run (third) drifted −0.92 % to +4.38 % against the
  first off run, and the largest drift is exactly the 128K rows. The
  matrix (same process, alternating arms) remains the effect authority at
  −4.98 % for 128K; the trial's on−control and pass-total deltas agree with it.
- **Activation evidence:** the on arm attempted **2,150** `async_eval` calls with
  **0 failures** over 17,200 `Block` calls, all on the single inference thread
  `ds41f-recipe-infer_0`; every measured request attempted 140–505 evals. (The
  receipt's `installed` field is false there because the application's shutdown
  handler closes the backend — and uninstalls the patch — before the final save;
  the counters are unaffected.)
- **Eligibility:** all 14 checks pass; the raw receipts' sha256 are in
  `trial.json.raw`.

The trial is **not** an effect-size measurement: arms run sequentially, at
temperature 0 on code prompts, and the control only brackets the drift. What it
establishes is that the shipped code path activates on every decode pass, never
fails, changes no canonical/cached/cycle/prompt state, and moves the client's
warm-turn wait in the expected direction and magnitude through the production
application. Installing the candidate into the Production venv remains a
separate migration decision; the launcher's default stays off.

## Production deployment (2026-12-02)

The trial's injection point was merged to `master` and enabled by default in the
ordinary launcher (`0af0910`: `ds41f_mlx/serve.py` constructs
`DecodePipeline(8)`; `--no-decode-pipeline` is the explicit kill switch). The
wheel built from that commit was installed into `/Volumes/SDXC-512/ds41f-1017`
and the Runtime restarted on `127.0.0.1:8000`.

- Installed admission **PASS**, execution identity unchanged
  (`1c2c5c38…`), `glm_profile=native`, checkpoint/Recipe/native/dependencies
  identical; the deployed `decode_pipeline.py`/`production_mtp.py` bytes equal
  this trial's candidate (`trial.json.candidate`).
- `/health` now reports `decode_pipeline`; after two real 2,210-token requests
  (64 greedy tokens, paired hit on the second) it read
  `{interval: 8, installed: true, blocks: 2520, attempts: 315, failures: 0,
  threads: {ds41f-recipe-infer_0: 2520}}` — exactly five evals per 40-layer pass
  and no failure. Both responses were `200`, the second reported 2,208 cached
  tokens, and the content hash was identical.
- Rollback: external archive of the previous installed tree, verified against the
  installed RECORD, at
  `/Volumes/SDXC-512/ds41f-1017-0af0910-rollback-20261202T042825Z/`.
- Deployment record (retained, untracked):
  `artifacts/production-0af0910/report.md` with `evidence/`.

This is activation and correctness evidence on the production instance; the
effect remains the paired matrix and the three-arm trial above.

## What the evidence covers, and what it does not

- Covered: four code-corpus prompts at temperature 0 (2,040 / 8,182 / 32,877 /
  132,864 prompt tokens), 64 greedy tokens per request in the paired matrix,
  a two-turn stateful session, a 256-token generation, and the production-path
  implementation trial (first and paired-hit requests at the same contexts plus
  the live session, off/on/control).
- Not covered: stochastic sampling (temperature > 0 changes acceptance and the
  token stream, so canonical identity would no longer be the gate), other prompt
  families, concurrent sessions (`max_active_generations` is 1), and the GPU
  overlap itself, which host timers cannot observe.
- The absolute wall-clock gain on a turn depends on how much of that turn is
  decode: at 128K a cold turn is prefill-bound (169.7 s prefill against a 2.7 s
  decode), so a 5 % decode improvement is invisible end-to-end there. The
  production-path trial reports the two regimes separately.

## Reproduction

```sh
cd docs/performance-e11-pipeline
python3 run_e11.py            # fresh artifacts/wp-e11-runs/<UTC>/ directory, ~13 min
python3 run_e11.py --summarise-only --raw-dir ../../artifacts/wp-e11 --out results.json
python3 test_e11_summary.py   # 6 summary cases, no model
```

The implementation trial needs a candidate payload (a copy of the production
venv; nothing in Production is modified) and one model process at a time:

```sh
# from the repository root, once
python3 tools/build_execution_package.py --checkpoint-variant flash-1017 \
    --output artifacts/e11-trial/wheels
cp -a /Volumes/SDXC-512/ds41f-1017 /Volumes/SDXC-512/ds41f-1017-e11
uv pip install --python /Volumes/SDXC-512/ds41f-1017-e11/bin/python --no-deps \
    --reinstall artifacts/e11-trial/wheels/ds41f_mlx-*.whl

cd docs/performance-e11-pipeline
python3 trial.py --raw-dir ../../artifacts/wp-e11-trial --out trial.json   # off, on (~18 min)
python3 trial.py --arms control --raw-dir ../../artifacts/wp-e11-trial    # A/B/A control (~9 min)
python3 trial.py --summarise-only --raw-dir ../../artifacts/wp-e11-trial --out trial.json
python3 test_trial.py         # 16 summary cases, no model
```

`E11_CANDIDATE_PREFIX` points the trial at a different candidate venv.

One model instance at a time. The tracked summary is derived from the raw
receipts; `sha256` of each receipt is in `results.json`.
