# WP-2 — adaptive cap 3 versus adaptive cap 4

**Measured 2026-12-01.** Step 0 measured the policy at 8K. The G3 matrix
([g3/README.md](g3/README.md)) then repeated the same comparison at 2K, 32K and
128K, and the policy **does not generalise**: it is 4.55 % faster per token at 8K
and slower at the other three lengths. The step-0 result stands as the 8K value;
the recommendation changes.

Evidence: `results.json` and raw run `artifacts/wp2-depth-cap.json` for step 0;
[`g3/results.json`](g3/results.json) and raw runs `artifacts/wp2-g3/*.json` for
the matrix. Driver: `../performance-wp1-decode-step/wp1_depth_sweep.py` (arms
`adaptive` and `cap4`; unchanged between the two runs).

## Step 0 — the same input at 8K

- Production path in-process (`ProductionMTPBackend` + `create_app` + `TestClient`),
  8,182 prepared prompt tokens, 128 greedy tokens, 3 repeats per arm, alternating
  arms so each restore starts from the same paired frontier.
- `adaptive` = cap 3, which is the production `n_mtp_layers`.
- `cap4` = the same controller with `_omlx_mtp_depth = 4`; it still returns
  `accepted + 1` and only the ceiling moves.

| Arm | ms/token | tok/s | Rows/pass | Settled/pass | Accepts/cycle | Pass (ms) | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cap 3 (production) | 35.61 | 28.08 | 3.36 | 2.560 | 1.52 | 79.1 | — |
| **cap 4** | **34.04** | **29.38** | 3.78 | 2.844 | 1.80 | 83.6 | **−4.42 %** |

The two arms produce the identical 128-token canonical sequence, each arm is
stable across its three repeats, and the run has a single distinct sequence
across arms. So the policy change is output-preserving on this workload.

## G3 — the same policy at four lengths

| Context | Prompt tokens | cap 3 ms/token | cap 4 ms/token | Δ |
| --- | ---: | ---: | ---: | ---: |
| 2K | 2,040 | 38.770 | 39.648 | **+2.27 %** |
| 8K | 8,182 | 36.020 | **34.380** | **−4.55 %** |
| 32K | 32,877 | 34.616 | 35.121 | **+1.46 %** |
| 128K | 132,864 | 41.664 | 44.038 | **+5.70 %** |

Every context passes the validity checks (both arms `fixed: false`,
`verify_captures == verify_cycles > 0` in every measured row, one cache condition,
one generated length) and every context produces a single identical 128-token
canonical sequence across arms and repeats. The 8K value reproduces step 0
(−4.55 % vs −4.42 % in a different process).

The mechanism is what the extra drafts buy: the cap only adds rows in cycles
where the controller would already draft 3. At 2K they bought no net accepted
token (68 → 68), at 32K one (79 → 80), and at 128K acceptance *fell* (70 → 67)
while cycles rose by 3 — even though the output stayed identical. The difference
must be in the proposals at the wider block, not in the target's choice. Full
tables and the per-context checks are in [`g3/README.md`](g3/README.md).

## Fixed width 4 — the other depth policy at the two extremes

WP-1 measured a fixed width 4 at 8K/32K (−6.97 %/−3.48 % against cap 3). The
complementary report ([fixed-width/README.md](fixed-width/README.md)) measures the
two extremes with the same driver and the same identity check: **+2.68 % at 2K and
+9.50 % at 128K**, with identical 128-token output at both. So fixed 4 wins only
at 8K/32K and loses at both ends, while the adaptive cap-4 policy wins only at 8K.

| Context | 2K | 8K | 32K | 128K |
| --- | ---: | ---: | ---: | ---: |
| fixed 4 vs cap 3 | **+2.68 %** | **−6.97 %** | **−3.48 %** | **+9.50 %** |
| adaptive cap 4 vs cap 3 | +2.27 % | −4.55 % | +1.46 % | +5.70 % |

**No single width policy wins everywhere**, and cap 3 is the only one that is
never much worse. The depth dimension is closed for policy purposes; the
production cap 3 stays, and the 8K/32K fixed-width wins are a per-workload tuning
fact, not a deployable policy.

## What it means for the roadmap

- **Rejected as a blanket change.** A raise would be −4.55 % at 8K and +2.27 % /
  +1.46 % / +5.70 % slower at 2K / 32K / 128K. The production cap 3 is the better
  default for the long-context workload, which is the workload this project exists
  to serve.
- **The 8K win is real but prompt-specific.** What sets the sign is whether the
  fourth draft converts (the depth-4 acceptance rate); these four points cannot
  separate context length from prompt as the cause, and 8K versus 128K already
  disagree. Any width change therefore needs either a per-workload measurement or
  an acceptance-conditioned controller, not a constant cap.
- **Do not read the step-0 number as a session effect.** −4.42 %/−4.55 % is one
  context and one prompt. It sits below submission scheduling (−5.25 %), copy
  elimination (−8.3 % on eligible turns) and the cold-prefill boundary (26.7 %), and
  above nothing measured at another context.
- **The width space is small and non-monotonic.** WP-1's fixed width-4 arm
  (4 drafts every cycle, a different policy) measured −6.97 %/−3.48 % against the
  adaptive arm at 8K/32K (absolute values in the WP-1 table, not repeated here).
  Cap 4 is a different policy — 34.380/35.121 ms per token at 8K/32K in this run —
  so the fixed arm's win does not transfer to the cap change. Fixed 4 is unmeasured
  at 2K and 128K; it is a candidate for its own matrix, not a recommendation.

## What this does not establish

- **Slot/ring state at the common frontier.** Only the canonical token list is
  compared; no slot/ring dump and no continuation turn from the cap-4 checkpoint.
- **Other prompts, tasks and temperatures.** One code-corpus prompt per length at
  temperature 0. The sign differs across these points (2K versus 8K), and the four
  lengths confound prompt with context, so neither is established as the cause.
- **Why 128K loses acceptance.** The draft proposals themselves were not captured.
- **Memory.** Peak RSS is per context process in G3 (19.1 / 19.7 / 31.5 / 56.5 GB)
  and does not separate the two arms.
