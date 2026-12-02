# WP-2 G3 — the cap-4 policy at 2K / 8K / 32K / 128K

**Measured 2026-12-01.** Step 0 measured the policy at 8K only and found −4.42 %.
The G3 matrix repeats the same comparison on four prompt lengths from the same
corpus: it **reproduces the 8K win and finds a loss at the other three**.

Evidence: `results.json` (derived from the raw receipts by
`run_g3.py --summarise-only`), the unchanged WP-1 driver
`../../performance-wp1-decode-step/wp1_depth_sweep.py`, and the four raw receipts
`artifacts/wp2-g3/{2k,8k,32k,128k}.json` (untracked; hashes below).

## Method

- Production path in-process (`ProductionMTPBackend` + `create_app` +
  `TestClient`), one fresh process per context.
- Arms: `adaptive` (cap 3 = production `n_mtp_layers`) and `cap4` (the same
  controller with `_omlx_mtp_depth = 4`; it still returns `accepted + 1`, so only
  the ceiling moves). Both arms show `fixed: false` in every receipt.
- Per context: 3 repeats per arm, arms alternating, 128 greedy tokens, temperature
  0. The driver's warm-up publishes the paired frontier and every measured row
  restores it (`cached_tokens = prompt − 2` in all 24 measured rows).
- Prompt is the same code corpus scaled to the target length, so the 2K prompt is
  a prefix of the 8K prompt; all comparisons are **within a context**, never
  across lengths.
- Measured with `/Volumes/SDXC-512/ds41f-1017/bin/python -I`, the installed
  payload the Runtime runs (WP-1 README).
- Checks before any number is used, all derived from the receipt plus the run
  metadata: the metadata records a **finished** run that exited 0 and did not time
  out (a `running` entry means an interrupted rerun); both arms are present and
  adaptive (`fixed: false`) with the **requested caps 3 and 4**; the procedure ran
  3 repeats and each arm has exactly 3 runs; the receipt **targeted the label's
  prompt length** and generated **128 tokens in every row and canonical list**;
  every measured row has `verify_captures == verify_cycles > 0`,
  `cached_tokens = prompt_tokens − 2` and finite numeric fields with
  `decode_ms_per_token > 0` (the delta divides by its median; a null `mean_rows`
  or zero time excludes that context by name and the others still summarise);
  and one canonical sequence across arms and repeats. All four contexts pass every
  check. A failed, timed-out or still-running run is ineligible even if a complete
  receipt from an earlier attempt is still on disk; an unreadable (half-written),
  non-object (`{}`, `[]`) or malformed receipt sinks only its own context, and the
  identity is taken from parsed receipts only so it cannot break the summary.
- Peak RSS is sampled from the context process every 1.5 s. It is a
  **per-context process peak**, not a cap-4-versus-cap-3 memory delta.

## Result

| Context | Prompt tokens | cap 3 ms/token (tok/s) | cap 4 ms/token (tok/s) | Δ | Rows 3/4 | Settled/pass 3/4 | Cycles 3/4 | Accepted drafts 3/4 | Output identical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2K | 2,040 | 38.770 (25.79) | 39.648 (25.22) | **+2.27 %** | 3.069 / 3.190 | 2.207 / 2.207 | 58 / 58 | 68 / 68 | yes |
| **8K** | 8,182 | 36.020 (27.76) | **34.380 (29.09)** | **−4.55 %** | 3.360 / 3.778 | 2.560 / 2.844 | 50 / 45 | 76 / 81 | yes |
| 32K | 32,877 | 34.616 (28.89) | 35.121 (28.47) | **+1.46 %** | 3.362 / 3.652 | 2.723 / 2.783 | 47 / 46 | 79 / 80 | yes |
| 128K | 132,864 | 41.664 (24.00) | 44.038 (22.71) | **+5.70 %** | 3.107 / 3.186 | 2.286 / 2.169 | 56 / 59 | 70 / 67 | yes |

Δ is the median cap-4 time per token against the median cap-3 time on the same
prompt; a positive Δ is slower. Within-arm repeat spread is 0.06–0.18 ms at every
context, so the sign at each context is not repeat noise (the smallest measured
difference, +0.505 ms at 32K, is about three times the largest spread). Absolute
ms/token moves ~1 % between processes (8K adaptive: 35.61 in step 0, 35.87 in
WP-1, 36.02 here), so only the within-process arm difference is compared. Peak
RSS 19.1 / 19.7 / 31.5 / 56.5 GB for the four context processes; total wall
16.1 min.

## Mechanism: the fourth draft's acceptance decides the sign

The cap only changes cycles in which the controller would already draft 3: with
cap 4 it may draft a fourth row. Whether that pays is what the extra drafts buy,
measured as accepted drafts and settled tokens per cycle.

- **2K** — 7 more drafts, the same accepted total (68) and the same 58 cycles:
  +0.88 ms/token. The extra row bought no net token.
- **8K** — 7 more drafts, 5 fewer cycles and 5 more accepted drafts:
  −1.64 ms/token. The fourth draft converted.
- **32K** — 11 more drafts, one fewer cycle and one more accepted draft:
  +0.51 ms/token. It almost pays for itself, but the pass grows 2.7 ms.
- **128K** — 11 more drafts, 3 more cycles and 3 **fewer** accepted drafts:
  +2.37 ms/token. Acceptance fell, not merely failed to rise. The canonical
  sequences are identical, so the target's tokens are unchanged; the difference
  must be in the proposals the drafter makes at the wider block. That is
  consistent with the pinned controller's own note that the V4.1 quantized
  backbone rounds differently at different row counts
  (`omlx/patches/deepseek_v41/mtp.py`).

## What it means

1. **The cap-4 policy is not a global win.** On the same corpus and decode length
   it is 4.55 % faster at 8K and slower at 2K (+2.27 %), 32K (+1.46 %) and 128K
   (+5.70 %). Step 0's −4.42 % is reproduced (−4.55 %) but it is the only context
   of the four where the policy helps.
2. **The production cap 3 is the better default for the long-context workload** on
   this evidence. A blanket raise would regress 32K and 128K.
3. **Output identity held in all four contexts**: 128 tokens at each length, six
   measured requests per context, one sequence per context. This is a stronger
   identity statement than step 0's single length, but still one prompt per length,
   temperature 0.
4. **The measured depth/width space is small and non-monotonic.** WP-1's fixed
   width-4 arm (a different policy: 4 drafts every cycle) measured −6.97 %/−3.48 %
   against the adaptive arm at 8K/32K; its absolute values are in the
   [WP-1 table](../../performance-wp1-decode-step/README.md) and are deliberately not
   repeated here, so the two reports cannot drift. Cap 4 measured 34.380/35.121 ms
   per token at 8K/32K in this run, so it is *not* the fixed-width policy. Fixed
   width 4 is unmeasured at 2K and 128K, so it is a candidate for a separate matrix,
   not a recommendation. Width tuning spans roughly 33–43 ms per token across the
   measured arms — a few percent, with the sign set by the workload.
5. **Consequence for the roadmap:** "raise the cap" moves from a top opportunity to
   **rejected as a blanket change**; cap 3 stays, and any width change needs an
   acceptance-conditioned design plus the same per-context identity check.

## What this does not establish

- **Slot/ring state at the common frontier.** Only the canonical token list is
  compared. A continuation turn restored from the cap-4 checkpoint was not run.
- **Other prompts, tasks and temperatures.** One code-corpus prompt per length at
  temperature 0. The sign can differ across lengths and prompts — 8K versus 128K
  already do — and these four points cannot separate the two factors.
- **Why 128K loses acceptance.** The proposals themselves were not captured; the
  claim is only that accepted drafts fell while the output stayed identical.
- **Memory.** The peak-RSS numbers are per context process and do not separate the
  two arms.

## Reproduction

```sh
cd docs/performance-wp2-depth-cap/g3
python3 run_g3.py
#   measures into a fresh artifacts/wp2-g3-runs/<UTC stamp>/ directory, prints the
#   table, and writes no file outside that directory (the runner itself is stdlib;
#   it launches the driver with /Volumes/SDXC-512/ds41f-1017/bin/python -I)

python3 run_g3.py --summarise-only --raw-dir ../../../artifacts/wp2-g3 --out results.json
#   rebuilds the tracked summary from the recorded receipts; writing a file is
#   only done when --out names one

python3 test_g3_summary.py
#   26 cases: failed/timed-out/running runs, an interrupted --force rerun,
#   wrong caps, short repeats, short generation, wrong target, off-edge cache,
#   a null mean_rows, zero time or malformed arms_applied beside a valid
#   context, a broken/`{}`/`[]` receipt beside a valid one, corrupt/partial
#   metadata, and legacy metadata without `status`
```

A measurement run refuses a directory that already holds receipts (`--force` is
the explicit override), writes a `running` entry to `<raw-dir>/run-meta.json`
**before** each child starts and replaces it with the exit code, timeout flag,
wall time and peak RSS when the context finishes. The file is written through a
same-directory temp file and `os.replace`, so a reader interrupted mid-update sees
the previous or the new complete record; an unreadable metadata file is reported
and makes every context ineligible instead of aborting. Every table value is
derived from the raw receipts through the same `summarise()` — no number is typed
in by hand.

## Raw evidence hashes

| File | SHA-256 |
| --- | --- |
| `artifacts/wp2-g3/2k.json` | `f78b3e59a92bfee9ce4c426ec2412d01e510cb60778d5691479c2ef57ca34d06` |
| `artifacts/wp2-g3/8k.json` | `821f6f500dc1bc07c07d52c84df0a226273a63fbaf2da4e4623ab0bb3069d25a` |
| `artifacts/wp2-g3/32k.json` | `1921f48672a0de442fa0ab981bb4eab512586dbaa4a36872335c1d5806105158` |
| `artifacts/wp2-g3/128k.json` | `a666b4d0301106dc275891ff42ef981317dfcd256d62187ab6a550edc2cc7a4d` |
