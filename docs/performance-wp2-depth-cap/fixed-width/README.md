# WP-2 — fixed width 4 at 2K and 128K

**Measured 2026-12-01.** WP-1 measured a fixed width 4 at 8K (−6.97 % per token
against the adaptive cap-3 policy) and 32K (−3.48 %), but not at the two
extremes. This extends the depth matrix there: **fixed 4 loses at both**, so the
depth dimension now has a measured sign at all four lengths and no single width
policy wins everywhere.

Evidence: `results.json` (derived from the raw receipts by
`run_fixed.py --summarise-only`), the unchanged WP-1 driver
`../../performance-wp1-decode-step/wp1_depth_sweep.py`, and the raw receipts
`artifacts/wp2-fixed4/{2k,128k}.json` (untracked; hashes below). The runner
imports its hardened helpers (`measure`, metadata, receipt validation) from
`../g3/run_g3.py`.

## Method

- Production path in-process (`ProductionMTPBackend` + `create_app` +
  `TestClient`), one fresh process per context.
- Arms: `adaptive` (cap 3 = production `n_mtp_layers`, not fixed) and `4` (fixed
  width 4: four drafts every cycle, `fixed: true`). Both carry the requested
  width and flag in the receipt.
- Per context: 3 repeats per arm, arms alternating, 128 greedy tokens, temperature
  0; the driver's warm-up publishes the paired frontier and every measured row
  restores it (`cached_tokens = prompt − 2`).
- Checks before any number is used: the run finished with exit 0 and no timeout;
  the arm specifications are 3-draft adaptive and 4-draft fixed; 3 repeats and 3
  runs per arm; the receipt targeted the label's prompt length and generated 128
  tokens in every row; every row has `verify_captures == verify_cycles > 0`,
  `cached_tokens = prompt_tokens − 2` and finite numeric fields with
  `decode_ms_per_token > 0`; one canonical sequence across arms and repeats.
  Both contexts pass. A malformed or non-object receipt (`{}`, `[]`) excludes
  only its own context, and the identity is taken from parsed receipts only.
- The 8K/32K values in the discussion are WP-1's, measured in its own process and
  procedure; this report does not re-run them. Absolute ms/token moves ~1 %
  between processes, so only within-process deltas are compared.

## Result

| Context | Prompt tokens | adaptive ms/token (tok/s) | fixed 4 ms/token (tok/s) | Δ | Rows 3/4 | Settled/pass 3/4 | Cycles 3/4 | Pass (ms) 3/4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 2,040 | 38.754 (25.80) | 39.792 (25.13) | **+2.68 %** | 3.069 / 5.000 | 2.207 / 2.844 | 58 / 45 | 75.37 / 97.79 |
| 128K | 132,864 | 42.145 (23.73) | 46.150 (21.67) | **+9.50 %** | 3.107 / 5.000 | 2.286 / 2.723 | 56 / 47 | 77.52 / 99.59 |

Both contexts produce one identical 128-token canonical sequence across arms and
repeats. The fixed arm always drafts four (rows 5.0), so its pass is ~29 % more
expensive at both lengths; it settles more tokens per pass (2.844 vs 2.207 at
2K, 2.723 vs 2.286 at 128K) and needs fewer cycles, but the extra row costs more
than the extra settled tokens at both extremes.

## The four-context depth picture

Fixed width 4 versus the adaptive cap-3 policy, all four lengths, from
output-identical measurements (8K/32K are WP-1, 2K/128K are this report):

| Context | 2K | 8K | 32K | 128K |
| --- | ---: | ---: | ---: | ---: |
| fixed 4 vs cap 3 | **+2.68 %** | **−6.97 %** | **−3.48 %** | **+9.50 %** |
| adaptive cap 4 vs cap 3 (G3) | +2.27 % | −4.55 % | +1.46 % | +5.70 % |

- **No single width policy wins everywhere.** Fixed 4 wins only at 8K/32K; the
  adaptive cap-4 policy wins only at 8K. The production cap-3 policy is the only
  one that is never much worse, and it is the best of the three at 2K and 128K.
- **The two width policies disagree at 32K**: fixed 4 is −3.48 % while adaptive
  cap 4 is +1.46 %. A stable width and a raised ceiling are not the same change;
  the trajectory matters, not just the mean row count.
- **The sign tracks marginal value, not context.** Fixed 4's extra rows buy
  0.64 settled tokens per pass at 2K (2.844 − 2.207) and 0.44 at 128K, while the
  pass grows ~22 ms; that nets out negative in both. At 8K/32K the same policy
  nets out positive. The measured space is therefore a per-workload tuning
  question with no constant answer.

## What it means for the roadmap

- **The depth dimension is closed for policy purposes.** Raising the ceiling
  (WP-2 G3) and fixing the width (this report) are both measured at 2K/8K/32K/128K
  and neither is a consistent win. The production cap 3 stays; the 8K/32K fixed
  wins are recorded as a per-workload tuning fact, not a deployable policy.
- **No "fixed width 4 above 8K" policy is supported.** It would win at 8K/32K and
  lose 9.5 % at 128K, which is the long-context workload this project targets.
- The remaining decode levers are the measured copy path (incidence), per-pass
  host work (WP-3) and the sub-8,322 cone (exactness-gated), in the roadmap's
  §1.2b order.

## What this does not establish

- **Slot/ring state at the common frontier.** Only the canonical token list is
  compared; no continuation turn was run from the fixed-4 checkpoint.
- **Other prompts and temperatures.** One code-corpus prompt per length at
  temperature 0.
- **A full four-context re-run in one process.** 8K/32K are WP-1's numbers; the
  deltas are within-process in each run but the two runs are separate processes.
- **Memory.** Peak RSS was 19.1 GB (2K) and 56.5 GB (128K) per context process;
  it does not separate the two arms.

## Reproduction

```sh
cd docs/performance-wp2-depth-cap/fixed-width
python3 run_fixed.py
#   measures 2k and 128k into a fresh artifacts/wp2-fixed4-runs/<UTC>/ directory
python3 run_fixed.py --summarise-only --raw-dir ../../../artifacts/wp2-fixed4 --out results.json
#   rebuilds the tracked summary from the recorded receipts
python3 test_fixed_summary.py
#   11 cases: arm flags/widths, sequences, failed/running runs, malformed/
#   non-object receipts, zero time, and a null mean_rows beside a valid context
```

`run_fixed.py` reuses the G3 runner's hardened helpers: fresh output directory by
default, `running` metadata written before each child, atomic metadata updates,
and per-context exclusion of failed, timed-out, unreadable or malformed
receipts. A summary is only written when `--out` names a path.

## Raw evidence hashes

| File | SHA-256 |
| --- | --- |
| `artifacts/wp2-fixed4/2k.json` | `ca8bc8999473b478…` (full value in `results.json`) |
| `artifacts/wp2-fixed4/128k.json` | `4ee9004a20938679…` (full value in `results.json`) |
