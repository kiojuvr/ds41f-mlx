# Measurement design for the next performance decision (2026-12-05)

**Status: predeclared design; the 10-pair variance study runs before any MLX
A/B.** The H2 edition (`flash-1017-sem-v2`) is the interim policy; the study
fixes the final statistic and repetition count in an H3 revision before the main
test. The current max−min rule is retired: `(max−min)/median` is a range, an
order statistic that tends to grow with the number of runs and is not a variance
estimate. It cannot be made smaller by adding repetitions.

## 1. What is measured

- One cold 32K prompt per run, measured decode rate = generated tokens /
  `trace.decode_s`, after a discarded short warm-up with a different prompt.
  The measured case must report `cached_tokens == 0`; the warm-up absorbs lazy
  compilation without warming the measured prefix.
- The 8K cold case is measured in the same run as a reference; the 32K is the
  decision case (H2).
- Each run is a fresh process with a normal model load, as in the bridge
  protocol. No source or benchmark change during the study.

## 2. Factors to separate

1. **Measurement order**: the 32K case measured after the 8K case (the bridge
   context) or first. The study balances 5 pairs of each order.
2. **Thermal and power state**: the run index, the elapsed time since the
   previous run, a fixed 30 s inter-run cooldown, `pmset -g therm` (CPU speed
   limit), `pmset -g batt` (AC/battery), and the model-load time are recorded,
   not inferred. If the CPU speed limit drops, the affected runs are identified
   rather than silently averaged.
3. **Generated token sequence**: the full `canonical_generated`, the MTP
   proposal/acceptance counts and the computed acceptance rate are recorded.
   Pairs 7–10 are run with a fixed request seed (`20261205`); their two runs
   test whether the server reproduces the same token sequence and whether the
   pair difference shrinks when the sequence is controlled. Pairs 1–6 keep the
   ordinary stochastic default.

## 3. A/A design

- 10 pairs (20 runs) of the **same production wheel**, AB/BA positions within a
  pair; the pair difference is the A/A noise at the decision workload.
- The pairs' two runs are consecutive, with the fixed cooldown; the case order
  is balanced by pair.
- The study is one-shot: no runs are added or dropped after inspecting the
  results. The analysis is fixed below.

## 4. Predeclared analysis and decision rule

- Per-pair difference: `d_i = (rate_{i,2} / rate_{i,1} − 1) × 100`.
- Statistic: the median of the pair differences and a 95 % bootstrap CI
  (10 000 resamples, fixed seed). The A/A stability is the CI width and the
  within/between-pair variance, not the range.
- The main-test adoption rule (to be fixed in H3 with the study's N):
  the candidate's paired median **≥ 3 %** and the **95 % CI lower bound > 0**,
  with the TTFT/peak guardrails and no invariant seam failure. The control
  spread is reported as a descriptive noise measure; it is not the threshold.
- The study's 10-pair A/A CI determines whether 5 pairs or 10 pairs are the
  final N. The N is fixed before the main test; the candidate data are not used
  to choose it.
- If the thermal/power or token-sequence analysis shows a systematic factor,
  the bridge protocol is changed **before** the main test (order balance,
  cooldown, seed policy), not after seeing the candidate.

## 5. Runs

`tools/run_variance_study.py` writes the design, then invokes
`tools/measure_variance.py` 20 times (fresh process per run) and
`tools/analyze_variance.py`. Raw runs and the design stay under
`.deploy/variance-<date>/`; the analysis is the evidence for the H3 revision.
