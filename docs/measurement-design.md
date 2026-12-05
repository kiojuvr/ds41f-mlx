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
   Four pairs use a fixed request seed (`20261205`); their two runs test whether
   the server reproduces the same token sequence and whether the pair difference
   shrinks when the sequence is controlled. The other six pairs keep the ordinary
   stochastic default.

## 3. A/A design

- 10 pairs (20 runs) of the **same production wheel**, AB/BA positions within a
  pair; the pair difference is the A/A noise at the decision workload.
- The pairs' two runs are consecutive, with the fixed cooldown.
- Allocation (order and seed are not confounded):

| pair | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order | 8K-first | 8K-first | 8K-first | 8K-first | 8K-first | 32K-first | 32K-first | 32K-first | 32K-first | 32K-first |
| seed | — | fixed | — | fixed | — | — | fixed | — | fixed | — |

  Two seeded pairs per order; two seeded pairs in each half (pairs 2,4 and 7,9).
- The study is one-shot: no runs are added or dropped after inspecting the
  results. The analysis is fixed below.
- The harness mirrors `tools/bench_public_mtp.py`: `config()` and `inspect()`
  run before the `ds41f_mlx.serving` imports. A single smoke run must complete
  before the 20-run study; the failed 2026-12-05 attempt (six runs stopped at
  `inspect()`: `non-installed executable origin: transformers`) is discarded.

## 4. Predeclared analysis and decision rule

- Per-pair difference: `d_i = (rate_{i,2} / rate_{i,1} − 1) × 100`.
- Statistic: the median of the pair differences and a 95 % bootstrap CI
  (10 000 resamples, fixed seed). The A/A stability is the CI width and the
  within/between-pair variance, not the range.
- The main-test adoption rule is fixed now, before seeing any A/A or candidate
  data: **10 pairs**, the candidate's paired median **≥ 3 %** and the **95 % CI
  lower bound > 0**, with the TTFT/peak guardrails and no invariant seam
  failure. The control spread is reported as a descriptive noise measure; it is
  not the threshold. Five-pair bootstrap CIs are too unstable for this
  decision, so the number of pairs is not chosen from the A/A.
- The study's 10-pair A/A CI is reported as a stability measure (how well the
  bridge protocol resolves the predeclared 3 % effect), not as a selector of N.
- The H3 edition (`flash-1017-sem-v3`) records this rule: 32K primary, 8K/128K
  reference, 10 pairs, paired median + 95 % bootstrap CI, median ≥ 3 %, CI
  lower > 0, control spread descriptive.
- If the thermal/power or token-sequence analysis shows a systematic factor,
  the bridge protocol is changed **before** the main test (order balance,
  cooldown, seed policy), not after seeing the candidate.

## 5. Smoke first

1. One smoke run: `measure_variance.py` completes 8K and 32K cold with
   `cached_tokens == 0` and the serving imports after `inspect()`.
2. Only then `tools/run_variance_study.py` writes the design and invokes
   `measure_variance.py` 20 times (fresh process per run), followed by
   `tools/analyze_variance.py`. Raw runs and the design stay under
   `.deploy/variance-<date>/`; the analysis is the evidence for the H3 revision.

The MLX candidate build and semantic gates can proceed on a separate host; they
must not run on the measurement host during the A/A, because CPU/compiler load
would contaminate the thermal and order analysis.


## H4 revision — upstream-evidence acceptance (2026-12-05)

The every-change bridge is retired. The acceptance path is:

1. **Correctness/execution gates (mandatory):** 1017 MTP gate, index gate,
   conformance, execution identity, wheel/install record, 30 seams.
2. **Upstream performance evidence:** the PR/commit benchmark is the primary
   performance evidence; record the commit, hardware, model, workload and
   effect. Do not re-derive it locally.
3. **Applicability review:** does the changed path run on M3 Ultra and in the
   ds41f-mlx MTP path? Check the Metal allocator/command-buffer functions, the
   oMLX overlays, the Flash-1017 shapes/dtypes, and the upstream hardware and
   feature gates (for example M5-only NAX paths do not transfer).
4. **Local smoke:** one 8K/32K cold run with the warm-up and install record;
   reject a large decode or peak-memory regression. The smoke is not an
   adoption measurement.
5. **Full bridge (exception only):** platform/version updates, changes without
   upstream performance evidence, contested or high-risk changes. Then the
   predeclared 5-pair 32K fixed-seed paired median ≥ 3 % + 95 % CI lower > 0
   rule applies.

The A/A variance study remains a one-time calibration of the smoke/exception
noise; it does not gate every change.


## H5 — upstream tracking and proportional verification (2026-12-05)

This supersedes the H4 acceptance wording.

- **Adoption reason:** following the latest upstream is legitimate by itself.
  A performance improvement proof is not a normal adoption condition, and
  missing performance evidence is not a rejection reason.
- **Verification:** per change, run the checks proportional to the impact (the
  touched subsystem, official semantics, execution identity). The **final
  combined configuration** runs the comprehensive verification: the 1017 MTP
  gate, index, conformance, execution identity, wheel/install record and the 30
  seams.
- **Smoke:** one 8K/32K cold run with the warm-up and install record. It looks
  only for obvious anomalies: non-completion, OOM/crash, abnormal peak memory, a
  severe slowdown, or MTP/cache malfunction. Percent-level differences are
  recorded, not judged.
- **Performance measurement is diagnostic:** the full bridge is run only to
  answer a specific question or anomaly, never as an adoption condition.
- **Unmerged performance PRs:** if the local measurement cost is not justified,
  wait for the upstream merge instead of maintaining a local patch.
- **Foundation growth:** extend the acceptance tooling only when an actual
  change requires it.


## A/A study result (2026-12-05, 20 runs / 10 pairs)

- **32K paired deltas:** median +0.354 %, 95 % CI [−0.549, +1.580], width
  2.129 %. Same-code bias is negligible and the predeclared 3 % effect is
  resolvable with 10 pairs.
- **8K paired deltas:** median +0.253 %, CI [−6.059, +1.448], width 7.507 %.
  The 8K is unsuitable for percent-level decisions; it remains the smoke case.
- **First 5 vs all 10 32K pairs:** CI width 8.981 % vs 2.129 %. Five pairs are
  too unstable; the diagnostic uses 10 pairs.
- **Fixed seed:** all four seeded pairs reproduced the identical token sequence
  (`tokens_equal = True`) and the same acceptance (0.607). Stochastic pairs had
  varied token sequences and a wider delta spread (down to −5.89 %). The fixed
  seed is the correct control for the diagnostic; it does not change the
  official route semantics.
- **Order/thermal:** 32K-first pairs were slightly faster in this session
  (median 27.39 vs 26.91 tok/s); no thermal warning was recorded and the host
  stayed on AC. The first-half outliers (−5.89 %, +3.09 %) carried most of the
  5-pair instability.
- Conclusion: the **diagnostic**, when a specific performance question is asked,
  is 10 pairs at 32K with the fixed seed, paired median + 95 % CI. It is not an
  adoption condition (H5). The one-run 8K/32K smoke remains anomaly-only.


### H5 checker alignment (2026-12-05)

The adoption checker now accepts the H5 current-arm change on the pinned upstream
commit, the combined verification with a conforming H5 conformance receipt, and
the 8K/32K smoke receipt. The bridge is not required; `bridge.status` may be
`not_measured` and the historical 2026-12-04 bridge remains historical evidence.
