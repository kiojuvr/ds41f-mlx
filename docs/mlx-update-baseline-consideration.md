# MLX updates and the three baselines — consideration (2026-12-04)

**Status: historical analysis (2026-12-04).** The H5 upstream-tracking policy
(`flash-1017-sem-v5`) superseded this note's recommendation on 2026-12-05, and
the MLX main-HEAD arm `prod-2026-12-05-mlx0325` was adopted under H5 — see the
[upgrade record](mlx-upgrade-0.32.5.md). The analysis below, including its "do
not update on the current evidence" reading, is retained as the reasoning under
the policy in force at the time; it is not the current decision. At the time
Production was MLX 0.32.2 / mlx-metal 0.32.2 / mlx-lm
`0.31.4.dev132+g94cdcae13`, oMLX 0.7.0 with the five ordered overlays, and the
execution ledger's current arm was `prod-2026-12-03-capacity-freeze`. This note
answers one question: **what moves when MLX moves, and what evidence decides the
update?**

The short answer: the semantic edition does **not** move. The semantic edition
already classifies `mlx-version`, `mlx-metal-version`, `mlx-lm-revision`,
`omlx-version`, `omlx-overlay`, `native-kernel-build`, `compiler-or-toolchain`,
`host-os-or-hardware` and `performance-result` as non-triggers. The execution
baseline must be re-certified against the same edition, and the performance
baseline must be re-bridged and re-published as a new series. An MLX update is an
**execution-baseline event**, not a semantic-edition event.

## 1. Why the edition does not move

The edition's `change_triggers` are the official checkpoint revision, the
official reference revision, a reviewed DeepInfer semantics change, a Recipe
contract change and an official API/protocol semantics change. An MLX/oMLX
version, overlay, native build or compiler change is explicitly a non-trigger.
The edition's own boundary statement is the governing one:

> The edition does not make MLX, oMLX, the overlay order, native kernels, the
> compiler or any performance value part of the semantic requirement. The
> ledger's current arm is the comparison point for the next update, not an
> authority.

So the following stay fixed across an MLX update:

- the edition file and its hash
  `95ab49f912d22de2d2213351f9dcdb53fb99c7c112623c09317e47f33a7d612c`;
- the Flash-1017 checkpoint, tokenizer and official reference (`model.py`
  `e5decd76...`);
- the numerical contract (`flash-1017-pre-woa-fp8-v1`), the finite-code FP8
  decoding and the reserved-code compatibility pin (`0x7f/0xff` → ±480);
- the 30 required seams, their fixture oracles and their predeclared
  tolerances;
- the adoption policy and the decision rules.

An MLX update therefore cannot be absorbed by editing the edition, re-pinning a
fixture or widening a tolerance. If a bounded seam fails, the candidate is
localized and rejected or reworked; an oracle revision is a controlled exception
only when the **official reference** was wrong, never because a platform change
made the runtime disagree with it.

## 2. What moves

| Item | Current (arm A) | On an MLX update |
| --- | --- | --- |
| Semantic edition hash | `95ab49f9…` | **unchanged** (non-trigger) |
| Official checkpoint / reference | Flash-1017 / `e5decd76…` | unchanged |
| Execution identity | `1c2c5c385e9a…` | **new**: the manifest's `dependencies` and native `payloads` change |
| ds41f wheel / manifest | `2f31bcd9…` / `ccb395d0…` | rebuilt: same sources for the platform-only arm, new manifest for the new pins |
| oMLX wheel / head | `935d8cec…` / `e53419fb…` | same code for the platform-only arm; a new wheel/head if an overlay must be re-derived |
| Dependency lock | `mlx==0.32.2`, `mlx-metal==0.32.2`, `mlx-lm @ 94cdcae13` | old while A is current; **new only after adoption** |
| Conformance receipt | `candidate-7a0ecbc` (30/30, same edition hash) | a new receipt for the new candidate; the edition hash is still `95ab49f9…` |
| Ledger current arm | `prod-2026-12-03-capacity-freeze` | unchanged until the decision; then the new arm replaces it and A is retired |
| Performance series | 2026-11-30 measured, 2026-12-03 published, 2026-12-04 bridge | a new series for the new arm; every old series is retained |
| Published benchmark | 2026-12-03 external campaign | does not transfer; a new campaign is needed before quoting new figures |

The identity change is not cosmetic. The installed manifest pins the exact
dependency versions (including `mlx`, `mlx-metal`, `mlx-lm` and `omlx`) and the
native `.so`/`.dylib`/`.metallib` payload hashes; `mtp_identity.inspect` includes
those in the identity digest, and `execution_identity.check_installed_packages`
compares every pinned version at admission. A wheel built against MLX 0.32.2
**will refuse** a different MLX at admission. That is why the update is an
admission event, not an in-place dependency swap.

### The platform-only arm is a rebuild, not the old wheel

The policy's B arm ("new platform, old code") therefore cannot be the current
wheel as-is. It is the **same executable sources rebuilt against the new
platform**, so that the new manifest pins the new versions. The single changed
variable is the platform; the manifest rebuild is its consequence. This is the
same packaging distinction the 2026-12-04 bridge recorded for a manifest-only
rebuild, except that the dependency change also changes the identity.

If only the platform changes, the bridge is **A/B** and B is the adoption
candidate: it must be `adoption_eligible`, and its performance is judged by
`B−A`. If the update also requires code changes (for example a re-derived
overlay), the bridge is **A/B/C**: B is the platform-only control, C is the
adoption candidate, and the report carries `B−A` (platform), `C−B` (code) and
`C−A` (realized). If the current oMLX/overlay code cannot run on the new
platform, B is unavailable; record the compatibility blocker and do not present
A/C as a clean platform measurement.

## 3. Numerical risk surface

The required set is 19 bounded, 4 invariant, 3 exact, 3 specified and 1
distributional seam (18 of the bounded seams are official-reference fixture
consumers; the nineteenth is the actual production MTP layer-24 MoE output).

| Group | Seams | What an MLX update can move | Response to a failure |
| --- | --- | --- | --- |
| Exact | `checkpoint-inventory`, `tokenizer-serialization`, `fp8-finite-code-decoding` | checkpoint/tokenizer should not move; the FP8 decoder is the version-sensitive one | localize; an MLX decoder change is the likely cause |
| Specified | `pre-woa-act-quant`, `hc-sinkhorn-order`, `indexer-index-k-publication` | arithmetic order, activation quantization, Sinkhorn order, source publication | bit-for-bit gates; no tolerance change |
| Compatibility | `fp8-reserved-code-mapping` (optional) | upstream MLX maps `0x7f/0xff` to NaN while the pin maps to ±480 | carry the pin; changing it is an edition review |
| Bounded | 18 `fixture:*` consumers + `hc-ffn-moe-subblock-runtime` | native kernels: FP8/BF16 linear, RMSNorm, rotary, attention prelude, sparse/compressed attention, compressed KV, hyper-connections, MoE gate/expert, routed reduction, shared merge, embedding/head, candidate block/consumer, window-KV prelude, projection | compare against the predeclared fixture tolerance; the runtime MoE gate applies that tolerance (BF16 ≤1 ULP, F32 ≤0.001, exact routing indices) to the actual 1017 MTP output (the 2026-12-04 candidate measured 0 BF16 ULP); localize the first difference |
| Invariant | `greedy-determinism`, `dspark-verify-state`, `paired-cache-publication`, `vision-capacity-policy` | discrete state, target/draft frontiers, cache publication, image policy | re-run within the new execution edition; a failure rejects the candidate |
| Distributional | `exp1-sampling` | MLX's Exp(1) primitive; the contract is positive independent samples, not a bit sequence | re-run the moment gate; a changed RNG is acceptable only if the contract holds |

The highest-risk mechanism is the **`bit-exact-kernels` overlay**. It changes
three oMLX source files (`gemv.py`, `hyper_connection.py`, `quantization.py`,
roughly 220 production LOC) and replicates MLX 0.32.2's `fp_qmv_fast` /
`fp_qmv_wide` arithmetic and `fp8.h` decoder (including the ±480 reserved-code
mapping) in a Metal kernel. Its pinned-source review is against **MLX v0.32.2**
headers and dispatch; an MLX update invalidates that review by construction. The
overlay must be re-derived and re-reviewed on the new `fp_quantized.h` /
`fp8.h` / dispatch, or the update fails the finite-code and GEMV/bounded gates.
That re-derivation is a **C-arm code change**, not part of the platform-only
measurement.

The `fp8-reserved-code-mapping` seam is optional for conformance but is a
compatibility pin: upstream MLX's NaN mapping is not the admitted behavior. An
MLX update that changes the upstream decoder must not silently inherit the new
mapping; carrying the pin is part of the update, and changing it is an edition
review.

The oMLX **Python** overlay is not sealed by the execution identity (MTP seals
native payloads, not Python sources). The ledger's oMLX wheel/head hashes and the
manifest's `provenance.overlays` are the provenance record; the 30 conformance
gates are the behavioral authority. An MLX update is exactly the situation where
that boundary must be read explicitly.

## 4. The procedure

This is the existing execution-baseline sequence, made specific to an MLX
update.

1. **Lock the semantic edition.** Run
   `check_semantic_edition.py --checkpoint … --require-evidence
   --require-gate-tools`. Do not start from a modified edition. Record the
   edition hash `95ab49f9…`.
2. **State the reason and the target.** The target platform versions
   (MLX/mlx-metal/mlx-lm) and the reason (performance, security, ABI/OS support,
   a required capability) must be written before measurement. "A newer version"
   is not a reason.
3. **Build the platform-only arm.** New environment with the new platform,
   the current ds41f sources and the current oMLX/overlay code; rebuild the
   ds41f wheel so its manifest pins the new versions; install and run
   `ds41f inspect` (admission). If no code change is needed, this arm is the
   adoption candidate **B** and the bridge is A/B. If the overlay code fails to
   apply or import, record the incompatibility; B is unavailable and the update
   is a combined platform+code change.
4. **Build the C arm only if code changes are required.** The new platform plus
   the required code changes (for example a re-derived `bit-exact-kernels`
   overlay or a new oMLX source/overlay combination). Rebuild, install,
   `ds41f inspect`; C is then the adoption candidate and B is the platform-only
   control.
5. **Run the 30 required seams on the adoption candidate** (B for a
   platform-only update, C for a combined update), exact and specified first,
   then bounded, then invariant and distributional. Use the predeclared
   tolerances; the runtime MoE gate applies the fixture's predeclared tolerance
   (BF16 ≤1 ULP, F32 ≤0.001, exact routing indices) to the actual 1017 MTP
   output; the 2026-12-04 candidate measured 0 BF16 ULP. Run the cheap
   exact/specified seams on the other arm as a diagnostic. A failure is
   localized and the candidate is rejected or reworked; the edition and the
   tolerances are untouched.
6. **Run the bridge.** A = current arm. Platform only: A/B, B is the candidate;
   report `B−A`. Platform plus code: A/B/C, B = platform-only control, C is the
   candidate; report `B−A` (platform), `C−B` (code) and `C−A` (realized). Three
   alternating paired repetitions per arm are the policy minimum; predeclare
   any extra repetitions. Primary metric: median end-to-end generation rate at
   8K; report 32K and 128K separately; guard TTFT and peak memory. One model
   instance at a time, same host, checkpoint, corpus and protocol.
7. **Decide.** Conformance failure rejects the candidate regardless of speed.
   With conformance, the performance rule is the `adoption_policy` table: adopt
   on a pass; inside the noise band (or a guardrail regression) adopt only for
   an independent reason with the measured cost; slower adopts only for a
   forcing reason. The noise band is the control arm's measured run-to-run
   spread, not a hoped-for effect.
8. **Rebaseline.** Only after the decision: update the dependency lock, append
   the new arm, move `current_arm`, attach the receipt, publish the new
   performance series, retain every previous series, re-run admission and
   leave a verified rollback. The edition hash does not change.

## 5. What the 2026-12-04 bridge says about the decision

The only complete bridge on this stack measured an identity-preserving A/A′
replication, so it is a **noise calibration**, not evidence of a gain. At 8K:

- control arm median 25.186 tok/s, full-range spread 7.47 %, minimum effect
  14.94 % under the predeclared `(max−min)/median` definition; this 14.94 % is
  the 2026-12-04 design's threshold, not a fixed next-time criterion;
- candidate replicas spread 10.2 % on the same code;
- 32K minimum effect 2.24 %, 128K 9.62 %.

Two consequences for an MLX update:

The benchmark now prepends a discarded warm-up (a different short prompt,
8 tokens, same ordinary defaults) before the measured cases, absorbing lazy
compilation and first-call setup while the measured 8K stays cache-cold. A
same-code A/A re-baseline with the warm-up measures the new control spread; the
next bridge's minimum effect is recomputed from its own A arm. The 14.94 % below
is the **pre-warm-up** 2026-12-04 value.

**2026-12-05 warm-up A/A result (same production wheel, six runs, AB/BA/AB
positions):** A = 25.795 / 25.676 / 27.836 tok/s (median 25.795, spread 8.375 %,
minimum effect 16.750 %); C = 26.439 / 24.601 / 26.476 tok/s (median 26.439,
spread 7.094 %); paired median **−4.189 %** on byte-identical code. The warm-up
absorbs first-call setup but does **not** reduce the 8K run-to-run spread; the
2026-12-04 7.47 % control spread and the 2026-12-05 8.38 % A spread are the same
noise regime. With three pairs the 8K primary resolves only effects above
roughly 17 %. The 2026-12-04 32K case's minimum effect was 2.24 %, so the 32K
case is the materially lower-noise performance signal; selecting a different
primary metric or a paired-median interval is a **policy change** (the adoption
policy lives in the edition), not a measurement detail.

**2026-12-05 policy decision (H5 — upstream tracking):** following the latest
upstream is a legitimate adoption reason. A performance proof is not a normal
adoption condition, and missing performance evidence is not a rejection reason.
Per-change verification is proportional to the impact; the final combined
configuration runs the comprehensive semantic/execution verification (1017 MTP,
index, conformance, identity, wheel/install record, 30 seams). The local smoke
(one 8K/32K run) looks only for obvious anomalies; percent-level differences
are recorded. The full bridge is a diagnostic tool for a specific question or
anomaly, not an adoption condition. The edition is `flash-1017-sem-v5` (SHA-256
`0be2c75044beefbe406fe1c50342a40d75e95ebacd311b366aabd0704ba01f50`); the
official semantics and non-triggers are unchanged. H1–H4 stay preserved; the
2026-12-04 bridge remains the H1 historical decision (`not_adopted`).
the adoption checker, and pass end-to-end against a ledger, before the MLX A/B.

1. **Under the 2026-12-04 design, a platform effect smaller than ~15 % at 8K
   cannot be adopted on the 8K primary metric alone with three pairs.** The next
   bridge recomputes the minimum effect from its own A arm's control spread.
   The 2026-12-04 32K case crossed its
   case-local threshold by +3.21 % on a byte-identical payload: that is
   multiple-comparison noise, not a platform gain, and it is the exact mistake
   this calibration exists to prevent.
2. **Changing the spread statistic is not free.** The policy does not define
   "run-to-run spread" precisely; the 2026-12-04 bridge predeclared
   `(max−min)/median`, which is conservative and grows with more runs. A
   lower-noise design needs a predeclared, defensible statistic and, if it
   changes the policy's meaning, an edition/policy review — not a silent
   re-interpretation after seeing the numbers.

The recorded upstream evidence does not supply a performance case for an update
today:

- the MLX 0.32.2 → ≥0.32.5 FP8 row-shape coverage is upstream-reported on M5,
  not transferable as-is, and the roadmap defers it until the projection work
  shows it is worth it;
- MLX SDPA is not applicable to this model's head_dim/MQA shape on 0.32.2 or
  0.32.5;
- the MLX 0.32.3 compatibility change (#4311) is conditional on a stack that
  ds41f does not admit (it admits its exact locked payload), so it is not a
  forcing reason.

## 6. Conclusion and recommendation

**Do not update MLX on the current evidence.** The semantic edition stays; the
current arm stays; the performance baseline stays as published and calibrated.
The recorded evidence gives no performance case above the minimum effect that
the next A arm would produce (the 2026-12-04 A arm measured 14.94 % at 8K), no
applicable ABI/security fix, and no required capability that the current
platform lacks. Updating would add a new identity, a new manifest, a
re-derived bit-exact overlay and a full 30-seam conformance campaign without a
decision rule that could justify the update on its merits.

An update becomes justified when one of these is true:

- a security, macOS/Python-support or ABI requirement forces it;
- a required upstream capability (for example, a kernel needed for a product
  feature) is unavailable on 0.32.2;
- a platform effect is measured **above** the control-based minimum effect on
  the primary metric, with all guardrails passing.

If a trigger appears, the next step is a **B-arm feasibility spike**, not a
full campaign: build the platform-only arm, run the exact/specified seams and
the 30-seam set, and check whether the five overlays apply and preserve the
admitted arithmetic. That spike is the go/no-go for the A/B (or A/B/C) bridge;
it is cheaper than the bridge and it answers the compatibility question first.

## 7. Open questions

- **Overlay compatibility with a newer MLX is untested.** The `bit-exact-kernels`
  overlay's Metal source is pinned to 0.32.2 dispatch and headers; a newer MLX
  may change either. The B-arm spike is the test.
- **The spread statistic is conservative and not fully specified** in the
  adoption policy. The 2026-12-04 bridge's `(max−min)/median` is recorded; any
  change to the statistic is a policy/edition decision, not a measurement
  convenience.
- **The oMLX Python overlay is not sealed by the identity.** The ledger's
  wheel/head hashes and the conformance gates are the coverage; an MLX update
  makes that boundary visible.
- **The published benchmark is a separate campaign.** Its figures belong to the
  arm it measured; they do not become the MLX arm's baseline. A new external
  campaign is required before quoting new public numbers.

## References

- [Semantic edition](semantic-edition/flash-1017-sem-v1.json) and [execution
  ledger](semantic-edition/execution-ledger.json)
- [Semantic baseline](semantic-baseline.md) — three baselines and the execution
  update sequence
- [2026-12-04 bridge](performance-bridge-20261204/README.md) and
  [receipt](performance-bridge-20261204/bridge.json)
- [Performance interpretation](performance.md) and the
  [performance roadmap](performance-optimization-roadmap.md) (E5, E7)
- [Runtime completeness](runtime-completeness.md) (§ oMLX 0.7.0+ delta, #4311)
- [Installed execution admission](runtime-admission.md) and
  [operations](operations.md)
- [bit-exact-kernels overlay](../third_party/mtp/bit-exact-kernels.json),
  [execution identity](../ds41f_mlx/execution_identity.py) and
  [dependency lock](../third_party/mtp/requirements-normal-local.lock)
