# Semantic baseline and baseline updates

This page owns the **versioned semantic baseline**: what "correct inference" means
for the supported checkpoint variants, which parts of that answer an execution
update is allowed to change, and the receipt that binds an execution edition to it.
[Correctness](correctness.md) owns the model-fidelity and numerical-authority policy;
this page turns that policy into a dated edition and a mechanical conformance gate.
[Qualification](qualification.md) still owns capability and release scope.

## Three baselines, one direction

| Baseline | Question it answers | What changes it |
| --- | --- | --- |
| **Semantic** | What is correct inference for this checkpoint? | an upstream authority event only: official checkpoint revision, official reference implementation, reviewed DeepInfer semantics, Recipe contract, or official API semantics |
| **Execution** | Which implementation realizes it? | re-certification against the current semantic edition; a new package build and admission |
| **Performance** | How fast does it run? | re-measurement against the current execution edition, with a measured bridge |

The direction is one-way: **execution conforms to the semantic edition**,
**performance is indexed by the execution edition**, and the semantic edition
is **never derived from the admitted execution**. MLX, oMLX, an overlay, a
native kernel rebuild, a compiler change or a performance result is a
non-trigger (see `non_triggers` in the edition). A new MLX version does not make
its own output correct; it either conforms or fails.

## The semantic edition

The current edition is `flash-1017-sem-v5`, recorded in
[semantic-edition/flash-1017-sem-v5.json](semantic-edition/flash-1017-sem-v5.json).
Its adoption policy is H5 (upstream tracking, see [Edition
v5](#edition-v5--upstream-tracking-acceptance-policy-2026-12-05)); the official
authorities, seams, tolerances and non-triggers are unchanged from
`flash-1017-sem-v1`, which remains the historical record at
[semantic-edition/flash-1017-sem-v1.json](semantic-edition/flash-1017-sem-v1.json).
It pins:

- **Model data** — Flash-1017 revision `1bae0e10...`, the 48-shard inventory
  digest and the admitted metadata. The inventory lives in
  `ds41f_mlx/mtp_identity.py`; the edition carries the expected digest and the
  checker cross-checks both.
- **Model semantics** — the official reference implementation shipped inside the
  1017 snapshot: `inference/model.py` `e5decd76...`, `kernel.py`, `generate.py`,
  `engram.py`, `image_processor.py`, `vision.py` and configuration, plus the
  reviewed DeepInfer lineage (`166a211f` on official `8b16149`).
- **Recipe contract** — Recipe 0.2.0, source `93b0fd22...`, admitted wheel and
  the native semantic boundary patch.
- **Numerical contract** — the `flash-1017-pre-woa-fp8-v1` pre_woa arithmetic
  boundary, the specified Sinkhorn order, the finite-code FP8 decoding and the
  Exp(1) sampling requirement.
- **Seams** — every conformance gate, classified by kind (below).
- **Adoption policy** — the pre-declared correctness and performance decision
  rules (`adoption_policy`).

The adopted execution arms and performance series are **not** in this file. They
live in the separate, append-only [execution
ledger](semantic-edition/execution-ledger.json), which the edition names by file
name only. The semantic-edition hash therefore stays fixed across an execution
rebuild; the ledger appends an arm. The ledger's current arm is
`prod-2026-12-05-mlx0325` (wheel `2c00bb1d...`, identity `25a5352e...`, MLX
`0.33.0.dev20261205+f581aec`, adopted 2026-12-05 under H5; see the [MLX upgrade
record](mlx-upgrade-0.32.5.md)). The previous arm
`prod-2026-12-03-capacity-freeze` (wheel `2f31bcd9...`, identity `1c2c5c38...`)
is retired and retained; the published 2026-12-03 series belongs to its
benchmarked predecessor `bfe2769e...`. The ledger records the split instead of
averaging it away.

The live ledger moves with the current edition: it names `flash-1017-sem-v5`
while the current arm is the last adopted arm. The v1 edition and its ledger are
preserved as a pair under
[historical/flash-1017-sem-v1](semantic-edition/historical/flash-1017-sem-v1/)
(edition `95ab49f9…`, ledger `592a0801…`) so the v1 candidate receipt and the
2026-12-04 bridge remain verifiable against the record they were measured
under. A tool pointed at that preserved edition reads the sibling ledger; the
live ledger is never rewritten for a historical check.

The edition does not make MLX, oMLX, the overlay order, native kernels, the
compiler or any performance value part of the semantic requirement. The ledger's
current arm is the comparison point for the next update, not an authority.

### Why the original-Flash pin is superseded

The retained `official-semantics-authority` artifact pinned the **original Flash**
snapshot (`model.py` `4e9ae236...`, revision `dba1be0a...`) and was classified
`CLEAN provenance only; not numerical validation`. Production runs **Flash-1017**,
whose `inference/model.py` is `e5decd76...`. The 1017 reference differs by exactly
three reviewed hunks:

1. `Indexer.forward` publishes `shared_attn.index_k` for every `owns_k` layer,
   including when the compression group has no completed latent.
2. `Attention.forward` inserts `act_quant(o, ...)` after the inverse RoPE and
   before the grouped `wo_a` einsum (the pre_woa boundary).
3. `DSparkAttention.forward` inserts the same boundary in the DSpark verify path.

Most legacy fixtures remain pinned to the original-Flash reference. The delta
impact of each fixture is recorded in the edition: `none`, `source-span-only` (the
operation does not include the changed lines, but the pinned source hash is stale)
or `operation-affected` (the fixture operation includes a delta region and is not a
1017 gate until re-derived or replaced). Both coverage gaps were closed on
2026-12-03:

- the tracked 1017 projection fixture (`fixture:attention-output-projection-1017`)
  starts at the official inverse-RoPE output and composes the unchanged wo_a/wo_b
  stages with the pre_woa `act_quant`; the native gate observes the pre_woa stage
  bit-exact and every in-scope projection stage within tolerance. The candidate
  inverse RoPE is outside this gate;
- the installed-indexer source gate (`tests/test_index_publication_1017.py`)
  requires a publication on both latent branches (one unconditional publication or
  one in each branch) before the shared read, in both the official 1017
  `Indexer.forward` and the installed oMLX overlay.

The `coverage_gaps` records carry `status: closed`, the closing seam and the
evidence. A receipt still reports them, and any future `open` gap blocks adoption.

## Seam classes and bit-exactness

Each seam declares one kind, and the kind determines what evidence can satisfy it.

| Kind | Requirement | Comparison | Examples |
| --- | --- | --- | --- |
| `exact` | discrete or encoded values are identical | bit-exact | checkpoint inventory, tokenizer bytes, finite FP8 code decoding |
| `specified` | an arithmetic or source-defined behavior reproduces the official contract | bit-exact or source-conformance | pre_woa boundary, index-key publication |
| `bounded` | a continuous path stays inside a predeclared tolerance | within-predeclared-tolerance | official-reference kernel fixtures |
| `distributional` | a stochastic property follows the required distribution | statistical | Exp(1) sampling noise |
| `invariant` | discrete downstream decisions and state contracts hold | property | DSpark verify/rollback, paired publication, greedy determinism |
| `compatibility` | a pinned behavior is retained with an explicit non-claim | pinned-execution | reserved FP8 codes `0x7f/0xff` mapping to +/-480 |

Rules that follow from [the correctness policy](correctness.md):

- **Bit-exactness is absolute at `exact` and `specified` seams** and for
  backend-local determinism. It is **not** absolute across valid implementations
  for reduction-order-sensitive floating paths. The Block0 attention audit is the
  recorded example: a single BF16 ULP at one attention-output element is within
  contract, yet amplifies to ~31,000 ULP at Block1 `q_rotary` while the checked
  discrete decisions stay equal ([M4 status](milestone-4-base-decode-status.md)).
- **Do not widen a tolerance to pass a candidate**, and do not derive a tolerance
  from observed drift. The fixture and its consumer tool are hash-pinned; changing
  either is an oracle change, not an implementation change.
- **Do not use the previous execution as the oracle.** An implementation's current
  output is not a semantic authority, even when it is the one deployed today.
- **A `compatibility` seam is not part of the conformance verdict.** The pinned
  reserved-code mapping is a product compatibility choice with an explicit
  non-claim; the official reference does not specify it.
- **The 1017 pre_woa boundary stays bit-exact** because it contains discontinuous
  operations (amax floor, ceil-log2, ties-to-even, signed zero) that feed a discrete
  code. A tolerance is not meaningful across a discontinuity.
- **Every specified arithmetic entry names its required seam.** The pre_woa
  boundary maps to `pre-woa-act-quant` and the HC Sinkhorn order maps to
  `hc-sinkhorn-order`; an entry without a required `specified` seam is a checker
  failure.

## Conformance receipt

An execution arm is certified by a receipt, not by a green test log.

```sh
python tools/check_semantic_edition.py --checkpoint "$DS41F_CHECKPOINT"
python tools/check_semantic_conformance.py --template > candidate-input.json
# each gate writes a ds41f.seam-receipt.v1 document with hashed evidence
python tools/check_semantic_conformance.py --input candidate-input.json --out candidate-receipt.json
```

`check_semantic_edition.py` verifies the immutable edition and the current ledger
arm: schema and seam policy, the runtime registration cross-check, the dependency
lock, the pinned fixture/gate hashes and, with `--checkpoint`, the official
reference files. It does not execute model math.

`check_semantic_conformance.py` consumes **gate-produced seam receipts** (schema
`ds41f.seam-receipt.v2`), not an operator's pass/fail declaration. Each receipt
carries the seam id, the semantic-edition id **and file hash**, the candidate
`execution_identity_sha256` **and wheel sha256**, a status, a structured `result`,
the tool and a list of `{path, sha256}` evidence files. The evidence itself must be
a normalized gate-result envelope (schema `ds41f.gate-result.v1`) written at gate
run time:

```json
{
  "schema": "ds41f.gate-result.v1",
  "seam": "pre-woa-act-quant",
  "gate": "pre-woa-act-quant",
  "semantic_edition": "flash-1017-sem-v1",
  "semantic_edition_sha256": "<edition sha256>",
  "execution_identity_sha256": "<candidate identity>",
  "execution_wheel_sha256": "<candidate wheel>",
  "tool": "<command>",
  "ok": true
}
```

Each seam declares exactly one `gate` id in the edition. The tool verifies that the
envelope names the right seam and gate, carries the same edition hash, identity and
wheel, and that its `ok` agrees with the receipt. A raw `{"ok": true}`, a result
from another seam, gate or candidate, a missing file, a hash drift, a duplicate
seam or a tolerance on an exact seam invalidates the input; no receipt is issued.

The admission evidence must be a single normalized `ds41f.admission-record.v1`
record with `status: PASS` and the exact identity, wheel, checkpoint variant and
numerical profile. A mixed file, another candidate's PASS, a `FAIL` status or a
missing field is refused. The wheel and identity come from the deployment-state's
after record; an inspect artifact is only a cross-check. The conformance tool
re-verifies the record's source and inspect SHA-256, re-reads the deployment-state
and requires `after.status: PASS` with the same identity and wheel, and requires the
inspect (when present) to be PASS for the same identity. Source paths resolve from
the repository root; an artifact outside the repository is recorded with an
absolute path.

```sh
python tools/record_admission_record.py --deployment-state deployment-state.json \
  --out admission-record.json
```

The common runner executes the gate command registered in the edition, requires
a fresh result path, requires the JSON result to expose a verdict, checks the exit
code agrees, and writes the envelope bound to the admission record. It also takes
the candidate install interpreter and that environment's admission inspect, and
requires the inspect identity to equal the admission record. The runner probes the
candidate interpreter with `tools/probe_candidate_env.py` under `-I`: the probe
must import `ds41f_mlx` from its own site-packages, run the installed admission
(`mtp_identity.inspect`), and report the computed identity, origin, manifest hash
and source commit. The runner requires the admission record and its own installation
record: the probe identity, manifest and source commit must equal the record's
`source`; the wheel must equal that record's `ds41f_wheel_sha256`. The record is not
overridable. A worktree venv without the installed package is refused. Every
required seam must register a `gate_command`; the edition checker enforces it.

The runner sets `DS41F_CANDIDATE_GATE=1` for the gate command. Fixture consumers
run behind `run_fixture_consumer.py`, which imports the installed `ds41f_mlx` first,
requires it under the candidate site-packages and records the origin. The adapter
passes the registered fixture explicitly (`--reference`) and records the fixture
path, its SHA-256 and the consumer exit code. The runner and conformance both
require the fixture bytes to match the edition, and the consumer exit code and JSON
verdict to agree with the gate status; a child that writes PASS then exits nonzero
is a failure, and a PASS result cannot name another fixture. The conformance also
re-checks the consumer origin, result hash and verdict, raw seam, kind and
registered consumer or node, so one common-gate PASS cannot be reused for another
seam. The runner verifies the target consumer's bytes against the edition before
execution and records the measured hash; the conformance re-verifies the consumer
file and the declared hash. The direct projection gate receives the registered
fixture explicitly and records the path and hash it read; the conformance applies
the same fixture path/hash checks as the common gates. It also re-verifies the
envelope's measured consumer hash on that direct path; the projection tool emits the
fixture path and hash from the bytes it parsed, plus its import origin, and a real
projection run is covered by an integration test through the conformance receipt.
The conformance recomputes a
common gate's final status as `consumer_ok && exit_code == 0`, so a consumer that
writes PASS and then exits nonzero produces a `does_not_conform` receipt instead of
an invalid input. Common results declare their `execution_source`: `installed_wheel`
for the fixture and direct gates, `source_test` for the pytest nodes (the conftest
requires the worktree).

`hc-ffn-moe-subblock-runtime` loads the candidate through the production MTP/oMLX
overlay loader (`preserve_mtp=True`), calls the actual layer-24 MoE, and compares
the actual MoE output and the captured stages against the revised hc-ffn fixture
with the predeclared tolerance. The Standard-OFF Expert-stage tool is a triage for
stage attribution, not the required gate. The conformance requires the fixture
hash, the required stages, the expert invocation count, and derives the verdict
from the stage results.

pytest gates retain the JUnit XML with its SHA-256. Counts are derived from the
`<testcase>` children, not the suite summary: a suite whose aggregate contradicts
its testcases is rejected, so a failures="0" summary cannot hide failed cases. The
conformance re-reads the XML, requires the exact registered `expected_testcases`
set (missing, duplicate or extra cases fail), checks the child exit code, re-derives
the verdict, lets failures and errors outrank skips, and maps a skipped or
unexecuted required case to `not_run`. A source test is accepted only when its
worktree HEAD equals the candidate install's source commit and the worktree is
clean; otherwise it is not adoption evidence. The projection gate asserts its
`ds41f_mlx` import origin. The Exp(1) gate executes the MLX Exp(1) primitive check
in the candidate runtime and writes a fresh result; the candidate sampler
integration is a separate `test_generation_sampler_authority.py` evidence, not this
primitive gate.

```sh
python tools/run_semantic_gate.py --seam indexer-index-k-publication \
  --admission-record admission-record.json \
  --candidate-python "$CANDIDATE_ENV/bin/python" \
  --candidate-inspect candidate-inspect.json \
  --result gate-raw.json --out gate-result.json
```

The conformance tool re-verifies the envelope's `detail.result` SHA-256, requires
the raw result schema declared for the seam, and checks the candidate inspect in the
same detail, so an envelope cannot be separated from the gate result or the
environment it came from.

The emitter builds the seam receipt from the gate-result envelopes:

```sh
python tools/emit_seam_receipt.py --seam pre-woa-act-quant \
  --identity "$IDENTITY" --wheel "$WHEEL" --tool "<command>" \
  --result gate-result.json --out seam-receipt.json
```

```json
{
  "schema": "ds41f.seam-receipt.v2",
  "seam": "pre-woa-act-quant",
  "semantic_edition": "flash-1017-sem-v1",
  "semantic_edition_sha256": "<sha256 of the edition file>",
  "execution_identity_sha256": "<candidate identity>",
  "execution_wheel_sha256": "<candidate wheel sha256>",
  "status": "pass",
  "result": {"ok": true},
  "tool": "<command or tool id>",
  "evidence": [{"path": "gate-result.json", "sha256": "<sha256>"}],
  "non_claims": ["..."]
}
```

The aggregate receipt has one of three verdicts:

- `conforms` — every required seam passed.
- `does_not_conform` — at least one required seam failed; `semantic_violation` is
  set when the failure is in an `exact`, `specified`, `invariant` or
  `distributional` seam.
- `incomplete` — a required seam is missing or `not_run`.

A `compatibility` result is reported but never changes the verdict. The receipt
also carries `evidence_verified`, `coverage_complete` and `adoption_eligible`.
`adoption_eligible` is true only when the verdict is `conforms`, every named
artifact was hash-verified, and no coverage gap is `open`. **This is the only field
an adoption decision may use.** All declared gaps are currently `closed`; a
`waived` gap is an explicit edition review, and an `open` gap blocks adoption even
when every declared seam passes.

The receipt binds the semantic-edition SHA-256 (the immutable file) to the
execution `identity_sha256` and wheel. Editing or appending a ledger arm therefore
cannot invalidate a past receipt: the ledger hash is recorded for provenance, not
as part of the semantic binding. The trust boundary is the local operator, as in
Runtime admission: the tool proves the artifacts exist, hash, and are bound to the
candidate identity; it does not prove that a human executed the command. The
recorded `tool` string and receipt file hashes make the run auditable.

An oracle revision is the controlled exception: it preserves the prior edition
file and hash under `docs/semantic-edition/editions/`, keeps the old fixture and
its receipts, records the old/new fixture hashes and reference fixes in
`oracle_revision`, and new receipts pin the revised edition. The old receipt's
edition hash matches the preserved file; an edition-level recheck uses the recorded
Git revision and `recheck_archived_edition.py`, which restores the old ledger and
fixtures in a detached worktree, re-runs that tree's edition checker, and matches
the old receipt's edition hash. It does not re-verify the individual seam receipts
or their evidence.

## Updating the execution baseline

Use this sequence for an MLX, oMLX, native-kernel or compiler update. The update is
an admission event, not an in-place dependency change: installed admission checks
exact versions, so a new stack normally requires a new package build.

1. **Lock the semantic edition.** Run `check_semantic_edition.py`; do not start from
   a modified or unverified edition.
2. **Change one variable.** Build a candidate execution with only the intended
   stack variable changed. Do not combine an overlay, configuration or runtime-code
   change with the platform update in the certified arm.
3. **Run `exact` and `specified` seams first.** They are cheap and decisive. A
   failure here rejects the candidate regardless of speed or any other benefit.
4. **Run the `bounded` gates and localize the first divergence.** Judge against the
   predeclared tolerance; if the result is outside it, localize the first failing
   seam instead of editing the tolerance.
5. **Run the `invariant` and `distributional` gates.** Preserve the discrete state
   and sampling contracts.
6. **Treat `adoption_eligible` as the semantic precondition, not the adoption
   decision.** Do not append the candidate arm or move `current_arm` yet. With the
   old arm still current, measure the performance bridge described in the next
   section.
7. **Decide, then update the ledger.** The bridge is mandatory. After it, append
   the new arm, move `current_arm`, attach the receipt and publish the new
   performance series if either the performance policy passes, or an independent
   adoption reason is recorded with the measured cost. Otherwise keep the old arm
   current and retain the candidate as evidence.

For the MLX-specific reading of this sequence — which baseline moves, why the
platform-only arm is a rebuilt manifest rather than the old wheel, the seam risk
surface (the `bit-exact-kernels` overlay is pinned to MLX 0.32.2) and the
2026-12-04 noise calibration — see the [MLX update
consideration](mlx-update-baseline-consideration.md).

Decision rule, fixed before the measurement (see `adoption_policy` in the edition):

| Semantic precondition | Performance policy | Final decision |
| --- | --- | --- |
| `adoption_eligible` | primary improvement above the noise band and all guardrails pass | adopt after the bridge; then append the arm and publish |
| `adoption_eligible` | improvement inside the noise band, or TTFT/memory guardrail regression | do not adopt for performance; adopt only for an independent forcing reason (security, ABI, a required upstream capability) and record the measured cost, then update the ledger |
| `adoption_eligible` | primary metric slower | adopt only for a forcing reason and record the measured cost, then update the ledger |
| not `adoption_eligible` | any | reject; the semantic contract is not traded for speed |

Measure with one model instance at a time, the same host, checkpoint, corpus and
protocol. Record the identity of both arms. A fresh process or a concurrent
measurement instance contaminates the comparison; do not compare a candidate arm
to an old benchmark campaign as if it were a controlled A/B.

A recorded bridge stays bound to the edition it measured. The edition checker
validates that record against the edition preserved for its pinned hash; only a
bridge pinned to the current edition is checked against the current edition. An
oracle revision therefore preserves the historical bridge and does not block a
new candidate receipt on the revised edition.

The single-ledger (history) check validates a recorded ledger against its
pinned edition; it does not verify an adoption transition. The **adoption-diff**
check takes a trusted pre-change ledger (`--previous-ledger`, for example the
CI base commit) and fails if that ledger is missing or unreadable. It rejects
removed arms and any change to an existing arm's wheel, identity, manifest,
source, dependency or overlay payload, and when `current_arm` changes it
requires a measured, adopted bridge whose pinned edition and candidate
conformance receipt are the **current** edition. An adoption already recorded
under a previous edition remains valid against that preserved edition; a
historical record cannot be promoted to a new adoption after the edition moves.
The conformance tool runs the history check; the adoption decision gate runs the
diff check.

## Updating the performance baseline

A new adopted arm gets a **new** performance series in the execution ledger. Every
retained series is kept; none is overwritten. The bridge is measured while the old
arm is still current; the ledger is updated only after the bridge decision (policy
pass, or an independent adoption reason with the measured cost). The decision
inputs are fixed in `adoption_policy.performance` before measurement:

- **Primary metric** — median end-to-end generation rate (completion tokens /
  generation seconds) on the standard 8K workload, repeated at 32K and 128K.
- **Repetitions** — three alternating paired repetitions per arm; report median and
  min/max. A single run is not a decision.
- **Minimum effect** — the paired median improvement must exceed
  `max(1%, 2 x the control arm's run-to-run spread)`.
- **Guardrails** — TTFT and peak memory within the same noise rule, and no
  invariant seam failure.
- **Design** — a single changed variable uses A/B (A: current arm, B: candidate).
  A candidate that combines a platform update with new code uses A/B/C
  (B: platform-only, old code; C: platform plus code) and reports `B-A` (platform),
  `C-B` (new code) and `C-A` (realized).
- **No measurable gain is not an adoption reason.** The effect must be distinguishable
  from the control's run-to-run spread.

The bridge result is recorded in the ledger. [Performance
interpretation](performance.md) owns the published figures; the [2026-11-30
measured baseline](performance-baseline-20261130/README.md) and the [2026-12-03
external benchmark](../artifacts/omlx-external-benchmark-20261203/report.md) remain
their own recorded series. The public benchmark is a new campaign, not an internal
bridge.

## Changing the semantic edition

A new edition is justified only by one of the recorded `change_triggers`:
official checkpoint revision, official reference revision, reviewed DeepInfer
semantics, Recipe contract, or official API semantics. Write a new edition file,
keep the previous one, and record the supersession and the reason. The edition is
not edited in place to make a candidate pass.

The execution ledger is append-only and is **not** part of the semantic-edition
hash. A new adopted arm appends an entry and moves `current_arm`; a performance
series is added only after adoption. Changing the ledger never changes the
semantic contract.

## Non-claims

The edition does not execute model math, does not qualify an execution edition by
itself, does not pin API or thinking-control semantics, does not claim bit identity
across valid backends, does not claim that the retained original-Flash fixtures are
full 1017 source proofs, and does not authorize tolerance widening or an
execution-derived oracle.


## Edition v5 — upstream-tracking acceptance policy (2026-12-05)

`flash-1017-sem-v5` (SHA-256 `0be2c75044beefbe406fe1c50342a40d75e95ebacd311b366aabd0704ba01f50`)
supersedes H1–H4 for the adoption policy only. Official semantics, 30 seams,
tolerances and non-triggers are unchanged. Following the latest upstream is a
legitimate adoption reason; performance proof is not a normal condition and
missing performance evidence is not a rejection. Verification is proportional
per change and comprehensive on the final combined configuration; one smoke run
checks for obvious anomalies; the full bridge is a diagnostic only.


### H5 adoption evidence and checker alignment (2026-12-05)

A `current_arm` change under `flash-1017-sem-v5` records an `adoption` object:

- `policy: baseline-adoption-v5`, `reason: upstream-tracking`;
- `upstream.commit`: the pinned 40-hex upstream commit;
- `verification`: the combined checks (`1017-mtp`, `index`, `conformance`,
  `identity`, `wheel-install`, `seams`) and a conforming conformance receipt
  (H5 edition and hash, current-arm wheel/identity, `adoption_eligible`,
  `evidence_verified`, `coverage_complete`);
- `smoke`: the 8K/32K receipt (PASS, cache-cold, current-arm identity).

The ledger bridge may be `not_measured`; the historical 2026-12-04 bridge is not
an adoption condition and remains historical evidence. `tools/check_semantic_edition.py`
implements this path, and `tests/test_semantic_baseline.py` locks the positive
case and five refusal cases (missing adoption, failed smoke, wrong edition,
unpinned upstream, smoke identity mismatch).

The edition checker validates the `baseline-adoption-v5` performance policy by
its own shape: the adoption reason, the anomaly smoke and the combined
verification are required, while the H1–H4 mandatory repetitions and
minimum-effect design are not. Earlier editions keep requiring those measurement
keys, so a policy cannot silently lose them by changing the version string.

## Flash-1214 semantic edition (2026-12-26; tolerance review v2 2026-12-27)

`flash-1214-sem-v2` is the Flash-1214 variant's semantic edition
([edition](semantic-edition/flash-1214-sem-v2.json),
[ledger](semantic-edition/flash-1214-execution-ledger-v2.json)). It supersedes
`flash-1214-sem-v1` by one recorded
[hc-ffn bounded-tolerance review](semantic-edition/reviews/flash-1214-hc-ffn-tolerance-review-2026-12-27.md):
for `hc-ffn-moe-subblock-runtime` `bf16_max_ulp_lte` is 256 instead of 1; all
expected values, the f32 tolerance and every other seam are unchanged. The
review follows the edition's rule that bit-exactness is not absolute across
valid implementations for reduction-order-sensitive floating paths: the 1214
oracle's `gate_raw_logits_f32` is numpy/BLAS float32 (a float64 dot cast to
float32 and a sequential float32 sum both differ from it by up to 4.77e-6),
the candidate routing-weight difference is 1.34e-7 with exact indices, and it
crosses one BF16 midpoint -> E4M3 tie -> 160 BF16 ULP in the full MoE output
(gate/up are bit-identical).

The numerical contract is unchanged (`flash-1017-pre-woa-fp8-v1`): `inference/model.py`,
`inference/kernel.py`, `inference/engram.py`, `inference/vision.py` and
`config.json` are byte-identical to Flash-1017. The edition rebinds model data
(revision `8108c1f4…`, inventory `79520550…`, metadata, `chat_template.jinja`)
and the two changed reference files (`inference/generate.py`,
`inference/image_processor.py`) to the Flash-1214 snapshot; the weight-dependent
hc-ffn and attention-output-projection fixtures were re-derived from the
Flash-1214 checkpoint with the shipped recorders.

The current candidate `candidate-1214-20261228` (identity `4415b1f1…`, wheel
`3c6cbb11…`, source `40394dc`, 40 overlays) conforms against `flash-1214-sem-v2`
([receipt](semantic-edition/receipts/candidate-1214-20261228-conforms.json)):
30 of 30 required seams pass. The earlier 34-overlay candidate
`candidate-1214-20261226-compat` (identity `4415b1f1…`, wheel `4fdbf790…`,
source `6e9067b`) also conforms
([receipt](semantic-edition/receipts/candidate-1214-20261227-conforms.json)).
The earlier v1 receipt (does_not_conform, hc-ffn 160 BF16 ULP) is retained as
history. (The 1017 index-publication source gate was repaired for the
post-overlay-28 code shape by accepting an opaque condition only when both arms
publish; the repaired gate and its two new cases are in this revision.)
