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

The current edition is `flash-1017-sem-v1`, recorded in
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
- **Reference execution and performance series** — the adopted execution edition
  and the retained measurement sources, for comparison only.

It does not make MLX, oMLX, the overlay order, native kernels, the compiler or any
performance value part of the semantic requirement. The recorded reference
execution is the comparison point for the next update, not an authority.

The reference execution is the currently deployed arm
(`prod-2026-12-03-capacity-freeze`, wheel `2f31bcd9...`, identity `1c2c5c38...`).
The published 2026-12-03 performance series belongs to its benchmarked
predecessor arm (`bfe2769e...`). Those two arms differ only by three
identity-preserving transport/admission commits; the edition records the split
rather than averaging it away. An identity-preserving wheel rebuild is therefore
still the same execution edition, but its provenance fields must be updated.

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

The original-Flash reference remains the oracle revision of the retained
official-reference fixture family. The delta impact of each fixture is recorded in
the edition: `none`, `source-span-only` (the operation does not include the changed
lines, but the pinned source hash is stale) or `operation-affected` (the fixture
operation includes a delta region and is therefore not a 1017 gate until re-derived
or replaced by an explicit 1017-specific gate). The two open coverage gaps are
listed in `coverage_gaps` and reported with every conformance receipt.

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

## Conformance receipt

An execution edition is certified by a receipt, not by a green test log.

```sh
python tools/check_semantic_edition.py --checkpoint "$DS41F_CHECKPOINT"
python tools/check_semantic_conformance.py --template > candidate-input.json
python tools/check_semantic_conformance.py --input candidate-input.json --out candidate-receipt.json
```

`check_semantic_edition.py` verifies the edition itself: schema and seam policy,
the runtime registration cross-check, the dependency-lock cross-check, the pinned
evidence hashes and, with `--checkpoint`, the official reference files. It does not
execute model math.

`check_semantic_conformance.py` validates a candidate input and issues one of three
verdicts:

- `conforms` — every required seam passed.
- `does_not_conform` — at least one required seam failed; `semantic_violation` is
  set when the failure is in an `exact`, `specified`, `invariant` or
  `distributional` seam.
- `incomplete` — a required seam is missing or `not_run`.

A `compatibility` result is reported but never changes the verdict. The receipt
carries the semantic-edition SHA-256 and the execution `identity_sha256`, so a
later session can tell exactly which pair was certified. The tool validates the
receipt; it does not run the gates. The gates remain the retained fixtures, tests
and acceptance tools named by each seam.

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
6. **Adopt only on `conforms`.** Name the new execution edition from
   `mtp_identity.inspect`'s `identity_sha256`, attach the receipt, then measure the
   performance bridge described in the next section. A failed candidate does not
   move the semantic edition.

Decision rule, fixed before the measurement:

| Gate result | Performance | Decision |
| --- | --- | --- |
| conforms | faster | adopt and issue a new execution edition |
| conforms | slower or equal | adopt only for an independent forcing reason (security, ABI, a required upstream capability); record the cost |
| does not conform | any | reject; the semantic contract is not traded for speed |
| incomplete | any | not a decision point; finish the gates or leave the baseline unchanged |

Measure with one model instance at a time, the same host, checkpoint, corpus and
protocol. Record the identity of both arms. A fresh process or a concurrent
measurement instance contaminates the comparison; do not compare a candidate arm
to an old benchmark campaign as if it were a controlled A/B.

## Updating the performance baseline

A new execution edition gets a **new** performance series. The retained series is
never overwritten. Before publishing new numbers, measure a bridge against the
reference execution (A: old stack and old code, B: new stack and old code, C: new
stack and new code) and report `B-A` (platform), `C-B` (new code) and `C-A`
(realized). [Performance interpretation](performance.md) owns the published
figures; the [2026-11-30 measured baseline](performance-baseline-20261130/README.md)
and the [2026-12-03 external benchmark](../artifacts/omlx-external-benchmark-20261203/report.md)
remain their own recorded series. The public benchmark is a new campaign, not an
internal bridge.

## Changing the semantic edition

A new edition is justified only by one of the recorded `change_triggers`:
official checkpoint revision, official reference revision, reviewed DeepInfer
semantics, Recipe contract, or official API semantics. Write a new edition file,
keep the previous one, and record the supersession and the reason. The edition is
not edited in place to make a candidate pass.

## Non-claims

The edition does not execute model math, does not qualify an execution edition by
itself, does not pin API or thinking-control semantics, does not claim bit identity
across valid backends, does not claim that the retained original-Flash fixtures are
full 1017 source proofs, and does not authorize tolerance widening or an
execution-derived oracle.
