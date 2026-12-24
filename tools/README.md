# Development and verification tools

The supported product is package-fixed Flash / Flash-1017, MTP-only, Recipe 0.2,
with a Runtime-only operator TUI. Provision through `python -m ds41f_mlx.mtp_setup`;
[operations](../docs/operations.md) owns prerequisites and publication. Never run
mutation/admission probes against a live or already qualified environment.

## Active delivery and integrity

- `build_execution_package.py`: existing clean staged-wheel builder; selects
  `--checkpoint-variant flash|flash-1017` and native/portable GLM explicitly.
- `build_glm_bundle.py`: publisher-owned native build from retained source inputs.
- `check_glm_build_fidelity.py`, `qualify_glm_admission.py`,
  `qualify_execution_admission.py`: bounded numerical/admission checks, not fallback
  selectors. Installed payload hashing and checkpoint admission remain authoritative.
- `check_semantic_edition.py`: validate the immutable semantic edition and the
  append-only execution ledger: seam policy, adoption policy, runtime registration,
  dependency lock and pinned fixture/gate hashes; no model execution.
- `check_semantic_conformance.py`: verify gate-produced seam receipts and their
  hashed evidence, then issue the conformance receipt with `adoption_eligible`;
  it does not run gates or accept declared statuses.
- `emit_seam_receipt.py`: derive a `ds41f.seam-receipt.v2` from normalized
  `ds41f.gate-result.v1` envelopes, pinning the seam, gate, edition hash and
  candidate wheel; no gate execution.
- `record_admission_record.py`: normalize a deployment-state installation record
  (optional inspect cross-check) into the `ds41f.admission-record.v1` the
  conformance gate accepts.
- `run_semantic_gate.py`: execute the edition-registered gate command in the
  candidate interpreter with a fresh result path, check the candidate inspect and
  the exit-code/verdict agreement, and write the candidate-bound
  `ds41f.gate-result.v1` envelope.
- `run_common_gate.py`: execute a registered fixture consumer or pytest node and
  write a `ds41f.common-gate.v1` result for the runner.
- `probe_candidate_env.py`: run under `<candidate-python> -I` to verify the installed
  Runtime origin, identity and manifest before a gate is accepted.
- `run_fixture_consumer.py`: run a registered fixture consumer with the installed
  package pinned, and record its import origin for the gate.
- `check_exp1_rng_gate.py`: execute the MLX Exp(1) primitive distribution check
  and write a `ds41f.exp1-rng-gate.v1` result; the sampler integration is separate.
- `check_repository_self_containment.py`: current documentation owners, live links
  and retained provenance destinations; no model execution.
- `check_legacy_import_integrity.py`, `check_native_import_dependencies.py`,
  `check_source_identity_hashes.py`, `source_identity.py`, `check_authority_labels.py`:
  source identity, attribution and imported evidence integrity. Source checks and
  wording checks execute independently. See the [verification baseline](../docs/verification.md).
  `audit_source_identity_hashes.py` is a historical receipt-normalization utility,
  not a supported verification step; do not use it to rewrite acceptance evidence.
- `promote_release.py` and R1 establish/finalize/qualification tools: retained
  reference/release construction and verification. Not routine cleanup commands.

## Supported serving acceptance and diagnostics

`accept_native_mtp.py`, `accept_generic_mtp_tools.py`, `accept_long_mtp_serving.py`,
`accept_mtp_vision.py`, `accept_generation_opencode.py` and `accept_remote_lan.ps1`
cover bounded, source-scoped serving/operator cases. `observe_native_selection.py`
observes the canonical installed launcher rather than owning another Runtime.
`qualify_production_sessions.py` checks logical-session behavior.

`bench_workloads.py` and `run_workload_benchmark.py` (with the pinned first-party
corpus `bench_workloads_corpus.json.gz`) implement the self-contained
`ds41f-bench-v1` workload-specific repeated-median benchmark suite published in
the root README (`code_gen_32k`, `code_edit_8k`, `prose_8k`, Native `/v1/messages`
`structured_tool_8k`, `stochastic_32k`, `warm_turn_32k`, `prefill_32k`,
`prefix_resume_36k`, and `long_128k`), including Phase 0 full warmup (`d5`/`d15`/32K),
Runtime `MTP[0]` alignment, wire verification, and cross-campaign 0-bit SSE parity
diffs.

`bench_public_mtp.py`, the MTP startup/verification/attention/head and target-prefill
bench/profile/summarize tools, cache-hit diagnostics, and bit-exact kernel/template
comparators remain optional affected-boundary diagnostics. They load models or
measure performance when invoked; do not run them as a documentation check or
inherit their historical results as current qualification.

## Numerical and retained reproduction tools

`run_official_attention_output_projection_1017_fixture.py` regenerates the tracked
1017 projection fixture (post-inverse-RoPE input, pre_woa `act_quant`, unchanged
projection stages); `run_native_attention_output_projection_1017_against_official_reference.py`
validates the production pre_woa primitive plus the native projection path.
`check_index_publication_1017.py` verifies the 1017 index-key publication in the
official source and the installed overlay on both latent branches. These are
bounded artifacts, not serving entry points.

`run_official_*_fixture.py`, `run_native_*`, `check_boundary*`, and the M4 same-input
and source-derived validation tools retain independent numerical/reference value.
Older prefill/P5/P6/P8 tools and R1/context-copy verification remain bounded
reproduction aids, not supported serving entry points. Follow their recorded
inputs and qualified interpreter; the tool prefix is not a production selector.

Some old numbered tools remain because executable tests, `ds41f_mlx.qualify`,
retained source archives or release records still consume them. In particular,
`accept_native_off.py` reproduces release-bound acceptance; it does not restore
OFF packaging/serving support. Historical milestone evidence generators and
unconsumed M0/M2 prototypes, old recipe clone drivers and retired server smoke/
soak scripts were pruned instead of repaired. Their source remains in Git at
`c1d1f716:tools/<name>`.
