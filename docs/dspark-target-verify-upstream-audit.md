# DSpark Target Verify — official DeepInfer alignment and upstream kernel audit

**Investigation only, 2026-12-02 (JST).** This document audits the current Target
Verify path of the ordinary MTP Runtime (`mtp-serving-v1`), the latest official
DeepSeek DeepInfer MTP implementation, upstream oMLX and independent Apple-Silicon
implementations, and the few-row MoE opportunity; it ranks candidates and selects
one implementation task. **No production optimization was implemented.** The
installed payload and the admitted execution identity were not modified; the
Runtime was observed stopped (last lifecycle `STOPPING` at 14:18:26 on
2026-12-02) and is left in that state.

It extends, and does not replace, [the performance roadmap](performance-optimization-roadmap.md),
[the E11 record](performance-e11-pipeline/README.md), and the earlier
[R1 MTP verification compute investigation](mtp-verification-compute-investigation.md).
Where this document disagrees with an earlier record, the source or measurement
cited here wins for the current build and the older record is not rewritten.

Anchors: `PAY` = the installed payload
`/Volumes/SDXC-512/ds41f-1017/lib/python3.13/site-packages`; `UP-OMLX` = upstream
`jundot/omlx` (HEAD `a19fe405`, 2026-12-02; released claims cite the release tag);
`UP-DF` = `deepseek-ai/DeepInfer` at `68f0edbe`; `AUD` = `artifacts/dspark-verify-audit-20261202/` (untracked, retained on this
host; its README and the tracked summaries are described in §H). Machine-readable summaries are tracked in
[the audit evidence directory](dspark-target-verify-audit-20261202/README.md).

---

## A. Current Production Execution Map

> This section records the **audit-time baseline (2026-12-02)**. The 2026-12-03
> WP-V1 adoption added the `head-weight-once` overlay and changed only
> `omlx/patches/deepseek_v41/head.py` (`4cc40064…` → `e53419fb…`); the admitted
> identity and every other row below stayed the same. See F.1.

### A.1 Execution identity

| Item | Observed value |
| --- | --- |
| Repository | `kiojuvr/ds41f-mlx`, `/Volumes/SDXC-512/ds41f-mlx`, branch `master`, HEAD **`fd1fe20`**, clean working tree at audit start |
| Installed package | `ds41f-mlx==0.23.0`, wheel SHA-256 `16f77bfb6b6e0ec7fd757f70965babf7ad4537ef129f6134b90a8ccdda3b8cdc`, built from source **`0af0910`**; installed package files equal the checkout (116/116 at deployment) |
| Execution identity | `1c2c5c385e9a5812880a9f5007a9b704edfecc6bf77b27d7a72c68dcabde1545` (`mtp_identity.inspect`, PASS) |
| oMLX | **0.7.0** (`PAY/omlx/_version.py`, `omlx-0.7.0.dist-info`), upstream base `4d4f5a280bc1739ba2cf39c1cee44fd5cc89cb40`, plus the pinned local export (semantic-horizon/committed-context additions, `artifacts/m33/omlx-semantic-horizon.patch`) and four overlays: `compressed-growth`, `bit-exact-kernels`, `template-reuse`, `context-copy` (`PAY/ds41f_mlx/execution_manifest.json:provenance.overlays`); the 2026-12-03 WP-V1 deployment added `head-weight-once` as the fifth |
| oMLX overlay provenance | All four overlays are upstream commits that first land in `v0.7.1.dev1`: `09be4f42` (#4365), `f0d4cb53` (#4360), `63917f5f` (#4354), `a2ee4a2c` (#4363). The missing V4.1 piece of that release is #4658 (see C) |
| MLX / mlx-lm / mlx-vlm | `0.32.2` / `0.31.4.dev132+g94cdcae13` (commit `94cdcae13`) / `0.7.1` |
| Python | 3.13.15 |
| DeepSeek Recipe | 0.2.0, upstream `93b0fd229cc9ffa6b1a8c63d42b0bf741bbec170` + native-semantic-boundary patch |
| Checkpoint | official DeepSeek-V4.1-Flash-1017, revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, 48 shards, 510,296,708,312 B |
| Model shape (from `config.json`) | 40 layers, hidden 5120, 384 routed experts with top-6 + 1 shared, `moe_intermediate_size` 2304, 64 query heads / 1 KV head, `head_dim` 512, `q_lora_rank` 1280, `o_lora_rank` 1024, `o_groups` 8, vocab 129280, sliding window 128, compress ratios 2, RoPE YaRN factor 16 |
| Numerical profile | `flash-1017-pre-woa-fp8-v1` (MXFP8 dense projections, MXFP4 routed experts, MXFP8 shared expert, BF16 head with FP32 output) |
| Serving profile | `mtp-serving-v1`, MTP ON, DSpark ON, native GLM distribution, `max_live_sessions = 16`, `max_active_generations = 1` |
| Production depth | **3** — the session re-applies `configure_mtp(True, n_mtp_layers=3)` per request (`PAY/ds41f_mlx/runtime/mtp_lifecycle.py:447-449`), so the ceiling is 3 although `dspark_block_size` is 5; observed verify widths are 2-4 rows |
| Depth controller | `AcceptanceDepthController`, `cur = min(max_depth, accepted + 1)`, `should_exit() = False` (`PAY/omlx/patches/deepseek_v41/mtp.py:9-31`), selected through `make_mtp_depth_controller` (`PAY/omlx/patches/mlx_lm_mtp/batch_generator.py:3262-3274`). The generic cost-aware `_DepthController` is present at `:2469-2870` but bypassed for V4.1 |
| E11 | `DecodePipeline(8)` enabled by default in ordinary `start` (`PAY/ds41f_mlx/serve.py:16-22,106-110`; `--no-decode-pipeline` is the kill switch); the patch wraps `language.Block.__call__` and calls `mx.async_eval` every 8 blocks (`PAY/ds41f_mlx/serving/decode_pipeline.py:80-105`) |
| Native Metal kernels | `glm_moe_dsa.fast` resolves `deepseek_v41_packed_attention`, `deepseek_mxfp4_gather_qmm_blocks`, `deepseek_mxfp4_gather_qmm_pair_concat_blocks` and `deepseek_v41_grouped_expert` (all `has_symbol(...) == True` on the installed payload) |

Observed runtime state: the launcher process (`PID 13137`) holds `127.0.0.1:18442`;
`127.0.0.1:8000` is not listening, and `artifacts/production-0af0910/runtime.log`
records `lifecycle STOPPING` and `runtime retired` at 14:18:26 on 2026-12-02. The
`/health` snapshot quoted in the deployment record predates that stop.

### A.2 The Target Verify path, stage by stage

| # | Stage | Implementation and anchor (installed payload) |
| --- | --- | --- |
| 1 | Draft generation | `_dspark_next_drafts` (`PAY/omlx/patches/mlx_lm_mtp/batch_generator.py:2892`) runs the three DSpark layers over `anchor + (width−1)` noise positions; `depth = min(controller.cur, dspark_block_size)`. The draft head reuses the target head kernel (`PAY/omlx/patches/deepseek_v41/dspark.py:213`, `project_logits`). |
| 2 | Verification-width selection | `AcceptanceDepthController.observe(used, accepted, ...)` sets `cur = min(3, accepted + 1)` after every cycle (`deepseek_v41/mtp.py:25-27`); no cost signal is read (`cycle_ms`/`time_sample` ignored). Called at `batch_generator.py:4409`. |
| 3 | Verification input construction | `inputs = mx.concatenate([state.next_main, state.drafts])` → one `(k+1,)` row (`batch_generator.py:4054`); per-position processor prefixes are updated at `:4058-4065`; one target forward per cycle (`:4069-4076`). |
| 4 | Target forward | `_call_backbone_captured` (`:2078`) → `_call_backbone_impl` (`:2099`) → the model with `return_hidden=True`, `n_confirmed=1`, `capture_layer_ids` for the drafter; `LanguageModel.__call__` loops the single row and attaches `mtp_verify_states` to each cache item (`PAY/omlx/patches/deepseek_v41/language.py:934-937`); `Block.__call__` (`:777`) runs 40 layers. |
| 5 | Expert routing and grouped computation | `Gate` (`language.py:589`, `__call__` `:598`) computes FP32 `sqrtsoftplus` scores, top-6 with bias; `MoE.__call__` (`:629`) hoists activation quantization, then for `rows < 32` takes the short path `Expert.__call__` (`:399`): three `mx.gather_qmm` calls over all routes (gate, up, down) + a fused `quantize_swiglu_activation`, then the native epilogue `glm_fast.deepseek_v41_grouped_expert` (`:399-466`). |
| 6 | Logit generation | `hc_pre` + RMSNorm + `project_logits` (`language.py:1033`; `head.py:38`), BF16 weights with FP32 output; the installed kernel runs one threadgroup row per query and supports ≤5 rows (`head.py:8-26,38-66`). |
| 7 | Acceptance and sampling | In-graph greedy acceptance: `targets = _greedy_targets(...)`, `matches`, `m = cumprod(matches).sum()`, then one `host_arr.tolist()` per cycle (`batch_generator.py:4099-4154`); stochastic sampling uses the batched Leviathan/Chen path (`:4162-4195`). |
| 8 | Partial rollback | `mtp_partial_rollback` (`deepseek_v41/mtp.py:106-151`) rebuilds the committed prefix from the verify-state snapshots, truncates the compressed growth slots and advances `count = accepted + 1`; layout mismatch is rejected. |
| 9 | Canonical settlement | ds41f settlement trace (`PAY/ds41f_mlx/serving/internal_mtp.py:429` attaches `mtp_stats`; `:499-501` exposes `considered_drafts`/`accepted_drafts`); decode time is accumulated in `trace['decode_s']` around `next_token` only. |
| 10 | Paired publication | `PairedCheckpointAuthority` (`PAY/ds41f_mlx/serving/paired_checkpoint.py:190`, `capture` `:211`, `publish` `:216`); one immutable target+DSpark checkpoint at the common frontier, 283 slots at 8K. |

### A.3 Measured shape of the pass after E11

New paired measurements in this audit (method in `AUD/head_paired.py`; Production
defaults: `mtp-serving-v1`, temperature 0, 64 greedy tokens, one request, one
in-process model instance on an isolated KV root):

| Baseline arm (no intervention) | 2K | 8K | 32K | 8K + E11 |
| --- | ---: | ---: | ---: | ---: |
| prompt tokens | 2,033 | 8,182 | 33,009 | 8,182 |
| decode ms/token (mean of 3) | 36.597 | 36.324 | 37.412 | 34.486 |
| verify pass ms (`backbone_per_chain_ms`) | 77.48 | 79.65 | 80.56 | 75.21 |
| rows per pass / settled per pass | 3.23 / 2.46 | 3.36 / 2.56 | 3.40 / 2.56 | 3.36 / 2.56 |
| verify cycles | 26 | 25 | 25 | 25 |
| capture (`_call_backbone_captured`) ms | 29.7 | 30.4 | 30.7 | 63.2 |
| outside-capture ms | 47.7 | 49.2 | 49.8 | 12.0 |
| residual inside `next_token` ms/token | 3.70 | 3.84 | 4.54 | 3.78 |

- The uninstrumented baseline reproduces WP-1's control (36.16 ms/token, pass
  79.4 ms) and E11's off arm (36.41 ms/token, pass 79.9 ms), so the process is
  comparable to the earlier matrix.
- With E11 the capture side doubles and the outside side collapses (63.2 / 12.0),
  exactly the E11 mechanism; the pass is 5.6 % lower and per-token time 5.1 %
  lower than the same-process no-E11 baseline — consistent with the recorded
  −5.17 % paired matrix.
- The earlier uncertainty is unchanged and unimproved: the outside-capture term
  mixes host acceptance work, the synchronising `tolist()` and GPU execution; no
  GPU-side attribution exists in this Runtime (no Metal System Trace, no per-token
  distribution). Nothing in this audit depends on resolving that split (see F).

---

## B. Official DeepInfer Alignment

Source: `UP-DF` HEAD **`68f0edbe7f273b2465303b014a5b763b0d3643df`** (2026-12-02,
`fix: disable NPU task queue during initialization`); the task's "December 2
update" is the current HEAD. Range `a679bb86..68f0edbe` is exactly two commits:
`70081482` (Dec 1, 259 files, +18,610/−10,441) and `68f0edbe` (Dec 2, 3 lines in
`deepinfer/platform.py:106-108`, NPU-only, no scheduling code). License
**Apache-2.0**, no additional restriction in tree. Full report:
`AUD/deepinfer-report.md`; 44-row classification: `AUD/deepinfer-facts.json`.

### B.1 Cost-aware verification scheduling (single device)

The scheduler is a **throughput argmax over the captured graph buckets**, not a
search (`UP-DF csrc/engine/mtp_varlen.hpp:241-279`):

- Candidate widths are exactly `_decode_perf_curve`'s graph sizes. Feasibility:
  a bucket below the request count is skipped (`:249-251`); the width is capped at
  `num_seqs + acc_queue_for_bsz.size()` (`:241,252`). No per-width acceptance
  table and no closed form.
- **Expected tokens** start at `cur_expected = num_seqs` and add the cumulative
  acceptance rate of each extra verified row, where `accept_rates` are the MTP
  confidence head's per-position estimates **cumulatively multiplied over depth**
  (`sequence.hpp:124`; `mtp_varlen.hpp:191,254-257`). Empty rates pad to 1.0 for
  a real draft, 0.0 otherwise.
- **Cost** is charged at the bucket the capped width actually runs;
  `time_ms(i) = baseline_ms(bucket) + slope_ms * graph_size(bucket) + sampler_ms`
  (`:264`). `slope_ms = max(0, ForwardRuntimeEstimator::get())` is a measured
  per-row marginal (`:153,236-238`); `sampler_ms` is a per-`num_seqs` median with
  a global fallback (`:228-235`).
- **Decision**: `select_index` maximises expected tokens / estimated time with a
  strict `>` (`:266-279`); the per-request split then spends a global budget of
  extra rows on the highest-rate draft positions (rate-ranked water-filling,
  `:325-333`). This is one global width plus a rate-ranked split — **not** a
  per-request optimum.
- Distributed coordination is separable and must not be ported: only
  `mtp_varlen.hpp:280-324` and `scheduler.hpp:112-120` are data-parallel
  (`disable`/`simple`/`complex`; `auto` resolves to `disable`), and the `disable`
  branch equals the pre-December algorithm.

### B.2 Feedback, staleness, buckets

- **Update rule: medians, never EMAs.** Forward slope: a 5,000-sample deque,
  per-graph running medians (minimum 10 samples per graph), then the median of
  per-graph medians, each graph weighted equally (`mtp_varlen.hpp:48-135`).
  Sampler: a fixed 9-sample ring, median after 5 samples (`:24-42`). Timings are
  CUDA event pairs around forward and sample launches (`worker/worker.py:140,164`),
  i.e. device-timeline, not host wall time.
- **Graph-size buckets** price an overshoot at the bucket that will really run
  (`:258-260`); the slope multiplies graph size, not context length.
- **Staleness** is a fixed `schedule_cnt − process_cnt` contract (N−2/N−1), not
  timestamps (`:172-219`); the Dec 1 change stops counting a post-prefill
  in-flight row as a real draft (`:211-212`).

### B.3 Target sampling and graph-backed verification

`target_sampling.py` + `target_sampling_cuda_graph_runner.py` separate the target
forward from target sampling; the runner captures the acceptance/sampling graph
and writes accepted-token metadata into **persistent, reusable output buffers**
(mapped/pinned host storage, no per-step allocation, stop-token handling inside
the graph), so the host reads results after one synchronisation instead of
building a sampling graph per cycle. The local runtime already has the
hardware-independent analogue: one `host_arr.tolist()` per cycle with the next
draft chain dispatched under `mx.async_eval` (`batch_generator.py:4099-4154`,
`_predraft` `:3993`), and E11 extends that overlap to the layer chain. The
CUDA/Ascend mechanisms themselves (graph capture, pinned DMA, event timers) have
no MLX counterpart and are not applicable.

### B.4 Verification input and metadata preparation

`prepare_verification_input.py`, `schedule_mtp_varlen.py`, `store_mtp_info.py`,
`fused_sample.py`, `fused_transform.py` and the DFlash graph runners remove
per-step metadata construction, intermediate allocations and extra launches on
CUDA. The transferable principle — prepare one compact metadata block once per
step, keep outputs in preallocated storage, and keep scheduling, execution and
consumption on one deferred boundary — is already the local shape; the specific
DMA/allocation savings do not transfer to unified memory.

### B.5 Official model-execution deltas (December 1)

Against `a679bb86`, `UP-DF`'s `v4_modules/mlp.py`, `hc.py`, `hc_lazy.py`,
`mhc_ops.py`, `v41f_projections.py`, `attn.py`, `engram.py`,
`models/mtp/dflash.py` are CUDA/DeepGEMM-revision adaptations (fused HC paths,
FP8 projection entry points, DeepGEMM/FlashMLA pin changes) rather than
algorithmic re-scheduling; no DeepSeek V4.1 checkpoint-format change. The
complete per-file delta list is in `AUD/deepinfer-report.md` §5. None of it
reaches an MLX execution path.

### B.6 Classification summary (44 mechanisms)

| Class | Count |
| --- | ---: |
| Already equivalent in the local path | 8 |
| Applicable without semantic changes | 6 |
| Applicable with Apple-Silicon adaptation | 13 |
| Hardware-specific / not applicable | 15 |
| Incompatible with current architectural invariants | 0 |
| Insufficient evidence | 2 |

### B.7 What is actually adoptable

1. **Confidence-driven width (missing, and not free).** Per-position confidence
   is **not** computed on the production proposal path: production calls
   `host.dspark_forward` → `proposal_forward`, which returns only `(logits, h)`
   (`PAY deepseek_v41/dspark.py:191-214`; call site `batch_generator.py:2930`).
   The confidence head runs only in `forward_spec`
   (`PAY deepseek_v41/dspark.py:141-190`), a different full-block entry. Using it
   for width selection needs one extra small head (`ConfidenceHead`,
   `[dim + rank] → 1`, `dspark.py:92-99`) plus a dispatch per cycle — cheap, but
   it must be measured and subtracted before any gain is claimed. The policy
   property is unchanged: confidence only orders candidate widths and cannot
   alter row-exact acceptance.
2. **Launch-curve estimator (partly missing).** The local controller uses one
   median per depth plus a 7.0 ms fallback prior
   (`batch_generator.py:2534-2545`) and ignores cycle time; DeepInfer's
   per-bucket baseline + fitted per-row slope is the transferable decomposition.
   Local measurement already shows a clean linear cycle cost (see E.3).
3. **Long-window median-of-medians and a sampler/forward split** — self-contained
   estimator changes with no verification-semantics effect.
4. **Not adoptable:** DP coordination, CUDA graph capture, pinned/mapped H2D,
   DeepGEMM/FlashMLA/DFlash kernels. Also **not** adoptable now: per-request
   ragged verification widths — the Runtime admits one active generation
   (`max_active_generations = 1`), so the batch-level budget that makes ragged
   widths useful has no local counterpart, and ragged rows are unverified against
   the installed path.

**Verdict for H1.** DeepInfer's objective (expected settled tokens / expected
cost) is the same objective oMLX's generic `_DepthController` already implements
with measured per-depth costs, and that controller is present in the installed
payload but bypassed for V4.1. Porting DeepInfer's algorithm would duplicate an
existing local mechanism; the genuinely new idea is the confidence prior. The
cost-aware depth question is therefore a policy experiment on the existing
controller, not a DeepInfer port (candidate C3).

---

## C. Upstream Implementation Gap Matrix

Full matrix (15 rows), lead resolution and release timeline:
`AUD/omlx-gap-matrix.md`, `AUD/omlx-facts.json`.

### C.1 Upstream identity

- HEAD `a19fe405` (2026-12-02, `v0.8.5.dev1-54`); latest tag `v0.8.5.dev1`
  (`158bfe29`, 2026-11-28); latest stable `v0.8.4` (`bc55984`, 2026-11-26); no
  `v0.7.4` GA. 1,059 commits since `v0.7.0`.
- The installed payload is effectively **v0.7.0 + the non-fused-decode parts of
  v0.7.1** (its four overlays are all `v0.7.1.dev1` commits). The one
  V4.1-relevant v0.7.1 piece it lacks is **#4658**.

### C.2 Investigation leads resolved

| Lead | Reality | Release |
| --- | --- | --- |
| PR #4658 | merged `3bb91628` 2026-10-20, "fused and batched decode with token-exact MTP verify", 25 files +3,820/−343; new `decode_fused.py`, `decode_layer.py`, `decode_moe.py`, `fused_attention.py`, `packed_kv.py` | **v0.7.1** |
| PR #4722 | merged `3e2316f0` 2026-10-21; affine/oQ layouts, MMA tiles, the `_omlx_verify_exact` flag (4 added lines in `mtp.py:69-74`) | **v0.7.2** |
| PR #4813 | merged `606beb68`; `deepseek_v4` (Flash) only, not V4.1 — design precedent, not a patch | v0.7.3 |
| Issue #2238 | an **issue**, not a PR; the shipped part is a Qwen3.5/3.6 gate/up fusion (`5a39ba3a`, v0.5.2); no V4.1 applicability | — |
| Issue #2077 | an **issue**, closed unimplemented after the reporter retracted the premise (`gather_qmm` already ≈62 % of peak bandwidth) | — |
| PR #5779 | 16-row verbatim-copy verify width + Engram 9-16-row exactness; merged `5eeb28dd` | **no tag (HEAD only)** |
| PR #5766 | M5 NAX decode/verify kernels; merged `54d83c19` | **no tag; M5-only** |

### C.3 Gap matrix (V4.1-relevant rows)

`Original` = official MXFP8/MXFP4 checkpoint; "no" in Installed means absent from
the payload.

| # | Optimization | Upstream symbol | Released | Installed | Checkpoint | M3 | Numerics | Adoptable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Fused V4.1 decode | `decode_fused.py:1112 decode_block`, dispatch `language.py:999-1008`; `decode_layer.py`, `decode_moe.py` | v0.7.1 | **no** | original + oQ | yes | reference rounding points; fp32 order free; changes profile | yes, as an upgrade/backport; not a one-file patch |
| 2 | Token-exact multi-row verify | `mtp.py:69-74` flag; `decode_fused.py:1029,1118,1122`; test `:657` | v0.7.2 | **no** | original | yes | verify row == armed decode row; MTP-off may differ at fp32 ties | comes with #1 |
| 3 | `decode_block_verify` | `decode_fused.py:934` (batch form `:1014`) | v0.7.1 | **no** | original | yes | per-token sequence = one-token decode | part of #1 |
| 4 | Weight-streaming verify MoE | `decode_moe.py:1083,1109,1197`: routed experts are processed per (token, expert) with weights read in place (`:637-700`); duplicate routes can hit cache but are not explicitly shared; only the shared expert reads its weights once per call | v0.7.1 | **no** | original | yes | rows kernels per (token, expert) | part of #1 |
| 5 | Few-row vocabulary head | `head.py:47` (weight once, up to 8 rows at v0.7.1, 16 at v0.8.0) | v0.7.1 | **older**: one query/threadgroup, ≤5 rows (`PAY head.py:38-66`) | original | yes | per-row order invariant | **yes — measured here, exact (C.6)** |
| 6 | `row_exact_qmv.py` | generic patch | v0.7.0 | present, **not imported by deepseek_v41** | Qwen/GLM | yes | n/a | **non-gap for V4.1** |
| 7 | SIMD-group matrix ops | `decode_layer.py`/`decode_moe.py`, `MMA_MIN_BATCH=4` | v0.7.1/0.7.2 | partial (`gemv.py` only) | original | yes | per-row invariant; tiles only at batch >1 | part of #1 |
| 8 | FP4 weight decode | `decode_moe.py:143 fp4_rows`, format macros | v0.7.1 | **no** custom FP4 row kernel | MXFP4 routed | yes | exact in fp32 | part of #1 |
| 9 | Generic `moe_verify_gather`/`moe_gate_up_fusion` | generic patches | v0.7.0 | present, **not used by V4.1** | Qwen/GLM | yes | n/a | **non-gap for V4.1** |
| 10 | Gate/up fusion | `decode_moe.py:1071 _routed_up_kernel` | v0.7.1 | no (only Qwen fusion, v0.5.2) | original | yes | reference rounding points | part of #1 |
| 11 | Packed KV + fused sparse attention | `packed_kv.py`, `fused_attention.py` | v0.7.1 | **no** | original | yes | bitwise equal to the replaced three-kernel path | part of #1 |
| 12 | DSpark verify/rollback | `mtp.py:160 mtp_verify_rows` (multi-request, v0.8.0) | v0.7.0 core | core present, single-request only | original | yes | fused rollback rebuild is exact | core non-gap; exactness gap is #2 |
| 13 | 16-row context-copy verify | `context_copy.py:39`, `_omlx_mtp_max_verify_rows` | **HEAD only** | narrow local copy overlay | original | yes | 9-16-row Engram exactness not released | **defer** (incidence 0.593 %) |
| 14 | M5 NAX decode/verify | `decode_nax.py` | unreleased | no | original | **no (M5+)** | per-row invariant claimed | reject for M3 |
| 15 | Multi-request batched decode | `language.py:1295-1400` | v0.7.1/0.8.0 | no | original | yes | per-request exact | **not needed** (singleton) |

### C.4 What the fused verify path changes

`decode_block_verify` re-implements `Block.__call__` for an R-row verify block of
one request (`UP-OMLX omlx/patches/deepseek_v41/decode_fused.py:934-1035`) and
dispatches from `language.py:994-1010` when `cache._mtp_verify_state` is set and
`shared["_verify_rows"]` is true. Per layer:

| Stage | Kernel | Work folded into one dispatch |
| --- | --- | --- |
| HC mix + norm | `mix` (`:117`) | previous hc_post + hc_mixes + hc_pre + RMSNorm + act_quant |
| Q/KV projections | `gemv_fp8` (`:139`) | `wq_a` + `wkv` pair |
| Q/KV norm + RoPE + pack | `attn_mid` (`:160`) | norms, partial RoPE, act_quant, packed window row |
| `wq_b` + RoPE | `wqb_rope` (`:170`) | projection + RoPE |
| attention | `split_attention` (`:201`) / `window_attention_bq` (`:815`) | window + compressed + index-selected rows + online softmax + o epilogue |
| `wo_a` / `wo_b` | `woa` (`:181`), `gemv_fp8` | MXFP8 einsum + act_quant / down projection |
| MoE | `decode_moe.py:1083,1109` | gate + top-k + act_quant (1), routed w1+w3 + SwiGLU + shared up (2), routed w2 + shared down + combine (3) — 3 dispatches instead of ~30; routed weights are read per (token, expert), the shared expert once per call |
| HC post | `hc_post` (`:193`) | post · x + Σ comb · res |
| vocab head | `head.py:47` | BF16 head, weights read once for all rows |

The module docstring states the goal: **~15 dispatches per decoder layer instead
of ~150** (`decode_layer.py:1-16`), a single-token decode figure. On the
**original** FP8/FP4 checkpoint the PR body reports, on M3 Ultra, 21.0 → 34.1
tok/s at one request, and separately 1 request + **MTP depth 3** at
28.6 / 40.3 / 30.3 → 40.9 / 41.6 / 42.3 tok/s across three prompts (1.0-1.4×,
i.e. −3 to −30 % time per token). For the verify block the exactness claim is
narrower than either figure: each token gets exactly what one-token decode
computes for it (`decode_fused.py:934-951`; test
`tests/test_deepseek_v41_fused_decode.py:657-730`).

### C.5 Exactness, and why this is not a numerics-free swap

- The kernels reproduce every rounding point the DeepSeek-V4.1-Flash-1017
  reference fixes and leave free only fp32 accumulation order and transcendentals
  (`decode_layer.py:1-16`, `decode_moe.py:1-22`). That is *reference-faithful*,
  not *bit-identical to the installed profile*.
- `_omlx_verify_exact` (#4722) makes one-token decode use the verify-block
  kernels so a verifier row equals decoding it alone **in the same MTP-armed
  build**; MTP-on versus MTP-off is only within fp32 summation order, and the
  #4722 body says greedy text "can start to differ from main after a while".
- The numerical delta is **not only FP8 rounding**. Commit 3 of #4658 follows the
  reference on: FP8 activation quantization (floor/scale/binade), FP4 activation
  and KV packing floors and scale rule, indexer tensor dtype and head-sum order
  (the PR says fp32 scores changed the selected top-512 on 23 % of prefill rows
  relative to upstream), Engram's `q_weight * k_weight` ordering, and the RoPE
  frequency-table construction. Any of these can move logits independently.
- The payload's `pre_woa` activation rounding is the older rule (`amax` floor
  `448·2^-126`, `ceil(log2(amax/448))`, `floor(log2)` binade:
  `PAY/ds41f_mlx/model_execution/activation.py:8-20`, injected into the oMLX
  `wo_a` boundary by `third_party/mtp/compressed-growth.patch:176-187`), while
  #4658 changes those rules (`UP-OMLX quantization.py:35-61`). Adopting the
  fused path therefore **produces a new numerical profile** that is closer to the
  1017 reference but different from the qualified `flash-1017-pre-woa-fp8-v1`.
- The profile name is load-bearing beyond numerics: `production_mtp.py:105`
  refuses a non-v1 profile when the aggregate image patch budget is exceeded, and
  `multimodal.py:370` / `capacity.py:47` switch pixel-validation and capacity
  modes on the same equality. A new profile is therefore an admission/capacity
  change as well; F.3 owns that re-certification and it is required before the
  fused path ships.
- State: the verify rollback state is rebuilt from the same rows
  (`decode_fused.py:934-951`, `mtp.py:179-224`), and the model-level test compares
  post-rollback continuation bitwise. Rollback correctness is therefore testable
  with the existing 283-slot gate.

### C.6 Controlled measurement of the one exact sub-change (head)

The upstream head rewrite (`head.py:13-16,47`) is the only part of #4658 that
changes **no** rounding point: each query row keeps the same dot/reduction order,
only the weight is loaded once for all rows instead of once per query. It was
therefore measured directly, in-process, on the installed payload and the real
checkpoint, with production defaults (temperature 0, 64 greedy tokens, E11 off/on
as noted), swapping only `language.project_logits` and `dspark.project_logits`
for the upstream kernel (`AUD/head_paired.py`; receipts `AUD/head-paired-*.json`).

| Context | pairs | off ms/token | on ms/token | Δ per token | pass off → on | canonical |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2K (2,033) | 3/3 | 36.597 | 33.622 | **−8.128 %** | 77.48 → 72.78 (−6.06 %) | identical |
| 8K (8,182) | 3/3 | 36.324 | 33.329 | **−8.245 %** | 79.65 → 74.80 (−6.09 %) | identical |
| 32K (33,009) | 3/3 | 37.412 | 34.341 | **−8.208 %** | 80.56 → 75.56 (−6.21 %) | identical |
| 8K + E11 | 3/3 | 34.486 | 31.574 | **−8.443 %** | 75.21 → 70.53 (−6.22 %) | identical |
| 8K + E11 rerun (fixed driver) | 2/2 | 34.157 | 31.356 | **−8.202 %** | 74.53 → 70.11 (−5.93 %) | identical |

Per-pair deltas: 2K −8.039/−8.246/−8.099; 8K −8.056/−8.328/−8.352; 32K
−8.208/−8.240/−8.176; 8K+E11 −8.101/−8.785/−8.444; rerun −8.291/−8.113. Every
arm has the same verify cycle count (25/26), the same rows per pass and the same
settled tokens; the canonical 64-token sequence is identical across every row of
every context. The E11-on arm recorded 1,020 `async_eval` attempts with 0 failures
(pipeline `installed=true`, single inference thread); the rerun recorded 730/0.

The rerun used the corrected driver: per-pair eligibility now requires equal
generated length, canonical sequence, cycle count, rows and settled tokens, and
`--dump-checkpoint-dir` wrote one checkpoint dump per arm. At 8K + E11 the four
arms (off/on × 2 pairs) have **bit-identical 283-slot checkpoints at frontier
8,246** (same None flag, shape, dtype and sha256 in every target and ring slot).
Logits equality is not dumped directly; it rests on the kernel's per-row order
contract plus canonical and slot identity.

**Measurement scope.** These are warm-cache, greedy, 64-token decode figures on
one prompt per context; the runtime patch accepted 1-8 rows, but every measured
cycle was 2-4 rows, so the numbers describe the 1-5-row band the overlay keeps. They are not whole-request latency (prefill and TTFT are
not included), not a Harness-session measurement, and not a built-payload
measurement — the head kernel was injected at runtime. The adopted-overlay number
is produced by the F.1 experiment.

The magnitude is exactly the DRAM traffic that disappears: the head weight is
129,280 × 5,120 BF16 = **1.323 GB**; the target verify block (3.2-3.4 rows) and
the three-row draft head each re-read it once per row in the installed kernel.
Saved per cycle ≈ (3.36−1)·1.323 + (3−1)·1.323 ≈ **5.8 GB**, and the measured
saving is 7.2-8.0 ms per cycle at ≈800 GB/s. The pass falls 4.7-5.0 ms (6.1-6.2 %) and the
remaining ~1 ms/token comes from the draft head's deferred cost inside
`next_token`, so the end-to-end effect is larger than the pass effect — a
property confirmed independently at all four conditions.

This is a **measured end-to-end −8.2 to −8.4 % per token**, not a microbenchmark
projection; the earlier October prototype measured the same kernel at 3.54× on
four rows in isolation (5.44 ms saved) and modelled 4-6 % decode from the target
head alone, which now looks conservative because it excluded the draft head.

### C.7 Real gaps and non-gaps

**Real, decision-relevant gaps:** (1) the fused decode/verify execution family
(#4658 + #4722) is absent from the payload; upstream measures it on M3 Ultra for
this checkpoint (MTP depth-3 row 1.0-1.4×) but its local incremental effect is
unmeasured; (2) the few-row BF16 head inside it is absent, exact, and measured
locally; (3) the cost-aware depth controller exists but is bypassed for V4.1 (a
policy gap, not an implementation gap).

**Non-gaps:** `row_exact_qmv`, `moe_verify_gather`, `moe_gate_up_fusion`,
generic gate/up fusion, multi-request batching — present but not wired to V4.1, or
irrelevant to a singleton Runtime. MLX `qmv_mma`/`gather_qmm` work does not reach
this shape (D.5). 16-row copy verify is unreleased and low-incidence. M5 NAX is
hardware-excluded.

---

## D. Few-Row MoE Opportunity Assessment

### D.1 Verified current path

The target verify block is 2-4 rows, top-6 of 384 routed experts + 1 shared
(config confirmed). `MoE.__call__` takes the short path (`rows < 32`), so each
route is an independent **one-row gather matvec**: `mx.gather_qmm` for gate, up
and down, plus the fused SwiGLU/act-quant and the native
`deepseek_v41_grouped_expert` epilogue (`PAY language.py:399-466`). Per-route
weight decoding is therefore repeated for every route, and duplicate routes are
not shared.

### D.2 Expert overlap — existing measurement, and what it bounds

The October observer recorded 1,280 target layer calls at a fixed four-row width
(`AUD` references `artifacts/mtp-verification/low-overhead.json.gz`,
`docs/mtp-verification-compute-investigation.md:190-219`):

- 30,720 assignments (4 rows × 6), but **22,729 active expert invocations**;
  mean local occupancy **1.352 rows**, maximum 4; 74.8 % of active invocations are
  singletons (55.4 % of assignments).
- Mean active experts per layer call 17.76 of 384. A sorted/flattened replay of
  the real routes preserved output but was **not faster** (0.495 vs 0.481 ms).
- Perfect once-per-active-expert reuse would remove **26.0 %** of assignment-based
  weight reads at four rows — an optimistic traffic bound, not a speedup.

Two quantities must be kept apart, because only one of them bounds weight reads:

- **duplicate references** — Σ over active experts of (n−1), the extra assignments
  beyond the first. The histogram gives 3,930·1 + 1,306·2 + 483·3 = **7,991** of
  30,720 assignments = **26.0 %** at four rows (6.24 per call).
- **pair overlaps** — Σ C(n,2) = **10,746**, i.e. **1.40 shared experts per row
  pair** (8.40 per four-row call). An expert taken by three rows counts three
  times here, so this is *not* the weight-read saving.

The saving in weight reads is bounded by the duplicate references, so 26.0 % is
the four-row bound. Production cycles mix 2-4 rows (2: 12-19 %, 3: 32-38 %,
4: 42-52 % across contexts), but the R=2/R=3 bounds are **not derivable** from
this aggregate: the observer stored per-call counts, not expert IDs, so no prefix
can be replayed. The defensible statement is 26 % at four rows, lower at the
narrower widths, with no fabricated value in between.

### D.3 Traffic accounting and the dedup bound

Per verify row a layer reads 6 experts × 3 matrices × 5,120 × 2,304 × 0.5 B
(MXFP4) ≈ **106 MB**; across 40 layers and 3.36 rows that is ≈14 GB per pass,
comparable to the dense attention projections (≈12 GB) and well above the BF16
head (≈4.4 GB target + 4.0 GB draft before the fix). Dedup bounded by the measured
four-row duplicate-reference rate (26 %) would therefore avoid at most ≈3.6 GB per
pass ≈ 4.5 ms at 800 GB/s ≈ 5.5 % of the verify pass — **a bandwidth estimate
under ideal once-per-expert reads**, not a measured ceiling: it assumes
bandwidth-bound matvecs, no cache hits for duplicates, no padding/occupancy cost
and perfect grouping. At production widths the bound is lower and unquantified.

### D.4 Candidate strategies

| Strategy | Status | Assessment |
| --- | --- | --- |
| Expert-union grouping / multi-row expert execution | not implemented locally; TensorFold does it (D.5) | bounded 3-5 % of pass; needs a route-plan kernel and two tiered kernels |
| Gate/up fusion | present upstream for V4.1 only inside #4658's fused MoE | part of C1; no separate local fusion left |
| Shared weight decoding | same as union grouping | same bound |
| Padding elimination | TensorFold tiers 2/4/6/8 with no padding stores | worth copying if the technique is ported |
| Sorted/flattened replay | **measured locally** | preserves output, 0.495 vs 0.481 ms — no gain by itself |
| Reuse Prefill kernels at small shapes | not applicable | P6 kernels are 8,192-row paths |
| `gather_qmm` / MLX kernel waiting | audited | not a lever (D.5) |
| Approximate expert selection | excluded | would alter official Router semantics |

### D.5 Independent implementations

- **TensorFold** `da397fdd` (tag `v1.3.2` = `b472b9f8`), Apache-2.0: multi-row
  MXFP4 expert decode, one 32-value group decoded once and streamed through 2-16
  rows (`experts.metal:239-278`), pass tiers 2/4/6/8 and 2/4 (`:281`), no padding
  stores, official V4.1 dims exactly (5120/2304/384/top-6), M3 Ultra numbers in
  the changelog (5-17 % at one and two streams). Not NAX-only. Bit-equality is
  upstream-claimed and structurally plausible, **not test-verified by us**. Its
  2-5 % at three/four streams matches the analytic bound above.
- **ds4-v41-m3ultra** `43f6851c`, MIT: all five identifiers exist
  (`VERIFY_STACK`, `VERIFY_COPIES`, `VERIFY_DECODE`, `VERIFY_INDEXED`,
  `ROWS_MMA`). Most valuable finding is not arithmetic: verify-block median
  79.8 → 70.1 → 72.5 ms across its switches, `ENGRAM_ASYNC` removing ~30 ms of
  idle before each six-row verify block, and `DECODE_QUEUE` taking 8K decode
  48.6 → 36.2 ms "almost all of it idle time". That is independent corroboration
  of the local diagnosis (host/idle on the critical path) and of E11's direction;
  `ROWS_MMA`/`VERIFY_INDEXED` are explicitly not bit-exact and are excluded.
- **MLX** `v0.32.2` = `1f8e74e3` has **no** `qmv_mma`; it arrives in 0.32.5
  (#4712/#4787) but is only reachable from dense `dispatch_qmm_t` with M≤16 and
  N≥4096 — `gather_qmm` never takes it, and 2304×5120 fails the gate anyway;
  NAX needs M5. Discussion #3801 self-corrects to "gather_qmm is within ~10 % of
  the union-bytes floor" and locates the residual verify cost in the
  indexer/attention path and per-cycle sync, not expert bytes.
- **dflash-mlx** `60803233`, Apache-2.0: `verify_qmm` exists but is affine
  4-bit-only (`bits == 4`) and NAX-gated (`applegpu_g17*`); pattern only.
- **moe-small-l-bench** `bc96a516`: **no LICENSE file** — cite the methodology,
  do not reuse code.

### D.6 Verdict

Few-row MoE is a **real but second-order term**: the measured bound is 26 % of
routed-expert weight reads at four rows (lower at production widths,
unquantified), which is an ideal-dedup bandwidth estimate of up to ~5 % of the
verify pass — not a measured speedup. Local measurements show sorting alone buys
nothing, and the only concrete implementation (TensorFold) reports 2-5 % at 3-4
concurrent *streams*, which is not the verify row count. It is not the largest
remaining opportunity, and it should be attempted only after the execution-side
work in F. The routing statistics above are retained for the deferred predictor
hypothesis (G).

---

## E. Candidate Ranking

Ranking rule: measured end-to-end effect and critical-path compression, not
ease. "Expected" is an Amdahl estimate on the measured share, labelled
`measured`, `upstream-reported` or `analytical`.

### E.0 Hypothesis verdicts

The five research hypotheses were treated as independent and are answered from
source and measurement, not assumption.

| Hypothesis | Verdict | Evidence |
| --- | --- | --- |
| **H1 — official cost-aware MTP scheduling** (DeepInfer's performance-aware width selection improves settled tokens per cost) | **Partly transferable, not a new algorithm.** The objective (expected settled / expected cost) and the machinery (measured per-depth cost, measured marginal, probes, score gate) already exist in the payload as oMLX's generic `_DepthController`; V4.1 bypasses it. DeepInfer's genuinely new input is the per-position confidence prior, which is computed only in the separate `forward_spec` entry (`dspark.py:141-190`), not on the production `proposal_forward` path, so adopting it needs one extra head call per cycle. Bounded at a few percent pending a live policy A/B; ranked C3. | B.1-B.2, B.7, E.3 |
| **H2 — fused Target Verify execution** (upstream has fused decode/multi-row verify absent locally) | **Confirmed, and it is the largest gap.** oMLX #4658/#4722 shipped the fused decode + verify family in v0.7.1/v0.7.2 for the official checkpoint, validated on M3 Ultra; the payload is v0.7.0 plus four v0.7.1 overlays, so it is missing exactly this. The one numerically exact slice (the head) measures −8.1 to −8.4 % per token locally; the fused path's local incremental effect is unmeasured, and upstream's MTP depth-3 row spans 3-30 % per token across three prompts. Ranked C2 primary, C1 conditional next. | C.2-C.6, F.1 |
| **H3 — few-row MoE weight reuse** (repeated expert weight reads across verify rows) | **Real but second-order.** Measured four-row occupancy is 1.352, i.e. 7,991 duplicate *references* of 30,720 assignments (26 %); production mixes 2-4 rows so the effective bound is lower but is not derivable from the aggregate histogram. An ideal-dedup bandwidth estimate is 2.5-3.6 GB/pass; sorting alone is a measured null; TensorFold's released kernel reports 2-5 % at 3-4 *concurrent streams*, which is not the verify row count. Ranked C4, deferred. | D.1-D.5 |
| **H4 — few-row projections and Hyper-Connections** (small-row paths less efficient than prefill) | **No separate gap found.** The dense MXFP8 projections already use MLX's four-row wide qmv (weights read once for the block); the only per-row weight re-read in the pass was the BF16 head, which is H2's measured slice; the HC projection is fused only at ≥256 rows, but the HC share did not appear as a large term and its pre/post kernels are already fused. | A.3, D.3, C.6 |
| **H5 — verification graph and synchronization** (DeepInfer's target-sampling, input-prep, graph-reuse, output-buffer changes) | **Mostly already equivalent or hardware-specific.** One host sync per cycle, deferred draft consumption under `async_eval`, and E11's layer pipelining already exist; CUDA-graph capture, pinned/mapped output and event timers have no MLX counterpart. The remaining host encode is addressed by H2's dispatch reduction, not by a new synchronization scheme. | B.3-B.4, B.7 |

Additional hypothesis introduced during the audit (deferred, not tested):
heterogeneous speculative expert routing via ultra-low-bit shadow layers (G.1).

### E.1 Ranked candidates

| Field | C1 Fused verify execution | C2 Few-row BF16 head | C3 Cost/confidence depth policy | C4 Multi-row MXFP4 expert dedup | C5 Attention dispatch below 512 slots | C6 16-row copy verify | C7 MLX upgrade (qmv_mma) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Source | oMLX #4658 `3bb91628` (v0.7.1) + #4722 `3e2316f0` (v0.7.2): `decode_fused.py`, `decode_layer.py`, `decode_moe.py`, `fused_attention.py`, `packed_kv.py`, `head.py`, `kernels.py`, `quantization.py`, `language.py`, `cache.py`, `mtp.py` | same commit, `deepseek_v41/head.py:13-16,45-66` (kernel only) | local `_DepthController` (`PAY batch_generator.py:2469-2870`, bypassed by `deepseek_v41/mtp.py:56`) + DeepInfer confidence prior (`UP-DF mtp_varlen.hpp:191`, local `dspark.py:188`) | TensorFold `da397fdd` `experts.metal:239-281` (+ route-plan `experts_kimi.metal:41`) | local `packed_attention.py:365-380`; MMA path | oMLX #5779 `5eeb28dd` (HEAD only) | MLX 0.32.5 #4712/#4787 |
| Current gap | entire fused decode/verify family absent from the payload | installed head re-reads the 1.323 GB weight per query row, ≤5 rows | V4.1 bypasses the cost-aware controller; per-position confidence unused; `cycle_ms` ignored | routes are per-assignment gather matvecs; duplicates not shared | the 496-slot case selects fused, not MMA, at 1.65× | no 16-row verify; local copy overlay narrow | `qmv_mma` absent from 0.32.2 |
| Target workload | every verify pass | every verify pass (target + draft head) | every verify cycle | 2-4-row verify blocks | verify attention, 496 ≤ slots < 512 | verbatim re-output turns only | dense projections |
| Bottleneck contribution | ~150 → ~15 dispatches/layer; the un-decomposed outside-capture term plus capture encode | 5.8 GB/pass of redundant head reads (target 3.1 + draft 2.7; measured 6 % of pass) | 12.7-13.0 ms per extra row vs 0.31-0.48 tokens; measured fixed-arm spread 3.5-7 % | ≤26 % of routed reads = 2.5-4.5 ms/pass | isolated leaf 0.900 vs 0.546 ms at 496 slots (1.65×); pass share unmeasured (per-call submission is included, so the values must not be summed) | incidence 0.593 % of drafts | none for MoE; possibly dense leaf |
| Expected improvement | **unmeasured locally**; upstream MTP depth-3 on the official checkpoint: 28.6/40.3/30.3 → 40.9/41.6/42.3 tok/s (1.0-1.4×, i.e. −3 to −30 % per token across three prompts), and that row includes the numerics change; the 150 → 15 dispatch figure is single-token decode | **−8.13 / −8.25 / −8.21 % per token** (2K/8K/32K), **−8.44 %** at 8K with E11 — measured | no measured value; the descriptive model (E.3) prefers 4 rows at 2K/8K/8K+E11 and 3 rows at 32K, from a selection-biased sample; needs a live A/B | ideal-dedup bandwidth estimate 3-5 % of pass; TensorFold reports 2-5 % at 3-4 concurrent streams | unknown; if the 0.35 ms/layer ratio were GPU time it would be up to ~14 ms/pass (17 %), but the isolated per-call sync inflates it — needs one targeted diagnostic, and WP-V2's fused attention kernels subsume the mechanism | <0.1 % session; −8.3 % on a copy turn | 0 (not reachable) |
| Evidence quality | upstream-measured MTP depth-3 row (M3 Ultra, original checkpoint), prompt-confounded and including the numerics change; no local measurement | **measured**, 3/3 pairs at four conditions, canonical identical | measured fixed-arm matrix + preliminary cost model (E.3), no live policy test | upstream-reported + local descriptive occupancy, not a measured speedup | measured leaf, output not bit-identical | measured incidence + upstream implementation | source-level containment facts |
| M3 applicability | yes (plain Metal; NAX optional) | yes | yes | yes (not NAX-only) | yes | yes | yes but unreachable shape |
| Numerical fidelity | reference rounding points; fp32 order free; **changes the qualified profile** | none — per-row arithmetic identical; measured identical canonical output | discrete policy change only; width changes can change logits at ties | per-row chain identical by construction; must be test-verified | **not identical** (max output diff 0.015625) | target-verified copy output | decoder/rounding changes |
| State correctness | rollback state rebuilt from the same rows; 283-slot gate applicable | post-layer only; cannot touch KV; canonical+cycles identical | width changes alter cycle counts, not state contract | output identical → state identical if bytes equal | no state-contract change; the numeric path differs | output-preserving by construction | n/a |
| Implementation scope | large: ~3.8k lines upstream across 12+ modules + verify-state seam | tiny: kernel body of one function; guard set unchanged | small: controller selection + p-vector + tests | medium: route-plan kernel + two tiered kernels + layout gate | tiny dispatch threshold | medium (unreleased base) | dependency upgrade |
| Upstream alignment | **reduces** divergence: retires all four local overlays; adds no new kernel invention | upstream kernel adopted; installed 1-5-row applicability and guards kept | uses upstream controller; confidence prior is DeepInfer-derived | new local kernel family (TensorFold port) | local divergence | upstream HEAD only | upgrade divergence |
| License | MIT | MIT | MIT / Apache-2.0 | Apache-2.0 | MIT | MIT | MIT |
| Validation | incremental A/B on a candidate payload: E11 → head → head+fused at 2K/8K/32K/128K; decode and whole-request reported separately | in-process measured; adoption gate = built-overlay, E11-on A/B (both arms' slots/logits/frontier, whole-request timing, non-greedy case) | live A/B off/on policy, 4 contexts | bit-exact per-row tests + 64-token benchmark | not adoptable without numerics campaign | copy-bearing turn benchmark | shape gate |
| Recommendation | **Next candidate — conditional** | **Proceed — primary** | **Investigate after C1** | **Defer (second-order)** | **Investigate inside WP-V2 only** | **Defer** | **Reject as a MoE lever** |
### E.2 Amdahl view and what may be claimed

The verify pass is 79.7-87.8 % of `decode_s` (76.1-87.8 % including
continuations). With E11, the pass is 75.2 ms at 8K and per-token decode
34.5 ms. The only measured end-to-end effect in this audit is WP-V1: a 4.7-5.0 ms
pass reduction (6.1-6.2 %) becomes 8.1-8.4 % of decode per token because the
draft head is included.

No additive claim is made for the fused family. Its local incremental effect over
E11 and over the head is **unmeasured**; the upstream MTP depth-3 row on the
official checkpoint spans 1.0-1.4× across three unidentified prompts (3-30 % less
time per token) and includes the reference-numerics commit, so it cannot be used
as a local estimate. The measurement ladder in F.2 exists to produce that number
before any adoption decision.

For scale: anything below ~5 % of decode is not worth a numerical
re-qualification. That threshold excludes C6 and C7. C5 is not excluded by
magnitude — its isolated 1.65× could be large — but it is not a standalone
candidate: its accounting is per-call submission-inflated, its output is not
bit-identical, and the fused path's attention kernels replace the dispatch, so it
is evaluated inside that work rather than reopened on its own.

### E.3 Preliminary cost model for the depth question (C3)

From the same runs, the per-cycle data (25-26 cycles per context, production
policy) gives acceptance probabilities and a linear cycle cost. The estimator is
`P(m ≥ j | k ≥ w)` on the **same observation set for every j at that width**;
this probability is already cumulative over positions (m ≥ j requires the first j
matches), so the expected settled tokens for width w is
`1 + Σ_{j≤w} P(m ≥ j | k ≥ w)` and no cumprod is applied again.

| Context | E[settled] rows 2 / 3 / 4 | cycle fit (ms) | settled/ms rows 2 / 3 / 4 | best |
| --- | --- | --- | --- | --- |
| 2K | 1.808 / 2.333 / 2.727 | 39.0 + 12.99·rows | 0.02781 / 0.02991 / 0.02997 | rows 4 by 0.2 % |
| 8K | 1.800 / 2.381 / 2.846 | 40.6 + 12.67·rows | 0.02730 / 0.03029 / 0.03118 | rows 4 by 2.9 % |
| 32K | 1.840 / 2.409 / 2.692 | 40.1 + 12.95·rows | 0.02786 / 0.03050 / 0.02928 | rows 3 by 4.0 % |
| 8K + E11 | 1.800 / 2.381 / 2.846 | 35.1 + 12.97·rows | 0.02951 / 0.03219 / 0.03274 | rows 4 by 1.7 % |

This is a **descriptive** model, not a policy result. The width was chosen by the
acceptance controller, so the width-3 probabilities are conditioned on
post-full-accept cycles: E[rows 4] = 2.846 is close to the WP-1 fixed-4 arm's
2.95, while E[rows 3] = 2.381 is biased above the fixed-2 arm's 2.138. It also
disagrees with the fixed-arm measurements across contexts (32K prefers 3 rows
here; WP-1's fixed corners prefer more), which is exactly why C3 needs a live A/B
and cannot be decided by simulation. Two robust observations survive: the cycle
cost is cleanly linear (12.7-13.0 ms per row at every context, matching WP-1's
12.25 ms), and **E11 compresses the fixed term much more than the marginal term**
(40.6 → 35.1 ms, per-row unchanged), so the optimal width will move on a fused
path and the WP-2 depth verdicts must be re-measured there rather than reused.

The five policy classes the brief asks to compare resolve as follows. Current
production, fixed depths and acceptance-driven caps are *measured*; the two
cost-aware classes are not, and cannot be replayed offline:

| Policy class | Status on this evidence |
| --- | --- |
| Current production (`cur = min(3, accepted+1)`) | measured: 3.23-3.40 rows/pass, 2.46-2.56 settled/pass, 36.3-37.4 ms/token |
| Fixed depth 1-5 | measured at 8K/32K (WP-1) and fixed width 4 at 2K/128K (WP-2); no constant width wins at four lengths |
| Acceptance-driven adaptive with another cap | measured at four lengths (WP-2 G3): cap 4 is −4.55 % at 8K but slower at 2K/32K/128K |
| DeepInfer-inspired cost-aware (settled/cost with a measured marginal) | not measured; the corrected model above prefers 4 rows at 2K/8K/8K+E11 and 3 rows at 32K — a context-dependent answer from a selection-biased sample |
| Context-dependent cost-aware (per-request/per-cycle width) | not measurable offline: widening changes unobserved matches and can change logits; needs a live A/B on a fused path |

An offline comparison can therefore bound the *space* (a few percent, strongly
context-dependent) but cannot claim a speedup. The earlier "all contexts prefer
3 rows" and "−2 to −4 %" statements were wrong (the estimator double-counted the
prefix, and the confidence prior is not on the production path); they are
withdrawn.

### E.4 Why the unresolved GPU attribution does not block the narrowed decision

Phase F of the brief asks whether the missing host/GPU split prevents a justified
selection. It does not, because the selected task is justified by a *measured*
end-to-end effect and not by an attribution model: the head kernel removes
5.8 GB of redundant DRAM traffic per cycle and measures −8.1 to −8.4 % per token
at four conditions, with an identical canonical sequence at every context and
bit-identical 283-slot checkpoints at 8K (C.6, F.1). The fused family is not
selected; it is a conditional next candidate whose incremental effect must be
measured (F.2), so no attribution estimate is needed to justify it either.

A narrow diagnostic (forcing the two attention paths inside a real pass, or
timing `host_arr.tolist()`) would improve a *magnitude* estimate for the fused
work. It is not a prerequisite: the fused decision is gated on the ladder effect
and on the profile re-certification, both of which are measured directly.

## F. Recommended Implementation Plan

### F.1 Primary work package — WP-V1: adopt the upstream few-row BF16 head, alone

**Objective.** Replace the installed per-query BF16 vocabulary-head kernel with
upstream oMLX #4658's weight-once NQ kernel (same per-row accumulation order) for
the inputs the installed function already accepts (1-5 rows, existing guards), so
a verify block reads the 129,280 × 5,120 matrix once instead of once per row,
without changing a rounding point, the applicability set, the acceptance/sampling
rule, any cache/rollback path, or the numerical profile.

**Target execution path.** `_run_verify_cycle_chain` → `_call_backbone_captured`
→ the last `language.Block.__call__` → `language.project_logits` (`head.py:38`),
and `_dspark_next_drafts` → `dspark.proposal_forward` → `project_logits` for the
three-row draft head.

**Measured bottleneck.** 1.323 GB per query row; 5.8 GB per cycle across the
target block (3.2-3.4 rows) and the three-row draft head; measured 7.2-8.0 ms
saved per cycle and −8.1 to −8.4 % per token (C.6).

**Relevant upstream implementation.** oMLX `3bb91628` (PR #4658),
`omlx/patches/deepseek_v41/head.py:13-16,45-66`; first released in v0.7.1 (it
raises the row limit to 8 there, 16 from v0.8.0 — that widening is **not** part of
WP-V1).

**Proposed changes.** Replace only the kernel body inside the installed
`project_logits`, keeping the installed applicability contract byte for byte:
BF16 weights, `x.shape[-1] == width`, **1 ≤ rows ≤ 5**, `width % 4 == 0`,
`width ≥ 256`, `rows ≥ 4096` (weight rows) and a GPU device; everything outside
that set keeps the existing FP32 matmul fallback. The v0.7.1 reference
(`3bb9162`, `head.py:45-57`) still carries the `rows < 4096` guard but widens the
supported band to `MAX_ROWS = 8`; the later HEAD drops the guard. WP-V1 takes
neither change: 6-8-row calls — reachable in this Runtime only by a forced depth
of 5, which is 6 rows — keep the old matmul path, so no caller outside today's
1-5-row contract changes behaviour. Within 1-5 rows the kernel loops all NQ rows
with one weight load over the same per-row dot/reduction order. A leaf test pins
the predicate (5/6/8 rows, small vocabulary, CPU, non-BF16, width guards) to the
installed function and asserts bit-identical outputs for the 1-5-row band.

**Files and components.** `third_party/mtp/` (new overlay and
`execution_manifest.json` provenance), the wheel build. No `ds41f_mlx` source
change.

**Expected performance benefit.** Measured in-process: −8.128 / −8.245 / −8.208 %
per token at 2K / 8K / 32K and −8.443 % at 8K with E11; a fixed-driver rerun at
8K+E11 gives −8.202 % (2/2 pairs), and the verify pass falls 6.1-6.2 %. These are
warm-cache, greedy, 64-token decode figures; they are not whole-request or
Harness-session numbers, and the built-overlay effect is still to be measured.

**Evidence.** C.6, A.3, `head-experiment.json` (all contexts plus the rerun and
the per-arm slot dumps).

**Numerical and state risks.** Low. The kernel keeps each query's dot/reduction
order (upstream comment, and the October real-operand test measured
`max_abs_error = 0.0`), runs after the last layer, and cannot touch KV; canonical
identity held in every measured arm, and the 8K+E11 rerun's four arms have
bit-identical 283-slot checkpoints at frontier 8,246. Residual risks: the
fallback contract for >5 rows (6-8-row calls keep the matmul path, as today), and
the fact that "identical logits" is a contract plus canonical/slot evidence rather
than a direct logits dump.

**Dependencies.** None beyond the build; works with or without E11.

**Minimal decisive experiment.** Build the overlay into a candidate wheel; run the
E11-on paired A/B (off = installed, on = candidate) at 2K/8K/32K/128K, 64 greedy
tokens; compare canonical tokens, both arms' 283-slot checkpoints and frontier,
and the per-row head outputs; report `decode_ms_per_token` and whole-request wall
time separately; then one live two-turn session, and one non-greedy case
(`temperature > 0` with a fixed request `seed`) in both arms.

**Acceptance criteria.** (i) bit-identical canonical tokens at all contexts and on
the session; (ii) bit-identical 283-slot checkpoints and equal frontier on the
built overlay; (iii) per-row head outputs bit-identical to the installed kernel for
1-5 rows, and the applicability predicate (6/8 rows, small vocabulary, CPU,
non-BF16, width guards) selects the same matmul fallback as the installed
function; (iv) decode ms/token improved at all four contexts with E11 on; (v) no
TTFT, capacity, admission, multimodal, thinking-control or streaming change;
(vi) no peak-memory or stability regression; (vii) **non-greedy**: one 8K case
with `temperature > 0` and a fixed request `seed` (`generation_policy.py` exposes
`seed` as best-effort) produces the same sampled sequence in both arms with the
RNG stream fixed, exercises at least one rejection with partial rollback and a
correct continuation, and keeps the Target/Draft frontier and 283 slots equal.

**Rollback.** Single-file overlay; rebuild without it. The deployed `0af0910`
wheel and the 2026-12-02 rollback archive remain the rollback truth.

**Explicit non-goals.** No fused verify, no numerical-profile change, no
MLX/dependency change, no depth-policy change, no engine/scheduler change, no
multi-row expert work.

**Implementation status (2026-12-02).** Landed as
`third_party/mtp/head-weight-once.patch` (last entry in `OVERLAYS`, pinned by
`head-weight-once.json`) with `tests/test_head_weight_once.py`. A candidate
wheel built from the retained source export plus the five ordered overlays was
measured against the admitted payload's own `project_logits` through the
production app. Measured gates pass: (i) identical canonical 64-token
sequences at 2K/8K/32K/128K and on the two-turn session — in-process and through
a real `ds41f-serve` HTTP process started by each venv's own interpreter, with
the serving process recording its loaded head path and SHA-256 (control
`4cc40064…`, candidate `e53419fb…`, i.e. different files; identical SSE content
and usage; 287 E11 attempts, 0 failures, in both arms); (ii) **all six
arms per context** have bit-identical 283-slot checkpoints at the same frontier;
(iii) 13/13 predicate cases and 1-5-row outputs (real head weight,
`max_abs_error = 0.0`) match the admitted file; (iv) `decode_ms_per_token` falls
**−6.88 / −7.51 / −8.29 / −6.77 %** at 2K/8K/32K/128K with E11 installed
(warm request wall falls 2.820→2.687 / 2.631→2.445 / 2.541→2.350 /
3.209→3.021 s); (vii) a non-greedy 8K case (`temperature=0.8`,
`seed=20261202`) produces the same sampled sequence in both arms with 16
rejections per arm and identical 283 slots.

`(v)-(vi)` were re-run on the installed payload during the **2026-12-03
adoption**: cold TTFT 20.50 → 20.93 s (+2.1 %, within the admitted payload's own
1.6 % run-to-run spread; content and usage identical); MLX peak memory after
load and after an 8K request **bit-identical** (311,557,023,676 B and
319,454,592,220 B); seeded `reasoning_effort=high` output bit-identical;
96×96 image request content/usage identical; capacity/vision/thinking code
byte-identical to the rollback archive; an 8K built A/B on the installed payload
−7.449 / −7.500 % per token with identical canonical tokens and four 283-slot
checkpoints at frontier 8,223; and an identical live two-turn session. `ds41f
inspect` PASS with the unchanged `1c2c5c38…` identity.
The built-overlay deltas are smaller than C.6's in-process −8.1 to −8.4 % because
these runs drew different prompts (2,026/8,159 tokens) and a lower 8K acceptance
(2.207 vs 2.56 settled/pass), so the same absolute saving is divided by more
fixed per-cycle cost; absolute ms/token are not comparable across sessions.
Evidence: [performance-wpv1-head](performance-wpv1-head/README.md). Production
now runs `c035f55` with the five-overlay oMLX payload on `127.0.0.1:8000`
(deployment record: `artifacts/production-wpv1-20261202T151726Z/report.md`).
Rollback: `/Volumes/SDXC-512/ds41f-1017-wpv1-rollback-20261202T151726Z/`.

### F.2 Next candidate — WP-V2: fused verify, behind an incremental measurement

Entry conditions: WP-V1 is landed and measured. Then:

1. Build the candidate payload described in C.4 (v41 family at the v0.7.2 state
   plus the minimal batch-generator verify seam), keeping the engine at 0.7.0.
2. Measure the ladder in one process where possible — current E11 → head only →
   head + fused — at 2K/8K/32K/128K, 64 greedy tokens; report the verify pass,
   `decode_s` per token and whole-request wall time **separately**; dump both
   arms' 283 slots and frontier.
3. Only after the incremental effect and the numerical diff are known, select the
   profile route (F.3) and decide adoption.

The upstream justification is the PR's own MTP depth-3 row on the official
checkpoint: 28.6 / 40.3 / 30.3 → 40.9 / 41.6 / 42.3 tok/s (1.0-1.4×, i.e. −3 to
−30 % time per token across three prompts). That row includes the reference
numerics commit, does not identify the prompts, and says nothing about E11 or the
head; the single-token 21.0 → 34.1 tok/s and the 150 → 15 dispatches/layer
figures are not verify measurements and are not used as a local estimate.

### F.3 Companion work package — WP-V3: numerical-profile re-certification (required before fused verify ships)

The fused family changes more than FP8 rounding: FP4 activation/KV packing, the
indexer's dtype/precision, Engram weighting and RoPE table construction are all
part of commit 3 of #4658. The Runtime also keys image behaviour to the profile
string, so a new profile is an **admission and capacity change**, not only a
numerics change:

- `production_mtp.py:105` refuses any profile other than
  `flash-1017-pre-woa-fp8-v1` when the aggregate image patch budget is exceeded
  (`aggregate image patch budget exceeded (unqualified numerical profile)`);
- `multimodal.py:370` and `capacity.py:47` switch `sequential_pixels`,
  `max_request_pixels` and the source-pixel validation mode on the same equality.

WP-V3 must: (i) enumerate each reference deviation of #4658 against the installed
profile and classify it (bitwise, bounded fp32 order, behaviour change); (ii)
define the new profile or the mixed rule and replace the string equalities with
capability registration where a capability, not a name, is meant; (iii) test
history-image continuation, the aggregate-patch-budget refusal, pixel
validation/capacity advertisement, admission, and canonical/slot/sampling
equivalence on the new profile; (iv) keep v1 selectable for rollback.

### F.4 Later — WP-V4: depth policy on the fused path

Use the corrected E.3 model only as a prior. Re-measure the four-context depth
matrix on the fused path, include the `forward_spec` confidence-head computation
and its dispatch in the policy cost, and judge by canonical correctness and state
consistency, not identical cycle counts.

### F.5 Proportional acceptance gates (for any future implementation)

G0 diagnostic / G1 leaf / G2 state / G3 serving / G4 integration as in the
roadmap, plus: (i) a "numerically exact" claim requires bit-identical canonical
tokens **and** bit-identical 283 slots and equal frontier on the **built overlay**;
(ii) an arithmetic change without bit identity requires a stated tolerance,
reference-model agreement, canonical tokens at 2K/8K/32K/128K and the profile
decision of F.3; (iii) width-changing policies are judged on canonical
correctness, state consistency and sampling semantics, not identical cycle counts;
(iv) microbenchmarks never substitute for `decode_ms_per_token`, whole-request
latency and a Harness session; (v) the measured E11 configuration
(`DecodePipeline(8)`, installed) is the baseline and both arms run it.

## G. Deferred Research and Rejected Candidates

### G.1 Deferred research — heterogeneous speculative Expert Routing (H6)

**Hypothesis.** An optional asynchronous Expert-Routing predictor on an RTX 4090
(1-bit shadow layers, low-rank expert approximations, or a small trained router
predictor) could prepare expert weights before the M3 Ultra's Target Verify needs
them, with advisory-only predictions that never replace official routing.

Sequence if pursued: (1) oracle routing from recorded exact expert IDs; (2) an
upper bound from a concrete preparation mechanism (prefetch, residency, placement);
(3) delayed and imperfect prediction simulation; (4) a lightweight predictor;
(5) optional RTX 4090 integration. The audit's routing statistics — 17.76 active
experts per four-row layer call, occupancy 1.352, 26 % duplicate *references* (and
1.40 shared experts per row pair) — are the quantifiable local input and are
retained in `AUD`. Nothing was implemented.

### G.2 Rejected

| Candidate | Reason |
| --- | --- |
| Attention dispatch below 512 slots (fused → MMA) | measured 1.65× on the isolated leaf (0.900 → 0.546 ms at 496 slots) but outputs are **not bit-identical** (max diff 0.015625) and the pass share is unmeasured: per-call submission is inside those numbers, so they cannot be summed (the R1 investigation's own warning). Not a standalone change; the fused path's `split_attention`/`window_attention_bq` replace the dispatch, so evaluate it there. |
| Sorted/flattened expert replay as a speedup | measured 0.495 vs 0.481 ms — sorting alone does not create a multi-row expert GEMM |
| MLX `qmv_mma` / gather_qmm waiting | `gather_qmm` never reaches `qmv_mma`; the shape fails its gate; NAX is M5-only |
| MLX SDPA / `TK=4` register-spill fix | MLX 0.32.2/0.32.5 reject `head_dim 512` / `q_len×GQA = 64 > 32`; unreachable for this attention layout |
| DeepInfer DP coordination, CUDA graphs, pinned/mapped H2D | hardware-specific or architecturally excluded; single-device `disable` branch equals the pre-December algorithm |
| Per-request ragged verification width (DeepInfer #4) | the Runtime admits one active generation, so the global budget has no counterpart; ragged rows unverified against the installed path |
| Re-quantization / a different checkpoint profile | breaks checkpoint fidelity; no measured bottleneck requires it |
| Using the single-token 21.0 → 34.1 tok/s as the verify estimate | the PR's own MTP depth-3 row is 1.0-1.4× across three unidentified prompts and includes the numerics commit; 150 → 15 dispatches/layer is single-token decode. The fused family's local effect is unmeasured (F.2) |

### G.3 Deferred (not rejected)

| Candidate | Why deferred |
| --- | --- |
| 16-row verbatim-copy verify (#5779) | copy incidence measured 0.593 % of drafts (<0.1 % session); implementation is HEAD-only and 9-16-row Engram exactness is unreleased |
| Engram `madvise` / verify-batch advise | E11 already changed the engram-boundary eval (18.83 → 11.86 ms); remaining advise path unmeasured |
| Sampler/forward cost split, median-of-medians estimator | small, no semantic effect; bundle with WP-V4 (depth policy) rather than a standalone task |
| Weight page-cache residency / prefetch | stability/variance work, not throughput; unchanged from the roadmap |
| oMLX upgrade to ≥v0.7.2 wholesale | would also subsume the overlays, but changes 979 files and the engine/scheduler seam (including a locally required semantic-horizon subsystem locked to 0.7.0); revisit only after WP-V1 if maintenance cost matters |

### G.4 Insufficient evidence / open

- The fused path's incremental local effect is **unmeasured**. Upstream's MTP
  depth-3 row spans 1.0-1.4× across three unidentified prompts and includes the
  numerics commit; it is not a local estimate.
- Whether the local verify forward can express per-request ragged rows was not
  inspected (moot while the Runtime is singleton).
- DeepInfer's vendor submodules (DeepGEMM/FlashMLA) were not fetched; only pin
  changes are verified.
- The head measurement used the installed oMLX with a runtime monkeypatch, not a
  built payload; the production install must reproduce it via the overlay.

---

## H. Evidence and artefacts

- **Tracked**, `docs/dspark-target-verify-audit-20261202/`: `README.md` (method,
  identities, reproduction), `head_paired.py` (paired A/B driver, adapted from the
  tracked WP-1 driver, with per-pair validity, per-arm checkpoint dumps and the
  restore-path fix), `analyse_cycles.py` (corrected acceptance estimator),
  `head-experiment.json` (four contexts, the 8K+E11 rerun, per-pair deltas, cycle
  statistics, per-arm slot comparison), and the three upstream fact files
  `deepinfer-facts.json`, `omlx-facts.json`, `independent-facts.json`;
  `sha256sums.txt`.
- **Untracked but retained on this host**, `AUD/`: the full reports
  `deepinfer-report.md` (511 lines), `omlx-gap-matrix.md` (323 lines),
  `independent-kernels.md` (380 lines); raw receipts `head-paired-2k.json`,
  `head-paired-8k.json`, `head-paired-32k.json`, `head-paired-8k-e11.json`,
  `head-paired-8k-e11-rerun.json`, `smoke-head.json`; the four per-arm checkpoint
  dumps under `slots-rerun/`; `cycle-analysis.json`; upstream source copies under
  `sources/`.
- Reproduction uses the **tracked** driver and a fixed corpus (upstream oMLX
  client tree `jundot/omlx@17fce1d9`, `admin/bench_corpora/code_mixed.txt`,
  sha256 `ac3fbc6b16bf18cbc76fd022c1d9ff1b1c4484587815ea6a882b9c7731b2277a`), with
  `VERIFY_AUDIT_CORPUS_DIR` as the override (not a `DS41F_*` name — the Runtime
  rejects unknown `DS41F_*` settings). One model instance at a time; the
  Production Runtime was stopped before these runs and was not restarted.

```sh
cd docs/dspark-target-verify-audit-20261202
mkdir -p /tmp/verify-audit-kv
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
DS41F_KV_ROOT=/tmp/verify-audit-kv \
VERIFY_AUDIT_CORPUS_DIR=/tmp/omlx-client/omlx/admin/bench_corpora \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I head_paired.py \
  --output /tmp/head-paired-8k-e11-rerun.json --target-tokens 8192 \
  --generation 64 --repeats 0 --arms adaptive --paired-head 2 \
  --decode-pipeline --dump-checkpoint-dir /tmp/verify-audit-slots
python3 analyse_cycles.py /tmp/head-paired-8k-e11-rerun.json   # explicit input; empty input exits 2
```

  The four original receipts were produced by the earlier copy of the driver; the
  rerun (2/2 valid pairs, −8.202 %) reproduces the effect with the corrected
  driver. The fixed lines (restore target, per-pair validity, per-arm dumps) run
  after or around the requests and cannot change a recorded timing.
