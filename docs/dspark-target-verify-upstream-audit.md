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

### A.1 Execution identity

| Item | Observed value |
| --- | --- |
| Repository | `kiojuvr/ds41f-mlx`, `/Volumes/SDXC-512/ds41f-mlx`, branch `master`, HEAD **`fd1fe20`**, clean working tree at audit start |
| Installed package | `ds41f-mlx==0.23.0`, wheel SHA-256 `16f77bfb6b6e0ec7fd757f70965babf7ad4537ef129f6134b90a8ccdda3b8cdc`, built from source **`0af0910`**; installed package files equal the checkout (116/116 at deployment) |
| Execution identity | `1c2c5c385e9a5812880a9f5007a9b704edfecc6bf77b27d7a72c68dcabde1545` (`mtp_identity.inspect`, PASS) |
| oMLX | **0.7.0** (`PAY/omlx/_version.py`, `omlx-0.7.0.dist-info`), upstream base `4d4f5a280bc1739ba2cf39c1cee44fd5cc89cb40`, plus the pinned local export (semantic-horizon/committed-context additions, `artifacts/m33/omlx-semantic-horizon.patch`) and four overlays: `compressed-growth`, `bit-exact-kernels`, `template-reuse`, `context-copy` (`PAY/ds41f_mlx/execution_manifest.json:provenance.overlays`) |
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

1. **Confidence-driven width (genuinely missing).** The local DSpark drafter
   already computes a per-position confidence (`deepseek_v41/dspark.py:188`) and
   the depth policy never reads it (`confidence` does not appear in
   `batch_generator.py`). DeepInfer's cumprod-over-depth rate vector is the
   missing prior; it only orders candidate widths, so it needs no new kernel and
   cannot change row-exact acceptance.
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
| 4 | Weight-streaming verify MoE | `decode_moe.py:1083,1109,1197`; verify reads weights once per pass for B·R rows | v0.7.1 | **no** | original | yes | rows kernels per (token, expert) | part of #1 |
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
| MoE | `decode_moe.py:1083,1109` | gate + top-k + act_quant (1), routed w1+w3 + SwiGLU + shared up (2), routed w2 + shared down + combine (3) — 3 dispatches instead of ~30 |
| HC post | `hc_post` (`:193`) | post · x + Σ comb · res |
| vocab head | `head.py:47` | BF16 head, weights read once for all rows |

The module docstring states the goal: **~15 dispatches per decoder layer instead
of ~150** (`decode_layer.py:1-16`), and its measured consequence on M3 Ultra is
"21.0 → 34.1 tok/s at one request" on the **original** FP8/FP4 checkpoint
(PR #4658 body; same model, same host class). For the verify block the claim is
narrower: each token gets exactly what one-token decode computes for it
(`decode_fused.py:934-951`; test `tests/test_deepseek_v41_fused_decode.py:657-730`).

### C.5 Exactness, and why this is not a numerics-free swap

- The kernels reproduce every rounding point the DeepSeek-V4.1-Flash-1017
  reference fixes and leave free only fp32 accumulation order and transcendentals
  (`decode_layer.py:1-16`, `decode_moe.py:1-22`). That is *reference-faithful*,
  not *bit-identical to the installed profile*.
- `_omlx_verify_exact` (#4722) makes one-token decode use the verify-block
  kernels so a verifier row equals decoding it alone **in the same MTP-armed
  build**; MTP-on versus MTP-off is only within fp32 summation order, and the
  #4722 body says greedy text "can start to differ from main after a while".
- The payload's `pre_woa` activation rounding is the older rule (`amax` floor
  `448·2^-126`, `ceil(log2(amax/448))`, `floor(log2)` binade:
  `PAY/ds41f_mlx/model_execution/activation.py:8-20`, injected into the oMLX
  `wo_a` boundary by `third_party/mtp/compressed-growth.patch:176-187`), while
  #4658 changes exactly those rules (`UP-OMLX quantization.py:35-61`). Adopting
  the fused path therefore **produces a new numerical profile** that is closer to
  the 1017 reference but different from the qualified `flash-1017-pre-woa-fp8-v1`.
  This is the main gate on the primary work package (F).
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

Per-pair deltas: 2K −8.039/−8.246/−8.099; 8K −8.056/−8.328/−8.352; 32K
−8.208/−8.240/−8.176; 8K+E11 −8.101/−8.785/−8.444. Every arm has the same verify
cycle count (25/26), the same rows per pass and the same settled tokens; the
canonical 64-token sequence is identical across every row of every context. The
E11-on arm recorded 1,020 `async_eval` attempts with 0 failures (pipeline
`installed=true`, single inference thread).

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
(#4658 + #4722) is absent and is the only mechanism in the audited upstream set
with a measured M3 effect on the *execution* side of the pass; (2) the few-row
BF16 head inside it (measured, exact); (3) the cost-aware depth controller exists
but is bypassed for V4.1 (a policy gap, not an implementation gap).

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

At production widths the bound is smaller. For rows *R* the duplicate count scales
with row pairs: at R=4, 24 − 17.76 = 6.24 duplicate assignments over 6 row-pairs
(≈1.04 per pair, i.e. ~17 % overlap between two rows' expert sets versus 1.6 % by
chance). Using that per-pair rate (analytical, prefix argument):

| Verify rows R | assignments | expected active | duplicate reduction |
| ---: | ---: | ---: | ---: |
| 2 | 12 | ~10.96 | **~8.7 %** |
| 3 | 18 | ~14.9 | **~17 %** |
| 4 (measured) | 24 | 17.76 | **26.0 %** |

Production widths (2: 12-19 %, 3: 32-38 %, 4: 42-52 % of cycles across contexts)
weight this to roughly **15-20 %** of routed-expert weight reads.

### D.3 Traffic accounting and the dedup bound

Per verify row a layer reads 6 experts × 3 matrices × 5,120 × 2,304 × 0.5 B
(MXFP4) ≈ **106 MB**; across 40 layers and 3.36 rows that is ≈14 GB per pass,
comparable to the dense attention projections (≈12 GB) and well above the BF16
head (≈4.4 GB target + 4.0 GB draft before the fix). A 15-20 % dedup of the routed
part is therefore ≈2-3.6 GB/pass ≈ **2.5-4.5 ms/pass** at 800 GB/s, i.e. **3-5 %
of the verify pass**. That is the analytic ceiling; cache behaviour and kernel
efficiency decide how much is reachable.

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

Few-row MoE is a **real but second-order term**: its analytic ceiling is 15-20 %
of routed-expert weight reads = **3-5 % of the verify pass**, local measurements
show sorting alone buys nothing, and the only concrete implementation
(TensorFold) reports 2-5 % at our stream count. It is not the largest remaining
opportunity, and it should be attempted only after the execution-side work in F.
The routing statistics above are retained for the deferred predictor hypothesis (G).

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
| **H1 — official cost-aware MTP scheduling** (DeepInfer's performance-aware width selection improves settled tokens per cost) | **Partly transferable, not a new algorithm.** The objective (expected settled / expected cost) and the machinery (measured per-depth cost, measured marginal, probes, score gate) already exist in the payload as oMLX's generic `_DepthController`; V4.1 bypasses it. DeepInfer's genuinely new input is the per-position confidence prior, which the local drafter already computes but the policy ignores. Bounded at ~2-4 % pending a live policy A/B; ranked C3. | B.1-B.2, B.7, E.3 |
| **H2 — fused Target Verify execution** (upstream has fused decode/multi-row verify absent locally) | **Confirmed, and it is the largest gap.** oMLX #4658/#4722 shipped the fused decode + verify family in v0.7.1/v0.7.2 for the official checkpoint, validated on M3 Ultra; the payload is v0.7.0 plus four v0.7.1 overlays, so it is missing exactly this. The one numerically exact slice (the head) measures −8.1 to −8.4 % per token locally. Ranked C1/C2, primary. | C.2-C.6, F.1 |
| **H3 — few-row MoE weight reuse** (repeated expert weight reads across verify rows) | **Real but second-order.** Measured four-row occupancy is 1.352 (26 % duplicate assignments), ~15-20 % at production widths, so the ceiling is 3-5 % of the pass; sorting alone is a measured null; TensorFold's released kernel reports 2-5 %. Ranked C4, deferred. | D.1-D.5 |
| **H4 — few-row projections and Hyper-Connections** (small-row paths less efficient than prefill) | **No separate gap found.** The dense MXFP8 projections already use MLX's four-row wide qmv (weights read once for the block); the only per-row weight re-read in the pass was the BF16 head, which is H2's measured slice; the HC projection is fused only at ≥256 rows, but the HC share did not appear as a large term and its pre/post kernels are already fused. | A.3, D.3, C.6 |
| **H5 — verification graph and synchronization** (DeepInfer's target-sampling, input-prep, graph-reuse, output-buffer changes) | **Mostly already equivalent or hardware-specific.** One host sync per cycle, deferred draft consumption under `async_eval`, and E11's layer pipelining already exist; CUDA-graph capture, pinned/mapped output and event timers have no MLX counterpart. The remaining host encode is addressed by H2's dispatch reduction, not by a new synchronization scheme. | B.3-B.4, B.7 |

Additional hypothesis introduced during the audit (deferred, not tested):
heterogeneous speculative expert routing via ultra-low-bit shadow layers (G.1).

### E.1 Ranked candidates

| Field | C1 Fused verify execution | C2 Few-row BF16 head | C3 Cost/confidence depth policy | C4 Multi-row MXFP4 expert dedup | C5 Attention dispatch below 512 slots | C6 16-row copy verify | C7 MLX upgrade (qmv_mma) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Source | oMLX #4658 `3bb91628` (v0.7.1) + #4722 `3e2316f0` (v0.7.2): `decode_fused.py`, `decode_layer.py`, `decode_moe.py`, `fused_attention.py`, `packed_kv.py`, `head.py`, `kernels.py`, `quantization.py`, `language.py`, `cache.py`, `mtp.py` | same commit, `deepseek_v41/head.py:13-16,47` | local `_DepthController` (`PAY batch_generator.py:2469-2870`, bypassed by `deepseek_v41/mtp.py:56`) + DeepInfer confidence prior (`UP-DF mtp_varlen.hpp:191`, local `dspark.py:188`) | TensorFold `da397fdd` `experts.metal:239-281` (+ route-plan `experts_kimi.metal:41`) | local `packed_attention.py:365-380`; MMA path | oMLX #5779 `5eeb28dd` (HEAD only) | MLX 0.32.5 #4712/#4787 |
| Current gap | entire fused decode/verify family absent from the payload | installed head re-reads the 1.323 GB weight per query row, ≤5 rows | V4.1 bypasses the cost-aware controller; per-position confidence unused; `cycle_ms` ignored | routes are per-assignment gather matvecs; duplicates not shared | the 496-slot case selects fused, not MMA, at 1.65× | no 16-row verify; local copy overlay narrow | `qmv_mma` absent from 0.32.2 |
| Target workload | every verify pass | every verify pass (target + draft head) | every verify cycle | 2-4-row verify blocks | verify attention, 496 ≤ slots < 512 | verbatim re-output turns only | dense projections |
| Bottleneck contribution | ~150 → ~15 dispatches/layer; the un-decomposed outside-capture term plus capture encode | 5.8 GB/pass of redundant head reads (target 3.1 + draft 2.7; measured 6 % of pass) | 12.7-13.0 ms per extra row vs 0.31-0.48 tokens; measured fixed-arm spread 3.5-7 % | ≤26 % of routed reads = 2.5-4.5 ms/pass | isolated leaf 0.900 vs 0.546 ms at 496 slots (1.65×); pass share unmeasured (per-call submission is included, so the values must not be summed) | incidence 0.593 % of drafts | none for MoE; possibly dense leaf |
| Expected improvement | **−12 to −18 % per-token decode** (pass −15 to −23 %), analytical from upstream's +13.1 tok/s at one request on M3 | **−8.13 / −8.25 / −8.21 % per token** (2K/8K/32K), **−8.44 %** at 8K with E11 — measured | −2 to −4 % if context classification is good; bounded by the fixed-arm matrix; possibly more after C1 | 3-5 % of pass (2-5 % reported at 3-4 streams) | unknown; if the 0.35 ms/layer ratio were GPU time it would be up to ~14 ms/pass (17 %), but the isolated per-call sync inflates it — needs one targeted diagnostic, and WP-V1's fused attention kernels subsume the mechanism | <0.1 % session; −8.3 % on a copy turn | 0 (not reachable) |
| Evidence quality | upstream-measured (M3 Ultra, original checkpoint) + local analytical | **measured**, 3/3 pairs at four conditions, canonical identical | measured fixed-arm matrix + preliminary cost model (E.3), no live policy test | upstream-reported + local analytic bound, not test-verified | measured leaf, output not bit-identical | measured incidence + upstream implementation | source-level containment facts |
| M3 applicability | yes (plain Metal; NAX optional) | yes | yes | yes (not NAX-only) | yes | yes | yes but unreachable shape |
| Numerical fidelity | reference rounding points; fp32 order free; **changes the qualified profile** | none — per-row arithmetic identical; measured identical canonical output | discrete policy change only; width changes can change logits at ties | per-row chain identical by construction; must be test-verified | **not identical** (max output diff 0.015625) | target-verified copy output | decoder/rounding changes |
| State correctness | rollback state rebuilt from the same rows; 283-slot gate applicable | post-layer only; cannot touch KV; canonical+cycles identical | width changes alter cycle counts, not state contract | output identical → state identical if bytes equal | no state-contract change; the numeric path differs | output-preserving by construction | n/a |
| Implementation scope | large: ~3.8k lines upstream across 12+ modules + verify-state seam | tiny: one function (`head.py:38-66`) | small: controller selection + p-vector + tests | medium: route-plan kernel + two tiered kernels + layout gate | tiny dispatch threshold | medium (unreleased base) | dependency upgrade |
| Upstream alignment | **reduces** divergence: retires all four local overlays; adds no new kernel invention | exactly upstream v0.7.1 code | uses upstream controller; confidence prior is DeepInfer-derived | new local kernel family (TensorFold port) | local divergence | upstream HEAD only | upgrade divergence |
| License | MIT | MIT | MIT / Apache-2.0 | Apache-2.0 | MIT | MIT | MIT |
| Validation | candidate payload; 64-token greedy at 2K/8K/32K/128K; canonical identity; 283-slot gate; pass and per-token time | done; re-confirm on the production payload after install | live A/B off/on policy, 4 contexts | bit-exact per-row tests + 64-token benchmark | not adoptable without numerics campaign | copy-bearing turn benchmark | shape gate |
| Recommendation | **Proceed — primary** | **Proceed — step 0 of C1** | **Investigate after C1** | **Defer (second-order)** | **Investigate inside WP-V1 only** | **Defer** | **Reject as a MoE lever** |

### E.2 Amdahl view

The verify pass is 79.7-87.8 % of `decode_s` (76.1-87.8 % including
continuations). With E11, the pass is 75.2 ms at 8K and per-token decode
34.5 ms. C2's measured 4.7 ms pass saving is 6.1 % of the pass → 8.2-8.4 % of
decode because the draft head is included. C1's dispatch/drain mechanism targets
the same pass, so its gain and C2's are not additive: C2 is a subset of C1, and
after C1 the head is already fixed. If C1 delivers the analytical 15-23 % pass
reduction, per-token decode falls 12-18 %, i.e. ≈+14-21 % tokens/s on top of
E11. Anything below ~5 % of decode is not worth a numerical re-qualification;
that threshold excludes C6 and C7. C5 is not excluded by magnitude — its isolated
1.65× could be large — but it is not a standalone candidate: the accounting is
per-call submission-inflated, its output is not bit-identical, and C1's fused
attention kernels already replace the dispatch, so it is evaluated as part of
C1 rather than reopened on its own.

### E.3 Preliminary cost model for the depth question (C3)

From the same runs, the measured per-cycle data (25-26 cycles per context,
production policy) gives conditional acceptance and a linear cycle cost:

| Context | rows/pass | p1 | p2 | p3 | cycle fit fixed + per-row (ms) | model best width (settled/ms) | WP-1 fixed-arm best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 3.23 | 0.808 | 0.524 | 0.364 | 39.0 + 12.99·rows | rows 3 (0.0286) | not measured |
| 8K | 3.36 | 0.800 | 0.571 | 0.385 | 40.6 + 12.67·rows | rows 3 (0.0287) | rows 3 = 34.40 ms/token |
| 32K | 3.40 | 0.840 | 0.545 | 0.308 | 40.1 + 12.95·rows | rows 3 (0.0291) | rows 4 = 35.37 ms/token |
| 8K + E11 | 3.36 | 0.800 | 0.571 | 0.385 | 35.1 + 12.97·rows | rows 3 (0.0305) | — |

The model is **preliminary and biased**: the p-vector is estimated on cycles whose
width the acceptance controller chose, so p3 is conditioned on post-full-accept
cycles; widening the window changes unobserved matches and cannot be replayed
offline. The 32K row already disagrees with the fixed-arm measurement (which
prefers 4 rows), which is exactly why C3 needs a live A/B and cannot be decided
by simulation. Two robust observations survive: the cycle cost is cleanly linear
(12.7-13.0 ms per row at every context, matching WP-1's 12.25 ms), and **E11
compresses the fixed term much more than the marginal term** (40.6 → 35.1 ms,
per-row unchanged), so after C1 the optimal width will move and the WP-2 depth
verdicts must be re-measured rather than reused.

The five policy classes the brief asks to compare resolve as follows. Current
production, fixed depths and acceptance-driven caps are *measured*; the two
cost-aware classes are not, and cannot be replayed offline:

| Policy class | Status on this evidence |
| --- | --- |
| Current production (`cur = min(3, accepted+1)`) | measured: 3.23-3.40 rows/pass, 2.46-2.56 settled/pass, 36.3-37.4 ms/token |
| Fixed depth 1-5 | measured at 8K/32K (WP-1) and fixed width 4 at 2K/128K (WP-2); no constant width wins at four lengths |
| Acceptance-driven adaptive with another cap | measured at four lengths (WP-2 G3): cap 4 is −4.55 % at 8K but slower at 2K/32K/128K |
| DeepInfer-inspired cost-aware (settled/cost with a measured marginal) | not measured; the model above prefers rows 3 at all three contexts, but the p-vector is selection-biased and the 32K row disagrees with the fixed-arm measurement |
| Context-dependent cost-aware (per-request/per-cycle width) | not measurable offline: widening changes unobserved matches and can change logits; needs a live A/B on a fused path |

An offline comparison can therefore bound the *space* (a few percent, strongly
context-dependent) but cannot claim a speedup, which is why C3 is a live policy
experiment and not a simulation result.

### E.4 Why the unresolved GPU attribution did not block the selection

Phase F of the brief asks whether the missing host/GPU split prevents a
justified selection. It does not, because the selected candidate is justified by
a *measured* end-to-end effect of its exact sub-change, not by an attribution
model: the head kernel removes 5.8 GB of redundant DRAM traffic per cycle and
measures −8.1 to −8.4 % per token at four conditions with identical canonical
output. The larger step's estimate is anchored on upstream's measured M3 Ultra
fused-vs-unfused difference for the same model and checkpoint layout (21.0 →
34.1 tok/s), cross-checked against the local unfused one-row cost (~50 ms derived
from WP-1 versus ~48 ms implied by 21.0 tok/s). A narrow diagnostic (forcing the
two attention paths inside a real pass, or timing `host_arr.tolist()`) would
improve the *magnitude* estimate for step 1, but it would not change the ranking:
no other audited candidate has comparable measured or upstream-measured
evidence, and the numerics gate dominates the decision instead.

---

## F. Recommended Implementation Plan

### F.1 Primary work package — WP-V1: adopt the upstream fused verify execution family, head first

**Objective.** Replace the installed unfused Target Verify execution with the
upstream oMLX v0.7.1/v0.7.2 fused verify path for the official checkpoint, in two
gated steps, so that one verify pass runs in ~15 dispatches per layer instead of
~150 with reference-faithful rounding points, and canonical greedy output is
preserved or its change is explicitly qualified.

**Target execution path.** `batch_generator._run_verify_cycle_chain` →
`_call_backbone_captured` → `language.Block.__call__` → `decode_fused.decode_block_verify`
(`R` rows) → `decode_layer`/`decode_moe` kernels → `head.project_logits`.

**Measured bottleneck.** The pass is 76-88 % of decode; the capture side is
~30 ms and the outside side ~49 ms without E11 (63/12 with E11); host build is on
the critical path 1:1; upstream measures the same unfused layer shape at ~47 ms
per token versus ~29 ms fused on M3 Ultra. The head slice alone is a measured
6.1 % of the pass.

**Relevant upstream implementation.** oMLX #4658 `3bb91628` (v0.7.1) and #4722
`3e2316f0` (v0.7.2); files listed in C.1; `decode_fused.py:934` for verify,
`language.py:994-1010` for dispatch, `mtp.py:69-74` for the exactness flag.

**Proposed changes.**

1. **Step 0 (independent, exact).** Add the upstream `head.py` NQ kernel
   (`project_logits` weight-once, up to 8 rows) as a minimal overlay. No protocol
   change, no numerics change. Expected: −8.2 to −8.4 % per token (measured).
2. **Step 1 (execution).** Bring the v41 fused family to the v0.7.2 state — new
   `decode_fused.py`, `decode_layer.py`, `decode_moe.py`, `fused_attention.py`,
   `packed_kv.py`; updated `language.py`, `cache.py`, `quantization.py`,
   `activation.py`, `kernels.py`, `head.py`, `mtp.py`, `dspark.py`, `engram.py`,
   `packed_attention.py` — and add the minimal `mlx_lm_mtp/batch_generator.py`
   seam that sets the verify-state row flag and passes `mtp_verify_states` into
   `shared` (the upstream protocol is `cache._mtp_verify_state` +
   `shared["_verify_rows"]`). Keep the local engine/scheduler at 0.7.0.
   Resolve the two local seams by hand: the `pre_woa` injection at the `wo_a`
   boundary and the semantic-horizon/committed-context wrappers.
   Route to evaluate first: upgrade the *v41 patch family only* (not the engine),
   because all four local overlays are already upstream v0.7.1 code and the
   semantic-horizon subsystem is locked to the 0.7.0 batch generator.

**Files and components affected.** `third_party/mtp/` (new fifth overlay +
`execution_manifest.json` provenance), the oMLX payload build, `ds41f_mlx`
numerical-profile selection (only if F.4 option (a) is chosen),
`docs/correctness.md` (profile statement), `docs/performance.md` (new measured
numbers), the roadmap.

**Expected performance benefit.** Step 0 measured −8.2 to −8.4 % per token; step 1
analytical −12 to −18 % per token (pass −15 to −23 %), to be replaced by a
measurement. Combined target: one verify pass in roughly 60-65 ms at 8K against
75.2 ms today with E11.

**Evidence supporting that expectation.** PR #4658's original-checkpoint M3 Ultra
result (21.0 → 34.1 tok/s at one request); the local unfused one-row cost derived
from WP-1 (62.67 − 12.25 ≈ 50.4 ms) matching upstream's unfused 21.0 tok/s
(47.6 ms/token), which cross-checks that the base costs are comparable; the local
head measurement (bandwidth arithmetic within 3 % of the observed saving).

**Numerical and state risks.**

- The fused path changes the qualified numerical profile (C.5). It is
  reference-faithful but not bit-identical to `flash-1017-pre-woa-fp8-v1`; greedy
  text may diverge at fp32 ties after longer generations. Mitigation: F.4.
- The fused MoE kernel embeds the reference activation quantization, while the
  local `pre_woa` boundary and the P6/P7 prefill path keep the older rule; the
  two can disagree on near-zero groups. Mitigation: decide F.4 before step 1.
- The verify-state protocol changes how rollback snapshots are recorded; a
  mis-wired seam could silently corrupt the committed frontier. Mitigation: the
  283-slot gate and post-rollback continuation test from the upstream suite.
- Removing the four overlays in favour of upstream code changes cache-growth,
  template and benchmark-adjacent code paths that were locally qualified.
  Mitigation: overlay-by-overlay equivalence check before the swap.

**Dependencies.** oMLX v0.7.2 source; MLX 0.32.2 unchanged; no checkpoint,
Recipe, or client change; an isolated candidate environment and KV root.

**Minimal decisive experiment.** A candidate payload carrying step 0 only, then
step 0+1, served through the production application
(`ProductionMTPBackend` + `create_app` + `TestClient`, E11 installed): 64 greedy
tokens at 2K/8K/32K/128K against the current payload, measuring `decode_ms_per_token`,
`backbone_per_chain_ms`, cycles/rows/settled, canonical sequence equality, and
the 283-slot checkpoint comparison. Stop at step 0 if step 1's numerics cannot be
qualified.

**Acceptance criteria.** Identical canonical greedy sequences at 2K/8K/32K/128K
and on a live two-turn session, or an explicitly justified tolerance with
reference-model agreement; identical prompt/cached-token accounting; correct MTP
acceptance and rollback; identical committed frontier (283 slots, bit-identical)
for step 0 and for step 1 if it is claimed numerically exact; correct
non-greedy sampling; long-context continuation and image workloads unchanged;
Flash-1017 thinking controls unchanged; no hidden replay; no weakened admission;
no peak-memory or stability regression; pass latency and per-token decode
improved.

**Rollback.** Step 0: a single-file overlay, revert by rebuilding without it.
Step 1: a new overlay + a profile switch; the deployed `0af0910` wheel and
`/Volumes/SDXC-512/ds41f-1017-0af0910-rollback-20261202T042825Z` archive remain
the rollback truth; `--no-decode-pipeline` is orthogonal and unchanged.

**Explicit non-goals.** No engine/scheduler upgrade, no MLX upgrade, no
deepening beyond the block size, no 16-row verify, no re-quantization, no
second scheduler, no DeepInfer DP port, no ragged per-request widths.

### F.2 Follow-on candidates (ordered, not part of WP-V1)

1. **WP-V2 — cost/confidence depth policy after fusion.** Use the upstream
   `_DepthController` (already in the payload) or extend
   `AcceptanceDepthController` with the measured marginal cost and the DSpark
   confidence prior; re-measure the four-context depth matrix on the *fused*
   path. Gate: canonical correctness and state consistency, not identical cycle
   counts. Expected 2-4 % if the context classification is good.
2. **WP-V3 — TensorFold-style multi-row MXFP4 expert execution.** Only if WP-V1
   leaves MoE dominant; port the tiered kernel and route plan with bit-exact
   per-row tests. Expected 3-5 % of pass.
3. **WP-V4 — narrow 16-row copy verify.** Only if copy incidence rises on real
   sessions; needs the unreleased Engram exactness work, so re-audit then.

### F.3 Numerical-profile decision required before step 1

The fused path's activation quantization follows the 1017 reference
(`amax` floor 1e-4, `fast_round_scale` from IEEE bits, exponent-bit E4M3 binade);
the local `pre_woa` boundary and the P6/P7 prefill path use the older rule.
Because a quantized activation rounding change can move an argmax after dozens of
tokens (upstream's own #4722 note), step 1 must choose one of:

- **(a) Adopt the reference rules at both boundaries** (v41 decode + `pre_woa`
  used by prefill and `wo_a`), define `flash-1017-pre-woa-fp8-v2`, and re-qualify
  the whole profile. Upstream-aligned; larger validation surface.
- **(b) Keep the deployed rounding at the local `pre_woa` boundary** and accept a
  mixed rule inside decode. Smaller validation surface; diverges from upstream
  and is harder to justify as "reference-faithful".
- **(c) Parameterise the fused kernels' activation quantization** to the deployed
  profile. Largest maintenance divergence; not recommended.

Recommendation: (a), staged after step 0 ships, because it is the only option
whose numerics can be defended against the official reference.

### F.4 Proportional acceptance gates (for any future implementation)

G0 diagnostic / G1 leaf / G2 state / G3 serving / G4 integration as in the
roadmap, plus the audit-specific requirements: (i) step 0 and any
"numerically exact" claim require bit-identical canonical tokens **and** the
283-slot comparison; (ii) any arithmetic change without bit identity requires a
stated tolerance, reference-model agreement and a canonical-token comparison at
2K/8K/32K/128K; (iii) width-changing policies are judged on canonical
correctness, state consistency and sampling semantics, not identical cycle
counts; (iv) microbenchmarks never substitute for `decode_ms_per_token`,
end-to-end request latency and a Harness session; (v) the measured E11
configuration (`DecodePipeline(8)`, installed and enabled) is the baseline.

---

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
experts per four-row layer call, occupancy 1.352, 26 % duplicate assignments — are
the quantifiable local input and are retained in `AUD`. Nothing was implemented.

### G.2 Rejected

| Candidate | Reason |
| --- | --- |
| Attention dispatch below 512 slots (fused → MMA) | measured 1.65× on the isolated leaf (0.900 → 0.546 ms at 496 slots) but outputs are **not bit-identical** (max diff 0.015625) and the pass share is unmeasured: per-call submission is inside those numbers, so they cannot be summed (the R1 investigation's own warning). Not a standalone change; WP-V1's `split_attention`/`window_attention_bq` already replace the dispatch, so evaluate it there. |
| Sorted/flattened expert replay as a speedup | measured 0.495 vs 0.481 ms — sorting alone does not create a multi-row expert GEMM |
| MLX `qmv_mma` / gather_qmm waiting | `gather_qmm` never reaches `qmv_mma`; the shape fails its gate; NAX is M5-only |
| MLX SDPA / `TK=4` register-spill fix | MLX 0.32.2/0.32.5 reject `head_dim 512` / `q_len×GQA = 64 > 32`; unreachable for this attention layout |
| DeepInfer DP coordination, CUDA graphs, pinned/mapped H2D | hardware-specific or architecturally excluded; single-device `disable` branch equals the pre-December algorithm |
| Per-request ragged verification width (DeepInfer #4) | the Runtime admits one active generation, so the global budget has no counterpart; ragged rows unverified against the installed path |
| Re-quantization / a different checkpoint profile | breaks checkpoint fidelity; no measured bottleneck requires it |

### G.3 Deferred (not rejected)

| Candidate | Why deferred |
| --- | --- |
| 16-row verbatim-copy verify (#5779) | copy incidence measured 0.593 % of drafts (<0.1 % session); implementation is HEAD-only and 9-16-row Engram exactness is unreleased |
| Engram `madvise` / verify-batch advise | E11 already changed the engram-boundary eval (18.83 → 11.86 ms); remaining advise path unmeasured |
| Sampler/forward cost split, median-of-medians estimator | small, no semantic effect; bundle with WP-V2 rather than a standalone task |
| Weight page-cache residency / prefetch | stability/variance work, not throughput; unchanged from the roadmap |
| oMLX upgrade to ≥v0.7.2 wholesale | would also subsume the overlays, but changes 979 files and the engine/scheduler seam (including a locally required semantic-horizon subsystem locked to 0.7.0); revisit only after WP-V1 if maintenance cost matters |

### G.4 Insufficient evidence / open

- The fused path's end-to-end effect on this payload is **analytical** until the
  candidate payload is measured; upstream's 21.0 → 34.1 tok/s is a different
  build and (likely) non-speculative decode.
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
  tracked WP-1 driver), `analyse_cycles.py`, `head-experiment.json`
  (all four contexts, per-pair deltas, cycle statistics), and the three upstream
  fact files `deepinfer-facts.json`, `omlx-facts.json`,
  `independent-facts.json`; `sha256sums.txt`.
- **Untracked but retained on this host**, `AUD/`: the full reports
  `deepinfer-report.md` (511 lines), `omlx-gap-matrix.md` (323 lines),
  `independent-kernels.md` (380 lines); raw receipts `head-paired-2k.json`,
  `head-paired-8k.json`, `head-paired-32k.json`, `head-paired-8k-e11.json`,
  `smoke-head.json`; `cycle-analysis.json`; upstream source copies under
  `sources/`.
- Reproduction (one model instance at a time; the Production Runtime was stopped
  before these runs and was not restarted):

```sh
cd artifacts/dspark-verify-audit-20261202
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
DS41F_KV_ROOT=<isolated empty dir> \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I head_paired.py \
  --output head-paired-8k-e11.json --target-tokens 8192 --generation 64 \
  --repeats 0 --arms adaptive --paired-head 3 --decode-pipeline
python3 analyse_cycles.py
```
