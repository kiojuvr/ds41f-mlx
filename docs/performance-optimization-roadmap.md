# ds41f-mlx performance optimization roadmap

**Investigation only, 2026-11-30.** This document records an evidence-driven
performance investigation of the ordinary MTP Runtime
(`mtp-serving-v1`): the current architecture, a reproducible measured baseline,
a bottleneck map, an assessment of upstream opportunities, and a prioritized
roadmap. **No production performance optimization was implemented.** Four temporary
diagnostic scripts and one measurement HTTP instance were created for this
investigation; they are not installed, not imported by the Runtime, and are
listed in [§11](#11-evidence-and-artefacts).

Authorities that did not change: [architecture](architecture.md),
[correctness](correctness.md), [ordinary MTP serving](mtp-production-serving.md),
[performance interpretation](performance.md) and
[capabilities](capabilities.md). Where this document disagrees with an earlier
historical record, the measured observation here wins for the current build and
the older record is not rewritten.

## 1. Executive summary

### 1.1 The three most significant measured bottlenecks

1. **Decode throughput is set by the DSpark verify pass.** At 2K–200K context
   the Runtime emits 22.7–27.1 tokens/s. One verify pass settles **2.5–2.7
   tokens** and costs **82.5 ms (2K) to 86.2 ms (200K)**; that pass is
   **79.7–87.8 % of `decode_s`** on the cold requests (76.1–87.8 % including
   continuations). Drafting is 3.2–4.6 %, sampling 0.2 %, rollback/trim
   0.35–0.43 %, and the unattributed remainder *inside* `next_token` grows from
   2.9 to 7.1 ms per token. `decode_s` covers `next_token` only — it excludes
   queueing, transport and delivery (§5.7). The pass cost is nearly
   context-independent (+4.5 % while context grows 80×), so attention is not
   why long-context decode is slower.
   **WP-1 measured the split** ([report](performance-wp1-decode-step/README.md)):
   a pass is **36–41 % graph build inside the capture call and 59–64 % the rest
   of the pass**; the remainder contains the acceptance/normalisation graph, the
   synchronising host read and GPU execution, and is **not decomposed**. One extra verify
   row costs **12.25 ms**
   while buying 0.36–0.48 settled tokens. A paired experiment shows submission scheduling
   recovers ≈5 %. Depth tuning is **fully context-dependent**: fixed depth 4 is 7.0 %/3.5 %
   faster per token at 8K/32K but **+2.68 % at 2K and +9.50 % at 128K**
   ([fixed width](performance-wp2-depth-cap/fixed-width/README.md)), while the *adaptive*
   cap-4 policy is 4.55 % faster at 8K but +2.27 / +1.46 / +5.70 % at 2K / 32K / 128K
   ([G3](performance-wp2-depth-cap/g3/README.md)); every comparison is output-identical.
   Neither depth policy is consistent, so the production cap 3 stays. Depth 5 changes the
   output and is slower at 32K. See §5.2.
2. **Cold prefill dominates time to first token, and its cost is work volume.**
   `prefill_handoff_s` is **98.6–99.9 % of cold TTFT** (2,287 prompt tokens:
   5.73 s; 31,032: 43.10 s; 184,988: 261 s). Throughput is 403.7 / 426.3 tok/s at
   2K / 8K against 708–720 tok/s at 32K–200K, and that **1.69× step is entirely
   work volume**: the five measured lengths differ in planned work per prompt
   token (40.0 at 2,287 and 8,308 against 21.1 / 21.4 / 20.7 at 31,032 /
   121,763 / 184,988) while the measured cost per row-layer is flat at
   **58.7–68.3 µs** across an 80× context range. The reason is a segment-mode
   threshold: only appends with ≥ 16,384 rows and ≥ 8,192 remaining get the
   deferred encoder that skips the layer 20–39 cone, and a 128-row DSpark tap
   reservation keeps sub-8,322-token prompts on the all-ordinary path (§5.1).
   The per-token ratio is **not** constant inside the intervals — it oscillates
   with the trailing appends (16,514 tokens measures 21.77, 41,089 measures
   24.70) — so only measured points are quoted. Region attribution (probe plan,
   §5.1a) puts the largest arithmetic term in the MoE gather and finds Engram row
   reads at 0.1 %.
3. **A paired hit is fast but structurally narrower than documented.** A full
   hit removes 99.7 % of prefill (TTFT 0.20–0.46 s, `cached_tokens = prompt − 2`,
   zero replay, zero cache repack), but the paged grid is inert:
   `block_size = context_tokens = 1,048,576`, so every hit comes from the single
   tail block registered per publish, with at most 8 tails per parent. Of the
   residual 0.20–0.46 s, a one-row tail pass and the P5 handoff account for
   ~110–165 ms and **Recipe's whole-conversation re-encode accounts for 36 % of
   it at 200K** (163 ms) — a Recipe cost, not a Runtime cache defect.

**Measured non-bottlenecks** (important because earlier plans named them):
**Engram row storage is 0.1 %** of an 8,308-token prefill (0.032 s over 12
reads; P7 overlap plus a warm page cache), MTP draft execution is 3.2–4.6 %,
rollback is 0.35–0.43 %, and the attention kernel is 7.7 % of a cone-mode prefill measured on the probe plan (§5.1a), not of the production 8K plan.

### 1.2 The three most promising opportunities

| Rank | Opportunity | Evidence | Expected end-to-end effect | Confidence |
| --- | --- | --- | --- | --- |
| 1 | **Pipeline the decode pass** (`async_eval` every 8 layers) — move graph submission under the GPU wait instead of removing it. | **Four-context paired matrix** (2K/8K/32K/128K, 3 pairs each, 64 tokens): **−5.82 / −5.17 / −5.67 / −4.98 %** per token, **12/12 pairs eligible** (canonical sequence and verify-cycle count identical, 145–170 attempts and 0 failures per on arm; published checkpoints bit-identical in all 283 slots at each context; a two-turn live session gives −6.46 % on the cold turn and −7.15 % on the continuation turn with identical canonical tokens and turn-2 slots, and a 256-token generation gives −5.09 % with identical canonical and slots); outside-capture wait 47–49 → 11–12 ms. The 8K value reproduces the earlier −5.25 % as −5.17 % ([report](performance-e11-pipeline/README.md)). The off/on phase split (separate processes) is consistent with that: the intervention adds **38.57 ms** of evals inside the capture, the model's own engram eval falls **18.83 → 11.86 ms**, the outside wait falls **49.11 → 11.97 ms**, and the pass total falls **79.60 → 74.73 ms** (−6.1 %); GPU overlap is not measured ([report](performance-e11-pipeline/README.md)). **Production-path implementation trial** (off/on/control over HTTP on an admitted candidate payload): 14/14 eligibility checks, 2,150 evals with 0 failures over 17,200 Block calls, canonical/cached/cycle/prompt state identical; warm turns **−6.87 % per token off→on, −7.68 % on−control**, e2e −6.13 %/−6.59 %; the 256-token turn −3.71 %/−6.08 %; control drift −0.92 to +4.38 % masks the single 128K off/on row (−0.94 %, on−control −5.09 %) ([trial](performance-e11-pipeline/trial.json)). **Enabled by default and deployed 2026-12-02** (`0af0910`, installed wheel `16f77bfb…`): admission PASS with the unchanged execution identity, 116/116 installed package files equal to checkout, `/health` after two real 2,210-token requests reports 315 evals / 0 failures over 2,520 Block calls on one thread, paired-hit content identical ([record](../artifacts/production-0af0910/report.md)). | **−5.0 to −5.8 % per token** (paired matrix); implementation trial reproduces it on the production path; **enabled in the deployed Runtime**; slot/ring state identical; live session, 256-token generation and implementation trial confirmed | High on the effect, Medium on generality |
| 2 | **Use the verbatim context-copy path where the output repeats the input** — already enabled at the verify width. | WP-7 A/B: **−8.318 % per token** on a copy-bearing verbatim re-output (identical canonical output, 13 cycles, verify width 4.0); the fill is the verify width, so a 15-token fill needs upstream `#5779`'s 16-row verify cap. **Incidence on the 2026-11-30 production traces: 15 copy drafts of 2,529 native drafts (0.593 %; 1.374 % of cycles) on 2 of 11 unique workloads**, so the expected end-to-end effect is **<0.1 %** ([report](performance-wp7-copy/incidence.json)). | **−8.3 % per token on copy-bearing turns**; session effect **<0.1 %** (measured incidence) | High per copy-bearing turn; Low on the session |
| 3 | **Extend the decoder cone below the 8,322-token boundary** — every prompt under it runs all 40 layers over every row, while the first append just above it gets the cone. The boundary is a planner constant (`count ≥ 8,192` plus the 128-row tap reservation), not a measured cost property. | §5.1 work profile, threshold scan and flat µs per row-layer; WP-4: the 8,320 bulk cone executes when tap-separated (13.99 s vs 18.75 s, 1.34×) but differs from the ordinary path in **21/283 cache slots** (layers 22–39 slot 1 = target local KV window, plus the 3 draft rings); at 4,000 tokens the tail reservation costs +2.65 % and the cone saves −5.38 % within the same structure (net **−2.87 %**), and the **output diverges** from the current path. | 1.34× on the tap-separated bulk (measured at 8,190 rows) — **already delivered by the production gate above 8,322**; below it the measured net is −2.87 % at 4K and exactness is open, so the remaining opportunity is small until a state-exact cone exists. | Medium (arithmetic), Low (exactness) |

Native FP8 shape coverage (MLX `#4712`-style 6–16-row kernels, `#4796` qqmm) is
not a separate top-three item: it is one possible implementation of opportunity
2, and the assessment in §6.1 shows there is no FP8 capability gap to close.

### 1.2b Ranking criterion: end-to-end elimination or critical-path compression

The project ranks work by whether it shortens the **end-to-end** path — by removing
processing or by genuinely compressing a wait — not by whether a component gets faster
in isolation. WP-1's follow-up measured what that allows on the decode path:

- **Host build is on the critical path**: injecting host work per layer appears in wall
  time almost 1:1 and leaves the outside-capture remainder unchanged. The remainder itself
  (≈49 ms/pass) is **not decomposed** — it holds the acceptance graph, the synchronising
  host read and GPU execution — so this evidence does not measure GPU time or rule out
  partial overlap.
- **Submission scheduling recovers ≈5 %.** A paired, same-condition comparison (off/on
  alternating in one process, 64 tokens) gives **−5.25 %** per token for `async_eval` every
  8 layers, reproducible across 3/3 valid pairs (−5.09 / −5.23 / −5.43 %) with 145 attempts
  and 0 failures per arm. An earlier −3.96 % figure compared different
  generation lengths and is withdrawn. Pipelining is therefore a **live low-priority**
  candidate, not a closed one; three intervals tried is not "no scheduling can help".
- Elimination remains the only measured lever above ~6 %: fewer passes per settled token,
  fewer row-layers per prompt, or a smaller GPU operation.

What measurement leaves is narrower than it looked at WP-1, but not as narrow as one
reading suggested. Prefill row-layer elimination is **open again**: a forced cone on the
8,320-token *tap-separated* bulk append executes and is **1.34× faster** (−25.4 %, 13.99 s
vs 18.75 s), so the sub-tile path works when the append is not tap-observed; only the
tap-observed 4K append is rejected. Its state, however, does not yet match the ordinary
path (fingerprints differ, reproducibility unchecked), so exactness is the gate.
Ranking that follows: **(1) scheduling (≈5 %)** — pipelining is the best measured universal
decode lever: its four-context matrix is −5.0 to −5.8 % per token with identical tokens,
cycles and slot state, and WP-3 found 61.7 % of the 30.4 ms capture is the model's
engram-boundary `async_eval` (18.80 ms, 4 calls/cycle) while the counted sites are 2.86 ms
([report](performance-e11-pipeline/README.md)). **(2) context-copy** — measured at
**−8.318 % per token** on a copy-bearing verbatim re-output, but the production traces put
copy at **0.593 % of proposed drafts** (15 of 2,529; 2 of 11 unique workloads), so the
expected session effect is **<0.1 %**; it stays enabled and the 15-token port is not
justified by this workload ([report](performance-wp7-copy/incidence.json)).
**(3) a sub-8,322 cone**, whose remaining net is −2.87 % at 4K and whose state differs from
the ordinary path. The depth policies are not on this list:
the G3 matrix measured the cap raise slower at 2K, 32K and 128K, and the fixed-width arm is
slower at 2K (+2.68 %) and 128K (+9.50 %) — no constant width wins at four lengths
([WP-2](performance-wp2-depth-cap/fixed-width/README.md)).

### 1.3 Recommended first implementation task

Both elimination candidates are blocked on measurement or exactness: the copy path is
already enabled and its fill is the verify width, and its incidence is measured at 0.593 % of
proposed drafts (<0.1 % end-to-end); the sub-8,322 cone differs in state. The host-submission fusion route is closed — WP-3 step 1 measured the
counted sites at 2.86 ms of the 30.4 ms capture while the model's own engram-boundary
`mx.async_eval` is 18.80 ms (4 calls/cycle). Removing the P7 donor object is rejected
(`HTTP 503`); a verify-only change to its scheduling was **not** tested. The first implementation is therefore **E11 — pipeline the decode pass**:
evaluate every 8 layers so that graph submission/encode overlaps the GPU wait. The paired
acceptance matrix now measures **−5.82 / −5.17 / −5.67 / −4.98 % per token at
2K / 8K / 32K / 128K** over 12/12 eligible pairs, with the canonical sequence and the
verify-cycle count identical in every pair (outside-capture time 47–49 → 11–12 ms). The off/on
phase split (separate processes) is consistent with that: the intervention adds 38.57 ms of
evals inside the capture while the model's own engram eval falls 18.83 → 11.86 ms, so the win
is not less Engram work; GPU overlap is not measured
(`performance-e11-pipeline/phase-off-on.json`).

Gate: the slot/ring state at the common frontier was checked and is **bit-identical at all
four contexts** (283 slots each, same frontier length, None/shape/dtype/sha256) in
`performance-e11-pipeline/slots.json`. With canonical tokens, cycle counts and slot state
all identical at 64 tokens, a live two-turn session is also confirmed (turn 1 −6.46 %,
continuation −7.15 %, identical canonical + turn-2 slots) and a 256-token generation gives
−5.09 % with identical canonical and slots.

The **implementation trial is complete**: `ds41f_mlx/serving/decode_pipeline.py`
is installed by an explicit `DecodePipeline` object on `ProductionMTPBackend`
(off by default — `ds41f-serve` constructs none) and was served through the
production HTTP application on an admitted candidate payload. Three arms (off,
on, control) over first/warm requests at 2K/8K/32K/128K, a 256-token warm turn
and a live two-turn session pass all 14 eligibility checks; the on arm attempted
**2,150** evals with **0 failures** over 17,200 Block calls; canonical, cached,
cycle and prompt state are identical. Warm 64-token turns move **−6.87 % per
token (off→on) and −7.68 % against the control**, **−6.13 % / −6.59 %
end-to-end**; the 256-token turn is −3.71 %/−6.08 % and the continuation
−5.18 %/−6.31 %. The A/B/A control drifted −0.92 % to +4.38 %, which masks the
single 128K off/on row (−0.94 %); there on−control is −5.09 % and the
verify-pass total −2.8 %, consistent with the matrix
([trial](performance-e11-pipeline/trial.json)). It is now **shipped and deployed**:
`0af0910` enables `DecodePipeline(8)` in ordinary `start` (`--no-decode-pipeline`
is the kill switch), the wheel is installed in `/Volumes/SDXC-512/ds41f-1017`,
and the running Runtime reports 315 evals / 0 failures after two real requests
with an identical paired-hit output; rollback archive retained
([record](../artifacts/production-0af0910/report.md)).

Copy incidence is now measured: **0.593 % of proposed drafts** on the 2026-11-30 production
traces (15 of 2,529; 2 of 11 workloads), so the session-level effect is **<0.1 %** and the
upstream 16-row verify port is not justified by this workload; the copy path stays enabled.
The cone stays blocked on exactness.

### 1.4 Important risks and unresolved uncertainties

- **MTP's value is bounded by the configuration space, not by a cross-path
  proxy.** The no-MTP executor is retired, so the counterfactual cannot be
  measured; but the measured MTP configuration space (depth 1–5 plus adaptive,
  WP-1) spans **26.0–30.0 tok/s at 8K and 23.3–29.9 at 32K**, where the low end is
  depth 5, which also changes the output. Within the output-preserving set
  (depths 1–4 plus adaptive) the spread is 26.3–30.0 tok/s. The earlier ≈1.6–1.9×
  proxy is withdrawn: depth-policy tuning can move decode by a few percent, not
  by a factor.
- **The four documented overlays are present in the installed Production
  payload but not in the repository `.venv`.** The production `omlx` package
  contains `gemv.py`, `context_copy.py` and the newer `language.py`/`dspark.py`
  hunks; the repository `.venv` contains none of them. Any local probe that uses
  `.venv` measures a different runtime. This investigation measures the
  production payload only.
- No per-token latency distribution, GPU-side kernel timing, or Metal System
  Trace exists in the Runtime. Attribution here is wall-clock phase timing plus
  synchronised region timing, and it is labelled as such.
- Page-cache state, SSD temperature and the shared Metal compiler cache make
  long-context first-call numbers noisy; §4 states the cache state for every
  number, and no first-call number is used for an attribution claim.

### 1.5 Candidates that should explicitly not be pursued

- **Replacing the custom packed-attention kernels with MLX
  `mx.fast.scaled_dot_product_attention`.** Measured on this host: MLX 0.32.2
  rejects head_dim 512 outright, and 0.32.5 still rejects the shape because
  `query_len × GQA = 64 > 32`. The upstream `TK=4` register-spill fix (`#4941`)
  is unreachable for 64 query heads / 1 KV head. There is nothing to migrate to.
- **Adopting "native FP8" as a new capability.** The Runtime already runs
  `mx.quantized_matmul(..., mode="mxfp8")` on E4M3 weights with row-replicated
  E8M0 scales; MLX has no FP8 MMA, so a "native FP8" rewrite cannot reduce
  arithmetic. The remaining FP8 leaf opportunity is shape coverage, not a new
  compute path.
- **Batching / multi-sequence serving, paged-cache redesign, distributed or
  heterogeneous prefill, M5-NAX kernels, MTPLX/Splash integration, and a second
  scheduler.** Either architecturally excluded, hardware-excluded (NAX requires
  M5-class), or no evidence they reach this model.
- **Re-quantising the checkpoint or changing the numerical profile.** No
  measured bottleneck requires it and it would break checkpoint fidelity.

### 1.6 2026-12-02 update — Target Verify upstream audit

The [DSpark Target Verify upstream audit](dspark-target-verify-upstream-audit.md)
adds source-grounded candidates that this roadmap did not assess; its decisions
supersede the "no further reorderable experiment" note in §8.1 only in the sense
that a new first implementation task is now selected. The measured baseline,
bottleneck map and §1.2 ranking above are unchanged.

- **Measured, exact: the few-row BF16 head.** The installed head re-reads the
  129,280 × 5,120 BF16 matrix once per query row; the upstream #4658 kernel loads
  it once for all rows with the same per-row order. Paired, in-process, 3/3 pairs:
  **−8.128 / −8.245 / −8.208 % per token at 2K / 8K / 32K**, **−8.443 %** at 8K
  with E11 installed, identical canonical sequence, cycles and rows in every arm.
  The pass falls 6.1-6.2 %; the draft head is included.
- **The largest upstream gap is the fused verify execution family, but its local
  incremental effect is unmeasured.** oMLX #4658 (`3bb91628`, **v0.7.1**) and
  #4722 (`3e2316f0`, **v0.7.2**) provide `decode_fused.decode_block_verify`
  (~15 dispatches per layer instead of ~150) for the official MXFP8/MXFP4
  checkpoint, validated on M3 Ultra; the installed payload is v0.7.0 plus four
  overlays that are themselves v0.7.1 commits, so #4658 is precisely the missing
  V4.1 piece. The PR's own MTP depth-3 row on that checkpoint is
  28.6/40.3/30.3 → 40.9/41.6/42.3 tok/s (1.0-1.4×, −3 to −30 % per token across
  three unidentified prompts) and includes the reference-numerics commit; the
  21.0 → 34.1 tok/s and 150 → 15 figures describe single-token decode, not verify.
  Treat the local effect as unmeasured until the incremental A/B (E11 → head →
  head+fused) is run.
- **DeepInfer adds no new scheduling algorithm.** Its objective is expected
  settled tokens / estimated time with measured bucket costs and a confidence
  prior; oMLX's generic `_DepthController` already implements that objective and
  is present in the payload but bypassed for V4.1 by
  `deepseek_v41/mtp.py:AcceptanceDepthController`. The adoptable delta is the
  confidence prior, not the algorithm — and it is not free: the production
  `proposal_forward` path does not compute confidence (`deepseek_v41/dspark.py:
  191-214`); it exists only in the separate full-block `forward_spec` entry
  (`:141-190`), so using it needs one extra head call per cycle.
- **Few-row MoE is second order.** 384 experts / top-6 confirmed; measured
  four-row occupancy is 1.352 (26 % duplicate references; pair overlap is a
  different quantity, 1.40 per row pair) and production mixes 2-4 rows, so the
  effective bound is lower but not derivable from the aggregate counts. An
  ideal-dedup bandwidth estimate is up to ~5 % of the pass, not a measured
  ceiling; sorting alone is a measured null; TensorFold's released multi-row
  MXFP4 kernel reports 2-5 % at three or four concurrent streams.
- **Decision.** Primary implementation task: adopt the upstream **few-row BF16
  head alone** (WP-V1 in the audit; measured, exact, one function). The fused
  verify family is a *conditional* next candidate (WP-V2): it is adopted only
  after its own incremental measurement over E11 and over the head, and only
  after a separate numerical-profile re-certification (WP-V3). The depth policy
  (WP-V4) moves after that — E11 compressed the cycle's fixed cost
  40.6 → 35.1 ms while the per-row marginal stayed 12.7-13.0 ms, so the WP-2
  depth verdicts must be re-measured on the fused path, not reused. Multi-row
  expert dedup is deferred; the attention-dispatch leaf stays rejected as a
  standalone change (output not bit-identical).
- **Numerical gate.** The fused path reproduces the 1017 reference rounding points
  but changes the qualified `flash-1017-pre-woa-fp8-v1` profile across FP8
  activation quantization, FP4/KV packing, the indexer dtype, Engram weighting
  and RoPE tables. The profile name is also an admission/capacity switch
  (`production_mtp.py:105`, `multimodal.py:370`, `capacity.py:47`), so a new
  profile needs its own re-certification task and history-image, patch-budget,
  pixel-validation and capacity tests before the fused path ships.
- **WP-V1 implementation status (2026-12-02).** The head overlay is landed as
  `third_party/mtp/head-weight-once.patch` (fifth ordered overlay, pinned by
  `head-weight-once.json`) and tested by `tests/test_head_weight_once.py`. A
  candidate wheel built from the retained source export plus all five overlays
  was measured against the admitted payload's own head: **−6.88 / −7.51 /
  −8.29 / −6.77 % per token at 2K/8K/32K/128K with E11 installed**, identical
  canonical tokens and bit-identical 283-slot checkpoints in all 24 measured
  arms, a non-greedy fixed-seed 8K case with 16 rejections/arm, and identical
  in-process and live-HTTP two-turn sessions (same SSE content/usage, 287 E11
  attempts each). These are built-overlay numbers, not the C.6 in-process
  −8.1 to −8.4 %: the prompts and 8K acceptance differed (2.207 vs 2.56 settled
  per pass), so the same absolute saving is a smaller share of a slower cycle.
  **Deployed 2026-12-03** after the user authorized adoption: Production now
  runs `c035f55` with the five-overlay oMLX payload (`omlx/patches/deepseek_v41/
  head.py` `4cc40064…` → `e53419fb…`), admission PASS with the unchanged
  `1c2c5c38…` identity, and checkpoint/numerics/Recipe/GLM/dependencies
  untouched. The deployment gate re-ran the remaining items on the installed
  payload: cold TTFT within run-to-run spread, bit-identical MLX peak memory
  (after load and after an 8K request), bit-identical seeded high-thinking and
  image-request output, byte-identical capacity/vision/thinking code, an 8K
  built A/B at −7.45/−7.50 % per token with identical canonical tokens and
  283-slot checkpoints, and an identical live two-turn session. Rollback:
  `/Volumes/SDXC-512/ds41f-1017-wpv1-rollback-20261202T151726Z/`.
  Evidence: [performance-wpv1-head](performance-wpv1-head/README.md).

## 2. Identities, configuration and scope

| Item | Value observed in this investigation |
| --- | --- |
| Repository | `/Volumes/SDXC-512/ds41f-mlx`, branch `performance-optimization` |
| HEAD | `dbe2c880d22e275c98b9a135e5d4631a7f845a72` (2026-11-29), clean working tree |
| Installed Runtime payload | `/Volumes/SDXC-512/ds41f-1017`, `ds41f-mlx==0.23.0`; **all 115 installed `ds41f_mlx/*.py` files are byte-identical to HEAD** |
| Dependency identity | `1c2c5c385e9a5812880a9f5007a9b704edfecc6bf77b27d7a72c68dcabde1545` (`mtp_identity.inspect`, PASS) |
| oMLX | 0.7.0, upstream base `4d4f5a280bc1739ba2cf39c1cee44fd5cc89cb40`, production build with the four audit-time overlays (`compressed-growth`, `bit-exact-kernels`, `template-reuse`, `context-copy`); **`head-weight-once` added by the 2026-12-03 WP-V1 deployment** |
| Recipe | 0.2.0, upstream `93b0fd229cc9ffa6b1a8c63d42b0bf741bbec170` + native-semantic-boundary patch |
| MLX / mlx-lm | 0.32.2 / `0.31.4.dev132+g94cdcae13` |
| Python | 3.13.15 |
| Checkpoint | `/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, 48 shards, 510,296,708,312 bytes |
| Numerics | `flash-1017-pre-woa-fp8-v1` |
| Profile | `mtp-serving-v1`, MTP ON, DSpark ON, native GLM distribution, `max_live_sessions=16`, `max_active_generations=1` |
| Host | Mac Studio, Apple M3 Ultra, 32 cores, 549,755,813,888 B, macOS 26.5.2 (25F84), GPU family `applegpu_g15d` |
| Measurement instance | installed payload re-served on `127.0.0.1:8100` through the production `create_app`, trace endpoint enabled; the Production Runtime on `:8000` was not reconfigured for the matrix (see §4.4 for the incidental stop and restart) |

Serving is single-active: `max_active_generations = 1`, so no concurrent-request
throughput dimension exists to measure. Concurrency was checked (see
[§4.6](#46-concurrency-multimodal-and-mtp-off)) rather than benchmarked.

## 3. Phase A — Current architecture and execution paths

This section is limited to what determines performance. Anchors are
`path:line`; the full structural description remains owned by
[architecture](architecture.md).

### 3.1 Request path

`LocalBoundary` (`serving/mtp_public.py:117`) admits the route, assigns the
request id and takes one preparation lease. `prepare_request`
(`serving/server.py:87`) performs Recipe conversion, rendering and encoding,
then `resolve_capacity`. `ProductionMTPBackend.ordinary_response`
(`serving/production_mtp.py:588`) enqueues into `ProductionScheduler`
(`production_mtp.py:397`), which is the *only* scheduler: it subclasses the
pinned oMLX `Scheduler` with `max_num_seqs=1` and never calls `super().step()`.
`_schedule_waiting` (`production_mtp.py:79`) performs the paired-cache lookup,
then `_start` (`serving/internal_mtp.py:199`) runs prefill, `_next`
(`internal_mtp.py:354`) drives one canonical token per call, `_settle`
(`internal_mtp.py:409`) performs quiescence and canonical settlement, and
`_retire` (`production_mtp.py:234`) publishes the paired checkpoint.

### 3.2 Prefill: P6/P7

- The engine is `prefill_fp8_mlx/p6_append.py:DeferredPrefillAppend`
  (`:164`); `execute_all` (`:277`) walks `plan.segments` and
  `block_runner.py:OfficialFP8MLXBlockRunner.execute_batch` (`:117`) executes
  commands. `block_runner.py:234` is the only call site of a model layer:
  `layer(h_chunk, pre_chunk, cache, shared, absolute_start, image_mask)`.
  The donor `LanguageModel.__call__` whole-prefix loop is **not** used.
- Geometry (`p6_append.py:23-29`): carry capacity 16,384; encoder tile 8,192;
  round 2,048; final-tail threshold 8,192. Segments are
  `ENCODER_SOURCE_ONLY` / `FINAL_ENCODER_DECODER` / `ORDINARY_COMPLETE_RANGE`.
  A 16,384-row segment issues 2 × 8,192 `ENCODE_ROWS` per layer. Layers 20–39
  in a completing segment run a compact cone: layer `l` sees
  `q = 1 + (39 − l) × 127` query rows and `q + 127` input rows (layer 20:
  2,414 / 2,541).
- `planner.py` supplies types only (`SweepPlanner` has no production caller);
  `executor.py` contributes `PrefillExecutionSetup` only; `tile_carry.py` is
  inactive unless `DS41F_P8_TILE_NATIVE_CARRY` is set; `p8_optimizer.py` is off
  unless `DS41F_P8_OPTIMIZER` is set.
- **P7 overlap** is enabled unconditionally by the production loader
  (`internal_mtp.py:84`, `_p7_enable_overlap = True`). It splits Engram work
  into 2,048-row microtiles, publishes the current tile with `mx.async_eval`
  and submits the *next* tile's row prefetch while the current tile is on the
  GPU (`p7_scheduling.py:399-418`, `:241-250`).
- **P5 handoff** (`prefill_fp8_mlx/handoff.py:214`) validates the sealed P6
  commit (40 layers × 7 slots, 3 rings, frontier equality, zero replay), then
  transfers the same `live_cache` to the generation session and forwards the
  held-out terminal token once. It copies no tensor.
- The production request also runs a 128-row tap tail for DSpark ring
  initialisation when the prompt exceeds the 8,192-row final-tail threshold
  (`internal_mtp.py:245-253`, `production_mtp.py:483-494`).

### 3.3 Decode: DSpark MTP verify cycle

- `OMLXMTPGenerationSession.next_token` (`runtime/mtp_lifecycle.py:507`) calls
  `BatchGenerator.next()` and then `mx.synchronize(generation_stream)` — one
  host synchronisation per emitted token.
- Inside a cycle (`omlx/patches/mlx_lm_mtp/batch_generator.py:4031`
  `_run_verify_cycle_chain`): drafts are proposed by `_dspark_next_drafts`
  (`:2892`) through the three DSpark layers with
  `depth = min(controller.cur, dspark_block_size) = ≤5` (`:2914-2915`);
  `AcceptanceDepthController.cur = min(max_depth, accepted + 1)`
  (`deepseek_v41/mtp.py:9-27`) so the width adapts after every cycle.
  `inputs = concatenate([next_main, drafts])` (`:4072`) → one target forward of
  `k+1` rows (`:4087`) → in-graph greedy acceptance (`:4139-4154`) → one host
  sync per cycle → `mtp_partial_rollback` (`deepseek_v41/mtp.py:106-151`) on a
  partial accept.
- Instruments (`_MtpStats`, `batch_generator.py:763-798`): `backbone_ms`
  (target verify forward incl. sync), `mtp_head_ms` (draft), `sample_ms`,
  `cache_ops_ms` (trim/rollback), plus accept/depth counters. These are
  accumulated per request into `trace['mtp_stats']` (`internal_mtp.py:429`).
- `trace['decode_s']` accumulates the wall time of every `next_token` call
  (`internal_mtp.py:356-361`), i.e. it is an amortised per-token time that
  includes whole verify cycles and excludes prefill, terminal bootstrap,
  settlement and HTTP delivery.

### 3.4 Attention dispatch (the Runtime does not use MLX SDPA)

`omlx/patches/deepseek_v41/language.py:341-362` chooses:

- **rows > 8** and native symbol available → the GLM-bundle Metal kernel
  `deepseek_v41_packed_attention` (verified present at run time: all five
  `glm_moe_dsa` symbols resolve). This is every 8,192-row encoder tile and the
  layer 20–38 decoder cones.
- **rows ≤ 8** (decode and verify) → `kernels.packed_sparse_attention`
  (`model_execution/kernels.py:345`), which for BF16 queries returns
  `rounded_packed_attention` (`packed_attention.py:365`). That selects
  `_mma_attention` when `window_slots + pooled_slots ≥ 512`, `_fused_attention`
  when ≤ 2,048, and a split score/value/merge path otherwise. At decode,
  `window_slots = min(C,128) = 128` and
  `pooled_slots = min(index_topk, C/ratio) = ≤ 512`, so width is capped at
  640 slots regardless of context.
- `mx.fast.scaled_dot_product_attention` is never called on the target path.
  It is used only by the vision tower (`model_execution/vision.py:60`) and by
  the DSpark draft attention (`deepseek_v41/dspark.py:50`).

Packed formats: window KV FP8 → `head_dim + head_dim/32 = 528` B/row;
compressed KV FP4 group 16 → 288 B/row; index keys FP4 → 72 B/row.

### 3.5 MoE, Hyper-Connections, Engram

- **MoE** (`language.py:615-661`): 384 routed experts, top-6, one shared expert,
  experts stored **MXFP4 (E2M1), group 32**. Gate scores are FP32
  (`sqrtsoftplus`, `noaux_tc`, topk-normalised, × 1.5). Activation
  quantisation is hoisted before route replication (`:628-630`). Rows ≥ 32 and
  ≥ 64 routes take the sorted path: `argsort` routes, native
  `deepseek_mxfp4_gather_qmm_pair_concat_blocks` for gate+up, a fused
  SwiGLU+quantise kernel, native `deepseek_mxfp4_gather_qmm_blocks` for down,
  and a fused `v41_unpermute_reduce` combine (`routing.py:30-55`). Rows < 32
  (decode/verify) take `Expert.__call__`'s short path (`:399-466`) with three
  `mx.gather_qmm` calls plus the native fused epilogue
  `deepseek_v41_grouped_expert`.
- **Hyper-Connections** (`model_execution/hyper_connection.py`): `hc_mult = 4`
  residual streams; all mix weights, `post` and `comb` are FP32; Sinkhorn is a
  Metal kernel over 4×4 matrices with **20 iterations** baked as a template
  constant (`:52-71`), one threadgroup per row. `hc_pre_norm` and `hc_post`
  are fused kernels; the HC *projection* is fused only when
  `x.shape[1] ≥ 256` (`language.py:688-705`), i.e. prefill only. Decode uses a
  compiled einsum path plus the serial Sinkhorn.
- **Engram** (`model_execution/engram.py`, `storage.py`): two layers
  (`engram_layer_ids = [1, 14]`), tables on the external SSD. Reads are
  `mmap` random gathers through a NumPy advanced index (`storage.py:152`), not
  per-row `pread`; a page warmer uses `os.pread` on up to 48 threads only when
  `rows > 128` (`PAGE_PREFETCH_MIN_ROWS`) and deduplicates *pages*, never rows.
  Warm-row reuse is a **single pending slot** per embedding
  (`storage.py:322-331`) plus one 16 MiB prefetch slot
  (`EngramPrefetch.submit` refuses above `PREFETCH_BYTES`). P7 overlaps the
  next 2,048-row microtile's prefetch with the current tile.

### 3.6 Cache and paired checkpoints

`PairedCheckpointAuthority` (`serving/paired_checkpoint.py:190`) builds
`PagedCacheManager(block_size = context_tokens, max_blocks = 19)`. Because
`context_tokens = min(max_position_embeddings, 1,048,576)`, **the paged block
grid can never match** (`num_full_blocks = len(tokens) // block_size = 0`), and
every hit is served by `_match_tail_block` against the single tail block each
`publish` registers, with `_TAIL_INDEX_PER_PARENT = 8`
(`omlx/cache/paged_cache.py:80-81,1209-1265`). A paired payload is 40 target
caches × 7 slots + 3 DSpark rings; `capture`/`restore` materialise a full copy
of every non-`None` array plus ring keys and `mx.eval` them
(`paired_checkpoint.py:102-124`). `cached_tokens` is the restored paired prefix
length, capped at `len(prompt) − 2`. Eviction is LRU over the free queue with
ref-count protection by session leases.

### 3.7 What is reachable, and what is not

| Claim in earlier records | Current status |
| --- | --- |
| "Four overlays are the delivered deltas" | True **in the installed payload**. The repository `.venv` oMLX has none of them; do not measure against it. |
| "Native GLM acceleration is the M3 default" | True and load-bearing: all five `glm_moe_dsa` symbols resolve, so prefill attention and both MoE gather paths are native kernels. |
| "`packed_sparse_attention` returns rounded packed implementation for BF16" | True and still the decode/verify path (§3.4). |
| "Standard-OFF is retired" | True: `serve.py` accepts only `mtp-singleton-v1` and `mtp-serving-v1`; there is no MTP-OFF serving profile. |
| "Pre-0.7.0 backlog closed" | Not re-audited here; the four overlays are present, which is the observable that matters. |


## 4. Phase B — Measured baseline

### 4.1 Methodology

The measurement reuses the existing infrastructure instead of adding a framework:

- **Prompt construction, streamed timing and metric definitions** are the
  unmodified upstream oMLX 0.7.3 external benchmark
  (`artifacts/omlx-external-benchmark/run.py` provenance:
  `jundot/omlx@17fce1d939f65a3cb92616862710c3007ea32b95`). The driver calls
  `_generate_external_prompt`, `_warmup_prompt_tokens` and
  `ExternalAPIClient.stream_chat_completion` and nothing else is reimplemented.
- **One deliberate difference from the published 2026-11-01 reference**:
  generation length is **512** tokens (as this investigation requires) instead
  of 128, and each context is exercised three ways — `cold` (unique
  `BENCH-<uuid>` prefix, no compatible cache), `warm` (the byte-identical
  request again, i.e. a full paired-prefix hit) and `continue` (the same prompt
  plus one assistant/user turn, i.e. a real continuation with a short suffix).
- **Server-side phases** are read from the Runtime's own settlement trace
  (`trace`, including `mtp_stats`) captured in-process, not inferred from HTTP.
  The measurement instance serves the *installed production payload* through the
  production `create_app` on `127.0.0.1:8100`; Production on `:8000` was not
  restarted or reconfigured.
- **Settings**: Chat Completions, `reasoning_effort: none` (Thinking OFF),
  temperature 0, no tools and no stop sequences, single active request, model
  already loaded and idle. MTP ON (the only supported profile).
  `context_profile = code_python`, approximate 4 chars/token, so actual prompt
  token counts are reported (2,287 / 8,308 / 31,032 / 121,763 / 184,988) and
  never the requested targets.
- **Not measured here**: per-token latency distribution (the Runtime keeps only
  the sum), GPU-side kernel time, Metal System Trace, and per-process wired
  memory. `mx.get_peak_memory()` is only available in-process, so peak figures
  below are process RSS sampled at 200 ms, which is a different quantity.

Raw evidence: `artifacts/performance-roadmap-20261130/client-results.json`
(HTTP view), `server-traces.jsonl` (Runtime traces),
`runtime-evidence/server-samples.jsonl` (process samples), `identity.json`.

### 4.2 TTFT, prefill throughput and the paired-hit path

| Requested context | Actual prompt | Generation | Cold TTFT | Cold prefill tok/s | `p5_handoff` | Warm TTFT | Cached tokens | Gen tok/s (cold / warm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 2,287 | 512 | 5.816 s | 403.7 | 0.060 s | 0.201 s | 2,285 | 27.06 / 27.52 |
| 8K | 8,308 | 512 | 20.072 s | 426.3 | 0.058 s | 0.214 s | 8,306 | 26.67 / 26.96 |
| 32K | 31,032 | 512 | 43.500 s | 720.1 | 0.068 s | 0.260 s | 31,030 | 26.85 / 27.73 |
| 128K | 121,763 | 512 | 169.728 s | 720.3 | 0.071 s | 0.387 s | 121,761 | 23.70 / 24.34 |
| 200K | 184,988 | 512 | 261.768 s | 708.5 | 0.091 s | 0.462 s | 184,986 | 22.69 / 23.24 |

Continuation (13-token genuine suffix over a restored pair):
TTFT 0.379 / 0.378 / 0.433 / 0.538 / 0.635 s and delivered generation
23.3 / 22.3 / 22.4 / 24.6 / 22.2 tok/s at the same five contexts.

Observations that drive the rest of this document:

- **`prefill_handoff_s / TTFT` = 98.6 %, 99.5 %, 99.7 %, 99.9 %, 99.7 %.** Cold
  TTFT *is* the P6 sweep. Request preparation (Recipe convert/render/encode),
  lookup and queueing are together 0.1–1.4 % of a cold request.
- **Prefill throughput has a 1.69× step between 8K and 32K.** 2K and 8K run at
  403.7 / 426.3 tok/s while 32K–200K run at 708–720 tok/s. §5.1 shows it is work
  volume: the five measured lengths need 40.0 row-layers per prompt token at
  2,287 and 8,308 against 21.1 / 21.4 / 20.7 at the three long ones, at a flat
  58.7–68.3 µs per row-layer. The step follows two planner/tap-reservation
  thresholds (8,322 and 24,706 tokens) rather than prompt length, and the ratio
  oscillates between them, so only measured points are quoted.
- **A full paired hit removes 99.7 % of prefill**: TTFT falls to 0.20–0.46 s and
  `cached_tokens = prompt − 2`. What remains is `paired_restore_s` (1–14 ms),
  a two-token suffix append (58–80 ms), `p5_handoff_s` (54–85 ms) and request
  preparation (14–185 ms, growing with context because Recipe re-encodes the
  whole conversation: `recipe_encode_s` 2.5 ms at 2K → 163 ms at 200K).
- **The absolute numbers are 6–11 % slower than the 2026-11-01 reference**
  (32K: 806 → 720 tok/s prefill, 29.7 → 26.85 tok/s decode). The reference used
  128-token generations and a process that had already compiled those shapes;
  this run uses 512-token generations on a fresh process. The difference is
  recorded, **not attributed**, and no regression claim is made.

### 4.3 Decode: where the 36.5–43.3 ms per token goes

`decode_s` is the Runtime's own accumulator around `owner.next_token(
transport_delivered=False)` (`internal_mtp.py:359-361`). It therefore contains
**only** the per-token native call and its host bookkeeping: **no queueing, no
transport, no delivery**. The `mtp_stats` counters are cumulative per request
and are divided by `cycles` below; the last column is what is left of `decode_s`
after the four counters, per token.

| Context | tok/s | Tokens per verify cycle | `backbone_ms` per cycle | `mtp_head_ms` per cycle | `sample_ms` per cycle | `cache_ops_ms` per cycle | `backbone` share of `decode_s` | Unattributed inside `next_token` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 27.06 | 2.56 | 82.5 ms | 3.25 ms | 0.20 ms | 0.41 ms | 87.8 % | 2.9 ms/token |
| 8K | 26.67 | 2.52 | 82.5 ms | 3.17 ms | 0.21 ms | 0.37 ms | 87.8 % | 3.0 ms/token |
| 32K | 26.85 | 2.73 | 86.1 ms | 3.43 ms | 0.22 ms | 0.38 ms | 85.8 % | 3.7 ms/token |
| 128K | 23.70 | 2.52 | 86.0 ms | 3.40 ms | 0.22 ms | 0.41 ms | 81.8 % | 5.9 ms/token |
| 200K | 22.69 | 2.49 | 86.2 ms | 3.47 ms | 0.22 ms | 0.41 ms | 79.7 % | 7.1 ms/token |

(Including the three continuation requests, the observed range is 76.1–87.8 %.)

Three properties matter more than any single number:

1. **The target verify forward is 80–88 % of `decode_s`.** Drafting is
   3.2–4.6 %, sampling 0.2 %, rollback/trim 0.35–0.43 %. Optimising draft cost,
   sampling or rollback cannot move decode throughput materially; optimising the
   verify forward or the unattributed host time could.
2. **`backbone_ms` per cycle is nearly constant (82.5 → 86.2 ms, +4.5 %) while
   context grows 80×.** Attention width is capped at 640 slots (§3.4), so long
   context does not make the pass itself dramatically slower. The term that does
   grow is the unattributed inside-`next_token` time (2.9 → 7.1 ms/token), whose
   cause is **not** identified in this trace.
3. **Each emitted token is one full 40-layer host-synchronised forward divided by
   the acceptance depth.** 2.5 tokens per pass is the only reason decode is
   22–27 tok/s rather than ~10–12.

### 4.4 Memory

The Runtime's own loader reports the fixed footprint of the model:
**1,151 tensor groups, 221.2 GiB of tensors, 223.3 GiB active, 3.1 GiB cached**
(oMLX `loading` log). The two Engram tables (~203 GB, shards 47–48) stay on the
external SSD and are read on demand, so they are not part of that figure.

Process RSS sampled every 200 ms, peak within each request:

| Case | Peak process RSS |
| --- | ---: |
| process just after load | 20.0 GB |
| 2K cold → warm | 10.6 GB |
| 8K cold | 16.0 GB |
| 32K cold | 25.8 GB |
| 128K cold | 50.6 GB |
| 200K cold | 63.7 GB |

RSS is *lower* than the 223 GiB MLX-active figure because weight arrays are
backed by the checkpoint's file mapping: only touched pages are resident, and
they are evictable. RSS is therefore neither an allocation ceiling nor a
`mx.get_peak_memory()` substitute. No swap was recorded during the baseline
(`vm.swapusage` total 1,024 MB, used 0 at start and at the end of the matrix).

**Operational note.** A second model instance was used for the probes and a
third for the prefill attribution. During that period both the measurement
instance and the Production Runtime stopped (~19:15 JST); no crash report, no
jetsam record and no swap growth were found, and the production Runtime was
restarted and verified ready. The measured matrix had already completed. This
investigation does **not** attribute the stop, but it does mean that running
several full model instances concurrently on this host is not an operation this
document recommends, and any future measurement campaign should serialise
instances. See §9.4.

### 4.5 Comparison with the historical reference, per dimension

| Dimension | Result |
| --- | --- |
| 2K / 8K / 32K / 128K / 200K | Measured, 512-token generation (§4.2) |
| Thinking OFF | Yes, `reasoning_effort: none` throughout |
| MTP ON | Yes (only supported profile) |
| MTP OFF | **Not available**: `serve.py` rejects every profile except `mtp-singleton-v1` and `mtp-serving-v1`; the Standard-OFF executor is retired. The substitute is the WP-1 forced-depth sweep on the same verify path (§5.2), which bounds the MTP configuration space to 26.0–30.0 tok/s at 8K and 23.3–29.9 at 32K; depth 1 is the slowest output-preserving arm but it still verifies a draft, so it is not the counterfactual. |
| Cold | Yes (`BENCH-<uuid>` prefixes, `cache_outcome: no_candidate`) |
| Warm | Yes (`cache_outcome: restored`, full hit) |
| Continuation | Yes (13-token suffix, `restored`) |
| Concurrency | Single-active by design; checked in §4.6 |
| Multimodal | Checked in §4.6 |
| Tool-carrying request | Checked in §4.6 |

### 4.6 Concurrency, multimodal, tool carry and MTP-OFF

Measured against the restored Production Runtime on `127.0.0.1:8000`
(`client-extras.json`), after the baseline matrix had completed:

| Case | Result |
| --- | --- |
| **Two simultaneous 2K requests**, 64 tokens each | Serialised by the single-active scheduler. Request A: TTFT 8.48 s, generation 2.51 s, end-to-end 10.99 s. Request B: TTFT 11.16 s, generation 2.44 s, end-to-end 13.60 s, `cached_tokens = 2,288`. Total wall 13.60 s for both. B's TTFT contains A's whole prefill; B then found the pair A published. **There is no concurrent throughput dimension**; a queued request's TTFT is charged with its predecessor's prefill. Both TTFTs are also inflated by first-request effects after a restart — compile state and cache warmth both differ from the baseline, and the split between them is not measured (the baseline's equivalent cold TTFT was 5.82 s). |
| **Tool-carrying request** | The first `bench_extras.py` attempt built a `tools` array and never transmitted it (the upstream client's `stream_chat_completion` accepts only messages/max_tokens/temperature), so its 2.93 s figure is an ordinary request that merely *mentions* a tool. A later controlled raw-SSE contrast (`tool_contrast.py`, same user text, only `tools` differing) cannot serve as an overhead measurement either: rendering one function schema changed the prompt from 1,160 to 1,428 tokens and the model terminated after 40 tokens with a tool call instead of 64, so prompt length and output length both differ. **No tool-overhead claim is made.** The observable effect is that a tool schema costs prompt tokens (measured +268 here). |
| **Multimodal**, one 1280×720 PNG + ~4,096 text tokens, Messages, non-streaming | HTTP 200, `input_tokens = 5,099` (≈1,024 image tokens), 32 output tokens, wall 13.62 s. The wall time is the 5,099-token prefill at the measured ~400 tok/s plus image encoding; the image adds ≈1K prompt tokens, not a separate cost class. |
| **MTP OFF** | Not obtainable — see §4.5. |

The multimodal case adds no new bottleneck class — it is the same prefill and
decode path with ~1K more prompt tokens. For tools, only the prompt-token cost is
measured; per-request tool overhead is an open question, not a measured zero.


## 5. Phase C — Bottleneck map

Each entry states the measured contribution, the evidence, the condition under
which it becomes significant, and the confidence. Contributions are **shares of
the phase named**, not of end-to-end latency; §5.7 converts them with Amdahl's
law for the two workloads that matter.

### 5.1 Prefill: the whole 1.69× step is work volume

| | |
| --- | --- |
| Path | `p6_append.P6AppendPlanner.plan` (`p6_append.py:527-561`), `_segment_commands` (`:579-628`), and the production tap-tail reservation `production_mtp._prefill_tap_start` (`:483-492`). |
| Measured | Prefill throughput 403.7 / 426.3 tok/s at 2K / 8K against 720.1 / 720.3 / 708.5 tok/s at 32K / 128K / 200K. |
| Work profile | Planned row-layers **per prompt token**: **40.0** at 2,287 and at 8,308; **21.1 / 21.4 / 20.7** at 31,032 / 121,763 / 184,988. Measured cost **per row-layer**: **62.0 / 58.7 / 65.9 / 64.9 / 68.3 µs** — flat across an 80× context range. |
| Mechanism | The planner only defers (`ENCODER_SOURCE_ONLY`, which skips the layer 20–39 cone for its whole span) when the append has ≥ 16,384 rows *and* ≥ 8,192 remain. Below that, an append of ≥ 8,192 rows uses `FINAL_ENCODER_DECODER` (20 encoder layers plus a per-layer cone) and anything shorter uses `ORDINARY_COMPLETE_RANGE`, i.e. all 40 layers over every row. Production additionally reserves a 128-row DSpark tap tail whenever `len(ids) − 2 ≥ 8,192`, so the bulk append is `len(ids) − 130` rows. |
| Segment-mode thresholds (planner, no model) | The **first** append switches mode at two points: `n = 8,322` (ordinary → `FINAL_ENCODER_DECODER`) and `n = 24,706` (cone → deferred `ENCODER_SOURCE_ONLY`). Both follow from the tap reservation and the 8,192-row cone gate, and both are step changes, not smooth trends. |
| What the ratio does **not** do | Row-layers per token is not constant inside those intervals: trailing appends can still be ordinary, so it oscillates. Confirmed by the planner at the review's counterexamples: **16,514 tokens → 21.77** and **41,089 tokens → 24.70**, i.e. outside any band implied by the five measured points. Only the measured points and the `boundary_scan` array in `prefill-work-profile.json` should be quoted; no interval-wide claim is made. |
| When significant | Every prompt below ~8,322 tokens — the ordinary agent turn — pays 40.0 row-layers per token (verified by the boundary scan at 2,287 / 4,000 / 6,000 / 8,000 / 8,321), against 20.5–24.7 at the ≥24,706 scan points. The 8,322 boundary is a one-token-wide cliff: at 8,321 tokens the plan is ordinary, at 8,322 it is a cone. |
| Confidence | **High** for the work profile, the per-row-layer rate and the thresholds (planner-derived and consistent with five measured prefill times). |

The earlier draft of this section claimed an "8K efficiency dip" of 100 µs per
row-layer. That was an artifact: the probe compared `(n − 2) − 128 >= 8192`
instead of Production's `prompt_capture − frontier >= 8192`, so for 8,308 tokens
it measured a `FINAL_ENCODER_DECODER` plan (195,131 row-layers) while Production
runs three ordinary appends (332,280 row-layers) at 58.7 µs each. With the
production rule there is **no dip**: 2K and 8K both run at ~40 row-layers per
token with the same per-row-layer cost, and the whole 1.69× throughput step is
work volume. The probe condition and the profile are corrected
(`prefill-work-profile.json` v2), and the region shares are relabelled
probe-specific in §5.1a until re-measured on the production plan.

### 5.1a Prefill composition (probe plan — not the production 8K plan)

> **Scope warning.** These shares were measured on the probe's
> `FINAL_ENCODER_DECODER` plan for 8,308 tokens. Production does **not** use that
> plan at this length: it runs three ordinary appends (§5.1). The shares
> therefore describe the kernel mix of a **cone-mode** prefill, and are kept as
> probe-specific values until re-measured on the production plan. Two
> consequences are nonetheless robust in direction: the MoE gather is the largest
> arithmetic term under either plan, and Engram row reads are negligible (its
> two layers read the same 8,192 rows under an ordinary plan, so its share can
> only fall as the denominator grows). The attention share is *not* portable:
> an ordinary plan runs layers 20–39 over 8,192 rows instead of small cones, so
> attention would take a materially larger share.

Region timing on the probe plan (one 8,192-row `FINAL_ENCODER_DECODER` segment
plus 114-row and 1-row completions), **total 22.91 s inside that run**. There is
no wrapped/unwrapped control for the *same* plan — 19.49 s is Production's
`all-ordinary` `suffix_append_s`, a different plan and a different request — so
the wrapper's inflation is **not quantified** here. The absolute shares are
therefore upper bounds for dispatch-heavy regions on the assumption (unverified)
that the wrappers inflate all regions similarly; a controlled run that toggles
only the wrappers on the same input and plan is the way to validate the
ordering:

| Region | Exclusive share | Note |
| --- | ---: | --- |
| MoE routed experts | **41.1 %** | of which the native `mxfp4` gate+up pair-concat gather is 25.8 % and the down gather is 14.1 % |
| Attention | **20.7 %** | of which the native packed-attention kernel is only **7.7 %**; the other ~13 % is packing/RoPE/quantise glue around it |
| MoE routing / combine / shared expert | 13.8 % + 3.9 % + 1.3 % | sorted-route `argsort`, gather, fused combine, shared expert |
| Block-level HC | 3.3 % | fused pre-norm/post/projection (projection only at ≥256 rows) |
| Indexer | 0.7 % | |
| **Engram row reads** | **0.1 %** (0.032 s, 12 calls) | P7 microtile overlap plus a warm page cache make storage I/O irrelevant on this workload |
| Unattributed (segment setup, embedding, hasher, publications, Python) | ~14 % | |

Two conclusions change the earlier plan of record: **Engram storage I/O is not
a performance bottleneck** for an 8K prompt on this host, and the attention
*kernel* is not where prefill time goes — the work around it is larger than the
kernel itself. MoE gather-QMM is the only large arithmetic term.

### 5.2 Decode: the verify pass, measured and split

| | |
| --- | --- |
| Path | `_run_verify_cycle_chain` → one target forward over `k+1` rows (`batch_generator.py:4031`; inputs `:4072`) → `BatchGenerator.next()` + `mx.synchronize` per emitted token (`mtp_lifecycle.py:507-516`). |
| Measured | `backbone_ms` per verify cycle = 82.5 / 82.5 / 86.1 / 86.0 / 86.2 ms at 2K / 8K / 32K / 128K / 200K, **79.7–87.8 % of `decode_s`** on cold requests; draft 3.2–4.6 %, sampling 0.2 %, rollback 0.35–0.43 %, 2.9–7.1 ms per token unattributed inside `next_token`. WP-1 re-measured the pass at 8K/32K with verify-scoped timing: 79.34 / 80.17 ms. |
| Internal split (WP-1) | Forced-depth sweep on the production path ([report](performance-wp1-decode-step/README.md)), counting captures only from inside `_run_verify_cycle_chain`: **inside capture = 35–40 %** of the pass (25.1–39.9 ms, 0.63–1.00 ms per layer) and **outside capture = 60–65 %** (37.6–72.4 ms). The latter is *not* pure GPU wait: it contains the acceptance/normalisation graph and the `host_arr.tolist()` that forces completion. Both halves are context-flat, and `verify_captures == stats.cycles` on every measured request. WP-3 step 0 split the 30.46 ms capture at 8K: 10.40 ms in the 40 layer calls (2.86 ms at the counted sites) and 20.06 ms outside them; step 1 localised almost all of the latter to the model's engram-boundary `mx.async_eval` (18.80 ms, 4 calls/cycle at two `_forward` sites), whose wall time mixes host encoding and possible GPU backpressure; with exclusive terms the accounting closes to a 0.47 ms residual. |
| Marginal row | **12.25 ms at 8K, 12.29 ms at 32K** by least squares over the fixed arms' means (inside +3.60/+3.70, outside +8.65/+8.59), buying **0.482 / 0.362** settled tokens per row. An extra settled token therefore costs 25–34 ms against a 33–39 ms average. |
| Depth space (all **fixed** arms) | 8K: depth 1 = 37.93, 2 = 34.40, 3 = 35.16, **4 = 33.24**, 5 = 34.79, adaptive (cap 3) = 35.73 ms/token. 32K: 38.23 / 36.00 / 35.37 / **33.38** / 42.86 / 34.58. Among output-preserving arms fixed 4 is **−6.97 %** of adaptive time per token at 8K and **−3.48 %** at 32K. A fixed arm drafts the same width every cycle, so this does **not** measure an adaptive cap change; the two policies are different, and the adaptive result was measured separately in WP-2. |
| Production cap | The session re-applies `configure_mtp(True, n_mtp_layers = 3)` on every request (`mtp_lifecycle.py:447-449`), so the effective depth ceiling is **3**, not `dspark_block_size = 5`; the drafter still builds a 5-position block and depths 4–5 run when forced. Upstream oMLX derives the ceiling from the block size (`#5527`); this runtime does not. |
| Numerical consequence | Greedy output is byte-stable within an arm; **fixed depths 1–4 reproduce the adaptive policy's 128-token sequence exactly at both contexts**, while depth 5 differs (78/128 and 64/128 positions). The identity is established for fixed arms on two prompts and for the adaptive cap-3/cap-4 pair at 2K/8K/32K/128K; WP-2 G3 adopts neither cap change, so the shipped policy is unchanged. |
| When significant | Always; it is the whole steady-state decode cost. |
| Dispatch inventory | **523 counted calls per verify cycle, 13.07 per layer**, counted only inside `_run_verify_cycle_chain` (the one-token initialisation forward excluded; `verify_cycles == stats.cycles` verified). Whitelist. |
| Confidence | **High** for the sweep and the output-identity result (2–3 repeats, two contexts, sequence-level comparison). **Medium** for the 38/62 split: it is a two-point decomposition, "inside capture" may include internal host reads, and "outside" mixes host acceptance work with the synchronising read. |

### 5.3 MTP draft execution is not a bottleneck### 5.3 MTP draft execution is not a bottleneck

| | |
| --- | --- |
| Path | `_dspark_next_drafts` (`batch_generator.py:2892-2971`), one parallel pass over `anchor + (width−1)` noise positions through three DSpark layers. |
| Contribution | 3.17–3.47 ms per cycle = **3.5–4.0 %** of decode. |
| Evidence | `mtp_stats.mtp_head_ms / cycles`, §4.3. |
| Condition | Becomes relevant only if draft width were raised by an order of magnitude, or if MTP were run at speculative-width 16–32. At the current adaptive depth (≤5) it is not worth optimising. |
| Confidence | High (instrumented). |

### 5.4 Long-context decode: what is and is not shown

| | |
| --- | --- |
| Path | `Indexer.__call__` (`deepseek_v41/language.py:179-243`) on `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`. Layers 2/8/14/20 call `packed_index_topk` over the whole compressed key history (`C/ratio` packed FP4 keys); layers 24/28/32/36 call `packed_index_scores` over the 2,048 × 8 = 16,384 candidates published by layer 20. This is the only O(C) work per decode pass in the layer stack. |
| Attention geometry | `window_slots = min(C,128) = 128` and `pooled_slots = min(index_topk, C/ratio) ≤ 512`, so `rounded_packed_attention` always runs at ≤ 640 slots and selects the MMA kernel (`packed_attention.py:365-371`). The attention kernel's *width* is therefore context-independent by construction; its cost is not separately timed. |
| Measured | Between 2K and 200K, `backbone_ms` per pass rose 82.5 → 86.2 ms (+4.5 %) and the time inside `next_token` not covered by the four counters rose 2.9 → 7.1 ms per token. Decode throughput fell 27.1 → 22.7 tok/s. |
| What that does **not** establish | Which mechanism produced either increase. The indexer is the only O(C) candidate in the layer stack, but it is not timed here; the residual is outside the layer stack entirely. An earlier draft attributed the majority of the long-context decode slowdown to "host/queue" and used the proximity of the 80 ms one-row P6 append to the 86.2 ms verify pass as indexer evidence; both are withdrawn — the first is outside the `decode_s` boundary (§5.7) and the second compares two paths (§5.2). The 86.2 ms is also an average over the adaptive verify depth, not a fixed six rows. |
| When it matters | Only at ≥ 32K context, at the 5–8 % level, and only if the indexer turns out to be the cause. Not a first-order target. |
| Confidence | Medium that attention width is context-independent (read from the dispatch guards); **none** on the size or cause of the long-context increase. |

### 5.5 One-row pass cost (P6 prefill path — not the verify path)

| | |
| --- | --- |
| Path | `DeferredPrefillAppend` with a one-row final segment: plan → `_make_segment_tensors` → 40 × `block_runner` layer calls → publication, then the P6 seal. |
| Measured | **58.0 ms** at 2K rising to **80 ms** at 200K (`pp*.warm` `suffix_append_s`, whose last segment is one row). `p5_handoff_s`, which contains the terminal-token forward plus session/guard setup, independently gives 54–85 ms. |
| What it supports | That a 40-layer pass over a single row costs tens of milliseconds, i.e. the Runtime pays a large per-pass cost that is not proportional to tokens emitted. That is why one verify pass can settle 2.5 tokens for a fraction more than a single token would cost. |
| What it does **not** support | (a) a decode per-layer figure — this is the prefill path; (b) a fixed-vs-marginal split of the verify pass — WP-1 measured that separately (§5.2), and the answers differ from what this cross-path subtraction suggested; (c) "≈1.45 ms per layer of dispatch". An earlier draft derived all three; they are withdrawn (§9.4). |
| When significant | It is the floor of every prefill suffix/tail segment and the reason a paired hit still costs 0.06–0.08 s of suffix work. |
| Confidence | High for the measurement; **none** for extrapolating it to the verify pass. |

### 5.6 Paired-cache reuse, settlement and delivery

| | |
| --- | --- |
| Path | `_match_tail_block` lookup, `clone_pair` restore, two-token suffix append, P5 handoff, publication. |
| Contribution | A full hit costs 0.201 / 0.214 / 0.260 / 0.387 / 0.462 s TTFT at 2K … 200K, of which `paired_restore_s` = 1–14 ms, `suffix_append_s` = 58–80 ms, `p5_handoff_s` = 54–85 ms and `request_prepare_s` = 14–185 ms (Recipe re-encodes the whole conversation: `recipe_encode_s` 2.5 ms → 163 ms). `prompt_replay = 0` and `full_cache_repack = 0` on every request: **no hidden recomputation was observed.** |
| Structural note | `block_size = context_tokens = 1,048,576` (`paired_checkpoint.py:190-206`), so `num_full_blocks = 0` for every admitted prompt and all hits come from the single tail block registered per publish; `_TAIL_INDEX_PER_PARENT = 8`. The paged grid is therefore inert: this is a single-tail-block cache with 19 capacity slots, not a paged prefix cache. |
| When significant | Only if the operator changes prompt prefixes so often that the tail block misses; on a hit the residual cost is dominated by the one-row tail pass and by Recipe re-encoding. |
| Decision | No Runtime-side prefix splice. `recipe_encode_s` is one `DeepseekV41Encoding.encode(Conversation)` call, and Recipe 0.2.0 exposes no incremental conversation-encode API (`MessagesSemanticSession` is output-side). Re-rendering or stitching token prefixes in ds41f would bypass Recipe's template/special-token/image/reasoning authority, so the 163 ms at 200K stays Recipe-owned until an incremental encode API exists. |
| Confidence | High (measured phases and zero replay/repack counters). |

### 5.7 Unattributed time inside `next_token`

| | |
| --- | --- |
| Contribution | `decode_s − (backbone + draft + sample + cache_ops)` = **7.9 % → 16.4 %** of `decode_s` from 2K to 200K, i.e. **2.9 → 7.1 ms per token**. |
| Boundary | `decode_s` wraps `owner.next_token(transport_delivered=False)` only (`internal_mtp.py:359-361`). **Queueing, transport and delivery are outside it by construction**, so nothing here may be attributed to them. |
| Nature | Whatever happens between `next_token` entry and exit that the four `mtp_stats` counters do not cover: the per-token canonical-history commit, `_bind_connection`, `semantic_guard` bookkeeping, `perf_counter` calls and the `BatchGenerator.next()` host path. The growth with context is consistent with per-token history work over a longer canonical list, but that is a hypothesis. |
| How to attribute it further | A separate timer inside `next_token` (before/after the history commit and the connection bind), not this residual. |
| Confidence | Medium — it is a residual and absorbs any instrumentation error. |

### 5.8 Amdahl view: what each phase could buy

For an agentic session the two dominant costs are **cold prefill** (TTFT) and
**decode**. Applying Amdahl to the *measured* shares only — no cross-path
inference — and stating the conditional for each row:

| If we improved… | by | cold 32K turn | steady decode |
| --- | --- | --- | --- |
| Cold prefill (99.7 % of TTFT) | 1.3× | 43.50 s → 33.5 s (−23 %) | – |
| The sub-8,322 all-ordinary path (40 → ~23 row-layers/token), 4K–8.3K only | **1.36× on prefill (measured at the boundary)** | 19.49 s → **~14.3 s at 8,308 (−26.7 %)** applying the measured step; ~1.3–1.4× at 4K is an extrapolation; no estimate for 2K (detach offset negative) | – |
| The verify pass (85.8 % of `decode_s` at 32K, 79.7 % at 200K) | 1.5× | – | 26.85 → 37.6 tok/s (+40 %) at 32K; 22.69 → 30.9 (+36 %) at 200K |
| Fixed depth 4 instead of the adaptive policy (a different policy, not an upper bound) | 6.97 % / 3.48 % less time per token at 8K / 32K, but **+2.68 % at 2K and +9.50 % at 128K** (measured) | – | +7.5 % tok/s at 8K, +3.6 % at 32K, −2.6 % at 2K, −8.7 % at 128K; no constant policy |
| Adaptive cap 3 → 4 (the policy actually proposed) | **−4.55 % at 8K, but +2.27 / +1.46 / +5.70 % slower at 2K / 32K / 128K** (G3, 3 repeats, identical output) | – | +4.8 % tok/s at 8K only; **rejected as a policy** |
| The whole verify pass | 1.5× | – | +40 % at 32K as above — an upper bound that requires the host and GPU halves both to fall |
| Pipeline the pass (`async_eval` every 8 layers) | 5.0–5.8 % less time per token at 2K/8K/32K/128K (measured, paired) | – | +5.2–6.2 % tok/s at the four contexts; slot/ring identity unverified |
| Draft cost (3.4 % share) | 2× | – | +1.7 % |
| Rollback/trim (0.38 % share) | 2× | – | +0.2 % |
| Unattributed inside `next_token` (7.9 % → 16.4 %) | 2× | – | +4.1 % at 2K, +8.9 % at 200K |

Two properties of this table are the actual conclusion: **prefill is the latency
problem and decode is the throughput problem**, and on the decode side only the
verify pass and the unattributed per-token host time are large enough to be worth
engineering. Whether the verify pass should be attacked by *more rows per pass*
or by *fewer dispatches per pass* is decided by WP-1, not by this table.

## 6. Phase D — Upstream opportunities assessed against this runtime

Primary sources were read directly (clones under `/tmp/up`, GitHub API), and the
two claims that decide the roadmap were re-verified on this host. Published
vendor numbers are marked **(V)**; observations made here are marked **(M)**.

### 6.1 D1 — Native block-scaled FP8

**What upstream has.** MLX's only FP8 path is **MXFP8**: E4M3 weight bytes plus
one `uint8` E8M0 scale per **32 consecutive elements along the last axis of each
output row**. `quantization_params_from_mode` fixes `mxfp8 → group_size 32,
bits 8`; there is no 2-D tile-scale API and no FP8 MMA on Apple GPUs — the
`fp_qmm_t`/`fp_qmv` kernels dequantise a 32-element group into registers and run
a BF16/FP16 simdgroup MMA with FP32 accumulation, so weights stay 1 byte per
element in memory and no BF16 intermediate is materialised.

**Layout mismatch and its bridge.** The official checkpoint stores **one E8M0
per 32×32 tile**. Upstream mlx-lm carries the adapter for exactly this JSON
signature (`quant_method=fp8`, `scale_fmt=ue8m0`, `weight_block_size=[32,32]`)
in `_repack`: replicate each tile scale across its 32 output rows
(`mx.repeat(scale, 32, axis=-2)`), keep the E4M3 bytes viewed as `uint32`, and
load them as `mxfp8(32,8)`. That commit
(`mlx-lm@94cdcae13`) **is the commit this runtime pins**, and the runtime's own
`checkpoint.py:119-129` performs the same replication and validates the block
shape before packing. The cost is scale bytes: 32× more scale entries than the
checkpoint (3.125 % of weight bytes instead of 0.098 %), which is negligible
against the 4-bit expert payload.

**Verdict: there is no FP8 capability gap to close.** The Runtime already
executes the official checkpoint through MLX's native MXFP8 quantized matmul;
"adopting native FP8" would not replace any custom implementation, would not
reduce arithmetic, and would not reduce weight traffic. Relevant *newer* MLX
changes are shape/overhead work, not a new compute path:

| Upstream | Mechanism | Reachability here | Assessment |
| --- | --- | --- | --- |
| MLX `#4712` `qmv_mma`/`qmv_nax` (v0.32.5) | weight-block-reusing GEMV for **6–16 rows**; `qmv_mma` runs on pre-NAX (M1–M4) | M3 yes for `qmv_mma`; 6-row verify is in range | **The one FP8-adjacent MLX change worth evaluating.** (V) mxfp8 batch-16 1.72× on M5 Max; local effect unmeasured. |
| MLX `#4796` qqmm without global scale (v0.32.5) | accept already-quantised E4M3 activations, removing the separate round-trip kernel | M3 yes | Removes ~1 dispatch per projection per layer. Numerically requires the internal quantise to reproduce the pinned rounding; not established. Investigate. |
| MLX `#4709` fast fp4→half dequant (v0.32.5) | half-precision loader in `fp_qmm_t` | M3 yes | Only if experts are consumed as MLX-layout fp4; local experts are mxfp4 group-32 — applies. Low risk, measure. |
| MLX `#4353`/`#4376`/`#4756` E8M0 rounding and NaN decode | correctness of scale rounding and NaN round-trip | 0.32.2 has `#4353`; `#4756` is 0.32.5 | Not a performance item; the local pinned decoder intentionally maps reserved codes to ±480 (§pin note in `performance.md`). Do not "fix" by upgrade alone. |

### 6.2 D2 — Long-context attention and the `TK = 4` register-spill report

**The reported upstream issue.** `#4596` (v0.32.4) unrolled `TK = 4` keys per
iteration in the SDPA vector kernel; at `D = V = 512` that spills, and `#4941`
(merged 2026-11-27, **unreleased**) sets `TK = (D + V > 512 ? 2 : 4)` with
published 1.66×–8.8× improvements on M5 Max at GQA 8.

**Re-verified on this host (M).** The shape is `q = [1, 64 heads, L, 512]`,
`k = v = [1, 1 kv-head, S, 512]`, `sliding_window = 128`:

- MLX **0.32.2** (the pinned version) with `force_fused=True` raises
  `"the vector attention kernel supports head dims {64, 96, 128, 192, 256} … got
  query head dim 512"` → **no fused kernel at all**.
- MLX **0.32.5** raises `"the vector attention kernel requires the query length
  times the GQA factor to be at most 32; got query length 1 and GQA factor 64"`
  → still unfused, and `#4941` cannot apply.
- The unfused fallback measured 335–530 µs per call, nearly flat from 2K to 16K
  keys.
- `#4723` `sdpa_split` excludes D = 512 and 1-KV-head MQA; `#4734`
  `window_size` has no reachable call site here; NAX items (`#4487`, `#4682`,
  `#5766`, `#5058`) require M5-class hardware.

**Verdict: reject the direction, keep the custom kernels.** The runtime never
calls `mx.fast.scaled_dot_product_attention` on the target path (§3.4); its
packed attention kernels exist precisely because MLX's fused path cannot serve
this shape. The `TK = 4` fix is real but **not reachable for this model's
attention layout**, and adopting it would require issuing attention at ≤ 8 query
heads per KV head — a numerical/product change, not a kernel swap.

### 6.3 D3 — MTP execution and verification

Measured locally (§4.3, §5.2): draft 3.2–4.6 %, rollback 0.35–0.43 %, sampling
0.2 %, verify 79.7–87.8 %. The leverage is therefore **tokens settled per pass**
and the per-pass cost; how much of either is per-row is unmeasured.

| Upstream | Mechanism | Reachability | Assessment |
| --- | --- | --- | --- |
| oMLX `#5779` `5eeb28dd` (2026-11-29) | declares a **16-row verify** cap so a verbatim context copy can fill 15 tokens; Engram projects 9–16-row verify blocks row-by-row with verify-block rounding; wide-verify prefetch de-duplication | M3 yes, official V4.1 path, same `batch_generator.py` | **Directly relevant.** It is the same "how wide may one verify pass be" question §5.2 identifies, and it demonstrates the upstream owner already widened it for this model family. |
| oMLX `#5527` `b454599f` | depth ceiling derived from the DSpark block size instead of a fixed value | M3 yes | Small, safe; local controller already clamps to `dspark_block_size`. |
| oMLX `#5359` `d1a5304a` | emit the first token before running the drafter | M3 yes | Affects TTFT floor by one draft pass (~3 ms) — negligible here. |
| oMLX `#5661` `2f2e84f9` | stop reading `left_padding` on the host after a ragged rollback (one pipeline drain per attention layer per cycle) | M3 yes | Local rollback already resets arrays and `mx.eval`s them (`mtp_partial_rollback`); the same class of hidden sync should be looked for, not assumed. |
| oMLX `#5651` `39d8c810` | batch DSpark drafts across requests | needs concurrency | Not applicable (single active generation). |
| MLX | no self-MTP; `speculative_generate_step` is an external-draft loop | – | Nothing to adopt. |
| MTPLX / Inco Splash | separate Metal engines for other model families (Inkling-2-Mini, Qwen3.8/3.6, Gemma 4) | no DeepSeek V4.1 | Design reference only. |

**Verdict: investigate, keep semantics.** The acceptance-depth controller sets
`cur = min(max_depth, accepted + 1)` (`deepseek_v41/mtp.py:9-27`), i.e. it prices
an extra draft row like a token. Whether that is wrong is **not established**: the
marginal cost of a verify row is unmeasured, and the one-row figure available
comes from a different path (§5.2). The experiment worth running changes only
*how many drafts are proposed*; proposal, row-exact acceptance, partial rollback
and settlement stay untouched. **Proceed to the experiment (WP-1 first), not to a
depth change.**

### 6.4 D4 — Engram row storage

| Upstream | Mechanism | Reachability | Assessment |
| --- | --- | --- | --- |
| oMLX `#5274` `1149baff` | `madvise(MADV_WILLNEED)` every page of a row read before copying, instead of pulling tensors through the I/O pool | M3 yes, same `storage.py` | Byte-preserving; the local reader currently warms pages with `os.pread` on 48 threads only above 128 rows and does **no** `madvise`. Candidate. |
| oMLX `#5464` `911f8141` | advise a whole **verify batch** rather than one decode token | M3 yes | Directly matches the DSpark verify width. Candidate. |
| oMLX `#5779` `5eeb28dd` | wide-verify Engram row prefetch de-duplication and verify-block rounding | M3 yes | Candidate, coupled to §6.3. |
| DwarfStar `bdae764` | warm the V4.1 Engram page cache when tables fit in physical memory | 512 GB class | Would need a residency decision and a global cache policy; conflicts with the Runtime's admission/reserve ownership. **Defer.** |

The local reader is already close to upstream 0.7.0 plus the `compressed-growth`
overlay: `mmap` + NumPy advanced index, page warmer above 128 rows, a one-slot
warm-row reuse, a 16 MiB prefetch cap and P7 microtile overlap. Rows are **not**
de-duplicated, and duplicate hash tuples are a property of the prompt
(§D4 in the earlier audit measured nothing locally).

**Verdict: bounded, low-risk, but only worth doing if Engram is a measured
share.** §5 reports the prefill composition; the two Engram layers appear there.
At decode, Engram is 2 of 40 layers and ≤ 6 rows, so it cannot be a large decode
term.

### 6.5 D5 — Prefill and kernel fusion

- The 8,192-row P6 sweep is **already** the fused path: one native Metal kernel
  for packed attention over all rows > 8, native `mxfp4` gather-QMM block
  kernels for gate/up (fused pair-concat) and down, a fused SwiGLU+quantise
  kernel, a fused expert combine, and a fused HC pre-norm/post/projection
  (projection only at ≥ 256 rows). There is no separate "fusion project" left:
  the remaining kernels are the arithmetic.
- oMLX `#5376` `ae12f01e` replaces the donor's **per-layer full sync** in
  `LanguageModel.__call__` with `async_eval` + a one-layer lag. P6 **does not
  use that loop** — `block_runner` calls layers directly — so this change is not
  automatically applicable. Whether P6 has an equivalent stall is a Phase C
  uncertainty (§9.4), not an assumed gain.
- DwarfStar medium-range suffix pruning (4096–8191-row sweeps) targets the same
  sub-24,576-row band §5.1 measures, but the donor policy explicitly excludes
  DSpark and Vision and needs a corrected raw-window seed; importing it would
  change state semantics. It addresses the same 40-row-layer-per-token band
  measured in §5.1, so the *arithmetic* is relevant; whether donor pruning is
  the right mechanism is a separate question.
- `#4946` tiled FP32 HC projection is a real M3-reachable leaf (local HC
  projection fusion requires ≥ 256 rows, so decode uses a non-fused path), but
  the local HC kernels are already fused for pre/post and use a 20-iteration
  serial Sinkhorn; the gain is bounded by the HC share measured in §6.

**Verdict:** no fusion campaign. The prefill lever is **work reduction below the
8,322-token gate** (40 → ~23 row-layers/token), which is a state-semantics
decision with high risk, or later **kernel shape coverage** — not another fusion
layer.

### 6.6 D6 — Scheduler and cache

| Measured local fact | Consequence for upstream work |
| --- | --- |
| Full hit costs 0.20–0.46 s; `prompt_replay = 0`, `full_cache_repack = 0` | There is no hidden recomputation to remove. |
| `block_size = 1,048,576` ⇒ the paged grid never matches; hits come from one tail block per publish, ≤ 8 per parent | The local cache is a **single-tail-block** design; generic paged-prefix improvements do not reach it. |
| `paired_restore_s` 1–14 ms, capture 1.6–6.8 ms | Copy cost is negligible at these sizes. |
| Recipe re-encodes the whole conversation per turn: 2.5 ms at 2K, 163 ms at 200K | The residual hit-path cost is Recipe-owned, not a cache or scheduler defect. |
| oMLX `#5748` (2026-11-30) reads a **cold SSD** prefix on a worker thread to avoid a 20 s command-buffer timeout | Local pairs are memory-resident; **not applicable** today. It becomes relevant only if the paired cache ever gains an SSD tier. |
| oMLX `#5615` reserves decode headroom for long-prompt KV | Applies to plain `KVCache`; the local compressed slots use the `compressed-growth` overlay which already sizes capacity. **Not applicable as-is.** |
| oMLX `#5255`/`#5533`/`#5395` (prefix chain cost, redundant append-only snapshots, async materialisation) | Generic; would need a paired-cache redesign. **Defer.** |

**Verdict: do not restructure the cache or scheduler.** This is a
single-tail-block reuse cache, not a paged prefix cache: the block size is the
full context envelope and the upstream tail index bounds ordinary lookup to the
8 most recently registered tails. The serving, architecture and state docs now
state that relationship directly, so generic paged-prefix work cannot reach it.

### 6.7 Explicitly not applicable

DeepInfer (CUDA/Ascend engine, no Metal backend, no V4.1 model definition),
deepseek-recipe (Rust encoding only, "the caller must provide inference"), MTPLX
and Inco Splash (separate engines, no DeepSeek V4.1), every NAX/M5-only kernel,
every oQ/oQh-specific kernel, and every oMLX commit for other model families.

## 7. Phase E — Candidate assessment

Every row is anchored to a measurement in §4–§5, not to a release claim.
"Expected impact" is an Amdahl estimate on the measured share and is labelled
`measured`, `analytical` or `upstream-reported`.

| Candidate | Bottleneck | Evidence | Applicability | Expected end-to-end impact | Implementation scope | Correctness risk | Compatibility risk | Maintenance | Validation | Confidence | Recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **E1. Raise the adaptive depth cap from 3 to 4** | Production caps depth at 3; the DSpark block is 5 | **WP-2 measured the policy at four lengths** ([G3](performance-wp2-depth-cap/g3/README.md)): −4.55 % per token at 8K, **+2.27 / +1.46 / +5.70 % slower at 2K / 32K / 128K**, identical 128-token output at every length over 3 repeats. The fixed depth-4 arm is a different policy and is now measured at all four lengths: −6.97 %/−3.48 % at 8K/32K but **+2.68 % at 2K and +9.50 % at 128K**, so it is a tuning fact, not a consistent policy | Official V4.1 DSpark, M3, no hardware gating | **Rejected as a blanket change**: +4.8 % tok/s at 8K only, a loss at the long-context lengths the workload uses | `mtp_lifecycle.py:448` depth argument, or `AcceptanceDepthController` cap | Low: proposal count only; identity held on all four prompts | None observed | Small, upstream-aligned | G3 matrix (done); a conditional design needs a per-workload signal plus slot/ring identity | Medium | **Rejected (WP-2); keep cap 3** |
| **E2. Reduce per-pass host work** (fewer dispatches / lower-overhead submission) | The 40-layer pass that dominates decode; a one-row pass is already 58–80 ms inside the P6 path | WP-1 split (§5.2): 25.1–39.9 ms inside the capture call per pass, 35–40 % of it; 523 counted entry points per verify cycle (13.07/layer); WP-3 step 0: the counted sites cost 2.86 ms (9.4 %) of the 30.46 ms; WP-3 step 1: the engram-boundary `mx.async_eval` is **18.80 ms (61.7 %, 4 calls/cycle at two `_forward` sites)**; removing the P7 donor is rejected (`HTTP 503`), a verify-only scheduling change is untested | All decode; also prefill tails | **~3.6 % of the pass** if every counted site vanished — not the +19 % host-half bound; the evaluable remainder is eval/encode and is P7-guarded | Fusion of counted sites only; the 18.8 ms term needs kernel-count or P7/async work outside this roadmap | Medium-high: any fusion must preserve the pinned reduction order, E8M0 rounding and `pre_woa` boundary | None expected if numerics are byte-identical | Medium: prefer upstream implementations over new local kernels | Byte-identical logits/cache slots on a live request + decode tok/s | High on the split, Low on an implementable win | **Closed for counted-site fusion (WP-3 step 0/1)** |
| **E3. Extend the decoder cone below the 8,192-row gate** (or make the tap reservation stop pushing the bulk append under it) | All-ordinary first append below 8,322 prompt tokens against a cone append above it, at a flat 58.7–68.3 µs per row-layer; measured 40.0 row-layers/token at 2,287 and 8,308 versus 20.7–21.4 at the three long points | §5.1 work profile + threshold scan; `tools/bench_target_prefill.py --p6-ab` already exercises the completing-cone topology | Official FP8 prefill, M3 | **Measured 1.36× at the boundary** (17.74 → 13.01 s for one token at 8,322, WP-4 step 0, 2 repeats each); ~1.3–1.4× at 4K is an extrapolation of the same mechanism; no estimate at 2K, where the existing cone's `count − 2,541` detach start is negative | `p6_append.P6AppendPlanner` segment policy + cone generation for ordinary ranges; DSpark tap tail reservation | **High**: completing-cone state, raw-window seeding, tap coverage and image masks are all involved; the DwarfStar donor policy excludes DSpark/Vision | None to the API; risk is a silent state error | High complexity, local ownership | Exact cache-slot bytes vs current path at several lengths + prefill tok/s + continuation correctness | Medium (opportunity), Low (that a given cone is exact) | **Open, blocked on numerics** — a forced cone on the tap-separated 8,190-row bulk executes at 1.34× (13.99 vs 18.75 s) but differs in 21/283 slots: layers 22–39 slot 1 (target attention local KV window) and the 3 draft rings; encoders and layers 20–21 are bit-identical. The 4K band is also blocked by the `Tap` wrapper |
| **E4. Attention surrounding work in prefill** | On a **cone-mode probe plan**, `Attention` = 20.7 % of the wrapped prefill and the native kernel is 7.7 %, i.e. ~13 % is packing/RoPE/quantise glue; the share is not portable to an ordinary plan (§5.1a) | §6 probe (`Attention` exclusive 4.733 s of 22.91 s; native kernel 1.758 s) | Prefill and long suffixes | **Prefill +5–10 %** (analytical, upper bound; the wrapped measurement inflates dispatch-heavy paths) | `omlx_suffix_math`/`packed_attention` glue, packing kernels | Medium: packing and rounding are the numerically sensitive boundary (`performance.md` records a rejected pack experiment) | None | Medium | Prefill tok/s + exact window/compressed bytes | Low–medium | **Investigate (WP-5)** |
| **E5. MLX FP8 row-shape coverage** (`qmv_mma` 6–16 rows, `qqmm`, fp4 dequant) | Part of E2's per-layer cost | §6.1; MLX 0.32.5 changelog | M3 (pre-NAX path) | Subsumed by E1/E2; **upstream-reported 1.72×** on M5 for 16-row mxfp8 (not transferable as-is) | MLX upgrade (0.32.2 → ≥0.32.5) + dispatch changes | Medium: MLX upgrade changes decoders/rounding; the pinned fp8 decoder maps reserved codes to ±480 while upstream NaN-maps them | None | **Reduces** maintenance if it replaces local GEMV kernels | Byte-exact 256-code decoder tests + decode tok/s | Low | **Defer** until E1/E2 show projections are worth it |
| **E6. Engram storage I/O** (madvise before copy, verify-batch advise) | Previously believed to be the best bounded opportunity | **Measured 0.032 s = 0.1 % of an 8,308-token prefill**; `P7` overlaps the next microtile's prefetch; page cache warm | M3, SSD Engram | **≈0** on this workload (measured) | `storage.py` page-warming path | Low | None | Low | Engram-region timing under a cold page cache | **High that it is not a top bottleneck** | **Reject as a performance item**; keep as a variance/robustness note |
| **E7. Replace custom attention with MLX SDPA / adopt the `TK=4` fix** | Supposed long-context attention cost | **Measured unreachable**: 0.32.2 rejects head_dim 512; 0.32.5 rejects `q_len × GQA = 64 > 32`; `#4723` excludes D512/MQA | Not applicable | **0** | — | — | — | Would *add* divergence | — | High | **Reject** |
| **E8. Paged-cache / scheduler restructuring** | Supposed cache overhead | Full hit = 0.20–0.46 s; `prompt_replay = 0`; `full_cache_repack = 0`; restore 1–14 ms; the residual is Recipe re-encoding (2.5 → 163 ms) | Cache already effectively a single tail block (`block_size` = envelope) | **≈0** from cache work; the real residual is 36 % of hit-path TTFT at 200K and is Recipe-owned | Recipe, not the Runtime | — | — | High | — | High | **Reject**; the residual is Recipe-owned (0.2.0 has no incremental encode API), so do not splice prompt prefixes in the Runtime |
| **E9. Compile warm-up at startup** | The very first append of a process is slow: **1.507 s** for a 66-token warm-up request. How much of that is Metal pipeline compilation is **not isolated** — the nearest warm figure (a one-row append at 58 ms) differs in both compile state *and* work. | §4.2 warm-up `suffix_append_s`; one-row warm append 58 ms (§5.5) | Operational | First-request TTFT only; **no steady-state effect** | `ProductionMTPBackend.load` | None | Slow start, size unmeasured | Small | Toggle warm-up only, same input and same cache state, compare first-request TTFT | Low | **Optional (WP-6)**, and only after that control; not a throughput project |
| **E10. Weight page-cache residency / prefetch policy** | 475 GB checkpoint demand-paged; 64–140 GiB observed resident; cold-phase variance unmeasured | §4.4, §9.4 | M3 Ultra 512 GB | Unknown; possible **variance** reduction, not throughput | Admission/resource ownership, `storage.py`, mmap policy | Medium (memory accounting, admission safety) | None | Medium | First-pass/second-pass prefill ratio under a cold cache | **Low** (unmeasured) | **Investigate only as stability work** |

| **E11. Pipeline the decode pass** (`async_eval` every N layers) | Host build is on the critical path; the remainder is not decomposed | **Four-context paired matrix** (2K/8K/32K/128K, 3 pairs each, 64 tokens): **−5.82 / −5.17 / −5.67 / −4.98 %** per token, 12/12 pairs eligible with identical canonical sequences and cycle counts, 145–170 attempts and 0 failures per on arm; outside-capture wait 47–49→11–12 ms. Off/on phase split (separate processes, consistent with scheduling, GPU overlap not measured): intervention evals 38.57 ms inside the capture, the model's engram eval 18.83→11.86 ms, pass total 79.60→74.73 ms | M3, pinned MLX | **−5.0 to −5.8 % per token at the four contexts** (measured, 12/12 pairs) | model layer loop, `language.py:1008-1015` | None (scheduling only) | None expected | Adds a local divergence from upstream for ~5 % | Four-context matrix, slot/ring gate, off/on phase split, a two-turn live session (−6.46 % / −7.15 %, canonical + turn-2 slots identical), a 256-token generation (−5.09 %, canonical + slots identical), and the production-path implementation trial (off/on/control; 14/14 checks, 2,150 evals/0 failures over 17,200 Block calls, canonical/cached/cycle identical; warm turns −6.87 % off→on / −7.68 % on−control) all done | High (effect), Medium (generality) | **Deployed** — enabled by default in ordinary `start`, installed at `0af0910`; `/health` reports the pipeline counters and the paired-hit output is identical; `--no-decode-pipeline` and the retained rollback archive are the rollback path |
| **E12. Use the verbatim context-copy path** (fill = verify width, not a 15-token knob) | Pass elimination when output repeats input | WP-7: copy fires on repetition (29 of 53 tokens on a verbatim re-output, 1 of 6 on a rename edit, 0 on new code); the same request with copy off/on gives **−8.318 % median on the 2 eligible pairs**; `_context_copy_drafts` requires `depth == state.depth`, the chain-depth clamp is 8, the native block is 5 and production stamps 3, and the installed 0.7.0 payload has no 16-row verify path, so a 15-token fill is an upstream port of `#5779` | Official V4.1, M3 | **−8.318 % per token on copy-bearing turns**, identical output, 13 cycles, width 4.0; the saving is not in the verify capture (unchanged, −0.7 ms) but −25.6 ms native drafting and −80.2 ms per-token work outside the chain; the session effect is <0.1 % at the measured 0.593 % incidence | `mlx_lm_mtp/context_copy.py` (already `ENABLED = True`) | **A width change is a numerics change and a chain-depth change**: a different verify width can change target logits (depth 5 is the counterexample) | Canonical + slot/ring identity only if a width change is attempted | Medium: upstream owns the copy logic, the width is local | Incidence measured (0.593 % of drafts); no width change until identity holds | Medium on a copy turn, Low on the session | **Keep enabled; do not plan a 15-token fill (incidence measured, WP-7)** |

Candidates that were considered and dismissed without a table row because the
measurement is unambiguous: MTP draft optimisation (3.2–4.6 % share), rollback
optimisation (0.4 %), sampling (0.25 %), speculative scheduler changes (no
concurrency to schedule), and every M5/NAX-only upstream change.

## 8. Phase F — Roadmap

Ordering rule: a work package runs only when the measurement it depends on is
complete, and each package is independently measurable. No package bundles a
performance change with a numerical or architectural change. Work is ordered by
§1.2b — end-to-end elimination first (context-copy), then scheduling (E11, −5.2 % measured),
then the sub-8,322 cone. Depth tuning is **not** in the order: both policies are measured at
four lengths and neither is consistent. Counted-site host fusion is **closed** (WP-3: 2.86 ms
of the 30.4 ms capture).

### WP-1 — Decode step economics and dispatch attribution (measurement only) — **DONE 2026-11-30**

- **Outcome:** complete. Inside `_call_backbone_captured` is 36–41 % of the pass
  and the remainder 59–64 % (the acceptance graph plus the synchronising host
  read; not pure GPU wait), context-flat; an extra verify row costs 12.25 ms and
  buys 0.36–0.48 settled tokens; **fixed depths 1–4 reproduce the adaptive
  policy's 128-token output exactly, and fixed depth 4 is 6.97 % (8K) / 3.48 %
  (32K) faster — a different policy, not an upper bound; the adaptive cap-4 policy was
  then measured at four lengths (−4.55 % at 8K, +2.27 / +1.46 / +5.70 % at 2K / 32K / 128K,
  WP-2 G3)**;
  the production depth cap is 3 (`n_mtp_layers`), not 5; depth 5 changes the
  output and is 23 % slower at 32K; 523 production entry points per verify cycle
  (13.07 per layer) are counted inside the capture call, with
  `verify_cycles == stats.cycles`. Evidence:
  [WP-1 report](performance-wp1-decode-step/README.md).
- **Objective:** turn E2's unproven mechanism and E1's marginal-row assumption
  into measured quantities.
- **Target bottleneck:** §5.2 and §5.5.
- **Evidence:** 82.5–86.2 ms per verify cycle at 79.7–87.8 % of `decode_s`;
  40 layers × ~20–25 dispatches; 2.9–7.1 ms per token of time inside
  `next_token` that the four counters do not explain. The 58–80 ms one-row
  figure is the P6 path and is **not** evidence for this split.
- **Approach:** in an isolated admitted instance, (a) run the real
  `BatchGenerator` verify chain at forced fixed depths 1…5 and record
  `backbone_ms`, `tokens/cycle`, accepted depth and `decode_s` — **all on the
  same verify path**, which is the only way to separate per-row from per-pass
  cost; (b) instrument one cycle into target forward / draft / sampling /
  rollback / host with `mx.eval` boundaries and, separately, count `mx.*`
  dispatches per layer by wrapping the oMLX language module (not
  `ds41f_mlx.model_execution`, which is the retired OFF lane); (c) measure the
  Python submission time per layer on a warm graph. Do **not** substitute the P6
  one-row append for any of these: it is a different path (§5.2, §5.5).
- **Affected components:** diagnostics only — a temporary script plus a
  diagnostic hook that is never installed.
- **Upstream references:** oMLX `#5376`, `#5661`, `#5779`; MLX `#4712`.
- **Dependencies:** none.
- **Expected benefit:** none directly; it decides E1 vs E2 and their sizes.
- **Risks:** the earlier probe attempt showed that a cloned-cache `lm(...)`
  forward costs 2.9 s and is therefore *not* the production path — the
  experiment must go through `BatchGenerator`, not a hand-built forward.
- **Acceptance criteria (met):** a numbers table for fixed depths 1–5 (rows,
  `backbone_ms`, `decode_s`, settled tokens, `tokens/cycle`) with the marginal
  cost of one verify row computable, plus, on the same verify path, a
  reproducible per-cycle total time, a host-submission time and a
  synchronisation-wait time with their boundaries stated. The submission/sync
  ratio is reported as a **result** (≈40/60) and was not a pass condition.
- **Benchmark procedure:** as §4.1, plus the diagnostic runbook in §11.
- **Rollback:** delete the diagnostic script; no production file is touched.
- **Non-goals:** changing depth, kernels or numerics.

### WP-2 — Depth policy — **done 2026-12-01; cap 4 and fixed width 4 both rejected, cap 3 stays**

- **Objective:** decide whether the adaptive controller's cap should be 4 instead of
  the `n_mtp_layers = 3` the session imposes, or stay at 3.
- **Result:** **stay at 3.** Step 0 at 8K found −4.42 %; the G3 matrix
  ([report](performance-wp2-depth-cap/g3/README.md)) repeated the same policy at four
  lengths: **−4.55 % at 8K, +2.27 % at 2K, +1.46 % at 32K, +5.70 % at 128K** (3 repeats,
  identical 128-token output everywhere). The mechanism is what the extra drafts buy: at
  2K no net accepted token (68 → 68), at 32K one (79 → 80), and at 128K acceptance fell
  (70 → 67) while cycles rose by 3 — so the extra row usually costs its 12 ms and buys
  nothing. The other depth policy, **fixed width 4**, is now measured at all four lengths
  ([report](performance-wp2-depth-cap/fixed-width/README.md)): **−6.97 %/−3.48 % at
  8K/32K but +2.68 % at 2K and +9.50 % at 128K**, output-identical. Neither policy is
  consistent, so the depth dimension is closed for policy purposes.
- **Target bottleneck:** §5.2 — at cap 3 the pass settles 2.21–2.72 tokens depending on the
  length while costing ≈75–80 ms, so the decision is what a fourth row buys.
- **Evidence:** WP-1's fixed-width sweep (two contexts, 2–3 repeats, sequence identity);
  WP-2 step 0 (8K); WP-2 G3 (four contexts); the 12.25 ms row cost; upstream `#5527`.
- **Approach (if ever pursued):** change only *how many drafts are proposed*. The decision
  site is the session's `configure_mtp(True, n_mtp_layers)` call (`mtp_lifecycle.py:448`)
  or the controller's `max_depth`. A blanket raise is rejected; a conditional design
  (per-workload width, or a controller that estimates depth-4 acceptance) would be a **new
  candidate** needing its own matrix and slot/ring check.
- **Affected components:** `mtp_lifecycle.py` depth argument (or the controller cap),
  DSpark ring capacity guards.
- **Upstream references:** oMLX `#5527` (ceiling from the block size), `#5779`, `#5359`.
- **Dependencies:** WP-1 (done); WP-2 step 0 and G3 (done).
- **Expected benefit:** none for a constant policy. The cap raise is **+4.8 % tok/s at 8K
  only** and a loss at 2K/32K/128K; the fixed width is +7.5 %/+3.6 % tok/s at 8K/32K and a
  loss at 2K/128K. The 8K/32K wins are a per-workload tuning fact, not a deployable
  policy.
- **Correctness/compatibility risk:** canonical output is identical at all four lengths, but
  slot/ring state at the common frontier, continuation turns, other prompts and temperatures
  are unverified. At 128K the wider block reduced acceptance although the text did not
  change — acceptance is not identity of logits.
- **Acceptance criteria (met for the decision, not for adoption):** both policies are
  measured at 2K/8K/32K/128K with identical canonical sequences; the decision only needed
  one of them to win where it would ship, and neither does. Any future conditional policy
  needs the full matrix again plus slot/ring identity.
- **Benchmark procedure:** the WP-1 driver, arms **`adaptive,cap4`** (both `fixed: false` in
  the receipt's `arms_applied`), 3 repeats per context; `g3/run_g3.py` runs the four contexts
  and derives every table value from the raw receipts. The `4` arm is the *fixed* policy and
  is only a comparison.
- **Rollback:** not needed — no production change is proposed.
- **Non-goals:** depth 5; changing acceptance semantics, sampling, or numerics.

### WP-3 — Host-submission reduction — **step 0 and step 1 done; closed for counted-site fusion**

- **Objective:** reduce the per-pass host build without changing arithmetic.
- **Target bottleneck:** §5.2 — 30.4 ms inside the capture per pass (37–41 % of the pass).
- **Step 0 (counted sites):** **2.86 ms/cycle, 9.4 % of the capture**; the largest single
  site is 0.74 ms; 20.06 ms (65.9 %) is outside the 40 layer calls
  ([report](performance-wp3-dispatch/README.md)).
- **Step 1 (model phases):** the 20.06 ms is almost entirely the model's
  **engram-boundary `mx.async_eval`** — exactly 4 calls/cycle (2 engram layers ×
  before/after), **18.80 ms (61.7 %)**; the 40 `Block` frames are 10.32 ms, projections
  inside them 0.69 ms, cache `extract` 0.10 ms. The accounting closes with exclusive terms:
  30.44 = 10.32 + 18.80 + 0.85 + **0.47 ms residual**; the async_eval wall time mixes host
  graph encoding with possible GPU backpressure.
- **Why it is closed:** the 18.8 ms is eval/encode that the production path already pays;
  removing the engram prefetch object fails the P7 donor check (`HTTP 503`), and a
  verify-only scheduling change was not tested. Counted-site fusion is bounded at
  ~2.9 ms/pass (~3.6 % of the pass), far below the +19 % host-half bound, which would need
  fewer kernels or an eval/async-strategy change — both outside this roadmap's non-goals.
- **What survives:** the scheduling result (E11). The phase split explains why pipelining
  helps: the capture already contains 18.8 ms of eval/encode, so moving it under the GPU wait
  shifts the split rather than removing work.
- **Affected components:** none (diagnostic only).
- **Upstream references:** MLX `#4796`, `#4712`, `#4709`; oMLX `#4946`.
- **Dependencies:** WP-1 (done); WP-3 step 0/1 (done).
- **Expected benefit:** none for counted-site fusion. A kernel-count or P7 change would be a
  separate, out-of-scope project.
- **Risks:** reduction order and E8M0 rounding remain the numerical boundary for any future
  fusion.
- **Non-goals:** new kernels of our own invention; FP8 format changes; P7 changes.

### WP-4 — Decoder cone below the 8,192-row gate

- **Objective:** give sub-8,322-token prompts the layer 20–39 cone instead of an
  all-ordinary 40-layer sweep, without changing completing-cone state semantics.
- **Target bottleneck:** §5.1 — 40 row-layers/token below the gate against ~21
  above it, at a flat measured per-row-layer cost.
- **Evidence:** the planner-derived work profile and threshold scan
  (`prefill-work-profile.json` v2); the flat 58.7–68.3 µs per row-layer across
  five measured lengths; `tools/bench_target_prefill.py --p6-ab` already has a
  tool-only completing-cone topology to start from.
- **Approach:** (0) **done 2026-11-30** — boundary pair measured
  ([report](performance-wp4-boundary/README.md)): prefill 17.74 s at 8,321 versus
  13.01 s at 8,322, a 1.36× step in 2/2 repeats each, so throughput does follow the
  plan and the time ratio is 1.36× rather than the 1.74× row-layer ratio.
  (1) **done 2026-11-30, planner-only** — the gate is policy above ~2,541 rows,
  not geometry ([study](performance-wp4-boundary/step1-cone-geometry.md)): a
  4,000-row cone has detach offset 1,459 and no negative offsets with a **1.54×**
  work ratio, while 2,287 rows has detach −254 and nine negative offsets, so 2K is
  out of reach. Execution is the open question: the cone runs through the
  tile-native path with `P6_ENCODER_TILE = 8,192`, so a 4,000-row cone is a
  partial tile and the fixtures start at 16,385. Expect ~1.2–1.3× at 4K (the
  1.54× work ratio scaled by the measured time-per-work ratio), not 1.36×.
  (2) **2026-12-01, control run:** the forced 4,000-row cone is rejected (HTTP 503
  `unsupported suffix layer semantics`), but that append is **tap-observed**; the
  8,320-token bulk append (8,190 rows, tap-separated because production reserves the
  128-row tail) **executes as a cone** at **13.99 s vs 18.75 s ordinary (−25.4 %,
  1.34×)** in request wall time (2-token decode included), with identical tokens. So sub-tile cones run; the 4K block is the `Tap`
  wrapper at `internal_mtp.py:266-270`, and its fix is either suffix-math support for
  those classes or a restructured append.
  (3) **Exactness measured and failed.** The ordinary arm reproduces its fingerprint
  across two fresh processes (`1b9e4599…`, 18.750 s and 18.756 s), so the cone's
  `26dd4384…` is a real state difference: the cone is 1.34× faster with the same decoded
  tokens but does **not** reproduce the ordinary cache state. Under the project's
  "no optimization may weaken checkpoint numerics" constraint it cannot ship as is.
  (4) **Per-slot localisation done:** 21 of 283 slots differ — layers 22–39 slot 1 (the
  target attention 128-row **local KV window**, `cache[1]`, not a tap) and the three DSpark
  rings (built from hidden-state taps). Every encoder slot and all layers 20–21 are
  bit-identical. Two separate state paths differ; the measurements do not say one produced
  the other.
  (5) **Behaviour check:** with 64 greedy tokens on the same input, the two arms produce
  the **same output sequence** (16.43 s vs 21.03 s, −21.9 %) despite differing checkpoints.
  That is the only claim the data supports: it is the settled output of one prompt, not an
  acceptance history, and the target's own KV window also differs, so Target verification
  is not guaranteed to keep producing the same token. Longer generation, and a continuation
  turn restored from this checkpoint, are **unverified for both output equality and
  acceptance efficiency**.
  (6) **The Tap blocker is avoidable; the 4K gain is small and the numerics do not hold**
  ([three-condition run](performance-wp4-boundary/tail4k.json), inputs matched by token-id
  hash): reserving the 128-row tail makes the bulk tap-free, and the 3,870-row cone beats the
  *same* structure without it by **−5.38 % median**, but the reservation itself costs
  **+2.65 %**, so net versus the shipped path is **−2.87 %** — not the −25 % seen at 8,190
  rows. Output is not preserved: on one input the tail split changes positions 3–7, on the
  other the cone changes positions 3, 5, 6, 7; both diverge from the fourth token. The tile-native
  path is not admitted in this profile, so why the 8,190-row cone is fast remains a
  code-level question.
- **Affected components:** `p6_append.P6AppendPlanner`, `_segment_commands`,
  `block_runner`, the tap-tail reservation in `production_mtp`.
- **Upstream references:** DwarfStar `565db43`/`773247a`/`ae40c5c`; the
  2026-11-04 audit's item E.
- **Dependencies:** none.
- **Expected benefit:** **1.36× cold prefill at the boundary, measured** (step 0:
  17.74 → 13.01 s for one extra token, 2 repeats, `cached_tokens = 0`). The earlier
  1.5–1.7× estimate was too high because row-layer arithmetic ignores the layers the cone
  does not touch (attention, indexer, engram, tap tail). Treat 4K as ~1.3–1.4× by the same
  mechanism; do not extrapolate to 2K: the
  existing cone begins its detach at `count − 2,541`, which is negative for a
  2.3K prompt, so that length needs a different (shorter-prefix) cone designed and
  qualified separately. Not a decode change.
- **Risks:** high — the donor policy excludes DSpark and Vision, and a wrong raw
  window seed produced a real append-state error upstream. The 8,192 gate may
  exist for a correctness reason that a work-reduction change would violate.
- **Acceptance criteria:** exact 7-slot bytes per layer versus the current path
  at 2K/4K/8K/8.3K; continuation and image continuation unchanged; prefill
  tok/s follows the work profile.
- **Rollback:** planner flag; both paths stay present until acceptance.
- **Non-goals:** changing admission limits, supported context, or the MTP verify
  window.

### WP-5 — Attention glue in prefill (investigate)

Bounded study of the ~13 % of prefill spent around the native attention kernel
(packing, RoPE, quantise, index glue). No implementation until the packs are
proven byte-identical; `performance.md` already records one rejected packing
experiment for exactly this reason.

### WP-6 — Operational compile warm-up (optional, control first)

Run one small prefill + one short decode at load so the first real request does
not pay whatever first-call cost exists. **The size of that cost is unmeasured**:
the only figure is a 1.507 s first append for 66 tokens, and the 58 ms comparison
is a one-row append on a warm cache hit — different compile state *and* different
work, so the JIT share cannot be read off the difference.

- **Acceptance criteria:** with the same input and the same cache condition
  (cold, no compatible pair), first-request TTFT with warm-up versus without,
  ≥3 restarts each. Any claimed saving must come from that contrast alone.
- **Non-goals:** treating the 1.507 s as a JIT measurement, or promoting warm-up
  as a throughput change (it has no steady-state effect by construction).

### WP-7 — Context-copy incidence at the production width — **step 0, A/B and incidence done**

- **Objective:** decide how much the verbatim context-copy path is worth on the actual
  agentic workload. The path is already enabled (`context_copy.ENABLED = True`); incidence
  is now measured at 0.593 % of proposed drafts.
- **Target bottleneck:** §1.2b — pass *elimination*, the only unbounded decode lever.
- **Evidence:** the installed overlay exposes `copy_proposed/verified/accepted`; a
  verbatim re-output copies 29 of 53 tokens, a rename edit 1 of 6, new code 0. The earlier
  "0 copies in the 16 baseline requests" was a **workload artifact**, not a runtime
  property, and is withdrawn.
- **Incidence (2026-11-30 production traces):** 16 traces / 11 unique workloads (five
  cold/warm reruns), 2,778 generated tokens, 2,529 native drafts, **15 copy drafts
  proposed (0.593 %; 1.374 % of cycles), 10 accepted, on 2 of 11 workloads**
  (`performance-wp7-copy/incidence.json`). Applying the A/B's per-token saving to this
  incidence gives **<0.1 %** end-to-end.
- **Controlled effect:** the same request with copy off/on in cache-matched pairs gives
  **−8.318 % per token** with identical output, 13 cycles and mean verify width 4.0.
  Region timers: verify capture unchanged (−0.7 ms), native drafting −25.6 ms, per-token
  work outside the chain −80.2 ms. The earlier 1.25× compared different requests and the
  earlier −9.16 % used a warm-up-less first pair; both are withdrawn.
- **Width bound:** the fill is the verify width. `_context_copy_drafts` returns `[]` when
  `depth != state.depth`, `state.depth` is clamped to `[1, 8]`, the native drafter caps at
  `dspark_block_size = 5`, and production stamps 3. A 15-token fill needs upstream `#5779`'s **16-row verify cap** (installed 0.7.0 has
  no such path; the chain clamp is 8 and the block is 5), so it is an upstream port that
  changes verify geometry and rounding — gated by canonical + slot/ring identity (depth 5
  is the counterexample), not a local knob.
- **Affected components:** none for the measurement; a width change would touch
  `mlx_lm_mtp/context_copy.py` and the chain-depth selection.
- **Upstream references:** oMLX `#5779`, `#5651`.
- **Dependencies:** none.
- **Expected benefit:** −8.3 % per token on copy-bearing turns (measured); the session
  effect is **<0.1 %** at the measured 0.593 % incidence, so the copy path stays enabled
  but is not a session-level lever.
- **Acceptance criteria:** a measured copy-proposal count on representative turns with the
  prompts retained (**done**, 0.593 %); for any later width change, canonical tokens **and**
  target/ring slot state must equal the current-width result on copy-bearing turns.
- **Non-goals:** changing copy semantics or acceptance; a 15-token fill.

### 8.1 The first implementation task

§1.3 is authoritative. In short: **E11 (pipeline the decode pass)** is the first
implementation — evaluate every 8 layers so submission/encode overlaps the GPU wait; the
four-context matrix measures −5.82 / −5.17 / −5.67 / −4.98 % per token at 2K / 8K / 32K /
128K with identical canonical sequences and cycle counts (12/12 pairs) and bit-identical
slot/ring state at all four contexts (283 slots each); a two-turn live session gives −6.46 %
on the cold turn and −7.15 % on the continuation with identical canonical tokens and turn-2
slots, and a 256-token generation gives −5.09 % with identical canonical and slots; the
off/on phase split (separate processes) is consistent with the scheduling explanation (38.57 ms of added evals inside the
capture, the model's engram eval 18.83→11.86 ms, pass total 79.60→74.73 ms), and GPU overlap
is not measured because host timers cannot observe GPU execution. The live session, the
256-token generation and the production-path implementation trial (off/on/control through
the production HTTP application; 14/14 checks, 2,150 evals/0 failures, canonical/cached/
cycle state identical, warm turns −6.87 % off→on / −7.68 % on−control) are all done, and
the pipeline is enabled by default in the deployed Runtime (`0af0910`; admission PASS with
the unchanged identity, `/health` shows 315 evals / 0 failures after two real requests, and
the paired-hit content is identical). Copy is already enabled at the
production width and its fill is the verify width, so copy's incidence is now measured (0.593 % of drafts,
<0.1 % end-to-end), so copy is not a session-level lever and the 15-token version is not
justified; the upstream 16-row verify port (`#5779`) stays unplanned. Depth is
closed (G3 plus the fixed-width extremes), the cone is exactness-blocked, and WP-3 is closed
for counted-site fusion because the remaining host time is model-owned eval/encode.

WP-1 came first for a reason worth keeping: two candidate families (E1 and E2) had their
entire expected benefit resting on one unmeasured quantity each — the marginal cost of a
verification row and the removable share of the per-layer fixed cost — and a wrong answer
would have sent E2 into a 40-file refactor chasing a 3 % term. WP-1 measured both in a
diagnostic-only change and is done.

### 8.2 The next reorderable experiment

The fixed-width arm at 2K and 128K is now measured (+2.68 % / +9.50 %, output-identical), so
the depth dimension is closed. **Copy incidence is also measured** (0.593 % of proposed
drafts, 2 of 11 workloads, <0.1 % expected end-to-end), so it no longer reorders the
ranking: E11 is the only measured universal decode lever left, and its acceptance and
implementation trial are done (warm turns −6.87 % off→on / −7.68 % on−control through the
production application) and it is enabled in the deployed Runtime (`0af0910`). The cone
stays blocked on exactness and WP-3 is closed for counted-site fusion. No further
reorderable experiment is pending; the order above stands.

## 9. Acceptance strategy for subsequent work

### 9.1 Proportional gates

| Gate | When | Contents |
| --- | --- | --- |
| **G0 — diagnostic** | any WP-1 / WP-5 measurement | no production file changed; numbers recorded with identities |
| **G1 — leaf** | a kernel or a single dispatch site | byte-exact operator tests against the *current* baseline for all dtypes/strides/shapes touched; 256-code FP8 decoder test if FP8 is involved |
| **G2 — state** | any change to prefill, verify, rollback or cache | exact equality of canonical tokens, all 7 target slots per layer, all 3 DSpark rings at every settlement frontier, `prompt_replay = 0`, `full_cache_repack = 0`; partial/full rejection rollback and continuation tests |
| **G3 — serving** | any change that reaches a request | §4.1 matrix at 2K/8K/32K/128K/200K with 3 repeats, cold + warm + continuation; MTP acceptance/depth counters; peak RSS; no swap |
| **G4 — integration** | before an installed payload is promoted | one representative DeepSeek Harness agentic session (tool calls, long context, continuation) against the candidate, not just synthetic requests |

### 9.2 What every adopted optimization must demonstrate

1. A measurable improvement under its intended workload (§4.1 method), reported
   as an end-to-end measure *and* the phase share that moved.
2. Numerical correctness within a stated tolerance — preferably exactly zero:
   byte-identical logits, slots and rings at temperature 0.
3. DeepSeek official API compatibility unchanged (both protocols, streaming and
   non-streaming, tool calls, stop handling).
4. Flash-1017 thinking control unchanged (`reasoning_effort`, thinking-off
   default, effort aliasing).
5. Target/Draft consistency and rollback unchanged (G2).
6. Long-context and multimodal functionality unchanged (image continuation).
7. No regression in memory consumption or operational stability (G3 peak RSS,
   swap, no new failure modes).

### 9.3 Microbenchmark vs end-to-end

A leaf win is not an adoption argument. The 2026-11-04 audit and
`performance.md` already record several accepted *structural* changes with
+0.2–1.3 % end-to-end effect; this roadmap therefore requires a phase-share
argument before a leaf change is even attempted, and an end-to-end measurement
before it is accepted.

### 9.4 Known measurement gaps

- **No GPU trace.** Every per-region number is a synchronised wall-clock
  measurement and inflates dispatch-heavy paths; the prefill region shares are
  therefore upper bounds, and their *ordering* is more reliable than their
  magnitudes.
- **No per-token latency distribution** exists in the Runtime; only the sum.
- **The pass split is a two-point decomposition, and the remainder is not GPU
  wait.** "Inside capture" is the time in `_call_backbone_captured` *when called
  from inside `_run_verify_cycle_chain`* (it may include internal host reads —
  cache offsets are `.item()`-read in the layer stack); "outside capture" is
  `backbone_ms − inside`, which contains the acceptance/normalisation graph and
  the `host_arr.tolist()` that forces completion. Treat the ≈38/62 ratio as ±5
  points. A pure GPU-wait figure needs a timer around `tolist()` and is not in
  this evidence. The one-token initialisation forward also uses
  `_call_backbone_captured`; it is excluded, and `verify_captures == stats.cycles`
  on every measured request.
- **Statistics are mixed by column and labelled.** `decode_ms_per_token` and tok/s
  are medians over repeats; pass/submit/outside and settled tokens are means over
  repeats; the per-row figures are least-squares slopes over the fixed arms'
  means. `results.json` carries the same labels and is generated from the same
  rows as the tables.
- **The dispatch count is a whitelist, per verify cycle.** 523 calls (13.07 per
  layer) count the 13 call sites imported into
  `omlx.patches.deepseek_v41.language` plus five `glm_moe_dsa.fast` symbols,
  enabled only around `_run_verify_cycle_chain`. MLX ops inside those sites are
  not counted, so the true Python dispatch count is higher.
- **Depth 1 is not the no-MTP counterfactual.** It still verifies a draft and
  awards a bonus token; the OFF executor that would measure the real counterfactual
  is retired (§1.4).
- **The cloned-cache row-scaling probe is unusable.** A hand-built
  `lm(tokens, cache=clone)` forward measured 2.9–3.1 s for 1, 2 and 6 rows,
  ~50× the production per-cycle cost; it does not exercise the batch path the
  Runtime uses. It was withdrawn rather than reinterpreted.
- **Withdrawn derivations (corrected after review).** An earlier draft of this
  document (a) attributed the 8K throughput dip to "all 40 layers over every row
  below 16K", which was wrong on the threshold — deferring needs 24,576 remaining
  rows; (b) then reported an "8K efficiency dip" of 100 µs per row-layer, which
  was an artifact of the probe's tap-tail condition: the probe compared
  `(n − 2) − 128 >= 8192` while Production compares `prompt_capture − frontier
  >= 8192`, so for 8,308 tokens the probe measured a `FINAL_ENCODER_DECODER`
  plan (195,131 row-layers) against Production's three ordinary appends
  (332,280), i.e. 58.7 µs per row-layer and no dip; (c) treated
  `82.5 − 58 = 24.5 ms` as the marginal cost of verify rows, which compares the
  BatchGenerator verify path with the P6 append path; (d) described the
  `decode_s` residual as "host+queue", although `decode_s` excludes queueing and
  delivery by construction; (e) quoted a 6.7 ms/token rate for a 114-row
  completing segment, but the probe's 0.763 s figure is a *one-row* append and is
  wrapper-inflated against Production's 58 ms; (f) treated the proximity of the
  80 ms one-row append and the 86.2 ms verify pass as indexer evidence, which is
  cross-path and in any case compares an average over the adaptive verify depth
  with a fixed one-row pass. None of those numbers decides anything in this
  document; the probe condition and the work profile are corrected
  (`prefill-work-profile.json` v2), and the region shares are relabelled
  probe-specific until re-measured on the production plan.
- **The region shares describe a cone-mode plan.** Production runs an
  all-ordinary plan at 8,308 tokens (§5.1), so the measured shares are not
  production's 8K kernel mix; re-measuring them requires one probe run on the
  corrected condition.
- **The tool contrast is confounded.** `bench_extras.py` never transmitted its
  `tools` array, and the corrected raw-SSE contrast changes the rendered prompt
  (+268 tokens) and the output length at the same time, so no tool-overhead
  figure is claimed.
- **MTP-OFF is not obtainable** without reviving the retired OFF executor.
- **Page-cache and compile state are uncontrolled**; the 6–11 % difference
  against the 2026-11-01 reference is not attributed.
- **Region timing for the small tail segments** is distorted by the diagnostic
  synchronisation (a 1-row append measured 0.763 s wrapped versus 58 ms in
  Production), so no small-segment timing is used.

## 10. Deliverable index

| Deliverable | Where |
| --- | --- |
| A. Performance baseline | §2, §4; tracked evidence in [docs/performance-baseline-20261130](performance-baseline-20261130/README.md) |
| WP-1 decode step economics (measurement) | [docs/performance-wp1-decode-step](performance-wp1-decode-step/README.md) |
| E11 acceptance matrix, implementation trial and production deployment | [docs/performance-e11-pipeline](performance-e11-pipeline/README.md); deployment record `artifacts/production-0af0910/report.md` (retained, untracked) |
| B. Bottleneck map | §5 |
| C. Optimization candidate assessment | §6, §7 |
| D. Performance optimization roadmap | §8 |
| Executive summary | §1 |

## 11. Evidence and artefacts

**Tracked** (auditable from any checkout):
[docs/performance-wp1-decode-step](performance-wp1-decode-step/README.md) (WP-1
driver, compact results and checksums),
[docs/performance-e11-pipeline](performance-e11-pipeline/README.md) (paired
matrix, slot gate, session, 256-token and implementation-trial summaries with
their scripts and tests) and
[docs/performance-baseline-20261130](performance-baseline-20261130/README.md) —
the four drivers, `client-results.json`, `client-extras.json`,
`tool-contrast.json`, `probe-prefill-regions.json`, the planner-derived
`prefill-work-profile.json`, the server-side `request-summary.json` (every phase
timing and `mtp_stats` field this document's numbers are derived from),
`sha256sums.txt`, and a README recording method, identities and caveats.

**Untracked but retained on the measurement host**: the full raw run under
`artifacts/performance-roadmap-20261130/` (`/artifacts/` is git-ignored). Its
captured files and SHA-256 values are listed in the tracked README, so the raw
bundle can be identified even though a regenerated run will differ. Nothing in
`artifacts/` is installed, imported by the Runtime, or referenced from
`ds41f_mlx/`.

| Piece | What it is |
| --- | --- |
| `bench_runtime_server.py` | The measurement instance: serves the installed production payload through the production `create_app` on `127.0.0.1:8100`, with `enable_diagnostics` set only after admission succeeds, plus a monitor thread that mirrors settled serving traces and process samples to JSONL. The monitor diffs the bounded `session_traces` deque **by trace identity**, not by length (a length diff stops at 32 and silently drops later requests), prunes `seen` to the live history rather than clearing it, and skips the poll when a read fails so a transient error cannot re-emit traces; `test_bench_runtime_monitor.py` covers all three. Deliberately not a launcher: `ds41f_mlx.serve` binds a singleton control port (18441) that Production already owns. |
| `bench_driver.py` | Baseline driver. Reuses the unmodified oMLX 0.7.3 client (`_generate_external_prompt`, `ExternalAPIClient.stream_chat_completion`), generation length 512, cold/warm/continue per context. |
| `bench_extras.py`, `tool_contrast.py` | Concurrency and multimodal cases; a raw-SSE tools/no-tools contrast (confounded — see §4.6). |
| `probe_prefill_attribution.py` | Prefill region attribution and segment dump on the production (oMLX donor) model. Its tap-tail condition was corrected to match `production_mtp._prefill_tap_start` after review, so a fresh run describes the production plan; the stored region shares predate that fix. Carries two further lessons: wrappers must target `omlx.patches.deepseek_v41.language` rather than `ds41f_mlx.model_execution` (the retired OFF lane), and the ≤8-row Expert path must not be wrapped because the native fused epilogue consumes lazy GatherQMM nodes. |
| `prefill-work-profile.json` | The planner's own segment and row-layer arithmetic for the measured prompt lengths plus a 21-point `boundary_scan` and a `do_not_infer_bands` note; regenerable without a model. |
| `test_bench_runtime_monitor.py` | Unit test for the trace monitor (no model, no MLX). |
| `request-summary.json` | Per-request phase timings and `mtp_stats` for the 16 baseline requests, in client order. |
| `runtime-evidence/` (untracked) | Settled traces (1.67 MB), 200 ms process samples, admission identity (`1c2c5c38…`), instance log, and the Production restart log. |

Reproduction order is in the tracked README. The one operational rule: run
**one** model instance at a time (see the §4.4 note).
