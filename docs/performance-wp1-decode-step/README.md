# WP-1 — Decode step economics measured

**Measured 2026-11-30, diagnostic only.** This closes the measurement work
package the [performance roadmap](../performance-optimization-roadmap.md) names
as its first task (§8 WP-1). No `ds41f_mlx/`, installed-oMLX, checkpoint,
configuration or API file was modified; no model process is left running.

Evidence: `results.json` (compact, this directory), the driver
`wp1_depth_sweep.py`, and the raw per-request JSON under
`artifacts/wp1-depth-sweep/` (untracked, hashes in the table below).

> **Revision note.** The first version of this report compared token *ids*
> instead of token *sequences* when checking greedy determinism, so it wrongly
> concluded that every depth changes the text; it also labelled the
> outside-capture remainder as "GPU wait" and divided a whole-request dispatch
> count by forwards. All three are corrected here from the saved requests, and
> the depth conclusion changes: **depths 1–4 reproduce the production adaptive
> output exactly at both contexts; only depth 5 differs.**

## Method

- **Path**: the ordinary production app in-process — `ProductionMTPBackend`
  with `create_app(profile='mtp-serving-v1')` and a `TestClient`, the same
  pattern the repo's `tools/bench_public_mtp.py` uses. The measured chain is the
  real `ProductionScheduler` → `OMLXMTPGenerationSession` → `BatchGenerator`
  verify cycle.
- **Arms**: fixed verify depth 1–5 plus the production adaptive policy. Depth is
  forced through the model's own `_omlx_mtp_depth` / `_omlx_mtp_depth_fixed`
  attributes — the per-instance values upstream's `set_mtp_depth()` writes at
  load — because the session re-applies `configure_mtp(True, n_mtp_layers)` on
  **every request** (`mtp_lifecycle.py:447-449`), which would otherwise overwrite
  a per-request setting. The diagnostic wraps that one call so an enabled call
  takes the arm's depth; disabled calls pass through untouched.
- **Workload**: one deterministic prompt per context (8,182 and 32,877 prepared
  prompt tokens), 128 greedy tokens, identical for every arm. The first request
  publishes the paired checkpoint, so every arm restores the same frontier and
  decodes the same tokens from the same state. 3 repeats at 8K, 2 at 32K,
  interleaved across arms.
- **Timers**: `backbone_ms` is the Runtime's own counter for one verify pass,
  split by wrapping `_call_backbone_captured` with `perf_counter`:
  **inside-capture** = graph build of the 40-layer forward; **outside-capture** =
  `backbone_ms − inside` = the acceptance/normalisation graph plus the
  `host_arr.tolist()` that forces completion. Since `verify_ms` is always 0, those
  are the only two additions to `backbone_ms`.

  **Boundary**: "outside-capture" is **not** pure GPU wait — it contains host-side
  graph construction and the host read. A pure wait figure needs a timer around
  `host_arr.tolist()`; that is not in this evidence.

## Results

Medians over repeats; `decode_s / generated`.

| Arm | 8K ms/token | Δ vs adaptive | Output = adaptive | Rows/pass | Settled/pass | Pass (ms) | Inside capture (ms) | Outside capture (ms) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| adaptive (cap 3) | 35.87 | — | — | 3.36 | 2.560 | 79.7 | 30.9 | 48.8 |
| 1 | 38.08 | +6.14 % | yes | 2.00 | 1.855 | 62.7 | 25.5 | 37.2 |
| 2 | 34.62 | −3.51 % | yes | 3.00 | 2.462 | 73.9 | 28.9 | 45.1 |
| 3 | 35.35 | −1.47 % | yes | 4.00 | 2.909 | 88.6 | 33.9 | 54.7 |
| **4** | **33.38** | **−6.95 %** | **yes** | 5.00 | 3.459 | 98.5 | 36.8 | 61.8 |
| 5 | 34.91 | — | **no** | 6.00 | 3.765 | 112.2 | 40.1 | 72.1 |

| Arm | 32K ms/token | Δ vs adaptive | Output = adaptive | Rows/pass | Settled/pass | Pass (ms) | Inside (ms) | Outside (ms) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| adaptive (cap 3) | 34.76 | — | — | 3.36 | 2.723 | 80.5 | 31.4 | 49.1 |
| 1 | 38.44 | +10.59 % | yes | 2.00 | 1.882 | 63.4 | 25.9 | 37.5 |
| 2 | 36.17 | +4.06 % | yes | 3.00 | 2.415 | 74.6 | 29.2 | 45.4 |
| 3 | 35.52 | +2.20 % | yes | 4.00 | 2.977 | 89.4 | 34.4 | 55.0 |
| **4** | **33.47** | **−3.73 %** | **yes** | 5.00 | 3.556 | 99.3 | 37.3 | 61.9 |
| 5 | 42.88 | — | **no** | 6.00 | 3.122 | 112.1 | 40.4 | 71.7 |

**Greedy identity** (sequence level, all 128 tokens): within every arm the
repeats are identical, and at both contexts **depths 1, 2, 3 and 4 return exactly
the same sequence as the adaptive policy**. Depth 5 differs (78/128 positions at
8K from token 50, 64/128 at 32K from token 62) and at 32K is also 23 % slower, so
it is outside the output-preserving candidate set.

### What the sweep establishes

1. **The pass splits into inside-capture and outside-capture halves** of roughly
   39 / 61 % (`submit_share_of_pass` 35.7–40.8 % across arms and contexts). Both
   halves are large and both are context-flat. The outside half is *not* pure GPU
   wait: it contains host work plus the synchronising `tolist()`.
2. **One extra verify row costs 12.4 ms at 8K and 12.6 ms at 32K** (inside +3.6,
   outside +8.7 per row) and buys 0.48 / 0.31 settled tokens. An extra row costs
   26–40 ms per extra settled token against a 33–39 ms average, so rows are
   neither free nor prohibitive.
3. **Among output-preserving arms, depth 4 is the fastest at both contexts**:
   −6.95 % time per token at 8K and −3.73 % at 32K against the adaptive policy,
   with the identical 128-token output. Depths 2 and 3 are within ±4 % of
   adaptive; depth 1 is 6–11 % slower.
4. **The full observed depth space is 33.4–42.9 ms/token**, but the top end is
   depth 5 at 32K, which also changes the output. The output-preserving
   sub-space is 33.4–38.4 ms/token.
5. **The production depth ceiling is 3, not 5.** The session
   (`mtp_lifecycle.py:448`) passes `n_mtp_layers` = 3 although the drafter builds
   a 5-position block (`dspark_block_size = 5`) and upstream oMLX derives the
   ceiling from the block size (`#5527`). Depth 4 runs and is output-identical,
   so the ceiling is a policy choice, not a geometry limit.
6. **Counted dispatch sites: 504 per verify forward, 12.6 per layer**, counted
   only inside `_call_backbone_captured` (graph build of one pass) over 7 verify
   forwards. Largest sites per forward: `quantize_activation` 88,
   `fused_hc_pre_norm` 80, `fused_hc_post` 80, `quantize_swiglu_activation` 80,
   `pack_activation` 47, `block` 40, `packed_sparse_attention` 40,
   `deepseek_v41_grouped_expert` 40, `packed_index_topk`/`scores` 4 each,
   `project_logits` 1. This is a whitelist of the 13 call sites imported into
   `omlx.patches.deepseek_v41.language` plus five `glm_moe_dsa.fast` symbols; MLX
   ops inside those sites are not counted, so the true Python dispatch count is
   higher. The counting pass perturbed the timed row by ≲1 %.

## What this changes in the roadmap

| Roadmap item | Before WP-1 | After WP-1 |
| --- | --- | --- |
| §5.2 "the pass's internal split is open" | hypothesis | measured: inside-capture 36–41 % / outside-capture 59–64 %, context-flat |
| §1.2 / E1 depth policy | "raise tokens per pass, +10–25 %, output may change" | **depth 4 is output-identical and −7.0 % / −3.7 % time per token** at 8K / 32K; the output-preserving space is 33.4–38.4 ms/token |
| §8 WP-2 acceptance | "byte-identical is impossible; accept self-consistency" | **wrong** — it was a token-id-vs-sequence bug. Byte-identity holds for depth ≤ 4 on both measured prompts, so WP-2 keeps it for those candidates and excludes depth 5 |
| §1.2 / E2 "reduce per-pass dispatch" | mechanism unproven | inside-capture is real and large (~31 ms/pass ≈ 0.77 ms/layer) but only ~39 % of the pass; halving it is ≈ +20 % decode, not +40 % |
| §3.3 depth cap "`dspark_block_size` = 5" | assumed 5 | the session sets 3 (`n_mtp_layers`); depth 4 is reachable and output-identical |
| MTP value | 1.6–1.9× cross-path proxy | the MTP configuration space spans 26.0–30.0 tok/s at both contexts (33.4–42.9 ms/token); the proxy is withdrawn |

## Not measured here

- **Pure GPU wait.** "Outside-capture" mixes host acceptance work with the
  synchronising host read; a `tolist()` timer is needed to separate them, and
  that matters if WP-3 targets the wait rather than the build.
- **No-MTP** remains unobtainable (OFF executor retired). Depth 1 still verifies
  a draft, so it is not the counterfactual.
- **Per-token latency distribution** — the Runtime keeps only the sum.
- **Only two prompt families.** The identity result covers a `code` corpus at
  8.2K and 32.9K with 128 greedy tokens; it is not a universal claim that depth 4
  reproduces every prompt.

## Reproduction

```sh
cd docs/performance-wp1-decode-step
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I wp1_depth_sweep.py \
  --output /tmp/wp1-8k.json --target-tokens 8192 --generation 128 \
  --repeats 3 --arms adaptive,1,2,3,4,5
```
Add `--count-dispatches` for the counting pass. One model instance at a time; the
arm override is process-local and disappears with the diagnostic process.

## Raw evidence hashes

Untracked, in `artifacts/wp1-depth-sweep/`; also embedded in `results.json`.

| File | SHA-256 |
| --- | --- |
| `wp1-8k.json` | `7e633a38af87…` (full value in `results.json`) |
| `wp1-32k.json` | `8d432794e227…` |
| `wp1-dispatch.json` | scoped re-run; full value in `results.json` |
| `wp1-8k.log`, `wp1-32k.log`, `wp1-dispatch.log` | idem |
