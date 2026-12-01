# WP-3 step 0 — where the 30 ms host build goes

**Measured 2026-12-01, diagnostic only.** WP-1 split a verify pass into
**30.3 ms inside the capture call** (graph build) and **48.8 ms outside it** (the
acceptance graph, the synchronising host read and GPU execution). This step
times the counted call sites inside the capture to decide whether the planned
WP-3 work — fuse or remove the largest dispatch sites — can reach the +19 %
bound on the host half.

Result: **it cannot by itself.** The 13 wrapped language sites plus the 5 native
fast symbols cost **2.86 ms per verify cycle (9.4 % of the capture)**, the
largest single site is **0.74 ms (2.4 %)**, and **20.06 ms (65.9 %) of the
capture is outside the 40 layer calls** — step 1 shows that almost all of it is
the model's **engram-boundary `mx.async_eval`** (4 calls/cycle, **18.83 ms,
61.8 %**), not per-layer Python bookkeeping.

Evidence: `dispatch-time.json` (compact), raw receipt
`artifacts/wp3-dispatch/dispatch-time.json` (untracked; hash in the compact
file), driver `../performance-wp1-decode-step/wp1_depth_sweep.py --time-dispatches`.

## Method

- Production path in-process, 8,182-token prompt, 128 greedy tokens, adaptive
  cap 3 (the shipped policy), one process.
- The WP-1 driver counts and now also times each wrapped site with
  `perf_counter`. **The timer is active only while `state['counting']` is true** —
  i.e. inside `_run_verify_cycle_chain`, the same scope as the inside-capture
  denominator. The one-row initialisation and the terminal forwards traverse the
  same symbols but are excluded from both numerator and denominator.
- **Three** timed requests, each with its own label (`dispatch-count-1..3`), so
  `verify_cycle_consistency` records all three and the output-identity flags are
  computed **after** the timed passes: `canonical_tokens_identical_across_repeats
  = {adaptive: true}`, `distinct_sequences = 1`.
- 50 verify cycles per request, **150 cycles** total;
  `verify_cycles == sum(stats.cycles)` (150 = 150).
- `Block.__call__` is wrapped too; it contains the leaf sites, so Block time and
  the leaf sum must not be added.
- The inside-capture time is measured in the same run (30.46 ms/cycle), so the
  shares use the same pass the sites were timed in.

## Result

Per verify cycle, mean over 150 cycles. Shares are of the 30.46 ms inside-capture
time; calls are per cycle.

| Site | Calls/cycle | ms/cycle | Share |
| --- | ---: | ---: | ---: |
| **Block** (whole layer frame) | 40 | **10.399** | **34.1 %** |
| packed_sparse_attention | 40 | 0.743 | 2.4 % |
| quantize_swiglu_activation | 86 | 0.431 | 1.4 % |
| fused_hc_pre_norm | 80 | 0.372 | 1.2 % |
| quantize_activation | 91 | 0.340 | 1.1 % |
| pack_activation | 48 | 0.336 | 1.1 % |
| fused_hc_post | 86 | 0.273 | 0.9 % |
| packed_index_topk | 4 | 0.270 | 0.9 % |
| deepseek_v41_grouped_expert | 43 | 0.058 | 0.2 % |
| packed_index_scores | 4 | 0.034 | 0.1 % |
| project_logits | 1 | 0.006 | 0.0 % |

- **All counted leaf sites together: 2.86 ms/cycle (9.4 %).** The remaining
  **7.54 ms** of the 10.40 ms Block time is work at unwrapped calls inside the
  layer (the projection/quantised-matmul path, normalisation, Python frame
  overhead) — not in the whitelist.
- **Outside the 40 Block calls: 20.06 ms/cycle (65.9 %).** This is host time in
  the capture that happens before, between or after the layer frames (model
  preamble/epilogue, cache and rope preparation, the capture path itself). The
  measurement does not localise it further.
- The site counts reproduce WP-1's 523 calls/cycle exactly (91 + 86 + 86 + 80 +
  48 + 43 + 40 + 40 + 4 + 4 + 1 = 523), so the two passes see the same
  execution. Ten of the 18 wrapped symbols fired on this path; the other eight
  (`quantize_paired_swiglu_activation`, `fused_hc_projection`, `sinkhorn`,
  `combine_sorted_experts`, and four of the five `fast` symbols) never appear in
  the receipt, so their time is zero by absence, not by measurement.

## Step 1 — the model-forward phases

Counting is raised only around `_call_backbone_captured` calls made from
`_run_verify_cycle_chain` — **150 captures = 150 chains**, the same region as the
inside-capture denominator. `mx.async_eval` is keyed by caller line and by whether
the call runs on the chain thread. Three uniquely labelled requests, 150 cycles.

| Phase | Calls/cycle | ms/cycle | Share of capture |
| --- | ---: | ---: | ---: |
| `_call_backbone_impl` (cumulative) | 1.00 | 30.481 | 100.0 % |
| `_forward` (cumulative) | 1.00 | 30.428 | 99.8 % |
| **Block** (cumulative) | 40.00 | **10.281** | **33.7 %** |
| **`async_eval` at `_forward:989`** (before the engram call) | 2.00 | **15.833** | **51.9 %** |
| **`async_eval` at `_forward:1012`** (after an engram layer) | 2.00 | **2.995** | **9.8 %** |
| QuantizedProjection inside Block | 88.00 | 0.688 | 2.3 % |
| engram hash / Engram call | 1.0 / 2.0 | 0.390 / 0.345 | 1.3 / 1.1 % |
| cache extract | 40.00 | 0.102 | 0.3 % |
| `mx.quantized_matmul` inside Block | 144.00 | 0.080 | 0.3 % |
| `mx.mean` outside Block | 7.00 | 0.019 | 0.1 % |

- **The dominant term is the engram-boundary `mx.async_eval`**: exactly **4 calls
  per cycle**, two at each of the two engram layers (2 layers × before/after), all
  on the chain thread. The earlier measurement reported 5 calls/cycle because the
  counter spanned the whole chain and picked up a call outside the capture; that
  call is now excluded and the count matches the two Engram layers.
- **The accounting closes**: `_forward` 30.428 = Block 10.281 + async_eval 18.828
  + disjoint host phases 0.863 + **residual 0.458 ms/cycle**, and the residual is
  positive under exclusive terms. The earlier "~1.6 ms wrapper overhead" came from
  summing overlapping `__outside` phases and is withdrawn; the current residual is
  the only unattributed main-thread term.
- **Caveats.** The async_eval wall time mixes host graph encoding with any GPU
  backpressure — a host timer cannot separate them. The instrumentation adds one
  `perf_counter` pair per call, and the measured phases include that cost.

## What step 1 means for WP-3

- **The counted-site path is closed.** Its ceiling is 2.86 ms/pass; the
  dominant 18.83 ms is eval/encode at the engram boundaries, already inside the
  production path.
- **A host-submission fusion cannot reach the +19 % bound** without reducing the
  number of kernels (kernel work, outside the roadmap's non-goals) or changing the
  eval/async strategy (a runtime change, not a diagnostic).
- **The 503 is a narrower result than "async_eval cannot be changed".** Setting
  `_engram_prefetch = None` removes the P7 donor object and the request fails with
  `HTTP 503 P7 requires model-owned ... donor`; that says nothing about a
  verify-only change to how the engram async_eval is scheduled. The E11 paired
  result (−5.25 % per token at 8K, 3/3 pairs) is a separate measurement, and the
  phase split is consistent with the scheduling explanation but does not prove it.
- **Scheduling remains the open host-side lever**: the production capture already
  contains 18.83 ms of eval/encode, so changing *when* it runs moves the split
  (E11's measured wait 49→12 ms, capture 30→63 ms) rather than removing work.

## What step 1 means for WP-3

- **The counted-site path is closed.** Its ceiling is 2.86 ms/pass; the
  dominant 18.83 ms is eval/encode at the engram boundaries, which the production
  path already pays (removing the P7 donor object fails the request; a verify-only
  scheduling change was not tested).
- **A host-submission fusion cannot reach the +19 % bound** without reducing the
  number of kernels (kernel work, outside the roadmap's non-goals) or changing the
  P7/async strategy (a runtime change, not a diagnostic).
- **Scheduling is the remaining host-side lever.** Moving submission under the GPU
  wait is what the paired `async_eval` experiment measures (−5.25 % per token at
  8K, E11); the phase split explains why that works: the capture already contains
  18.8 ms of eval/encode, so changing *when* it happens shifts the split rather than
  removing work.

## What step 0 means

- **The counted-site plan is bounded at ~2.9 ms/pass.** Even if every wrapped
  site vanished, the capture would shrink from 30.5 ms to ~27.6 ms (9.4 % of the
  host half, ~3.6 % of the 79 ms pass, ~3.1 % of decode at 8K). Realistic
  fusions recover a fraction of that, so the earlier "up to +19 % if half the
  submission time is removed" cannot be reached by this route — it would need
  **15 ms** of the 30 ms, and 27.6 ms of it is outside the counted sites.
- **The host build is dominated by unattributed work**: 20.06 ms outside the
  layer calls plus 7.54 ms of unwrapped work inside them (90.6 % of the capture).
- **Step 1 attributed that 90 %:** the 20.06 ms outside the layer calls is the
  model's engram-boundary `mx.async_eval` (18.83 ms, 4 calls/cycle at two
  `_forward` sites), and the Block interior is 0.69 ms of projections plus
  Python frame overhead — see below.

## What this does not establish

- **GPU time.** These are host wall times around lazy graph-building calls; a
  call that triggers an internal synchronisation would include GPU wait, so the
  per-phase numbers are not a kernel-time decomposition. The **counted-site**
  2.86 ms is an upper bound on pure Python submission cost for those sites.
- **The async_eval split.** The 18.83 ms mixes host graph encoding with any GPU
  backpressure; a host timer cannot separate them.
- **Other prompts or policies.** One 8,182-token prompt, adaptive cap 3, 128
  tokens; site counts are prompt-dependent (expert and index routing change).
- **Absolute timing without overhead.** Each wrapped call adds one
  `perf_counter` pair (~0.1 µs); 523 calls/cycle is ~0.05 ms (0.2 % of the
  capture), inside the stated precision.

## Reproduction

```sh
cd docs/performance-wp1-decode-step
export DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
PY=/Volumes/SDXC-512/ds41f-1017/bin/python

# step 0 — per-site split (three timed requests)
$PY -I wp1_depth_sweep.py --output ../../artifacts/wp3-dispatch/dispatch-time.json \
  --target-tokens 8192 --generation 128 --repeats 0 --arms adaptive --time-dispatches

# step 1 — model-forward phase split
$PY -I wp1_depth_sweep.py --output ../../artifacts/wp3-dispatch/phase-time.json \
  --target-tokens 8192 --generation 128 --repeats 0 --arms adaptive --time-phases

# control attempt (rejected at the request boundary by the P7 donor requirement)
$PY -I wp1_depth_sweep.py --output /tmp/no-prefetch.json \
  --target-tokens 8192 --generation 128 --repeats 0 --arms adaptive \
  --time-phases --no-engram-prefetch
```

One model instance at a time. The tracked summaries are derived from the raw
receipts; `sha256` of each receipt is in the corresponding JSON.
