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
the model's **engram-boundary `mx.async_eval`** (5 calls/cycle, **20.87 ms,
68.7 %**), not per-layer Python bookkeeping.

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

Same scope rule (timed only inside the verify capture), three uniquely labelled
requests, 150 cycles. Cumulative phases (`backbone_impl`, `forward`, `Block`)
contain the smaller ones, so they are not summed.

| Phase | Calls/cycle | ms/cycle | Share of capture |
| --- | ---: | ---: | ---: |
| `_call_backbone_impl` (cumulative) | 1.00 | 30.398 | 100.0 % |
| `_forward` (cumulative) | 1.00 | 30.345 | 99.8 % |
| **Block** (cumulative) | 40.00 | **10.282** | **33.8 %** |
| **`mx.async_eval` (outside Block)** | 5.00 | **20.870** | **68.7 %** |
| QuantizedProjection inside Block | 88.00 | 0.692 | 2.3 % |
| engram hash | 1.48 | 0.466 | 1.5 % |
| Engram call | 2.00 | 0.329 | 1.1 % |
| QuantizedProjection outside Block | 18.00 | 0.182 | 0.6 % |
| cache extract | 40.00 | 0.100 | 0.3 % |
| `mx.quantized_matmul` inside Block | 144.00 | 0.078 | 0.3 % |
| `mx.mean` outside Block | 7.00 | 0.019 | 0.1 % |
| `make_mask`, `mx.repeat`, `mx.broadcast_to` | ≤2 each | 0.010 | 0.0 % |

- **The dominant term is `mx.async_eval` at the engram-layer boundaries** (5 calls
  per cycle, 4.2 ms each). In the decode loop the model calls it before and after
  each engram layer, which encodes/launches the lazy graph accumulated up to that
  point. The 40 `Block` frames are 10.3 ms; the counted sites are 2.86 ms.
- **Caveats.** The phase sum (Block + async_eval + the small phases) is ~31.9 ms
  against a 30.3 ms `_forward`, i.e. **~1.6 ms of wrapper overhead over ~600
  wrapped calls per cycle** — the shares are coarse to that order. And the
  async_eval wall time mixes host graph encoding with any GPU backpressure; a
  host timer cannot separate them.
- **Control failed by design.** Setting `language_model._engram_prefetch = None`
  (the switch that also disables the engram `async_eval` calls) is rejected at the
  request boundary with `HTTP 503 P7 requires model-owned
  language_model._engram_prefetch donor`. The async_eval cannot be removed by a
  local diagnostic setting.

## What step 1 means for WP-3

- **The counted-site path is closed.** Its ceiling is 2.86 ms/pass; the
  dominant 20.87 ms is eval/encode at engram boundaries, which is model-owned and
  guarded by P7.
- **A host-submission fusion cannot reach the +19 % bound** without reducing the
  number of kernels (kernel work, outside the roadmap's non-goals) or changing the
  P7/async strategy (a runtime change, not a diagnostic).
- **Scheduling is the remaining host-side lever.** Moving submission under the GPU
  wait is what the paired `async_eval` experiment measures (−5.25 % per token at
  8K, E11); the phase split explains why that works: the capture already contains
  21 ms of eval/encode, so changing *when* it happens shifts the split rather than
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
  model's engram-boundary `mx.async_eval` (20.87 ms, 5 calls/cycle), and the
  Block interior is 0.69 ms of projections plus Python frame overhead — see
  below.

## What this does not establish

- **GPU time.** These are host wall times around lazy graph-building calls; a
  call that triggers an internal synchronisation would include GPU wait, so the
  2.86 ms is an upper bound on pure Python submission cost, not a kernel-time
  decomposition.
- **The async_eval split.** The 20.87 ms mixes host graph encoding with any GPU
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
