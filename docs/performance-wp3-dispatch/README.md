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
capture is outside the 40 layer calls altogether** and is not attributed.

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

## What it means for WP-3

- **The counted-site plan is bounded at ~2.9 ms/pass.** Even if every wrapped
  site vanished, the capture would shrink from 30.5 ms to ~27.6 ms (9.4 % of the
  host half, ~3.6 % of the 79 ms pass, ~3.1 % of decode at 8K). Realistic
  fusions recover a fraction of that, so the earlier "up to +19 % if half the
  submission time is removed" cannot be reached by this route — it would need
  **15 ms** of the 30 ms, and 27.6 ms of it is outside the counted sites.
- **The host build is dominated by unattributed work**: 20.06 ms outside the
  layer calls plus 7.54 ms of unwrapped work inside them (90.6 % of the capture).
- **Revised step 1:** attribute that 90 % before choosing a mechanism — wrap the
  model-forward boundary and the capture entry to split the 20.06 ms, and time
  the unwrapped per-layer calls (the quantised matmul/attention prep) for the
  7.54 ms. A candidate that only touches the counted sites is not worth
  prototyping yet.

## What this does not establish

- **GPU time.** These are host wall times around lazy graph-building calls; a
  call that triggers an internal synchronisation would include GPU wait, so the
  2.86 ms is an upper bound on pure Python submission cost, not a kernel-time
  decomposition.
- **The 20.06 ms decomposition.** The report names its location, not its cause.
- **Other prompts or policies.** One 8,182-token prompt, adaptive cap 3, 128
  tokens; site counts are prompt-dependent (expert and index routing change).
- **Absolute timing without overhead.** Each wrapped call adds one
  `perf_counter` pair (~0.1 µs); 523 calls/cycle is ~0.05 ms (0.2 % of the
  capture), inside the stated precision.

## Reproduction

```sh
cd docs/performance-wp1-decode-step
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I wp1_depth_sweep.py \
  --output ../../artifacts/wp3-dispatch/dispatch-time.json \
  --target-tokens 8192 --generation 128 --repeats 0 --arms adaptive --time-dispatches
```

One model instance at a time. The tracked summary is derived from the raw
receipt; `sha256` of the receipt is in `dispatch-time.json`.
