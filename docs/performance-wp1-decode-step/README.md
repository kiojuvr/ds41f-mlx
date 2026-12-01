# WP-1 — Decode step economics measured

**Measured 2026-11-30, diagnostic only.** This closes the measurement work
package the [performance roadmap](../performance-optimization-roadmap.md) names
as its first task (§8 WP-1). No `ds41f_mlx/`, installed-oMLX, checkpoint,
configuration or API file was modified; no model process is left running.

Evidence: `results.json` (compact, this directory), the driver
`wp1_depth_sweep.py`, and the raw per-request JSON under
`artifacts/wp1-depth-sweep/` (untracked, hashes in the table below).

> **Revision note (v4).** Three corrections from review are folded in. (i) The
> greedy-determinism check compared token *ids* instead of token *sequences*;
> recomputed at sequence level, **depths 1–4 reproduce the adaptive policy's
> 128-token output exactly, and only depth 5 differs**. (ii) The "sync" timer
> included host work; it is now reported as *outside the capture call* and is not
> called GPU wait. (iii) Both the timing split and the dispatch count included
> the one-token initialisation forward; both are now scoped to
> `_run_verify_cycle_chain`, and `verify_captures == stats.cycles` on every
> measured request. A fourth point is carried explicitly in the conclusions: the
> **fixed** depth arms are not the same policy as raising the **adaptive** cap,
> so the fixed-4 result below is an upper bound for that change, not its effect.

## Method

- **Path**: the ordinary production app in-process — `ProductionMTPBackend`
  with `create_app(profile='mtp-serving-v1')` and a `TestClient`, the same
  pattern the repo's `tools/bench_public_mtp.py` uses. The measured chain is the
  real `ProductionScheduler` → `OMLXMTPGenerationSession` → `BatchGenerator`
  verify cycle.
- **Arms**: fixed verify depth 1–5 plus the production adaptive policy. Depth is
  forced through `_omlx_mtp_depth` / `_omlx_mtp_depth_fixed`; because the session
  re-applies `configure_mtp(True, n_mtp_layers)` on every request
  (`mtp_lifecycle.py:447-449`), the diagnostic wraps that one call so an enabled
  call takes the arm's depth. Fixed arms draft the same number every cycle;
  adaptive drafts `min(3, accepted + 1)`.
- **Workload**: one deterministic prompt per context (8,182 and 32,877 prepared
  prompt tokens), 128 greedy tokens, identical for every arm. The first request
  publishes the paired checkpoint, so every arm restores the same frontier and
  decodes the same tokens from the same state. 3 repeats at 8K, 2 at 32K,
  interleaved across arms.
- **Timers**: `backbone_ms` is the Runtime's own per-pass counter, split by
  wrapping `_call_backbone_captured` with `perf_counter` **only when it is called
  from inside `_run_verify_cycle_chain`**:
  **inside capture** = graph build of the 40-layer forward; **outside capture** =
  `backbone_ms − inside` = the acceptance/normalisation graph plus the
  `host_arr.tolist()` that forces completion. The latter is **not** GPU wait.
- **Statistics**: `decode_ms_per_token` and tok/s are **medians over repeats**;
  the pass/submit/outside/settled figures are **means over repeats** (a full
  table needs both); the per-row marginal is a **least-squares slope over the
  fixed-depth arms' means**. `results.json` carries the same labels.

## Results

Medians over repeats (ms/token, tok/s); passes and splits as means.

| Arm | 8K ms/token | Δ | Output = adaptive | Rows/pass | Settled/pass | Pass (ms) | Inside (ms) | Outside (ms) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| adaptive (cap 3) | 35.73 | — | — | 3.36 | 2.560 | 79.34 | 30.20 | 49.14 |
| 1 | 37.93 | +6.17 % | yes | 2.00 | 1.855 | 62.67 | 25.08 | 37.59 |
| 2 | 34.40 | −3.70 % | yes | 3.00 | 2.462 | 73.55 | 28.14 | 45.41 |
| 3 | 35.16 | −1.59 % | yes | 4.00 | 2.909 | 88.22 | 33.05 | 55.18 |
| **4 (fixed)** | **33.24** | **−6.97 %** | **yes** | 5.00 | 3.459 | 98.06 | 35.77 | 62.29 |
| 5 | 34.79 | — | **no** | 6.00 | 3.765 | 111.65 | 39.24 | 72.40 |

| Arm | 32K ms/token | Δ | Output = adaptive | Rows/pass | Settled/pass | Pass (ms) | Inside (ms) | Outside (ms) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| adaptive (cap 3) | 34.58 | — | — | 3.36 | 2.723 | 80.17 | 30.70 | 49.47 |
| 1 | 38.23 | +10.58 % | yes | 2.00 | 1.882 | 63.11 | 25.35 | 37.77 |
| 2 | 36.00 | +4.11 % | yes | 3.00 | 2.415 | 74.29 | 28.57 | 45.72 |
| 3 | 35.37 | +2.30 % | yes | 4.00 | 2.977 | 89.05 | 33.62 | 55.43 |
| **4 (fixed)** | **33.38** | **−3.48 %** | **yes** | 5.00 | 3.556 | 98.99 | 36.51 | 62.48 |
| 5 | 42.86 | — | **no** | 6.00 | 3.122 | 112.19 | 39.87 | 72.32 |

**Greedy identity** (sequence level, all 128 tokens): within every arm the
repeats are identical, and at both contexts **depths 1–4 return exactly the
adaptive policy's sequence**. Depth 5 differs (78/128 positions at 8K from token
50, 64/128 at 32K from token 62) and at 32K is also 23 % slower.

### What the sweep establishes

1. **Inside-capture is 35–40 % of the pass and outside-capture 60–65 %**, at both
   contexts. The outside half contains host acceptance work and the synchronising
   host read, so it is an upper bound on GPU wait, not a measurement of it.
2. **An extra verify row costs 12.25 ms (8K) and 12.29 ms (32K)** by least-squares
   over the fixed arms' mean pass time (inside +3.6/+3.7, outside +8.7/+8.6) and
   buys **0.482 / 0.362** settled tokens. So an extra settled token costs 25–34 ms
   against a 33–39 ms average: rows are near break-even, not free.
3. **The fixed-depth ranking is the same at both contexts**: fixed 4 fastest
   (−6.97 % / −3.48 % vs adaptive), fixed 1 slowest (+6.17 % / +10.58 %), and
   fixed 2 and 3 within ±4 %. **But this is a fixed-depth arm, not the adaptive
   cap-4 policy** the roadmap would change: adaptive at cap 4 drafts fewer rows
   after a rejection, so its rows, settled tokens and time will differ. The
   fixed-4 numbers are an **upper bound** for that policy, and measuring the
   policy itself is WP-2's first step.
4. **The output-preserving set is depths 1–4**; depth 5 both changes the text and
   is the slowest arm at 32K. Any depth change must be judged on the arms that
   preserve the sequence.
5. **The production depth cap is 3, not 5.** The session passes `n_mtp_layers` = 3
   (`mtp_lifecycle.py:448`) although the drafter builds a 5-position block
   (`dspark_block_size = 5`) and upstream oMLX derives the ceiling from the block
   size (`#5527`). Depth 4 runs, so the cap is policy, not geometry.
6. **Counted dispatch sites: 523 per verify cycle, 13.07 per layer**, counted only
   around `_run_verify_cycle_chain`; `verify_cycles` and the Runtime's own
   `stats.cycles` agree (6 = 6) on the counted request, and the initialisation
   forward is excluded. Largest sites per cycle: `quantize_activation` 91,
   `fused_hc_post` 86, `quantize_swiglu_activation` 86, `fused_hc_pre_norm` 80,
   `pack_activation` 48, `deepseek_v41_grouped_expert` 43, `block` 40,
   `packed_sparse_attention` 40, `packed_index_topk`/`scores` 4 each,
   `project_logits` 1. Whitelist: the 13 call sites imported into
   `omlx.patches.deepseek_v41.language` plus five `glm_moe_dsa.fast` symbols; MLX
   ops inside those sites are not counted. The counting pass perturbed the timed
   row by ≲1 %.

## What this changes in the roadmap

| Roadmap item | Before WP-1 | After WP-1 |
| --- | --- | --- |
| §5.2 pass split | hypothesis | measured: inside capture 35–40 %, outside 60–65 %, context-flat; outside is **not** GPU wait |
| §1.2 / E1 depth policy | "raise the ceiling, +10–25 %" | **fixed 4 is output-identical and 7.0 % / 3.5 % faster** — an upper bound; the **adaptive cap-4** policy is the actual candidate and is unmeasured |
| §8 WP-2 | decide the ceiling; self-consistency acceptance | **step 1 is adaptive(cap 3) vs adaptive(cap 4) on the same input**, then byte-identity for that policy; fixed-4 numbers are context, not evidence for the cap change |
| §1.2 / E2 host work | mechanism unproven | inside-capture is real (~31 ms/pass ≈ 0.77 ms/layer) and 35–40 % of the pass; halving it is ≈ +20 % decode |
| §3.3 depth cap | assumed 5 | the session sets 3 (`n_mtp_layers`); depth 4 is reachable and output-identical |
| MTP value | 1.6–1.9× cross-path proxy | the MTP configuration space measures 26.0–30.0 tok/s at 8K and 23.3–29.9 at 32K; the proxy is withdrawn |

## Critical-path experiments (follow-up, same day)

The question is whether anything short of *eliminating work* can compress decode
end-to-end. All variants here use prompt 8,182 and **generation 64**, and the decision
evidence is a **paired design**: off/on requests alternate inside one process, so prompt,
cache state, generation length and initialisation amortisation are identical.
`critical-path.json` carries the numbers and raw hashes.

| Variant (same conditions) | ms/token | Pass (ms) | Inside capture (ms) | Outside capture (ms) |
| --- | ---: | ---: | ---: | ---: |
| control, no intervention (3 pairs) | 36.16 | 79.4 | 30.1 | 49.2 |
| `async_eval` every 8 layers (3 pairs) | **34.26** | 74.8 | 62.7 | 12.0 |
| paired delta | **−5.25 %** | −5.8 % | +33 | −37 |
| 1 ms host work injected per layer | 63.73 | 146.1 | 95.7 | 50.5 |

Per-pair deltas were −5.09 %, −5.23 % and −5.43 %, so the effect is reproducible rather
than a one-off. Each on-arm recorded **145 `async_eval` attempts and 0 failures**, and a
pair with any failure is marked invalid and excluded from the mean rather than being
counted as a measurement (`--strict-async` re-raises instead). Off and on produced the same
canonical sequence. (An earlier version quoted −3.96 %, which compared a 64-token
intervention against a 128-token baseline; that comparison is withdrawn.)

**What is established.** Injecting host work per layer appears in wall time almost 1:1 and
leaves the outside-capture remainder unchanged, so **host build is on the critical path**.
Forcing `async_eval` moves 37 ms out of the remainder into the capture side and buys 5.2 %
per token at best — not the ~30 % a clean overlap model would predict, and not zero either.

**What is not established.** The outside-capture remainder is *not* decomposed: it contains
the acceptance/normalisation graph, the synchronising host read and GPU execution, and this
evidence does not say how much is GPU time or whether some overlap already existed before
the intervention. A large injected delay growing wall time does not prove the absence of
partial overlap. Equally, the interval reference does not prove that *no other* scheduling
could recover more: only the 8-layer interval was measured paired (−5.25 %); 1 and 16 layers
come from separate processes against the same control and give **−4.22 %** (34.63 ms) and
**−3.35 %** (34.95 ms), i.e. indicative values, not paired results.

**Consequence for prioritisation.** The measured sizes are: host build ≈30 ms/pass, the
remainder ≈49 ms/pass (composition unknown), submission scheduling recoverable ≈5 %, and
depth tuning 3.5–7 % (fixed-4 upper bound). The larger item, prefill row-layer elimination,
is an **estimate** — 41 % of the work on 4K–8.3K prompts from the planner's row-layer
arithmetic at the measured per-row-layer cost — not a before/after production measurement.
It leads the ranking because it is the largest estimate and its boundary pair is the
smallest experiment that can turn it into a measurement; pipelining stays a live,
low-priority candidate rather than a closed one.

## Not measured here

- **Adaptive cap 4.** The proposed policy change; only fixed 4 was measured.
- **Pure GPU wait.** Outside-capture mixes host acceptance work with the
  synchronising read; a `tolist()` timer is needed to separate them.
- **No-MTP.** The OFF executor is retired; depth 1 still verifies a draft.
- **Per-token latency distribution** — the Runtime keeps only the sum.
- **Universality.** Two `code`-corpus prompts (8.2K, 32.9K), 128 greedy tokens;
  the identity result is not a claim about every prompt.

## Reproduction

```sh
cd docs/performance-wp1-decode-step
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I wp1_depth_sweep.py \
  --output /tmp/wp1-8k.json --target-tokens 8192 --generation 128 \
  --repeats 3 --arms adaptive,1,2,3,4,5
```
Add `--count-dispatches` for the counting pass, `--time-dispatches` for the per-site
timing (three timed requests, same verify scope), `--time-phases` for the model-forward phase
split (WP-3 step 1), and use the paired form for an intervention comparison:

```sh
python -I wp1_depth_sweep.py --output /tmp/paired.json --target-tokens 8192 \
  --generation 64 --repeats 0 --arms adaptive --paired-async-every 3 --paired-async-k 8
```
`--paired-async-every` and `--layer-async-every` are **mutually exclusive**: the paired
mode's off side must carry no intervention, and argparse refuses the combination. One
model instance at a time; the arm override is process-local and disappears with the
diagnostic process.

## Raw evidence hashes

Untracked, in `artifacts/wp1-depth-sweep/`; full values in `results.json`.

| File | SHA-256 (first 12) |
| --- | --- |
| `wp1-8k.json`, `wp1-8k.log` | v4 re-run (scoped capture) |
| `wp1-32k.json`, `wp1-32k.log` | v4 re-run (scoped capture) |
| `wp1-dispatch.json`, `wp1-dispatch.log` | verify-cycle-scoped count |
