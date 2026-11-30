# WP-1 — Decode step economics measured

**Measured 2026-11-30, diagnostic only.** This closes the measurement work
package the [performance roadmap](../performance-optimization-roadmap.md) names
as its first task (§8 WP-1). No `ds41f_mlx/`, installed-oMLX, checkpoint,
configuration or API file was modified; the Runtime was not left running.

Evidence: `results.json` (compact, this directory), the driver
`wp1_depth_sweep.py`, and the raw per-request JSON under
`artifacts/wp1-depth-sweep/` (untracked, hashes in the table below).

## Method

- **Path**: the ordinary production app in-process — `ProductionMTPBackend`
  with `create_app(profile='mtp-serving-v1')` and a `TestClient`, exactly the
  pattern the repo's `tools/bench_public_mtp.py` uses. The decode path under
  measurement is the real `ProductionScheduler` → `OMLXMTPGenerationSession` →
  `BatchGenerator` chain cycle.
- **Arms**: fixed verify depth 1–5 plus the production adaptive policy. The
  depth is forced through the model's own `_omlx_mtp_depth` /
  `_omlx_mtp_depth_fixed` attributes — the same per-instance values upstream's
  `set_mtp_depth()` writes at load — because the session re-applies
  `configure_mtp(True, n_mtp_layers)` on **every request**
  (`mtp_lifecycle.py:447-449`), which would otherwise overwrite a per-request
  setting. The diagnostic wraps that one call so an enabled call takes the arm's
  depth; disabled calls pass through untouched.
- **Workload**: one deterministic prompt per context (8,182 and 32,877 prepared
  prompt tokens, `code` corpus), 128 greedy tokens, identical for every arm. The
  first request publishes the paired checkpoint, so every arm restores the same
  frontier and decodes the same tokens from the same state. 3 repeats at 8K, 2
  at 32K, interleaved across arms.
- **Timers**: `backbone_ms` is the Runtime's own counter for one verify pass. It
  is split by wrapping two module-level call sites with `perf_counter` only:
  `_call_backbone_captured` = **graph submission**, and the remainder
  (`backbone_ms − submit`) = **the host read that forces GPU completion**, since
  `verify_ms` is always 0 and those are the only two additions to `backbone_ms`.
  `decode_s` remains the Runtime's own per-token accumulator.

  Boundary caveat: "submission" may contain internal host reads inside the model
  (cache offsets are `.item()`-read in the layer stack), so it is an upper bound
  on pure Python submission, and "sync" is a lower bound on pure GPU wait.

## Results

Median of repeats, `decode_s / generated`:

| Arm | 8K ms/token | 8K tok/s | Rows/pass | Tokens settled/pass | Pass (ms) | Submission (ms) | Sync wait (ms) | Submission share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive (cap 3) | 35.87 | 27.88 | 3.36 | 2.560 | 79.7 | 30.9 | 48.8 | 38.8 % |
| 1 | 38.08 | 26.26 | 2.00 | 1.855 | 62.7 | 25.5 | 37.2 | 40.7 % |
| 2 | 34.62 | 28.89 | 3.00 | 2.462 | 73.9 | 28.9 | 45.1 | 39.1 % |
| 3 | 35.35 | 28.29 | 4.00 | 2.909 | 88.6 | 33.9 | 54.7 | 38.2 % |
| 4 | **33.38** | **29.96** | 5.00 | 3.459 | 98.5 | 36.8 | 61.8 | 37.3 % |
| 5 | 34.91 | 28.64 | 6.00 | 3.765 | 112.2 | 40.1 | 72.1 | 35.7 % |

| Arm | 32K ms/token | 32K tok/s | Rows/pass | Settled/pass | Pass (ms) | Submission (ms) | Sync (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive (cap 3) | 34.76 | 28.77 | 3.36 | 2.723 | 80.5 | 31.4 | 49.1 |
| 1 | 38.44 | 26.01 | 2.00 | 1.882 | 63.4 | 25.9 | 37.5 |
| 2 | 36.17 | 27.65 | 3.00 | 2.415 | 74.6 | 29.2 | 45.4 |
| 3 | 35.52 | 28.15 | 4.00 | 2.977 | 89.4 | 34.4 | 55.0 |
| 4 | **33.47** | **29.88** | 5.00 | 3.556 | 99.3 | 37.3 | 61.9 |
| 5 | 42.88 | 23.32 | 6.00 | 3.122 | 112.1 | 40.4 | 71.7 |

Both contexts agree because attention width is capped at 640 slots, so the pass
is context-independent; arm 5 at 32K lost acceptance (2.07 accepted/cycle
against 2.71 at 8K) and fell out of the pack, which is why it is not ranked.

### What the sweep establishes

1. **The verify pass splits 37–41 % graph submission and 59–63 % GPU wait**, and
   both terms are large: a pass is 26–40 ms of host work and 37–72 ms of waiting
   across arms. The pass is not dominated by one side.
2. **One extra verify row costs 12.4 ms at 8K and 12.6 ms at 32K** (sum of the
   submission and sync slopes over depths 1→5: +49.5 ms / 4 rows). It buys
   0.48 settled tokens per row at 8K and 0.31 at 32K, so an extra row costs
   26–40 ms per extra settled token against a 33–39 ms average: depths 2–4 are
   near break-even, depth 1 is clearly worse, depth 5 is acceptance-dependent.
3. **The production adaptive policy is within ~4 % of the best fixed depth** at
   both contexts (35.9 vs 33.4 ms/token at 8K; 34.8 vs 33.5 at 32K) and clearly
   better than depth 1 (+10 %). Changing the depth policy is therefore a
   few-percent lever, not the +10–25 % the roadmap hypothesised.
4. **The production depth cap is 3, not 5.** The session
   (`mtp_lifecycle.py:448`) passes `n_mtp_layers` = 3, although the drafter
   builds a 5-token block (`dspark_block_size = 5`) and upstream oMLX derives the
   ceiling from the block size (`#5527`). Depth 4 and 5 are reachable — the sweep
   ran them — so this is a policy choice, not a geometry limit.
5. **Greedy output depends on verify depth.** Every arm is byte-stable across its
   own repeats (`canonical_identical_within_arm` is true for all six) but the
   sequence differs **across** arms. This is the behaviour the pinned controller
   documents ("V4.1's quantized backbone can round differently at different row
   counts"). It makes "byte-identical output versus the current arm" an
   impossible acceptance criterion for any width change (WP-2), and it means a
   depth change is an observable behaviour change even at temperature 0.
6. **Counted dispatch sites**: about **516 production entry-point calls per
   pass, ~13 per layer**, from a whitelist of the 13 call sites imported into
   `omlx.patches.deepseek_v41.language` plus the five `glm_moe_dsa.fast` symbols
   (largest: `quantize_activation` 90/pass, `fused_hc_post` 84,
   `quantize_swiglu_activation` 84, `fused_hc_pre_norm` 80,
   `pack_activation` 47, `deepseek_v41_grouped_expert` 42,
   `packed_sparse_attention` 40). MLX-level ops inside those call sites are not
   counted, so the true Python dispatch count is higher. The counting pass
   perturbed the timed row by ~0.6 %.

## What this changes in the roadmap

| Roadmap item | Before WP-1 | After WP-1 |
| --- | --- | --- |
| §5.2 "the pass's internal split is open" | hypothesis | measured: 37–41 % submission / 59–63 % sync, both context-flat |
| §1.2 / E1 "raise tokens per pass, +10–25 %" | conditioned only on cheap rows | rows cost 12.4 ms each and buy 0.31–0.48 tokens; the whole depth-policy space spans 33.4–38.4 ms/token, so the realistic headroom is **a few percent** |
| §1.2 / E2 "reduce per-pass dispatch, up to 1.4×" | mechanism unproven | host submission is real and large (~31 ms/pass ≈ 0.77 ms/layer) but it is only ~39 % of the pass; halving it would be ≈ +20 % decode, not +40 % |
| §8 WP-2 acceptance "byte-identical canonical tokens" | required equality | **impossible**: greedy output differs across widths; must assert per-arm self-consistency and declare the width-dependent text |
| §3.3 depth cap "`dspark_block_size` = 5" | assumed 5 | the session sets 3 (`n_mtp_layers`); depth 4–5 are reachable but need an explicit override |
| MTP value | 1.6–1.9× cross-path proxy | the MTP configuration space (depths 1–5, adaptive) spans **26.0–30.0 tok/s** at both contexts; the proxy is withdrawn in favour of that measured spread |

## Not measured here

- **No-MTP** remains unobtainable (OFF executor retired). Depth 1 is the closest
  measured point and it still verifies+awards a bonus token, so it is not the
  counterfactual.
- **Where inside the pass the 31 ms of host time goes** (per-layer attribution is
  by ~13 counted sites, not a profiler) and **whether "submission" is pure host**
  (internal `.item()` reads would be counted as submission).
- **Per-token latency distribution** — the Runtime keeps only the sum.

## Reproduction

```sh
cd docs/performance-wp1-decode-step      # or artifacts/wp1-depth-sweep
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
| `wp1-8k.json` | `7e633a38af8792bea750e4551e49100d60de3b114ab2072d5b2bdea120b2a374` |
| `wp1-32k.json` | `8d432794e227e025fe06fbb825fea04690603bceef3fc1cebfcf102c20a40bae` |
| `wp1-dispatch.json` | `cac720d14304888532272d49ed8413b78c3a5e541df36e41cafb4c1da106d6b2` |
| `wp1-8k.log` | `5613ed1ced32128606faf89058230b89bf9fe9284f4323753159ada77a346426` |
| `wp1-32k.log` | `58b75de04cf440973c982b649526866bf88f648bf75ab6d09bf1caf0cfeef988` |
| `wp1-dispatch.log` | `256ef661475259c33a088bb05dd7a9dc91e2eb0f0dde4d778c4d4620ef1d237d` |
