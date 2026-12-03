# oMLX External Benchmark — 2026-12-03

**PASS.** Official external warmup and all eight single-request trials completed
against the current Flash-1017 Production. No test size was omitted or retried.

This run replaces the [2026-11-01 campaign](../omlx-external-benchmark/report.md)
as the README's published benchmark source. It keeps the same upstream client and
request settings; the measured Runtime is the 2026-12-03 Production payload with
the E11 decode pipeline and WP-V1 BF16 head overlay installed.

## Standard and identities

- Upstream: <https://github.com/jundot/omlx>, exact revision
  **`17fce1d939f65a3cb92616862710c3007ea32b95`** (0.7.3 HEAD at acquisition).
  Measurements use its **unmodified** `omlx/admin/benchmark.py`,
  `omlx/admin/external_api.py` and `bench_corpora/code_python.txt`.
  [Revision](upstream-revision.txt), [source/corpus SHA-256](upstream-sha256.txt),
  [clean-tree check](upstream-status.txt). The three source hashes are identical
  to the 2026-11-01 campaign.
- Host: **Mac Studio / Apple M3 Ultra / 512 GB** (549,755,813,888 bytes), 32 CPU
  cores, macOS **26.5.2 / 25F84**. Client and server are on the same host, over
  loopback HTTP at `http://127.0.0.1:8000/v1`, model ID `deepseek-v4.1-flash`.
- Production: `/Volumes/SDXC-512/ds41f-1017`, `ds41f-mlx==0.23.0`, installed
  wheel `bfe2769e…`, source **`c035f5534bc2b11dadbdf3129bb0872615353962`**, oMLX
  **0.7.0** wheel `935d8cec…` with the five ordered overlays
  (`compressed-growth`, `bit-exact-kernels`, `template-reuse`, `context-copy`,
  `head-weight-once`). **`mtp-serving-v1`**, **native GLM**, paired MTP,
  `DecodePipeline(8)` enabled, numerical profile `flash-1017-pre-woa-fp8-v1`,
  dependency identity `1c2c5c385e9a5812880a9f5007a9b704edfecc6bf77b27d7a72c68dcabde1545`.
  Execution-manifest SHA-256 `25a9dab6995e80d8965a283d4f0781a68372c3461abf930be5e944e72c02fcc0`.
  [Full identity receipt](identity.json.gz).
- Actual checkpoint: **DeepSeek-V4.1-Flash-1017** at
  `/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision
  `1bae0e1088993b9b82de08f59de5be5a34e42170`, 48 shards. Metadata SHA-256:
  `config.json` `8be45ce0…`, `model.safetensors.index.json` `74b0686a…`,
  `tokenizer.json` `c90dfa01…`.
- **Corrected Recipe 0.2.0**, source `93b0fd229cc9ffa6b1a8c63d42b0bf741bbec170`
  plus the installed native-semantic-boundary patch; admitted native Recipe wheel
  SHA-256 `be5299f4649675ce2e6159a87bcc4a89c05bf24aa3b0bc7ba3f58d5124df38bb`.
  Production Python 3.13.15, MLX **0.32.2**, MLX-LM
  **0.31.4.dev132+g94cdcae13**, Transformers 5.17.0, tokenizers 0.23.2,
  FastAPI 0.142.2, Starlette 1.7.0.
- Process: PID **38362**, started **2026-12-03 08:44:35 JST**, parent launchd,
  command `…/python -I -m ds41f_mlx.serve --profile mtp-serving-v1 --host
  127.0.0.1 --port 8000`; environment `DS41F_CHECKPOINT` and `DS41F_KV_ROOT` as
  recorded in [server-process.txt](server-process.txt) and
  [server-env.txt](server-env.txt). Model-ready after **133 s**. One model
  instance; no other load.

**Process state.** The previous Production process (PID 25011, started
2026-12-03 00:43) remained model-ready but could no longer open the checkpoint's
`config.json`: macOS System Policy attributed its file access to the DSH app,
which had lost removable-volume access. `/health` and all new requests returned
500 by 08:38. The Runtime was restarted at 08:44 from Terminal.app (which has
Full Disk Access) with the **same installed payload, environment and command**;
no rebuild, re-admission, configuration or checkpoint change. The benchmark ran
against that restarted process, 27 s after model-ready. The TTFT
comparison below therefore mixes a fresh process with the deployed runtime
change and is **not** a controlled prefill A/B.

## Methodology and request settings

The bounded [invocation script](run.py) calls the upstream prompt builder,
external streamed client and single-test measurement function, without copying or
changing any measurement algorithm. It follows upstream external orchestration:

1. Official **quick warmup**: approximate prompt target 32, generation cap 8,
   temperature 0. Actual usage: **65 prompt / 8 completion / 0 cached tokens**;
   content observed, `[DONE]`. This also verifies
   `stream_options.include_usage` support before long requests.
2. One sequential single-request trial per standard target:
   **1,024; 4,096; 8,192; 16,384; 32,768; 65,536; 131,072; 200,000**.
   Context profile **`code_python`**, requested generation **128**, temperature
   **0**, no ANE alignment, no batching, no retries or repeated trials.
3. Each prompt uses upstream's fresh `BENCH-<UUID>` prefix and bundled corpus,
   estimated at four characters per token. These are **approximate target
   lengths**, not exact tokenizer lengths. Actual counts come exclusively from
   streamed endpoint usage, not SSE event counts.
4. Official `extra_body={"reasoning_effort":"none"}` keeps benchmark requests
   non-thinking. Runtime's headless default is `none` and is not changed. The
   installed Recipe converter confirms effective **temperature 0, top-p 1.0,
   thinking false**, top-k/min-p 0, repetition penalty 1, presence/frequency
   penalties 0, seed unset. See [effective settings](effective-settings.json)
   and the read-only [conversion probe](settings.py).

Production was model-ready and idle before the warmup. There is no cold
model-load phase, cache flush, session reuse request, native diagnostic pass or
optimization. Read-only health checks between trials require no active/queued
requests before sending the next trial. HTTP transport capture buffers bytes in
memory and writes raw files between timed trials. The benchmark window was
**08:47:15–08:57:26 JST**; each trial's request/stream is retained.

## Results

| Target prompt | Actual prompt / completion tokens | TTFT (s) | Processing estimate (tok/s) | Generation (tok/s) | End-to-end (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 1,158 / 128 | 3.093 | 374.4 | 35.6 | 6.687 |
| 4K | 4,513 / 128 | 10.787 | 418.4 | 34.5 | 14.500 |
| 8K | 8,308 / 128 | 18.911 | 439.3 | 39.1 | 22.187 |
| 16K | 15,914 / 128 | 24.148 | 659.0 | 30.5 | 28.350 |
| 32K | 31,029 / 128 | 39.769 | 780.2 | 34.0 | 43.537 |
| 64K | 61,938 / 128 | 77.557 | 798.6 | 31.2 | 81.654 |
| 128K | 121,761 / 128 | 160.354 | 759.3 | 29.3 | 164.727 |
| 200K | 184,987 / 128 | 242.543 | 762.7 | 29.1 | 246.940 |

All eight streams returned HTTP 200, usage matching these actual counts,
`finish_reason=length`, and `[DONE]`. All reported **0 cached tokens**, 128
nonempty content deltas and no reasoning deltas. Content-delta counts are a wire
sanity check, **not the source of token counts**. Heartbeat comment lines were
ignored by the upstream client. All TTFT, processing and generation metrics
passed upstream's observed-timing validity conditions. [Wire validation](validation.json),
[published table](published-table.md), [raw results](results.json). Each
`pp<target>.request.json`, `.sse` and `.http.json` retains the exact request,
original response bytes and HTTP status; `warmup.*` retains the same for warmup.
No measurement failed or was omitted.

## Runtime-side context

The Runtime's own `mtp_stats` for the same eight requests is retained in
[mtp-runtime-stats.json](mtp-runtime-stats.json). Acceptance is workload-dependent
in this single observation:

| Target | Cycles | Settled tokens / cycle | Accepted / considered | Acceptance | `backbone_ms` | `mtp_head_ms` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 44 | 2.91 | 82 / 98 | 83.7 % | 3,171.7 | 120.1 |
| 4K | 46 | 2.78 | 80 / 95 | 84.2 % | 3,259.2 | 124.3 |
| 8K | 38 | 3.37 | 88 / 96 | 91.7 % | 2,832.6 | 108.6 |
| 16K | 51 | 2.51 | 75 / 98 | 76.5 % | 3,558.3 | 138.2 |
| 32K | 42 | 3.05 | 84 / 100 | 84.0 % | 3,149.0 | 117.8 |
| 64K | 45 | 2.84 | 81 / 102 | 79.4 % | 3,314.1 | 129.3 |
| 128K | 47 | 2.72 | 79 / 100 | 79.0 % | 3,401.2 | 139.6 |
| 200K | 45 | 2.84 | 81 / 101 | 80.2 % | 3,344.9 | 129.1 |

`backbone_ms` is the whole 128-token request's accumulated verify-pass time, not
a per-pass or per-token figure; it is not the TTFT. The deployed
`DecodePipeline(8)` reported **17,720 Block calls, 2,215 `async_eval` attempts
and 0 failures** on one inference thread over the full matrix
([final health](final.health.json)). The hook counts prefill Block calls as well
as decode passes, so these counters are not a decode-only total. Initial health
already had 200 blocks / 25 attempts from setup requests.

## Comparison with the 2026-11-01 campaign

Same upstream client, prompt construction, 128-token generation, temperature 0,
reasoning none, fresh UUID prefixes, and loopback conditions. The current
installation includes the E11 decode pipeline (deployed 2026-12-02) and the WP-V1
head overlay (deployed 2026-12-03); the 2026-11-01 process had neither.

| Target | TTFT old → new | Generation old → new | End-to-end old → new |
| ---: | ---: | ---: | ---: |
| 1K | 2.901 → 3.093 s (**+6.6 %**) | 29.5 → 35.6 tok/s (**+20.7 %**) | 7.247 → 6.687 s (**−7.7 %**) |
| 4K | 9.925 → 10.787 s (**+8.7 %**) | 28.9 → 34.5 tok/s (**+19.4 %**) | 14.362 → 14.500 s (**+1.0 %**) |
| 8K | 17.625 → 18.911 s (**+7.3 %**) | 28.6 → 39.1 tok/s (**+36.7 %**) | 22.103 → 22.187 s (**+0.4 %**) |
| 16K | 23.059 → 24.148 s (**+4.7 %**) | 29.0 → 30.5 tok/s (**+5.2 %**) | 27.469 → 28.350 s (**+3.2 %**) |
| 32K | 38.497 → 39.769 s (**+3.3 %**) | 29.7 → 34.0 tok/s (**+14.5 %**) | 42.801 → 43.537 s (**+1.7 %**) |
| 64K | 74.786 → 77.557 s (**+3.7 %**) | 28.2 → 31.2 tok/s (**+10.6 %**) | 79.330 → 81.654 s (**+2.9 %**) |
| 128K | 155.107 → 160.354 s (**+3.4 %**) | 24.7 → 29.3 tok/s (**+18.6 %**) | 160.284 → 164.727 s (**+2.8 %**) |
| 200K | 245.073 → 242.543 s (**−1.0 %**) | 24.1 → 29.1 tok/s (**+20.7 %**) | 250.387 → 246.940 s (**−1.4 %**) |

- **Generation is 5.2–36.7 % higher (median +19.0 %).** This is the expected
  direction from the deployed decode changes: E11 measured −5.0 to −5.8 % per
  token at 2K–128K in paired production-path tests, and WP-V1 measured −6.8 to
  −8.3 % per token with E11 on. This benchmark is **not** a paired A/B; it is a
  single observation and the acceptance range above (76.5–91.7 %) also moves the
  delivered rate, so the two effects are not separated here.
- **Cold TTFT is 3.3–8.7 % higher on 1K–128K and 1.0 % lower at 200K.** The
  prefill path was not changed by E11 (Block scheduling) or WP-V1 (vocabulary
  head), but the new process was freshly loaded, and the E11 hook does fire
  during prefill Block calls. The difference is **recorded, not attributed** to a
  prefill regression; the 2026-11-30 baseline also measured 6–11 % below the
  2026-11-01 campaign, a difference recorded rather than attributed.
- **End-to-end is −7.7 % at 1K and −1.4 % at 200K, and +0.4 to +3.2 % at
  4K–128K.** For a single cold request, prefill is 98–99 % of TTFT at longer
  contexts, so a decode gain cannot move that wait much; it matters on warm
  pairs, continuations and long generations, which this campaign does not
  measure. That is the end-to-end limit of a decode-only change under this
  workload, not a claim that the deployed changes are neutral in agent traffic.

## Post-matrix state check (not used for the table)

After the matrix and final health, the same upstream single-test function was run
once at 1K/4K/8K with fresh UUID prefixes on the now-warm process
([warm-recheck.json](warm-recheck.json), [script](warm_recheck.py)). TTFT was
**5.097 / 9.963 / 18.010 s** and generation **32.7 / 32.4 / 32.1 tok/s**. The 1K
TTFT is an outlier relative to both the table and the earlier campaign; 4K/8K
land between this run and 2026-11-01. This is retained as a single-observation
state check, not a correction, and no fresh-process or thermal attribution is
made from it.

## Metric definitions and limitations

- **TTFT:** upstream `first_content_time - start_time`, where start precedes the
  HTTP request and first content is the first nonempty content/reasoning delta.
  It includes HTTP, server preparation, scheduling and delivery overhead. SSE
  comment heartbeats and role/empty deltas do **not** establish first content.
- **External processing estimate:** actual `prompt_tokens / TTFT_seconds`,
  rounded by upstream to 0.1 tok/s. This is **not** direct native prefill/P6
  throughput. Zero reported cached tokens does not make it a synchronized native
  prefill timer.
- **Generation throughput:** upstream `completion_tokens / (last_content_time -
  first_content_time)`, rounded to 0.1 tok/s; the numerator includes the first
  completion token. It is valid only for at least 16 completion tokens and a
  positive observed content span. It measures delivered generation, not
  accumulated native decode-call time.
- **End-to-end:** upstream `end_time - start_time`, including stream consumption
  through `[DONE]`, rounded to 0.001 seconds. README TTFT seconds are the
  official `ttft_ms / 1000`, formatted to three decimals; other published values
  are copied unchanged from upstream result dictionaries.
- These are **single observations**, not confidence intervals, universal
  throughput guarantees or an SLA. No thermal state, compile-cache state or
  repeat campaign is controlled. External Benchmark does **not directly measure
  MTP acceptance**, device peak memory or native execution phases; the table
  above is Runtime-side context, not an acceptance SLA. No 1M request, endurance
  run, tools, images or concurrent load was measured. Production was not
  restarted or reconfigured during the timed matrix except as described under
  "Process state" before it.
- The earlier 2026-11-01 table remains the historical campaign record; it is not
  rewritten.

## Files

| File | Contents |
| --- | --- |
| `run.py` | Bounded invocation of the unmodified upstream benchmark functions; writes the raw request/SSE/http receipts and `results.json`. |
| `settings.py` | Read-only installed-Recipe conversion probe for the effective request settings. |
| `snapshot.py` | Read-only identity/state receipt (process, installed inventory, checkpoint metadata, operator settings). |
| `warm_recheck.py` | Post-matrix 1K/4K/8K state check; not part of the published table. |
| `verify.py` | Wire/usage/README-table verification; run after the README update. |
| `results.json` | Official upstream single-test result dictionaries. |
| `published-table.md` | Table rendered from `results.json`. |
| `validation.json` | Per-trial wire checks (usage, finish, deltas, heartbeats). |
| `mtp-runtime-stats.json` | Runtime `mtp_stats` parsed from the serving log for the eight requests, plus the recheck rows. |
| `identity.json.gz` | Process/installation/checkpoint identity receipt (gzip; decompress for the exact JSON). |
| `initial.health.json`, `final.health.json`, `final-state.json` | Idle/ready and policy/identity checks around the matrix. |
| `warmup.*`, `pp*/` | Exact warmup and per-trial request, SSE and HTTP receipts. |
| `execution.log` | Client log for the run. |
| `runtime-benchmark.log` | Serving log slice for the timed matrix (health, per-request MTP stats, E11 counters). |
| `restart-production.log`, `snapshot.log` | Pre-run TCC repair restart and identity-snapshot logs. |
| `upstream-revision.txt`, `upstream-sha256.txt`, `upstream-status.txt` | Upstream revision, source/corpus hashes and clean-tree check. |
| `server-process.txt`, `server-env.txt` | Serving process command and DS41F environment. |
