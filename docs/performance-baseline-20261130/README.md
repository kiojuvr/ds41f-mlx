# Performance baseline — 2026-11-30 (tracked evidence)

Auditable companion to [the performance optimization
roadmap](../performance-optimization-roadmap.md). This directory is **tracked**
so another checkout can inspect the measurements; the full raw run bundle is
regenerable and its hashes are recorded below.

## What was measured

The ordinary MTP Runtime (`mtp-serving-v1`) of the **installed Production
payload**, on the official Flash-1017 checkpoint, Mac Studio M3 Ultra / 512 GB,
macOS 26.5.2. Single active request, model already loaded, Thinking OFF
(`reasoning_effort: none`), temperature 0, 512-token generations, 16 requests:
2K / 8K / 32K / 128K / 200K context × (cold, warm repeat, one-turn continuation),
after one upstream quick warm-up.

- **Client view** — `client-results.json`, `client-extras.json`,
  `tool-contrast.json`. Produced with the unmodified upstream oMLX 0.7.3 external
  benchmark client (`jundot/omlx@17fce1d9`) for prompt construction and streamed
  timing; `tool_contrast.py` uses raw SSE so a `tools` array can be sent.
- **Runtime view** — `request-summary.json`: the audit subset of the settled
  serving traces (phase timings plus `mtp_stats` counters) for the same 16
  requests, in the same order as `client-results.json`. The instance's monitor
  diffs the bounded `session_traces` deque **by trace identity**
  (`response_id` → `scheduler_request_id` → `diagnostic_id`); an earlier version
  compared the deque length, which stops changing at 32 and silently dropped
  request 33 onward. A second failure mode is bounded memory: clearing the
  `seen` set wholesale re-emits the 32 entries the deque still holds, so a long
  run duplicates traces with no new settlement. The monitor therefore prunes
  `seen` to the ids still present in the history. A third case is a transient
  read failure: passing an empty history would prune `seen` to nothing, so the
  poll is skipped and `seen` kept when the read raises.
  `test_bench_runtime_monitor.py` asserts 40/40 through a `maxlen=32` deque, no
  re-emission after an unchanged poll, 8,193 unique ids with `seen` bounded to
  32, and no duplication when a read fails and then succeeds again.
- **Work profile** — `prefill-work-profile.json`: the P6 planner's own segment
  and row-layer arithmetic for the measured prompt lengths. No model is loaded
  to regenerate it; `probe_prefill_attribution.py` produces the same segment
  lists from a real run.

## Identities

| Item | Value |
| --- | --- |
| Runtime source | repository `dbe2c880d22e275c98b9a135e5d4631a7f845a72`, clean tree |
| Installed payload | `/Volumes/SDXC-512/ds41f-1017`, `ds41f-mlx==0.23.0`; all 115 installed `ds41f_mlx/*.py` byte-identical to HEAD |
| Dependency identity | `1c2c5c385e9a5812880a9f5007a9b704edfecc6bf77b27d7a72c68dcabde1545` |
| oMLX | 0.7.0 + the four overlays (production install only; the repository `.venv` has none of them) |
| MLX / mlx-lm | 0.32.2 / `0.31.4.dev132+g94cdcae13` |
| Checkpoint | DeepSeek-V4.1-Flash-1017, revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, 48 shards, 510,296,708,312 B |
| Numerics | `flash-1017-pre-woa-fp8-v1` |

## Reproduction

Every script takes an explicit destination; **none writes into this tracked
directory**, so a re-run cannot overwrite the baseline it is being compared
against.

1. Start `bench_runtime_server.py` with the Production interpreter
   (`/Volumes/SDXC-512/ds41f-1017/bin/python -I`). It serves the installed
   payload through the production `create_app` on `127.0.0.1:8100`; the canonical
   launcher cannot be used for a second instance because it binds the singleton
   control port 18441. **Run one model instance at a time** — see the operational
   note in the roadmap §4.4.
2. `python bench_driver.py --out-dir /tmp/rerun-1` (baseline matrix). The
   default destination is a fresh `rerun-<stamp>` directory, never this one.
3. `python bench_extras.py --base-url http://127.0.0.1:8100 --out-dir /tmp/rerun-2`.
4. `python tool_contrast.py --base-url http://127.0.0.1:8100 --out /tmp/rerun-3/tool-contrast.json`.
   It defaults to the measurement instance, **not** Production port 8000.
5. `python probe_prefill_attribution.py --output /tmp/rerun-4/probe.json --lengths 8308`
   with **no other model instance running**. `--output` is required.
6. `python test_bench_runtime_monitor.py` — no model needed; it checks that a
   run longer than the 32-entry trace history still records every settlement.

The probe's tap-tail condition matches `production_mtp._prefill_tap_start`
(`prompt_capture - frontier >= 8192`, with the 128-row capacity subtracted
afterwards). An earlier version compared `n-2-128 >= 8192`, which for ~8,200–8,320
tokens measured a `FINAL_ENCODER_DECODER` plan that Production does not use; the
condition and the derived work profile were corrected on 2026-11-30. The probe
also carries two lessons in its comments: wrappers must target
`omlx.patches.deepseek_v41.language` (not `ds41f_mlx.model_execution`, the
retired OFF lane), and the ≤8-row `Expert` path must not be wrapped because the
native fused epilogue consumes lazy GatherQMM nodes.

Because the probe's plan at 8,308 tokens genuinely differs from Production's,
the region shares in `probe-prefill-regions.json` describe a **cone-mode** plan
and are reported as probe-specific until re-measured on the production plan.

## Untracked raw bundle

`/artifacts/` is git-ignored, so the full raw run lives at
`artifacts/performance-roadmap-20261130/`. The captured bundle at the time this
document was written:

| File | SHA-256 | Bytes |
| --- | --- | ---: |
| `runtime-evidence/server-traces.jsonl` | `9285c53550866b3b1434036f1fca220b3b53446a79b3aa3c97bcebc0dc96db7b` | 1,669,047 |
| `runtime-evidence/server-samples.jsonl` | `0fdd8f382c12977167742c9e7bfd18dd733715a0e92f5843e3bede90a4fdbe27` | 363,403 |
| `runtime-evidence/identity.json` | `cb699ca6a1439707d87164f3bbcd225ae493b2ac818c9a94bd88fe1655535524` | 102,299 |
| `runtime-evidence/bench-runtime.log` | `0396073a8a3c5032253551d33d6e52622608471c39c00c76855a8b9284e7ff4d` | 3,527 |
| `runtime-evidence/ds41f-production-restore.log` | `4b04030fb5de43fff70fe7f04cb69c6c24399cd362c8281bea7352f203d7603e` | 16,253 |
| `baseline-run.log` | `a14f3fe35abb2649074c982cee7be44c43ffbad84c659ef7c1214b6332709b4c` | 3,484 |
| `extras.log` | `c8b0adad1ebff03487946cb653f54985c6546890bdaf9dc0ed96f805867c9bbe` | 1,201 |

A regenerated run will produce different files (timings, request ids); the
**stable, tracked projection** of the same evidence is `request-summary.json`,
which carries every field the roadmap's numbers are derived from. The probe
outputs `probe-prefill-8308.json` and `probe-prefill-*.log` are not needed to
audit a published figure: the segment list they produced is reproduced in
`prefill-work-profile.json`, and the region shares they produced are reproduced
in `probe-prefill-regions.json`.
