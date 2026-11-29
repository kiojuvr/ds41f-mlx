# dsh-ds41f-mlx

A DeepSeek Harness bundle that adds a dedicated **`ds41f-mlx`** provider route
for a ds41f-mlx Runtime, plus a capability/readiness probe and a bounded,
content-free attempt log.

The Runtime owns the machine it runs on, so the Harness driving it is normally a
different host: the endpoint defaults to the `baseURL` of the official DeepSeek
connection (`llm-deepseek`) and can be overridden per row. An inherited endpoint
must answer as a ds41f-mlx Runtime before the route mounts.

**Phase: P5 R1 implemented.** This build implements the provider route, the probe,
the content-free log, the **record-only vision estimator** (`vision.mode:
record`), localized Plugin Manager metadata, a detail page/icon, and the
`/ds41f-mlx` status command. A1 planner parity, A4 inertness and real-Runtime
A5(a-d) are verified; P4's installed command/resources pass 19 isolated checks,
while browser-rendered Plugin Manager display is unverified. P5 adds Runtime
`X-Request-ID` on non-2xx responses; a real image preparation 400 matched the
plugin-log requestId to the Runtime failure record. Streaming SSE refusals remain
outside R1. A5(e) mid-session tool addition and a mid-history system update pass;
R3 is deferred. The estimator never
requests offload and never blocks. The shipped DeepSeek adapter keeps its own
IMAGE_OFFLOAD_REQUIRED path for image-count/byte limits; this plugin adds no
automatic offload path.

## What it does

- Registers the provider route `ds41f-mlx` from the Harness-shipped DeepSeek
  Messages transport. The official `deepseek-official` route is untouched, and
  selecting the local route is a user action in the model selector.
- Probes `GET /v1/models` and `GET /health` lazily (activation, then after the
  TTL) and advertises the Runtime's model id, context length, text/image
  modalities and a neutral `local` badge.
- Fails fast with a clear message when `/health` freshly reports `alive` rather
  than `ready`; an unreachable Runtime still takes the transport's bounded
  retry path.
- Appends one JSONL record per Harness model call to
  `$DSH_HOME/logs/ds41f-mlx/` (UTC daily file, 0600, `maxBytes × maxFiles`
  ring). Records hold counts, dimensions, identifiers and fixed classes only:
  no prompt text, image bytes or attachment ids, tool arguments or output,
  headers, credentials, or paths. A failure before any stream (for example
  `admit`) is a `kind: "failure"` record.

## Configuration

The bundle patch inserts one row with a minimal config; every value has a
default in `src/config.js`.

| Key | Default | Meaning |
| --- | --- | --- |
| `runtime.baseURL` | official connection's `baseURL` | Messages root; the transport appends `/v1` and `/messages`. Reused from `llm-deepseek` unless set, and the route mounts only when that endpoint answers as a ds41f-mlx Runtime |
| `runtime.probeIntervalMs` | `15000` | probe snapshot TTL |
| `runtime.probeTimeoutMs` | `2000` | one probe request deadline |
| `provider.displayName` | `ds41f-mlx (local)` | selector label |
| `provider.modelId` | empty → probe | override if the Runtime advertises an unexpected id |
| `provider.fallbackModelId` | `deepseek-v4.1-flash` | cold-start catalog id before the first successful probe |
| `provider.maxTokens` | `131072` | output **default**; an explicit caller `maxTokens` wins (not a cap) |
| `provider.imagePixelBudget` | unset | forwarded transport image target; changes sent dimensions |
| `provider.maxImagesPerRequest` | `600` | transport count bound; not a patch bound |
| `provider.maxInlineRequestImageBytes` | `12582912` | below the Runtime's 16 MiB body limit |
| `retry.mode` / `maxRetries` / `retryableCodes` | `normal` / `2` / `TRANSPORT, SERVER` | provider retry policy |
| `vision.mode` | `off` | `off` or `record`; `record` requires `log.enabled: true` (the estimator writes into the attempt log) |
| `log.enabled` / `dir` / `maxBytes` / `maxFiles` | `true` / `$DSH_HOME/logs/ds41f-mlx` / `8 MiB` / `5` | ring bounds |
| `status.command` | `true` | registers `/ds41f-mlx` (probe, model, budget, since-activation counters, refusal age/handoff) |

`provider.maxTokens` is intentionally a **default**, not a cap: the shipped
transport lets an explicit caller value (for example the session-title
generator's 4096) win. The Runtime's capacity invariant
`prompt + effective max_tokens ≤ 1,048,576` is therefore evaluated with the
effective request value; the Runtime remains the enforcement point.

## Install on another machine

The implementation is shared through the GitHub repository; no Runtime or
tarball is bundled. See [INSTALL.md](docs/INSTALL.md) /
[INSTALL.ja.md](docs/INSTALL.ja.md) for Windows/LAN setup. The short version:

1. `git clone https://github.com/kiojuvr/ds41f-mlx.git`;
2. `dsh plugin --profile <profile> add <clone>\plugins\dsh-ds41f-mlx`;
3. point the official DeepSeek connection at the Runtime — the route reuses its
   `baseURL` — or set the profile override row `runtime.baseURL`;
4. restart DSH and select the `ds41f-mlx (local)` route.

An inherited endpoint that does not answer as a ds41f-mlx Runtime (for example
because the official connection still points at the public API) leaves the route
unmounted and logs the reason once. The ordinary Runtime has no authentication,
so keep it on a trusted LAN and do not expose it to the internet.

## Limitations (P3/P5)

- `vision.mode: record` computes per-image sent/planned dimensions, patches and
  normalized `attachmentBytes`, and appends them to the call record with a
  tri-state `overBudget` against the probe's fresh-patch budget (`null` when the
  budget or image resolution is incomplete). It is arithmetic only: the request
  and chunks are unchanged, and the Runtime remains the only admission authority.
- `requestShapeChanged` is a structural request-shape comparison, not a
  system-content detector or cache prediction. Oversized records keep totals and
  drop per-image detail with `imagesTruncated`.
- `/ds41f-mlx` prints readiness, model/context, fresh Vision patch budget, log
  counters, the last call/estimate and the last refusal. A streaming refusal with
  no status/request id is shown as "not available"; R1 covers non-2xx only.
  `status.command: false` disables the command.
- The plugin adds no automatic offload and the estimator never produces
  `IMAGE_OFFLOAD_REQUIRED`; the shipped DeepSeek adapter keeps its own
  image-count/byte limit path.
- The mapped 400 failure keeps `INVALID_REQUEST`, not the ds41f provider code;
  the log records a fixed `refusal-suspect` class plus the Runtime request id
  when the Runtime emits `X-Request-ID` on error responses (R1, P5).
- `retry.mode` is `normal` only, and `INVALID_REQUEST` is refused at activation:
  a deterministic capacity refusal is never resubmitted.
- The last successful catalog is kept across a transient `/v1/models` failure;
  dispatch starts a background probe refresh when the snapshot is stale.
- With `log.enabled: false`, no observation listeners are registered, so a long
  session pays no matching cost.
- Plugin Manager metadata/locales/detail/icon are present; the browser-rendered
  display was not visually verified in the build environment.
- One Runtime per profile, one fixed route name.
- The attempt log is local only; there is no upload path.

## Development

```sh
# model-free unit tests (Electron's Node can read the app.asar installation)
ELECTRON_RUN_AS_NODE=1 "$DSH_NODE_EXECUTABLE" --test plugins/dsh-ds41f-mlx/test/*.test.js
```

The P2 fake-server E2E is reproducible from
`artifacts/dsh-ds41f-mlx-p2/report.md`; P3 estimator/A5 evidence is in
`artifacts/dsh-ds41f-mlx-p3/report.md`, P4 in `artifacts/dsh-ds41f-mlx-p4/report.md`,
P5 R1 in `artifacts/dsh-ds41f-mlx-p5/report.md`, and A5(e)/mid-history in
`artifacts/dsh-ds41f-mlx-a5e/report.md`.
