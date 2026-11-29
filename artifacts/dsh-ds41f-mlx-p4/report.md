# P4 — plugin metadata and `/ds41f-mlx` status command

**Status: implementation complete after display review; installed command/resources
pass 19 checks.** Four status/locale inaccuracies found in review are fixed and
covered by saved-A5-record regressions. The rendered Plugin Manager row, detail
page and icon were **not** visually verified because this session has no browser
control; no desktop-profile installation or activation was performed.

Under the [documentation policy](../../docs/documentation-policy.md) this file is
unlisted, source-scoped **EVIDENCE**, not a CURRENT contract.

## 1. Review corrections

| # | Finding | Disposition |
| --- | --- | --- |
| 1 | en/ja descriptions claimed prompts and images stay local unconditionally, although any non-loopback `runtime.baseURL` is accepted. | Both locales now say the default is loopback `http://127.0.0.1:8000`; requests, prompts and images go to the configured endpoint, and a non-loopback baseURL sends them to that host. The plugin itself does not upload logs and sends no credential. |
| 2 | `AttemptLog.stats()` dropped `budgetPatches`, so a known 38,272/36,864 estimate displayed "budget unknown". | `lastCall.estimator` now persists `budgetPatches`. The saved A5 call/refusal records are fed through `AttemptLog → formatStatus` and must display `38,272 patches / budget 36,864 (over budget)`, never `budget unknown`. |
| 3 | One `lastFailure` was shown as "last refusal"; a later `TRANSPORT` overwrote the refusal, and an HTTP 400 without an id was described as a streaming SSE refusal. | `lastFailure` and `lastRefusal` are separate counters. The refusal line uses only `lastRefusal`; a distinct later failure is shown separately. "streaming SSE refusal" is used only for a refusal-suspect record with no HTTP status; an HTTP 400 without an id says "no request id on this HTTP response". Regressions cover refusal → TRANSPORT and HTTP 400 without id. |
| 4 | `automatic image offload: disabled` read like a route-wide guarantee. | The line now names the subject: `patch estimator: record-only; never requests offload` (or `off (no estimate recorded)`). Locales state that the shipped DeepSeek adapter keeps its existing `IMAGE_OFFLOAD_REQUIRED` path for its own image-count/byte limits; this plugin adds no automatic offload path. |

## 2. What was delivered

| Deliverable | Path |
| --- | --- |
| English metadata | [locale/en.json](../../plugins/dsh-ds41f-mlx/locale/en.json) |
| Japanese metadata | [locale/ja.json](../../plugins/dsh-ds41f-mlx/locale/ja.json) |
| Detail document (one image) | [docs/DETAIL.md](../../plugins/dsh-ds41f-mlx/docs/DETAIL.md), [docs/DETAIL.ja.md](../../plugins/dsh-ds41f-mlx/docs/DETAIL.ja.md) |
| Text-free feature image | [docs/preview.svg](../../plugins/dsh-ds41f-mlx/docs/preview.svg) |
| Original icon, 36×36 | [icon.svg](../../plugins/dsh-ds41f-mlx/icon.svg) |
| Status formatter | [src/status.js](../../plugins/dsh-ds41f-mlx/src/status.js) |
| Content-free log counters | [src/attempt-log.js](../../plugins/dsh-ds41f-mlx/src/attempt-log.js) |
| Command registration | [index.js](../../plugins/dsh-ds41f-mlx/index.js) |
| Manifest exports/files | [package.json](../../plugins/dsh-ds41f-mlx/package.json) |
| Installed verification | [evidence/result.json](evidence/result.json) |
| Saved-A5 status regression | [regression/status-regression.test.js](regression/status-regression.test.js) |

The manifest exports `./locale/*.json` and `./icon`, and its `files` list includes
`locale/*.json`, `docs`, and `icon.svg`. Every localized `meta.detail` points to a
document containing exactly one image line; functionality and limitations live in
`meta.description`.

## 3. `/ds41f-mlx`

The command is registered through `ctx.commands` when `status.command` is true.
It prints endpoint, readiness/probe age, model, context, fresh Vision patch
budget, attempt-log path and **since-activation** counters, last call/estimate,
**last refusal with its age**, a text-handoff reminder when a refusal exists,
**last failure** when distinct, and the estimator mode. Counters are process-local:
`last refusal: none` after a restart means "none observed since activation", not
"the retained log has no refusal"; the command says so explicitly.

The refusal line never claims a request id that the transport did not expose.
A streaming SSE refusal (no HTTP status) is labeled as such; a non-streaming HTTP
response without an id is not. Example from the installed run (vision off):

```text
ds41f-mlx local route
  endpoint: http://127.0.0.1:8000
  readiness: ready (probe 0s ago)
  model: p4-model
  context: 1,048,576 tokens
  fresh Vision patch budget: 36,864
  attempt log: .../evidence/logs
  observations (since activation): 0 calls, 0 failures, 0 refusal-suspect, 1 probes
  last refusal: none (since activation; this is not a check of the retained log)
  patch estimator: off (no estimate recorded); never requests offload
```

When `vision.mode: record`, the last line becomes
`patch estimator: record-only; never requests offload`.

## 4. Verification

A disposable `p2test` profile was booted as a separate `dsh web` process. The
harness started a fake `/health` and `/v1/models` server on port 8000, refreshed
the route probe, created an agent without a model turn, executed `/ds41f-mlx`,
and inspected the declared resources. Results: **19 checks, 0 failures**.

| Check | Result |
| --- | --- |
| command registered / executes success | PASS |
| endpoint, readiness, model, context, patch budget, log counters | PASS |
| "since activation" scope on counters and a no-refusal line that does not claim the saved log | PASS |
| vision-off wording and absence of route-wide "automatic offload disabled" claim | PASS |
| status output does not say "missing" | PASS |
| locale exports, package `files`, en/ja title and description | PASS |
| both `meta.detail` paths and documents exist with the image reference | PASS |
| icon is a 36×36 SVG with no text/script/style/image/foreignObject | PASS (553 bytes) |

`evidence/result.json` records `renderedDisplay: "not verified: no browser
control in this run"`. The same check was repeated by installing the release
tarball (`release/dsh-ds41f-mlx-0.1.0-p5/dsh-ds41f-mlx-0.1.0-p5.tgz`) into the
disposable profile: the profile dependency resolved to the `file:` tarball and
the 19 checks passed. See
[install-verification.json](../../release/dsh-ds41f-mlx-0.1.0-p5/install-verification.json).

### Saved-A5 status regression

Three tests feed the saved A5 call/refusal records through
`AttemptLog.append()` and `formatStatus()`:

1. the persisted estimate renders `38,272 / 36,864 (over budget)`, not
   `budget unknown`;
2. a later `TRANSPORT` failure does not replace the last refusal;
3. a non-streaming HTTP 400 without an id is not described as a streaming SSE
   refusal.

Result: **3 pass / 0 fail** ([regression output](evidence/regression-tests.txt)).

## 5. Tests

- Unit/fixture/A5-check tests: **74 pass / 0 fail** ([unit-tests.txt](evidence/unit-tests.txt)).
- Saved-A5 status regression: **3 pass / 0 fail**.
- P4 installed harness: **19 checks / 0 failures**; combined with the 3 saved-A5 regressions, **77 tests pass**.
- P2 record-mode regression remains 58 checks; P3 A5(a-d) remains 19 checks with
  saved-run strict verification.

## 6. Boundaries

- No desktop-profile install, activation or browser-rendered Plugin Manager
  verification. The plugin remains uninstalled in the desktop profile. Both SVGs
  decode via Quick Look, but that does not verify Plugin Manager composition,
  light/dark rendering, or the 390 px layout.
- No model call was made in the P4 installed harness; the saved-A5 regression
  supplies recorded calls/refusals without a model.
- No plugin-initiated image offload, request mutation or log upload. The shipped
  DeepSeek adapter's own count/byte `IMAGE_OFFLOAD_REQUIRED` path is unchanged and
  is not claimed as disabled by this plugin.
- The configured Runtime may be non-loopback; locale text no longer says prompts
  and images always stay local.
- A5(e) and mid-history `systemPromptUpdate: in-history` were not part of this
  P4 run; they passed separately in the
  [A5(e) report](../dsh-ds41f-mlx-a5e/report.md).

## 7. Cleanup

The `p2test` profile, its P4 session and cache entry, the fake server and the
temporary pnpm shim were removed; port 8000 is free. The desktop profile was not
touched; no commit was made. See
[cleanup-verification.json](evidence/cleanup-verification.json).
