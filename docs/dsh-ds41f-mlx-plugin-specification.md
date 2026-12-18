# dsh-ds41f-mlx — DeepSeek Harness client plugin for ds41f-mlx

**Status: revised after external review (2026-11-28); P1–P5 and A5(e) implemented; P4 rendered display and P5 streaming-SSE correlation remain unverified. R3 is deferred.**
The review approved P0/P1 — try the dedicated provider route — and rejected
enabling automatic image offload in this specification. Four corrections were
accepted and are applied throughout this revision. G is now an **estimate
recorder**; no plugin-initiated automatic offload path exists in the proposed first delivery. The shipped DeepSeek adapter's existing image-count/byte `IMAGE_OFFLOAD_REQUIRED` path is unchanged.

> **The plugin now lives in its own repository:
> [github.com/kiojuvr/dsh-ds41f-mlx](https://github.com/kiojuvr/dsh-ds41f-mlx).**
> This document stays as the design record. Paths written `plugins/dsh-ds41f-mlx/`
> describe where the bundle was developed inside this Runtime repository; source
> links below now point at the standalone repository.

P1 (import and observability) is recorded in the
[P1 spike report](../artifacts/dsh-ds41f-mlx-p1/report.md). P2 (bundle skeleton,
`[P]` provider route, probe and `[L]` content-free log) is implemented in the
separate [dsh-ds41f-mlx repository](https://github.com/kiojuvr/dsh-ds41f-mlx) and
verified in an isolated `p2test` profile against a fake Messages Runtime; its 58
checks pass for A2/A3/A6/A7/A9. P3 implements the record-only vision estimator
(`vision.mode: record`) with A1/A4 model-free PASS and a real Flash-1017 A5 image
E2E PASS (19 checks); the Runtime was started for the run and stopped gracefully.
P4 metadata/locales/detail/icon and `/ds41f-mlx` are implemented; the isolated
command/resource run passes 19 checks, while the rendered Plugin Manager display
was not browser-verified. P5 implements R1: non-2xx responses carry
`X-Request-ID`, and an installed Flash-1017 E2E matches the plugin-log id to the
Runtime failure record. R1 does not cover the streaming SSE refusal.
The first installed attempt in the user's
`desktop` profile crashed the Host three times because of a **disposable harness**
defect, not the bundle; that defect is fixed, the desktop plugin was disabled by
the user and then removed, and P2 verification moved to the isolated profile. The
full record is the [P2 report](../artifacts/dsh-ds41f-mlx-p2/report.md). Nothing
is installed in the desktop profile or committed. Under the
[documentation policy](documentation-policy.md) this file
is unlisted, source-scoped **EVIDENCE**, not a CURRENT contract.

The plugin is named **`dsh-ds41f-mlx`** to match the Runtime repository name
(`ds41f-mlx`). Names used throughout:

| Name | Value | Meaning |
| --- | --- | --- |
| Package / bundle | `dsh-ds41f-mlx` | one npm package containing one Cordis Host plugin and one bundle patch |
| Provider route | `ds41f-mlx` | `GenerateOptions.provider` value and model-selector label |
| Log namespace | `$DSH_HOME/logs/ds41f-mlx/` | local, bounded, content-free attempt log |
| Human command | `/ds41f-mlx` | P4 status surface; since-activation counters and handoff reminder |

## Review record

| # | Review finding | Severity | Disposition in this revision |
| --- | --- | --- | --- |
| 1 | A client-side session/history diff cannot prove a Runtime cache miss: checkpoint lookup is content-addressed by token blocks and image identity, not by Harness session id, so another session can warm the same prefix; the total-patch estimate is an upper bound on fresh work, not a refusal proof; R2 does not remove the counterexample. | High | G is **record-only**; automatic offload deferred to a separate decision that requires a Runtime-observable cold fact (§5.5). Cross-session test added (A4/A5). |
| 2 | Public helper return values do not yield patch counts: `deepSeekRequestImageDimensions()` returns source dimensions when the padded grid fits, and `deepSeekImageTokens()` returns tokens, not patches. | High | Estimate separates **sent dimensions** from **Runtime-planner dimensions**; A1 compares against the Runtime planner, including non-aligned dimensions, the small-image floor and `imagePixelBudget` changes (§3.3, §5.5, §10). |
| 3 | R1 correlates mainly HTTP error responses, not every attempt: the success path consumes only the SSE body, a short-circuit would have no HTTP request, and internal Files retries make one stream call span several HTTP requests. | Medium | Log unit is the **Harness `ctx.llm.stream` call**; `requestId` is optional and mainly available on refusals; A3 scoped to that range (§5.6, §10). |
| 4 | When `(session, turn, step)` is available is undefined: `GenerateOptions` carries at most `sessionId`; `agent/request-error` fires only after earlier stream listeners and only on failure. | Medium | P1 must identify a concrete linking event/ID and test success / offload-retry / next-step distinction; until then the log records `unknown` and never infers retry from time (§5.6, §11). |

**Priority accepted by the review:** P1 import and observability first; P and the
refusal log before G; G observation only. The remaining decisions are listed in
section 13.

### Follow-up review (P1, 2026-11-28)

| # | Follow-up finding | Severity | Disposition |
| --- | --- | --- | --- |
| 1 | The P1 fixture logged sessions outside its target and could store failure text from any provider. | High | Every fixture listener now uses the probe's session allowlist; no failure/throw message text is recorded; the mixed-scope raw logs were discarded and the clean run re-executed. |
| 2 | "4/4" proved event presence, not one-to-one attempt correspondence; timestamp matching can reuse another attempt's events. | Medium | The recovery analysis matches in record order with single use, and the retry scenario adds a normal second turn after 500 → 500 → 200. Clean run: 5 attempts matched, 4 retry events bound, 0 unmatched. A9 is the P2 regression. |
| 3 | `provider.maxTokens` was called a "cap", contradicting the title request's explicit 4096 with a 256 default. | Medium | The specification now calls it a **default**; an explicit caller value wins. A plugin-enforced cap would be a separate policy wrapper. The P2 entry condition records this semantics. |

P2 entry conditions (set by this follow-up): the ordered one-to-one pairing
regression including the post-retry normal step (A9) and the `maxTokens` default
semantics are both settled in this revision; the clean P1 evidence is
[here](../artifacts/dsh-ds41f-mlx-p1/report.md).

### P2 implementation (2026-11-29)

P2 is implemented and verified in a disposable `p2test` profile (shipped `web`
template, separate `dsh web` process), not in the desktop app:

| Item | Result |
| --- | --- |
| Bundle | `dsh-ds41f-mlx` (separate repository) — Host plugin, one insert patch row, no locale/icon yet |
| Route `ds41f-mlx` | Registered from the shipped `DeepSeekAdapter` via `ctx.profileContext.installAnchor`; official routes untouched |
| Probe | `/v1/models` + `/health`, lazy (activation and demand after TTL), 1 s failed-probe retry floor |
| Log | `$DSH_HOME/logs/ds41f-mlx/attempts-YYYYMMDD[-N].jsonl`, 0600/0700, `call`/`failure`/`probe` records |
| A2 / A3 / A6 / A7 / A9 | 21 / 7 / 9 / 12 / 9 checks PASS; `failures: 0`; 52 model-free tests pass |
| Desktop profile | Plugin disabled by the user after the fixture crash, then removed; package/lock/workspace hashes match the pre-P2 snapshot |

The crash cause was a `ReferenceError` in the disposable fake server's SSE
handler (`probeModelId` out of scope); its async rejection escaped to the Host.
The production bundle's listeners were not named in any crash log. The fixture
now contains every handler failure and is unit-tested; the isolated process is
the verification environment for installed phases.

### Follow-up review (P2, 2026-11-29)

| # | Finding | Severity | Disposition |
| --- | --- | --- | --- |
| 1 | Confirmed attempts were retained in `state.attempts`; `MAX_SESSIONS` only bounds sessions, so a long conversation grows memory and `boundary()` scans history. The recorder was registered even when `log.enabled: false`. | High | `finalize()` removes the attempt; only open attempts and `state.seq` remain. With the log disabled, no observation listeners are registered. A 25-turn regression asserts the open set stays empty. |
| 2 | `retry.mode: always` and `retryableCodes: ['INVALID_REQUEST']` were accepted, but the shipped `always` policy ignores code selection and the retry bound, so "never resubmit a capacity refusal" held only at the default. | High | Activation rejects `retry.mode !== 'normal'` and any `retryableCodes` containing `INVALID_REQUEST` (case-insensitive); unit tests pin both negatives. |
| 3 | A transient `/v1/models` failure replaced the whole snapshot and lost the advertised model id; dispatch did not refresh after the TTL, so a healthy Messages endpoint could reject the selected id with `UNKNOWN_MODEL`. | Medium | The last successful catalog is kept separately from the latest probe result; dispatch starts a non-blocking `ensureFresh('dispatch')` when stale. A new installed `catalog-retention` scenario fails only `/v1/models`, then dispatches the previously selected non-default id successfully. |
| 4 | The shard sort parsed the base file's date as its shard number, so pruning could delete a newer shard before the older base file; reopening a nearly full file bypassed the byte bound. | Medium | The base file is shard 0 and only `-N` is parsed; reopening rechecks capacity and rotates first. Tests pin newest-shard retention and reopen-at-capacity. |

These four fixes were re-verified in the same isolated `p2test` process (58 checks,
0 failures; 52 model-free tests). No desktop reinstall or real-model run was done.

### P3 implementation (2026-11-29)

G is implemented as a pure estimate recorder in `vision.mode: record`:

| Item | Result |
| --- | --- |
| Planner port | `src/grid.js`, matched exactly against a fixture generated from the installed Runtime's `plan_image_grid` (10 cases) |
| Estimator | `src/estimate.js`: per-occurrence sent/planned dimensions, patches, `attachmentBytes`; totals; probe `budgetPatches`; tri-state `overBudget`; `unresolvedImageCount`; `incomplete` |
| Recorder fields | call record carries `estimator` and the structural `requestShapeChanged`; session-title calls do not advance shape state |
| A1 | 10/10 fixture cases PASS (4,784 / 5,184 / 1,521 / 8,748 / 1,560 / extreme solvers) |
| A4 | 8 × 1280×720 = 38,272 patches recorded as over-budget with no offload, no short-circuit and unchanged chunks |
| Record-mode integration | same P2 fake-server suite still 58 checks / 0 failures; estimator fields present |
| Follow-up fixes | `requestShapeChanged` rename, tri-state `overBudget`, oversized-record compaction, `attachmentBytes`; 66 tests pass |
| A5 | **PASS**: 19 checks on the real Flash-1017 Runtime; cross-session seven-plus-one, cold eight-image refusal, changed-system acceptance; Runtime stopped gracefully |
| Config | `vision.mode: off \| record`; `record` requires `log.enabled: true` because the estimate writes into the attempt log |

The estimator's total is an upper bound on fresh work, never a refusal proof. No
automatic offload path exists.

### P3 follow-up review (2026-11-29)

| # | Finding | Severity | Disposition |
| --- | --- | --- | --- |
| 1 | `prefixChanged` compared a whole structural digest and used system length, so a same-length system change was invisible while appended history was `true`; A5(d) could pass without a system change. | Medium | Renamed to `requestShapeChanged` and documented as structural only. A5(d) verifies changed-system acceptance and system-length difference separately from the shape record; A5(a) verifies a `true` shape change on history growth. |
| 2 | `overBudget` was `false` when the budget was unknown or when only a resolved subtotal existed. | Medium | Tri-state now: known subtotal over budget is `true`; complete total within is `false`; no budget or unresolved below budget is `null`. Tests cover each case. |
| 3 | Per-image estimator detail could exceed a small `maxBytes`; an eight-image record was 1,182 bytes at `maxBytes: 1024`. | Medium | Oversized records drop `estimator.images` and set `imagesTruncated`/`imageDetailsOmitted` while retaining totals; a still-oversized record is dropped with one warning. Tests pin 1,024 bytes. |
| 4 | `imageBytes` was normalized attachment bytes, not wire bytes. | Low | Renamed the estimator field to `attachmentBytes`; the call-level `imageBytes` short field is unchanged. |

The real A5 run also exposed that a streaming capacity refusal has no HTTP status
on the mapped failure (the Runtime commits HTTP 200 before admission). The log
classifies `INVALID_REQUEST` as `refusal-suspect` from the frozen remedy text when
status is absent; the Runtime's failure record carries
`fresh_vision_patch_budget`, `fresh_patches 38,272` and `patch_budget 36,864`.

## 1. Summary

`ds41f-mlx` already implements the hard part: official Flash-1017 semantics,
MTP execution, paired-prefix continuation and a bounded, content-free refusal
contract. The 2026-11-20 incident exposed the **client half** of that contract
([incident record](incidents/2026-11-20-fresh-vision-patch-admission.md)):

1. a patch budget cannot be expressed with the image-count and byte budgets a
   generic client route exposes;
2. when the Runtime refuses, the client receives a provider-neutral failure and
   loses the provider code, the bounded numbers and (for a non-streaming error)
   the Runtime request id;
3. the client keeps no durable, content-free record of calls, so twelve
   consecutive failures could not be explained after the fact;
4. there is no user-facing action for a refusal (the documented remedy is a new
   conversation with a text handoff).

The proposed plugin addresses the client half with three capabilities:

- **P — provider route.** A dedicated `ds41f-mlx` LLM route built from the shipped
  DeepSeek Messages transport, so the local Runtime coexists with the official
  route, advertises its real catalog and keeps official-API request extensions out
  of local requests.
- **G — vision estimate recorder.** A client-side estimator using the same
  published planner the Runtime uses, recording per-occurrence sent dimensions,
  planner dimensions and patch counts. It **never offloads and never blocks**. An
  earlier design that converted "likely cold" requests into
  `IMAGE_OFFLOAD_REQUIRED` is withdrawn: the review showed the Runtime's cache is
  content-addressed and not observable from the client (§5.5).
- **L — content-free attempt log.** A bounded JSONL ring of per-Harness-call facts.
  Runtime request ids are recorded when the transport exposes them (non-2xx error
  responses); the log does not claim an id for successful calls, for the internal
  Files retry, or for a streaming capacity refusal. A streaming refusal starts
  with HTTP 200 and emits an SSE error event, so R1 cannot correlate it.

The only Runtime prerequisite that affects this delivery is **R1:
`X-Request-ID` on HTTP error responses**, which the shipped adapter already reads
when it converts a non-2xx response. **R1 does not cover the streaming SSE
capacity refusal** exercised by A5(c): that refusal has no client `status` or
`requestId`, and its absence is expected, not a log defect. R2 (boot identity) is
diagnostic only and is explicitly *not* a cold-cache proof.

**Explicitly not in scope:** changing the 36,864-patch guard or any admission
limit, changing the Messages protocol, forking the Harness transport, re-encoding
images, retrying a deterministic refusal, automatically offloading images,
uploading logs, or reconstructing the 2026-11-20 client state.

## 2. Scope and non-goals

| In scope (proposed) | Out of scope (this revision) |
| --- | --- |
| Bundle, patch, Plugin Manager metadata (title/description/detail/icon), locales | Implementation, installation, profile or patch changes |
| `ds41f-mlx` provider route and capability probe | Automatic image offload on any predicted condition |
| Vision **estimate recording** (no action) | A Runtime-side preflight/estimate endpoint |
| Content-free per-call log and refusal correlation | Raising or replacing the 36,864-patch guard |
| Status command and refusal handoff guidance | Prompt/image/tool-content capture, log upload, telemetry |
| Runtime asks R1–R2 | Runtime admission, capacity-envelope or performance changes |

The plugin must remain useful without the estimator and without the log; each is
an independent capability with its own switch.

## 3. Evidence base

### 3.1 Versions and identity

| Component | Identity | How verified |
| --- | --- | --- |
| Harness | Desktop **0.2.2-rc.5**, profile `desktop`, bundles `@deepseek-ai/dsh-base` + `dsh-web-app` + local cognitive bundles | `DSH_INSTALL_DIR/package.json`, profile `package.json` |
| Runtime | ds41f-mlx source **`4d4a9df`**, installed at `/Volumes/SDXC-512/ds41f-1017` | [deployed-source record](incidents/2026-11-20-fresh-vision-patch-admission.md), [4d4a9df report](../artifacts/production-4d4a9df/report.md) |
| Model | Flash-1017, MTP-only, Recipe 0.2.0 | [capabilities](capabilities.md), [ordinary MTP](mtp-production-serving.md) |
| Client path already exercised | Harness **0.2.2-rc.5** direct DeepSeek Messages adapter against the local Runtime | [fresh Vision E2E](../artifacts/production-fresh-vision-f2233ae/report.md) |

Harness facts below were read from the installed package sources inside the
Desktop archive. A reviewer with the same installation can reproduce them with:

```sh
ELECTRON_RUN_AS_NODE=1 "$DSH_NODE_EXECUTABLE" -e \
  "console.log(require('node:fs').readFileSync(process.argv[1],'utf8'))" \
  "/Applications/DeepSeek Harness.app/Contents/Resources/app.asar/dsh/node_modules/@deepseek-ai/dsh-llm/src/index.ts"
```

Paths cited as code in this document are relative to that archive's
`dsh/node_modules/` directory. They are implementation references, not a public
API promise.

### 3.2 Runtime contract relied on (verified in this repository)

| Fact | Value | Source |
| --- | --- | --- |
| Total text capacity | 1,048,576 tokens (smaller if the checkpoint declares less) | [capacity.py](../ds41f_mlx/serving/capacity.py) |
| Ordinary output ceiling | 393,216 requested tokens | same |
| Fresh Vision patch budget | **36,864 patches** per request | [multimodal.py](../ds41f_mlx/runtime/multimodal.py) |
| Fresh source-pixel budget | 16,777,216 aggregate where the profile charges pixels; the Flash-1017 sequential profile publishes `pixels: null` and keeps only per-image protection | [capacity.py](../ds41f_mlx/serving/capacity.py) |
| Image occurrences | 600 per request | [multimodal.py](../ds41f_mlx/runtime/multimodal.py) |
| Aggregate encoded image bytes | 64 MiB | same |
| Per-image encoded bytes / pixels | 16 MiB / 4,194,304 | same |
| Request body | 32 MiB JSON | [capacity.py](../ds41f_mlx/serving/capacity.py) |
| Image planning grid | 14 px patches, 3:1 per-axis downsample, 1,024 tokens per image cap, 544×544 pixel floor, no aspect clamp | [processing.py](../ds41f_mlx/model_execution/processing.py), [config.py](../ds41f_mlx/model_execution/config.py) |
| **Checkpoint identity** | **Content-addressed by token blocks plus image identity ranges; no Harness session id participates.** Any earlier request that published a matching pair (from any Harness session) can be restored by a later request with the same prefix | [paired_checkpoint.py](../ds41f_mlx/serving/paired_checkpoint.py) (`acquire`, `get_computed_blocks(..., extra_key_ranges=image_ranges(images))`) |
| Output defaults when omitted | 8,192 / 65,536 / 131,072 tokens for none, low-or-high, max thinking | [README](../README.md) |
| Model listing | `GET /v1/models`: `id`, `aliases`, `context_length`, `max_output_tokens`, `vision_admission` | [server.py](../ds41f_mlx/serving/server.py) |
| Health | `GET /health`: `alive` / `ready` / `unavailable`, `model_ready`, `fatal_error`, `generation_policy`, `capabilities.vision_admission`, queue and prefix-cache counters, `dependency_identity` | same |
| Refusal contract | HTTP 400; `error.code ∈ {fresh_vision_patch_budget, fresh_vision_pixel_budget, historical_image_coverage}`; `retryable: false`; `remediation`; bounded `error.capacity` numbers; `cache_outcome` | [capacity_rejection.py](../ds41f_mlx/capacity_rejection.py) |
| Refusal message | frozen text plus remediation; **contains no numbers** | [server.py](../ds41f_mlx/serving/server.py) |
| Messages content admission | `text`, `thinking`, `image`, `tool_use`, `tool_result`, `tool_addition` accepted; `tool_removal` rejected; `thinking.budget_tokens` rejected by ordinary MTP | [messages_admission.py](../ds41f_mlx/serving/messages_admission.py), [ordinary_admission.py](../ds41f_mlx/serving/ordinary_admission.py) |
| Request id header | `X-DS41F-Request-ID` on streaming responses only | same, `production_mtp.py` |
| Files API | process-local ids; a Runtime restart invalidates them | [harness image Files](harness-image-files.md) |
| Deployed Files recovery | one bounded `file_not_found` names every unresolved id, matching the shipped client's single stale-id retry | [4d4a9df record](../artifacts/production-4d4a9df/report.md), [stale-id recovery](../artifacts/stale-file-id-recovery/report.md) |

The `vision_admission` block publishes `fresh_workload_budget {patches: 36864,
pixels: …}`, `historical_images_require_paired_cache: true`,
`implemented_total_tokens`, and `expanded_capacity_model_execution: "unverified"`.
Those fields state the **budget**, not whether a particular request will be
charged for a particular image.

### 3.3 Harness mechanisms relied on (verified in the installed 0.2.2-rc.5 sources)

| Mechanism | Verified behavior | Source |
| --- | --- | --- |
| `llm/stream` waterfall | `(options: GenerateOptions, next: () => AsyncIterable<StreamChunk>) => AsyncIterable<StreamChunk>`; a listener may call `next()` or yield its own chunks to short-circuit | `dsh-llm/src/index.ts` |
| `GenerateOptions` | `provider`, `model`, `reasoningEffort?`, `messages`, `system?`, `tools?`, `toolHistory?`, `temperature?`, `maxTokens?`, `stop?`, `signal?`, `sessionId?`, `purpose?` — **no turn or step** | `dsh-llm/src/types.ts` |
| Terminal chunk | `{ type: 'finish', reason: FinishReason }`; `error`/`aborted` reasons carry an `LlmFailure` | same |
| `LlmFailure` | `message`, `code`, `status?`, `providerRetryAfterMs?`, `requestId?`, `offloadImages?` | same |
| `agent/request-error` waterfall | payload `{agent, turn, step, provider, failure, retryPolicy, signal}`; fires only for a failed attempt, after earlier `llm/stream` listeners settled; a listener returns `{kind:'retry'}` or calls `next()` | `dsh-agent/src/runtime-types.ts` |
| Image offload executor | acts on `IMAGE_OFFLOAD_REQUIRED` failures that carry `offloadImages`; records a durable `image/offload`; retries without spending the provider retry budget; oldest occurrences first, skipping assistant nodes and already-marked images | `dsh-compaction-image-offload/README.md` |
| Retry executor | provider-owned `retryPolicy` retried at durable agent-step boundaries; `INVALID_REQUEST` is not in the default retry set | `dsh-llm-retry/README.md`, `dsh-llm/src/error.ts` |
| DeepSeek transport exports | `DeepSeekAdapter`, `registerDeepSeekProvider`, `deepSeekImageTokens`, `deepSeekRequestImageDimensions`, `catalogModelInfo` | `dsh-llm-deepseek/src/index.ts` |
| Transport wire shape | `thinking: {type: enabled\|disabled}` plus `output_config: {effort: low\|high\|max}`; `max_tokens` from request, model, then connection default | `dsh-llm-deepseek/src/serialize.ts` |
| Transport defaults | context 1,000,000; default per-request output value 256,000 (an explicit request value wins); image occurrences 600; Files bytes 128 MiB; inline fallback 20 MiB | `dsh-llm-deepseek/src/defaults.ts`, `src/config.ts` |
| **Transport image target** | `deepSeekRequestImageDimensions()` returns the **source dimensions unchanged** when the 14 px-padded grid fits 1,024 tokens (for 1280×720 it returns 1280×720); only over-cap images are shrunk to the solved long edge. Small images are **not** enlarged by the transport. The **provider pads** each edge to whole patches. `deepSeekImageTokens()` returns **vision tokens**, never patches | `dsh-llm-deepseek/src/image-tokens.ts` (`deepSeekRequestImageDimensions` line 132, `deepSeekImageTokens` line 147) |
| Transport error mapping | HTTP 400 or `invalid_request_error` → `INVALID_REQUEST`; `status` retained; on **non-2xx only**, request id read from `request-id`, `x-request-id`, `x-deepseek-request-id`; `Retry-After` retained | `dsh-llm-deepseek/src/adapter.ts` (fetch line 142, `if (!response.ok)` line 155), `src/transport.ts` |
| **One call, several HTTP requests** | The transport resolves/upload Files, sends `/messages`, and on a stale-id 404 re-uploads and retries **inside the same stream call**; the success path consumes only the SSE body and never reads response headers | `dsh-llm-deepseek/src/adapter.ts` (`files.retry` line 162), `src/request-files.ts` (`retry` line 135) |
| Adapter registration | `ctx.llm.registerAdapter(providers, adapter)` validates routes structurally via `providerInfo`/`providerRetryPolicy`, not `instanceof` | `dsh-llm/src/index.ts` |
| Base composition | `dsh-base` mounts `llm-retry`, `compaction-image-offload`, the official api-key route and the account route | `dsh-base/cordis.patch.yml` |
| Host module anchor | The Host process carries **no `DSH_INSTALL_DIR` / `DSH_PROFILE_DIR` / `DSH_HOME` / `DSH_PROFILE` environment** (only `DSH_CLIENT_VERSION`, `DSH_PRIMARY_RUNTIME`, `DSH_USER_AGENT_SUFFIX`). `ctx.profileContext.installAnchor` names the shipped `@deepseek-ai/dsh/package.json`; a bare `import('@deepseek-ai/dsh-llm-deepseek')` from a profile-installed bundle fails with `ERR_MODULE_NOT_FOUND`, while `createRequire(installAnchor).resolve(…)` + dynamic `import()` loads the host's module instance | [P1 spike report](../artifacts/dsh-ds41f-mlx-p1/report.md) |
| Attempt coordinates | `agent/request` fires per loop attempt with `turn`/`step` immediately before the loop-built stream; `assistant/attempt` (failed) and `assistant/message` (success) carry the same coordinates; `llm/retry` and `llm/retry-started` carry `retryId`, `turn` and `step`. `request/header` is a header snapshot, not a per-attempt record. `purpose: session-title` calls share the session and route but are not loop-built | P1 spike report (ordered one-to-one: 5 attempts matched, 4 retry events bound, 0 unmatched) |

Consequences:

- `pi-ai`'s `anthropic-messages` route cannot carry the reasoning controls ordinary
  MTP accepts; its image budgets are count/byte bounds.
- The direct DeepSeek adapter is the only currently verified path for
  `thinking` + `output_config.effort`, Files-API images and the official request
  extensions.
- The transport applies official extensions only through its `prepareExtensions`
  hook; constructing `DeepSeekAdapter` directly with a no-op hook keeps a local
  route free of session-log and package-inventory fields.
- **Patch arithmetic is not a helper call.** It requires applying the Runtime
  planner to the dimensions the transport actually sends. The helper return
  values alone do not produce patch counts (review item 2).
- **The client cannot see the Runtime's cache candidate or restored frontier.**
  Session identity, boot identity and prefix diffs are all insufficient to prove
  a miss (review item 1).

### 3.4 What the incident does not establish

The 2026-11-20 record shows twelve consecutive failures with distinct request ids,
`cached=0`, `stage=historical_image` and `validate_workload:79`, and it shows that
the Runtime stayed `ready`. It does **not** establish that the twelve were automatic
retries, what changed in the client history, or what error body the client saw
([incident record](incidents/2026-11-20-fresh-vision-patch-admission.md)). A log
that records per-call outcome, image arithmetic and failure class is the only way a
later occurrence becomes decidable — provided it does not overstate what it knows
about retries (review item 4).

## 4. Problem statement

1. **Budget expressiveness.** A route can bound image count, bytes or pixels; the
   Runtime charges *patches*, which depend on the planner's geometry. The incident
   case (eight 1280×720 images = 38,272 patches against 36,864) is invisible to an
   image-count limit of 600.
2. **Refusal opacity.** The error object carries code, numbers and cache outcome,
   but the shipped adapter keeps only the mapped failure code, the message and the
   HTTP status. The client therefore sees `INVALID_REQUEST` with status 400 and a
   text message; it loses the provider code as a field, the bounded numbers and
   (for a non-streaming error) the request id.
3. **No client record.** Nothing durable and content-free records per-call facts,
   so "were these retries, and what changed?" cannot be answered.
4. **No safe preemptive action.** The Runtime's remedy is "reduce the images in the
   conversation history, or start a new conversation with a text handoff". The
   Harness has a native offload mechanism, but the client cannot prove that the
   Runtime will refuse a given request: a different session may have warmed the
   same prefix. Preemptive offload can therefore destroy usable image context
   without preventing any refusal (review item 1). The safe client action today is
   to record and to surface the remedy, not to act.
5. **Route coexistence.** The official route's endpoint is a single `baseURL`;
   pointing it at the local Runtime replaces official access. A dedicated route is
   the only way to keep both.

## 5. Design

### 5.1 Architecture

```text
Agent loop (dsh-base)
  │
  ├─ ctx.llm.stream({ provider: 'ds41f-mlx', … })
  │     │
  │     └─ llm/stream waterfall
  │           ├─ [G] estimate recorder ── records only; never short-circuits
  │           └─ [P] DeepSeekAdapter ── POST {baseURL}/v1/messages  (SSE)
  │                  ├─ GET {baseURL}/v1/models   (capability probe, cached)
  │                  └─ GET {baseURL}/health      (readiness, cached)
  │
  ├─ agent/request-error waterfall ── [L] failure record (turn/step only here)
  └─ dsh-compaction-image-offload ── unused by this delivery (shipped, untouched)
```

The plugin owns no authority that the Runtime or the agent loop owns. It observes
and records. The Runtime remains the only admission authority, and the
`IMAGE_OFFLOAD_REQUIRED` recovery remains available to the Harness for other
producers — this plugin does not produce it.

### 5.2 Package and bundle layout

```text
dsh-ds41f-mlx/               # P2 source; its own repository since the split
  package.json               # name, type module, exports, dsh.bundle.patch, engines.dsh
  cordis.patch.yml           # one insert row (below)
  index.js                   # apply(ctx, config): probe, route, log, recorder
  src/anchor.js              # profileContext.installAnchor module access
  src/config.js              # defaults + explicit validation (no Schemastery export yet)
  src/constants.js           # route id, fallback context
  src/runtime-api.js         # /v1 root and /health URL arithmetic
  src/probe.js               # /v1/models and /health snapshot, lazy refresh
  src/provider.js            # [P] route registration, catalog, admission
  src/projection.js          # [L] counts, structural digest, failure class
  src/attempt-log.js         # [L] bounded JSONL ring
  src/recorder.js            # [L] per-call/attempt/retry matching
  test/*.test.js             # 68 plugin model-free tests (plus harness tests)
  README.md                  # limitations and configuration
  locale/{en,ja}.json        # P4 metadata
  docs/DETAIL{,.ja}.md, docs/preview.svg, icon.svg  # P4 detail and icon
```

```yaml
- insert:
    - id: ds41f-mlx
      name: dsh-ds41f-mlx
      config:
        runtime:
          baseURL: http://127.0.0.1:8000
        provider:
          displayName: ds41f-mlx (local)
          maxTokens: 131072
        vision:
          mode: off           # P3 implements "record"; opt-in, no offload
        log:
          enabled: true
```

The bundle inserts one row and overrides nothing: the official `llm-deepseek`
route, `llm-deepseek-account`, `agent-default-model`, `compaction-basic` and
`session-log-deepseek` settings stay user-owned. Selecting the local model is a
user action in the model selector; the plugin does not change defaults.

### 5.3 Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `runtime.baseURL` | `http://127.0.0.1:8000` | Messages root; the transport appends `/v1` (unless the path already ends with it) and `/messages` |
| `runtime.probeIntervalMs` | `15000` | cached capability/readiness TTL |
| `runtime.probeTimeoutMs` | `2000` | one probe request deadline |
| `provider.displayName` | `ds41f-mlx (local)` | selector label |
| `provider.modelId` | empty → probe | override if the Runtime reports an unexpected id |
| `provider.fallbackModelId` | `deepseek-v4.1-flash` | cold-start catalog id used only before the first successful probe; keeps the route image-capable instead of silently text-only |
| `provider.maxTokens` | `131072` | default request output value; an explicit caller `maxTokens` wins (not a cap) |
| `provider.imagePixelBudget` | unset → published grid | forwarded to the transport image target; changes sent dimensions and therefore patches |
| `provider.maxImagesPerRequest` | `600` | transport count bound; not a patch bound |
| `provider.maxInlineRequestImageBytes` | `12582912` | must leave room for context JSON within the 32 MiB body limit |
| `retry.mode` / `retry.maxRetries` / `retry.retryableCodes` | `normal` / `2` / `TRANSPORT, SERVER` | transport retry policy executed by `dsh-llm-retry`; P2 refuses `always` and any `INVALID_REQUEST` entry so a deterministic capacity refusal is never resubmitted |
| `vision.mode` | `off` | `off` or `record`; `record` requires `log.enabled: true`; **no plugin/estimator offload exists**; the adapter's own limit path remains |
| `log.enabled` | `true` | independent switch |
| `log.dir` | `$DSH_HOME/logs/ds41f-mlx` | absolute override; the installed E2E pointed it at repository evidence |
| `log.maxBytes` / `log.maxFiles` | `8 MiB` / `5` | ring bounds |
| `status.command` | `true` | register `/ds41f-mlx`; shows probe, catalog, log counters and last refusal without treating a missing streaming request id as a defect |

Every value is a plain Config field so the profile patch layer survives plugin
upgrades. P2 validates this object explicitly at activation and rejects unknown
keys. A Schemastery `Config` export and its settings form remain future work;
they are not required for P4's metadata/status exit. Secrets:
none are required; the Runtime does not authenticate loopback requests, and the
plugin sends no credential. `runtime.probeIntervalMs` is the TTL of a successful
snapshot; a failed snapshot is retried no faster than once per second (a
hardcoded floor) so a catalog consumer cannot turn a stopped Runtime into a
probe storm.

### 5.4 [P] Provider route

**Construction.** Instantiate the shipped `DeepSeekAdapter` directly and register
it with `ctx.llm.registerAdapter(['ds41f-mlx'], adapter)`:

- `options()` returns the current probe snapshot: `baseURL`, a resolved model
  catalog, `maxTokens`, image bounds and `retryPolicy`.
- `resolveAuth` returns empty headers. No `x-api-key` is needed for a loopback
  Runtime; if a deployment adds authentication later, this hook is the one place
  to add it.
- `prepareExtensions` resolves to empty fields. This is deliberate: official
  session-log and package-inventory extensions must not be attached to local
  requests, and the Runtime has no obligation to ignore unknown top-level fields.
- `resolveAttachments`, `resolveImageAccess`, `resolveUserId` and the diagnostic
  callbacks are wired from `ctx.get(...)` and `ctx.logger`; no new services.
- `admit` rejects model ids outside the catalog with `UNKNOWN_MODEL` and, when the
  last probe said the Runtime is not ready, fails fast with a `SERVER` failure
  whose message names the observed `status`.
- `discoverModels` returns the catalog so the model selector can offer the local
  route. A neutral `local` badge distinguishes it from the official route.

**Module access (P1 result).** A bare `import('@deepseek-ai/dsh-llm-deepseek')`
from a profile-installed bundle fails (`ERR_MODULE_NOT_FOUND`); the host's copy is
reached through the launcher-owned anchor:

```js
// node:module createRequire, node:path dirname/join, node:url pathToFileURL
const anchor = ctx.profileContext.installAnchor   // …/app.asar/dsh/node_modules/@deepseek-ai/dsh/package.json
const requireFromAnchor = createRequire(anchor)
const pkg = requireFromAnchor.resolve('@deepseek-ai/dsh-llm-deepseek/package.json')
const { DeepSeekAdapter } = await import(pathToFileURL(join(dirname(pkg), 'lib/index.js')))
```

The anchor import yields the **same module instance** the host uses
(`DeepSeekAdapter.prototype instanceof LlmAdapter` is true), so `LlmError` identity
and image access are preserved. `ctx.profileContext` exists only in a
dsh-launched profile; without it the plugin must fail activation with a clear
diagnostic instead of guessing a path. Do not declare the shipped packages as
dependencies: this loaded the host copy without a second installation, and the
P1 fixture confirmed the route serves conversation and title calls.

**Catalog.** One entry, derived from the probe when available; before the first
successful probe it is the configured `provider.modelId` or
`provider.fallbackModelId` with the contract context value:

| Field | Value | Note |
| --- | --- | --- |
| `id` | `/v1/models` `data[0].id` (`deepseek-v4.1-flash` today) | aliases accepted by the Runtime are not listed separately |
| `name` | `DeepSeek-V4.1-Flash (ds41f-mlx)` | selector label |
| `contextWindow` | `/v1/models` `context_length` | advertised capacity, not a qualification claim |
| `maxTokens` | `provider.maxTokens` | **default** when the request omits `maxTokens`; an explicit caller value wins (P1: session-title sent 4096 with a 256 default) |
| `inputModalities` | `['text', 'image']` | bounded Vision |
| `systemPromptUpdate` | `in-history` | same mode the official `deepseek-flash` entry declares; lets a changed system prompt be appended after cached history |
| `toolUpdate` | `addition-only` | required by the Runtime's Messages admission: `tool_addition` blocks are accepted, `tool_removal` blocks are not ([messages_admission.py](../ds41f_mlx/serving/messages_admission.py)) |

Declaring `addition-only` keeps the Harness from emitting removal notices the
Runtime would reject; `defer_loading` on tool declarations and `cache_control` on
blocks are admitted. The Runtime also tolerates the official
`dsh_plugin_packages` inventory field, but the plugin does not rely on that
tolerance: local requests carry no official extension at all.

**Capacity invariant.** The Runtime enforces `prompt + max_tokens ≤ 1,048,576`
using the **effective request value**. The configured `provider.maxTokens` is only
the default for requests that omit one; a caller-specified `maxTokens` (for
example the session-title generator's 4096) wins and is not capped by the plugin.
The plugin documents the invariant and warns when the default plus a conservative
compacted-prompt estimate cannot fit the advertised context, and it records the
effective value per attempt. Enforcing a cap would require a `llm/stream` policy
wrapper, which this revision does not propose. Configured compaction policy
remains a user concern; the plugin does not overwrite it.

**Probe.** On activation, then lazily when a catalog/readiness consumer finds the
snapshot older than `runtime.probeIntervalMs`, issue `GET /v1/models` and
`GET /health` with a 2 s deadline. There is no background poll. `/health` returns
HTTP 200 while the process is merely `alive`, so readiness is decided from
`status`/`model_ready`, not the status code. The snapshot supplies the catalog,
readiness, `vision_admission`, `context_length` and `max_output_tokens`. When the
catalog changes, emit `llm/models-updated` for the route. Probe results are logged
(see 5.6) with their own `ts` but never block a request: a stale snapshot is
better than a stopped client. The **last successful catalog** is stored
separately from the latest probe result, so one failed `/v1/models` request
cannot erase the advertised model id; dispatch starts a non-blocking
`ensureFresh('dispatch')` when the snapshot is stale. `admit` fails fast only
when a **fresh** snapshot says not-ready; a stale not-ready snapshot falls
through to the transport so a recovered Runtime is not blocked until the next
refresh.

**Retry policy.** `normal`, two retries, `TRANSPORT` and `SERVER` only. A capacity
refusal is `INVALID_REQUEST` and is never retried.

**Minimum Runtime source.** `4d4a9df`. Earlier sources name only the first
unresolved Files id, which breaks the shipped client's single stale-id retry
([stale-id record](../artifacts/stale-file-id-recovery/report.md)). The plugin
warns when the Runtime reports a source older than this, if a source identity is
published at all; otherwise the deployment documentation pins it.

### 5.5 [G] Vision estimate recorder (`vision.mode = record`)

P3 implements G as an estimate recorder. It **never calls the image-offload
executor, never short-circuits `llm/stream`, and never changes a request**. This is
a direct result of review item 1.

**Why G does not act.** The Runtime restores a pair by matching token blocks and
image identity ranges, not by Harness session id
([paired_checkpoint.py](../ds41f_mlx/serving/paired_checkpoint.py), `acquire`).
A request that is "the first of a session" or "changed its prefix" may still find a
pair published by another session, another client, or an earlier conversation with
the same images. The total of all image patches is an upper bound on fresh work,
never a proof that the Runtime will refuse:

> **Counterexample accepted by the review.** Session A processes a prefix
> containing seven of eight images. Session B then sends the same seven images plus
> a new eighth image. Session B's first request restores the seven-image prefix and
> is charged 4,784 fresh patches — far under 36,864 — so it is admitted. A
> client-side cold rule would have offloaded the oldest image permanently and
> prevented nothing.

R2 (boot identity) only says the process did not restart; it says nothing about
whether a pair exists. The only safe client action today is to record and to leave
the Runtime's refusal (and its remedy) intact.

**Step 1 — sent dimensions.** For each image occurrence in `options.messages`
(excluding `offloaded` ones), determine the dimensions the transport will send.
The transport's target is the source dimensions when the 14 px-padded grid fits
1,024 tokens; over-cap images are shrunk to the solved long edge; small images are
**not** enlarged; a configured `imagePixelBudget` replaces the grid rule. These are
the transport's rules as verified in `dsh-llm-deepseek/src/image-tokens.ts` and
`src/request-pricing.ts`.

**Step 2 — planner dimensions.** Apply the **Runtime planner** to the sent
dimensions: pad each edge to 14 px, apply the 544×544 pixel floor (the Runtime
enlarges small images; the transport does not), and shrink to the 1,024-token cap
if needed. Patches are `(plannedH / 14) · (plannedW / 14)`. Worked values:

| Source | Sent by transport | Runtime planner | Patches |
| --- | --- | --- | --- |
| 1280×720 | 1280×720 | 728×1288 | 52 × 92 = **4,784** |
| eight × 1280×720 | same | same | **38,272** |
| 1000×1000 | 1000×1000 | 1008×1008 | 72 × 72 = 5,184 |
| 300×300 | 300×300 | 546×546 (floor) | 39 × 39 = 1,521 |
| 4000×3000 | solved long edge (1512×1134) | padded from the sent version, 1512×1134 | 108 × 81 = 8,748 |

Do **not** use `deepSeekImageTokens()` as a patch count (it returns tokens) and do
**not** divide the helper's returned dimensions by 14 without the planner step
(review item 2). A1 pins the JS planner against the Runtime planner for a matrix
that includes all of the cases above and an `imagePixelBudget` variant.

**Step 3 — record.** Attach an `estimator` object to the call record:
per-occurrence sent dimensions, planned dimensions, patches and `attachmentBytes`;
total patches; image count and attachment bytes; the probe's `budgetPatches`;
tri-state `overBudget`; `unresolvedImageCount`; and `incomplete`. The call record
also carries the structural `requestShapeChanged` for conversation calls, with a
documentation note that it is neither a system-content comparison nor a cache
prediction. P3 does not emit a separate `kind: "estimate"` record. An oversized
record keeps totals and drops image detail (`imagesTruncated`,
`imageDetailsOmitted`); a record that still exceeds `maxBytes` is dropped.

**Step 4 — no action.** G always calls `next()`. If a request is refused, the
refusal is logged and the remedy is surfaced; the images remain in history.

**Deferred: automatic offload.** Not part of this delivery and not approved. It
could be designed only around a **Runtime-observable fact for the actual request**
— for example a preflight or admission probe that returns the candidate/restored
frontier and the fresh estimate, or a way for the client to see
`cache_outcome`/`candidate_frontier` before sending. Even then it would need: a
proved counterexample suite (including the cross-session case above), a per-step
cap, no removal of current-turn images, and an explicit decision that permanent
image removal is preferable to refusal plus handoff. R5 in section 6 names the
Runtime surface this would require.

**Why not `pi-ai`.** Its `anthropic-messages` route cannot express ordinary MTP
reasoning (`thinking.budget_tokens` is rejected; `output_config.effort` is not
sent), it sends inline images only, and its budget fields are count/byte bounds.
It remains the right route for other providers, not for this one.

### 5.6 [L] Content-free attempt log

One JSONL file per UTC day under `$DSH_HOME/logs/ds41f-mlx/` (absolute
`log.dir` override allowed), append-only, mode 0600 in a 0700 directory,
ring-bounded by `maxBytes` × `maxFiles`. The unsuffixed daily file is shard 0
and `-1`, `-2`, ... follow; pruning keeps the newest `maxFiles` files, and a
reopened file is checked against `maxBytes` before writing. Records are written
on best effort; a write failure is logged once and never fails a request.

**Log unit.** One record per **Harness `ctx.llm.stream` call**, finalized when its
coordinates become known. This is not the same as one HTTP request: the transport
may upload Files and may retry a stale-id 404 inside the same call, so an ordinary
call can span several HTTP requests (review item 3). The log does not claim
otherwise. P1 established the finalization path: `agent/request` supplies
`turn`/`step` per attempt, and the durable `assistant/attempt` (failed) or
`assistant/message` (success) that follows the stream confirms the coordinates.
A record whose stream is not followed by a durable attempt event within the same
step (or within a bounded timeout) is finalized with `coordinates: unknown` rather
than paired across attempts.

| Field | Type | Source / note |
| --- | --- | --- |
| `ts`, `seq` | ISO 8601, number | host clock; `seq` is the per-session **call** sequence. File order is finalization order, which can differ when an interleaved title call finalizes before a failed loop call's retry decision |
| `kind` | `call` \| `failure` \| `probe` \| `estimate` | `failure` is an attempt that never produced a stream (e.g. `admit`); `probe` records carry `ts` but no `seq`; `estimate` is P3 |
| `sessionId` | string \| null | `GenerateOptions.sessionId` (optional) |
| `loop`, `purpose` | boolean, string \| null | `isAgentLoopRequest(options)`; `purpose` distinguishes session-title/compaction calls |
| `turn`, `step` | number \| `unknown` | `agent/request` at attempt start; confirmed by the following `assistant/attempt` or `assistant/message` |
| `provider`, `model`, `effort`, `maxTokens` | string / number | request; `effectiveMaxTokens` also records the configured default when the request omitted one |
| `msgCount`, `imageCount`, `imageBytes` | numbers | request projection |
| `estimator` | `{images:[{index,sent,planned,patches,attachmentBytes}], imageCount, attachmentBytes, totalPatches, budgetPatches, overBudget, unresolvedImageCount, incomplete, imagesTruncated?, imageDetailsOmitted?}` | G when `vision.mode: record`; attached to the call record |
| `requestShapeChanged` | boolean | conversation calls when G is enabled; structural request-shape comparison, **not** system content or a cache prediction |
| `digest` | hex | normalized request-prefix digest, for later correlation only |
| `outcome` | `ok` \| `error` \| `aborted` | terminal chunk |
| `durationMs` | number | measured |
| `usage` | `{input, output, cacheRead, cacheWrite, reasoning}` | terminal usage chunk, when present |
| `failure` | `{code, status, requestId, class}` | `LlmFailure`; **requestId is optional** — available on non-2xx responses after R1 |
| `retry` | `{scheduled, started, retryId}` \| `unknown` | durable `llm/retry` / `llm/retry-started` events (P1-verified) |
| `probe` | `{status, modelReady, contextLength, patchBudget}` | `/health` + `/v1/models` at call start |
| `finalizeReason` | `assistant` \| `retry` \| `boundary` \| `non-loop` \| `timeout` \| `dispose` | why the record was written; a diagnostic, not a cache claim |

**Request id is not per-attempt (P1-confirmed).** The transport does not read
response headers on success; a short-circuit (if one existed) would have no HTTP
request at all; and a Files retry multiplies HTTP requests within one call. In the
P1 refusal case the failure carried the fake server's `X-Request-ID` (not the
separate `X-DS41F-Request-ID`), which confirms R1 as designed: the id is available
on error responses, not for every call.

**P2 implementation result (A9, 58-check isolated run).** The installed bundle
logged four loop calls at `turn 1/step 1, 1/1, 1/1, 2/1` with outcomes
`error,error,ok,ok`, request ids `p2-reqid-retry-1/2`, and retry fields
`scheduled:true/started:false → true/true → false/true → false/false`, plus the
interleaved session-title call (`loop:false`, coordinates unknown). No record was
left unmatched. `finalizeReason` values were `retry`, `retry`, `assistant`,
`assistant`.

**Only open attempts are retained (follow-up review).** `finalize()` removes the
attempt from its session state and keeps the monotonic `state.seq`; a long
conversation therefore retains only unresolved attempts, and `boundary()` no
longer scans confirmed history. With `log.enabled: false`, `index.js` registers
no `llm/stream`, `agent/request` or `session/event` listener at all.

**Pre-stream failures.** `admit` runs inside `prepareCall`, before `llm/stream`, so
no call record exists. The agent loop emits `step/end` and then `turn/end`; the
recorder keeps the pending attempt through `step/end` and writes one
`kind: "failure"` record at `turn/end` with the `agent/request` turn/step, the
mapped failure code and `retry: "unknown"`. The first P2 attempt cleared the
pending attempt on `step/end`, silently losing this record; the recorder and its
unit test were corrected.

**Attempt coordinates and retries are observable (P1 result).** Within one session
the loop is serial: `agent/request` fires per attempt immediately before the
loop-built stream, and the durable `assistant/attempt`/`assistant/message` that
follows carries the same turn/step. Retry decisions are durable events:
`llm/retry` (scheduled, binds to the attempt it follows) and `llm/retry-started`
(binds to the attempt it precedes) both carry `retryId`, `turn` and `step`. The P1
clean run matched **one-to-one in record order**: four attempts in the retried
turn plus a fifth normal turn after 500 → 500 → 200, five durable assistant events,
four retry events, and no unmatched record. `purpose` separates session-title
calls, which share the session and route but are not loop-built. Caveats: attempts
are serialized **per session**, so pending stream records must be keyed by
`sessionId` and matched once; a stream that never produces a durable attempt event
must expire as `coordinates: unknown`, not inherit another attempt's coordinates.

**Refusal class is not recoverable from the mapped failure (P1 finding).** The
adapter maps a 400 to `INVALID_REQUEST` and keeps the body `message`; the provider
code (`fresh_vision_patch_budget` etc.) lives in `error.code` and, in the P1
reproduction, was not present in the message text. The log therefore records
`INVALID_REQUEST` plus a fixed "refusal-suspect" classification derived from
status 400 or, for a streaming refusal, the frozen remedy text; it does not claim
a specific ds41f code until R3 or an adapter change preserves it. P2's fake-server
run confirms the client half: status 400, `requestId` from `X-Request-ID`, no
resubmission. Real-Runtime **non-2xx** correlation waits for R1 (P5); the
streaming A5(c) refusal is outside that correlation by construction.

**Never stored:** prompts, message text, image bytes or digests, tool names or
output, headers, credentials, file-system paths, request bodies. Dimensions,
counts and fixed classifications are not content. The Runtime's own failure record
keeps the authoritative `error.capacity` numbers; the client log keeps its own
estimate and the refusal class.

**Privacy.** Local only. No upload path exists in the plugin. The file never
leaves `$DSH_HOME` unless the operator copies it; a future export is a separate
decision.

### 5.7 Status and handoff (P4 implemented)

- `/ds41f-mlx` (Host command registry) prints: readiness and `model_ready`, the
  reported model id, advertised context and fresh-patch budget, the last probe
  time, process-local counters **since activation**, the age of the last refusal,
  and the most recent estimate totals. `last refusal: none` after a restart means
  no refusal was observed **since this activation**; it does not assert that the
  retained JSONL has no refusal. The output says so explicitly.
- Handoff: when a refusal is present, the command offers the documented remedy:
  start a new conversation with a text handoff and point at the retained
  conversation. The command does **not** create or seed a session; that remains
  unverified/out of scope.
- A model-facing `ds41f_status` tool is deliberately not proposed. The model can
  already run `curl` if it needs the probe; the operator is the audience.

### P3 close-out review (2026-11-29)

The P3 review accepted the record-only estimator and asked for three reporting
corrections, applied here:

1. R1 is explicitly **non-2xx only**; the A5(c) streaming SSE refusal has no
   client status or request id, and that absence is not a log defect. P4's status
   surface must show "not available (streaming refusal)", never "missing".
2. The A5(c) harness check was hardened to diff Runtime `failures` before/after
   the cold request and require the exact
   `fresh_vision_patch_budget`/`covered_images=0`/`fresh_patches=38,272`/
   `patch_budget=36,864`/`no_candidate` record; it counts the cold session's
   `image/offload` events instead of searching the whole log. A saved-run strict
   verification is retained; no model rerun was performed.
3. A5(d)'s verified range is a **different initial system prompt accepted**. A
   mid-history `systemPromptUpdate: in-history` change was not exercised in P3;
   it and A5(e) later passed in the
   [A5(e) report](../artifacts/dsh-ds41f-mlx-a5e/report.md).

### P4 implementation (2026-11-29)

| Item | Result |
| --- | --- |
| Metadata | `locale/en.json` and `locale/ja.json` with localized `meta.title`, a functionality/usage/limitations `meta.description`, and `meta.detail` |
| Detail page | `docs/DETAIL.md` and `docs/DETAIL.ja.md`, each exactly one image line, sharing the text-free `docs/preview.svg` (640×300) |
| Icon | original 36×36 `icon.svg`; no text, script, style, image or foreignObject |
| Packaging | `./locale/*.json` and `./icon` exports; `files` includes `locale/*.json`, `docs`, `icon.svg` |
| Status command | `/ds41f-mlx` registered on the command service when `status.command: true`; prints endpoint, readiness/probe age, model/context/patch budget, since-activation counters, last call/estimate, last refusal with age and handoff reminder, last failure when distinct, and estimator-scoped offload state |
| Refusal id wording | absent request id is printed as "not available (streaming SSE refusal; R1 covers non-2xx responses only)", never "missing" |
| Verification | disposable p2test, separate `dsh web`, fake `/health` + `/v1/models`: 19 checks / 0 failures; 74 unit/harness tests and 3 saved-A5 regressions |
| Review corrections | Locale network scope; `budgetPatches` persisted through `AttemptLog.stats()`; `lastFailure` separated from `lastRefusal`; estimator-scoped offload wording; 3 saved-A5 regressions |
| Limits | Plugin Manager browser rendering (row, detail page, icon in light/dark) was not visually verified; no desktop install. A5(e)/mid-history were verified separately |

### P5 implementation (2026-11-29)

| Item | Result |
| --- | --- |
| Id source | `LocalBoundary` assigns `ds41f.diagnostic_id` at ordinary ingress; it is the same id used by `Projection.begin`/failure records |
| Non-2xx responses | Central response-start injection adds `X-Request-ID` for every ordinary status ≥ 400; individual handlers remain defense in depth |
| Unhandled 500 | Generic ordinary `Exception` handler adds the ingress id to framework-generated 500 responses outside the boundary |
| Health 503 and other explicit errors | Covered by central response-start injection, with or without a Projection failure |
| Boundary denials | Early host/path/query/content-type/body-limit denials add the header when an id exists |
| Success/stream | No `X-Request-ID` on 2xx; `X-DS41F-Request-ID` stays on the SSE stream; R1 does not cover 200-then-SSE refusal |
| Model-free tests | 5 request-id tests (including unhandled 500 and health 503); 27 R1-related Runtime tests pass |
| Real E2E | Installed Flash-1017, 8-image preparation 400; plugin-log requestId equals Runtime failure `request_id` (`41520cba29644820a34b075488a95c0e`); 8 checks, 0 failures. Header-only additions were deployed after this run without a model restart |
| Deployment | Installed `server.py`/`mtp_public.py` hashes equal repository source; originals retained in P5 evidence; Runtime stopped after the check |
| Scope | R1 only; R2/R3/R4 not accepted; provider refusal code remains R3 work |

### A5(e) and mid-history system update (2026-11-29)

One real Flash-1017 session, text-only:

1. turn 1 completed;
2. after turn 1, a new `a5e_probe` tool and a scoped system-prompt section were
   registered;
3. turn 2 asked the model to call the tool; the tool executed and the final step
   completed.

Result: 2 turns, 3 requests (turn 1; turn 2 tool call; turn 2 final), one tool
result, system chars 2,752→2,828, no retry, no offload — **7 checks / 0 failures**.
This is a **simultaneous-change continuation** feature test: the checks count a
tool result and compare Harness-side system chars; they do not assert the
executed tool's name or the wire type/order of `tool_addition`/system-update
blocks. The catalog pins `toolUpdate: addition-only` and
`systemPromptUpdate: in-history`; arbitrary tool removal/replacement remains out
of scope. Wire-contract guarantees would need a fake-server block-type/order
regression. Evidence: [A5(e) report](../artifacts/dsh-ds41f-mlx-a5e/report.md).

**R3 decision: defer.** R3 is refusal-reason visibility, not an SSE request-id
mechanism. R1 already correlates non-2xx responses by request id, and the Runtime
failure record carries the provider stage. The record-only client makes no
decision from the refusal code; R3 would add protocol/parse surface without a
current consumer. Revisit if a later phase needs provider-specific codes/capacity
in the client log or a different refusal action.

## 6. Runtime prerequisites

| ID | Change | Why | Size / risk |
| --- | --- | --- | --- |
| **R1 (required for non-2xx refusal correlation)** | Emit `X-Request-ID` on **HTTP error responses** (non-2xx, including the 400 refusal); keep `X-DS41F-Request-ID` on streams | The shipped adapter already reads `request-id` / `x-request-id` / `x-deepseek-request-id` when it converts a non-2xx body. **P1 verified this end to end with a fake 400**: the failure carried the `X-Request-ID` value and ignored `X-DS41F-Request-ID`. Success streams do not read headers, and an SSE capacity refusal starts with HTTP 200, so R1 **cannot** correlate that path. **P5 implemented and installed:** the runtime sends the same id as its Projection failure on non-2xx; a real image preparation 400 matched the plugin log. It is not an every-attempt id | small; header-only, content-free |
| R2 (diagnostic) | Add a boot identity to `/health` (`started_at`, `pid`, or `boot_id`) | Distinguishes a restart from a probe gap; Files ids are process-local. It does **not** prove a cache miss and does not enable offload | small; content-free |
| R3 (recommended) | Include bounded capacity numbers **and the refusal code** in the refusal message, or preserve `error.code`/`error.capacity` on the failure | P1 showed the mapped failure is only `INVALID_REQUEST`; the provider code and numbers are not recoverable from it. R3 is the only way to record the specific ds41f refusal class and its numbers client-side without a DSH adapter change | small; must stay content-free |
| R4 (optional) | Publish the planner coefficients in `/v1/models` (`patch_size`, `downsample_ratio`, `max_n_token`, `min_pixels`) | Detects planner drift between the JS port and the Runtime; A1 is the alternative | tiny |
| R5 (only if automatic offload is later approved) | A Runtime surface that returns, for a specific pending request, the candidate/restored frontier and the fresh-work estimate (or an equivalent preflight verdict) | A client-side proof of cold does not exist (review item 1); only the Runtime can say "this request will be refused" | protocol design; separate decision |

R1 is the prerequisite for **non-2xx** refusal correlation only (P1-verified). It
does not cover the streaming SSE refusal; the client records that refusal without
a status or request id and does not treat the absence as a defect. R3 is now
recommended rather than optional: without it the log cannot name the refusal code.
R2/R4 are diagnostics. R5 is the precondition for revisiting automatic offload,
not part of the plan.

## 7. Alternatives considered

| Option | Pros | Cons | Verdict |
| --- | --- | --- | --- |
| A. Configuration only: point the official `llm-deepseek` `baseURL` at the Runtime | no code, no package | official route replaced; no log/estimator; model identity becomes local | acceptable fallback and first P0 spike |
| B. `pi-ai` hand-declared `anthropic-messages` route | coexistence, custom models | reasoning incompatibility, inline images only, no patch budget | rejected |
| C. Fork or reimplement the Messages transport inside the plugin | full control of failure fields and headers | duplicates verified wire semantics, Files recovery, replay and extensions; large maintenance | rejected |
| D. This design: dedicated route from the shipped transport + estimate recorder + log | coexistence, verified wire path, no unsafe action | depends on shipped exports; no preemptive recovery | proposed and approved for P0/P1 |
| E. Runtime preflight endpoint returning the exact fresh-patch estimate and cache candidate | authoritative; the only route to safe preemption | new protocol surface; scheduler knowledge in an API; separate decision | deferred; precondition R5 for any future offload |

## 8. Security and privacy

- Default endpoint is loopback. The Runtime supports explicitly trusted private-LAN
  access; the plugin may target such a URL but logs a warning at activation.
- No credential is sent. If one becomes necessary, `resolveAuth` is the only place
  it is added, and it is never logged.
- Only the configured `baseURL` receives data. The plugin has no other network
  path; there is no telemetry and no log upload.
- The attempt log stores counts, dimensions, identifiers and fixed classifications
  only; the privacy rules in 5.6 are part of acceptance, not policy prose.
- Log directory 0700, files 0600, bounded by rotation. A full disk drops records,
  not requests.
- Dependency surface: Node built-ins plus the shipped DSH packages; no new network
  or native dependency. `engines.dsh` pins the tested minor line.

## 9. Failure modes and recovery

| Condition | Behavior |
| --- | --- |
| Runtime not running | adapter transport failure (`TRANSPORT`), bounded retries, clear message; probe logs the failure |
| Runtime `alive` but not `ready` | `admit` fails fast with the observed status; no long hang |
| Probe stale but Runtime healthy | request proceeds; the probe refreshes on the next interval |
| Files ids stale after restart | the shipped adapter's single stale-id retry plus the Runtime's aggregate `file_not_found` (4d4a9df) recover within the same call |
| Capacity refusal, non-2xx | no automatic retry; message rendered; log records the mapped code (`INVALID_REQUEST`), status and, after R1, requestId; the estimator records its arithmetic; the specific ds41f refusal class awaits R3 |
| Capacity refusal, streaming SSE | status and requestId are absent by construction (HTTP 200, SSE error event); no retry; remedy recorded; the Runtime's own failure record carries the refusal code and numbers; this path is not R1-correlated |
| Cross-session warm prefix | the estimator records; nothing is offloaded; the Runtime restores what it can |
| Estimator disagrees with the Runtime | A1 pins the arithmetic; A5 compares a real refusal's client estimate with the Runtime's failure record for the same refusal (operator read) |
| Log write failure | dropped, warned once, never blocks |
| Plugin unload / HMR | every listener and the route registration are effects owned by the plugin context |
| DSH upgrade changes the transport exports | activation fails loudly with a version diagnostic instead of running half-wired |

## 10. Acceptance criteria

Model-free and fake-server tests run in the plugin repository; the real-model
tests run against the installed Runtime on the reference host.

| ID | Test | Pass condition |
| --- | --- | --- |
| A1 | Planner parity (JS port vs Python `plan_image_grid`) | for 1280×720 (planned 728×1288 → 4,784), 1000×1000 (5,184), 300×300 (floor → 1,521), an over-cap 4000×3000 case and an `imagePixelBudget` case: the JS planner matches the Runtime planner exactly; the estimator is never compared against `deepSeekImageTokens()`. **P3: 10/10 fixture cases PASS.** |
| A2 | Provider route against a fake Messages server | anchor import loads the host's transport (bare import fails; `instanceof LlmAdapter` true); catalog comes from `/v1/models`; `admit` rejects unknown ids; wire request carries `thinking`/`output_config`; no official extension fields; empty auth; a transient `/v1/models` failure keeps the last advertised id and dispatch succeeds |
| A3 | Refusal observability (scoped) | a real non-2xx 400 body produces a log record with mapped `code`, `status`, `requestId` (after R1) and no retry; streaming SSE refusals have no status/requestId and are recorded that way, not as defects; no provider resubmission; a configuration with `retry.mode: always` or `INVALID_REQUEST` in `retryableCodes` is refused at activation |
| A4 | Estimator is inert | with `vision.mode: record`, no `IMAGE_OFFLOAD_REQUIRED` is ever produced, no `image/offload` is recorded, and the request is delegated unchanged; the cross-session warm case records an over-budget total but performs no action. **P3: unit tests PASS for 8×1280×720 = 38,272 over-budget with unchanged chunks; the real-Runtime cross-session case passed in A5.** |
| A5 | Real Runtime E2E | (a) warm same-session follow-up shows `cacheReadTokens > 0` and no offload; (b) cross-session seven-plus-one is admitted with only the new image fresh, and the estimator records the total without acting; (c) cold eight-image refusal is unchanged and carries the remedy; (d) a changed system prompt is accepted, with the system-length difference verified separately and the structural shape change recorded on an ordinary history change (not credited to the system change); (e) a mid-session tool addition completes with `toolUpdate: addition-only`. **P3: A5(a-d) PASS, 19 checks. A5(e) and mid-history system updates PASS separately as a simultaneous-change feature E2E: 7 checks, one tool result (name not asserted), 2,752→2,828 Harness chars; wire block type/order not asserted (see [A5(e) report](../artifacts/dsh-ds41f-mlx-a5e/report.md)).** |
| A6 | Log privacy and coordinates | a canary prompt/image/tool output never appears; loop calls carry `turn`/`step`, retries carry `llm/retry*` coordinates, and a stream without a durable attempt event expires as `coordinates: unknown`; rotation keeps the newest shard, rechecks `maxBytes` on reopen, and file mode is 0600; a disabled log registers no observer |
| A7 | Degradation | Runtime stopped → bounded failure, no crash, no retry storm; `/health` alive-not-ready → clear message |
| A8 | DSH upgrade smoke | the bundle loads, the route registers, and A2/A3 pass on the next DSH patch release |
| A9 | Attempt/retry pairing (P1 regression) | with a fake 500→500→200 route followed by a second normal turn, ordered single-use matching binds each attempt to exactly one stream and one `assistant/attempt`/`assistant/message` at the same turn/step; `llm/retry` binds to the failed attempt it follows and `llm/retry-started` to the retry it precedes; the second turn has no retry events; a session-title call is excluded by `purpose`; no record is left unmatched |

**P2 evidence (2026-11-29, after follow-up review).** A2 (21 checks), A3 (7),
A6 (9), A7 (12) and A9 (9) pass in an isolated `p2test` profile against a fake
Messages Runtime
(`failures: 0`, [P2 report](../artifacts/dsh-ds41f-mlx-p2/report.md)). A3 is the
client half: the fake server emits `X-Request-ID`; P5 subsequently verified
real-Runtime **non-2xx** correlation end to end. Streaming SSE refusals have no id
and remain outside R1. A1/A4 belong to P3. A8 is a future DSH
upgrade check. P3 evidence: A1 10/10 planner cases and A4 inert tests PASS; a
record-mode isolated run still passes the P2 58 checks and writes estimator
fields. A5 real-Runtime (a-d) passes 19 checks; image counting/content exclusion
and the planner are also unit-tested.

## 11. Delivery plan

| Phase | Deliverable | Exit condition | Effort |
| --- | --- | --- | --- |
| P0 | No code: point the official route's `baseURL` at the Runtime in a scratch profile | catalog, thinking, Files images and a normal turn verified against 4d4a9df | 0.5 day |
| P1 | Import spike + observability spike (done 2026-11-28) | **Complete.** Bare import fails; `ctx.profileContext.installAnchor` reaches the host's transport; route registration and a fake-400 failure verified; `agent/request` + `assistant/*` + `llm/retry*` pair every loop attempt; report: [P1 spike](../artifacts/dsh-ds41f-mlx-p1/report.md) | done |
| P2 | Bundle skeleton, `[P]` route, probe, `[L]` log (done 2026-11-29) | **Complete after follow-up review.** A2/A3/A6/A7/A9 pass in an isolated fake-server run (58 checks, 0 failures); 52 model-free tests pass; report: [P2](../artifacts/dsh-ds41f-mlx-p2/report.md) | done |
| P3 | `[G]` estimate recorder (`vision.mode: record`) | **Complete.** A1/A4 model-free PASS; A5(a-d) real Flash-1017 PASS (19 checks); A5(e)/mid-history PASS separately (7 checks); **no offload path exists** | done |
| P4 | Metadata, locales, detail page, icon; `/ds41f-mlx` status | **Implementation complete.** Installed command/resources verified 19 checks; rendered Plugin Manager display remains for a browser-capable session; no desktop install | done |
| P5 | Runtime R1 (and R3/R2/R4 if accepted) | **Complete for R1.** All ordinary non-2xx responses, including framework 500s and `/health` 503, carry `X-Request-ID`; installed Flash-1017 400 matched the plugin-log id (8 checks); 27 R1 tests pass. R3 is deferred; R2/R4 untouched; streaming SSE refusals remain outside R1 | done |

P0/P1 are approved by the external review; P1–P5 implementations and A5(e) are
complete. P4's rendered Plugin Manager display and P5's streaming-SSE correlation
are explicitly unverified/out of scope. R3 is deferred. Automatic offload is not
in this plan; it would require R5 and a new review.

The first P2 installed attempt used the desktop profile and crashed the Host three
times: the disposable harness's SSE handler referenced an out-of-scope variable and
its async rejection escaped to the Host. The production bundle was not named in a
crash log, and the plugin's own listeners contain their failures. The harness was
fixed and unit-tested, and verification moved to a separate `p2test` process. The
user disabled the plugin after the crash; the desktop bundle and its local links
were then removed. The desktop profile's package/lock/workspace hashes match the
pre-P2 snapshot; `cordis.patch.yml` differs because the disable rewrote it and no
longer names ds41f. The fixture failure is recorded in full in the P2 report.

## 12. Risks and open technical items

1. **Shipped-package import (resolved by P1).** A bare import fails from a
   profile-installed bundle; `ctx.profileContext.installAnchor` + `createRequire` +
   dynamic import loads the host's copy and the route works. The plugin must fail
   activation when `profileContext` is absent instead of guessing a path. The
   cross-copy variant (declaring a dependency on shipped packages) was not tested
   and is not part of the design. Residual risk is version coupling to the shipped
   exports, bounded by `engines.dsh` and A8.
2. **No client proof of cold.** Accepted; G is record-only. Any future preemption
   needs R5 and a new decision. The cross-session counterexample is part of the
   acceptance suite, not an edge case.
3. **Planner drift.** A1 pins the JS planner against the Runtime. R4 would expose
   drift earlier; the estimator's value is only as good as this parity.
4. **Coordinates and retries (P1/P2-resolved, ordered).** `agent/request` + the
   durable `assistant/*` event + `llm/retry*` give attempt coordinates and retry
   decisions. The matcher is ordered and single-use per session; P2's installed
   A2/A9 run confirms five calls over four attempts and a second turn with no
   retry. Residual cases: a stream with no durable attempt event expires as
   `unknown`, and concurrent sessions require keying by `sessionId`. Request ids
   remain error-response only; success ids would need an adapter change.
5. **Refusal class (P1 finding).** The mapped failure is only `INVALID_REQUEST`;
   the provider code is not in the message. Until R3 or an adapter change, the log
   records a fixed "refusal-suspect" class, not `fresh_vision_patch_budget` etc.
6. **Upstream export stability.** The design depends on package exports that are
   documented but not a stability guarantee. `engines.dsh` plus A8 bound the risk.
7. **Context invariant and compaction.** The plugin documents
   `prompt + max_tokens ≤ 1,048,576`; it does not own compaction. A user setting
   that violates the invariant still produces a Runtime `context_capacity_exhausted`
   refusal, logged like any other.
8. **Model identity and aliasing.** The catalog follows `/v1/models`; a reinstall
   that changes the reported id would change the selector entry. The config
   override exists for that case.
9. **Product surface.** Locale/detail/icon, command naming and whether a settings
   page is warranted are open; P4 is intentionally small.
10. **Host test-fixture containment (new, 2026-11-29).** A disposable fixture ran
    an HTTP server inside the Host. Its SSE handler had a scope error and the
    async handler rejection exited the Host (`dsh: fatal load failure`). Test
    fixtures must contain every async callback; installed-phase verification must
    run in a disposable profile/process, not the user's desktop app. The harness
    now has four fake-server unit tests.
11. **Probe demand and GUI catalog polling.** The installed environment calls
    `listModels` for the selector; a stopped Runtime would otherwise be probed
    twice per catalog call. P2 uses a 1 s failed-probe retry floor. Whether this
    belongs in config is open (report Q3).

## 13. Remaining review questions

1. For the deferred automatic offload, what Runtime-observable fact would be
   sufficient (candidate/restored frontier, `cache_outcome`, a preflight verdict),
   and is R5 the right shape for it?
2. Should R3 be required before P5 so the log can name the ds41f refusal code and
   its bounded numbers? P2 shipped without it: the log keeps status 400,
   `refusal-suspect` and the request id, and does not claim the provider code.
3. Should the estimator ship enabled as `record` by default, or stay `off` until
   an operator turns it on?
4. Is error-response-only request-id correlation enough (P1 confirmed the
   mechanism), or should a small adapter change retain the streaming
   `X-DS41F-Request-ID` for successful calls as well?
5. Are R2 and R4 worth the Runtime change on their own (restart diagnosis and
   planner-drift detection)?
6. Is `toolUpdate: addition-only` verified enough by A5(e), or should mid-session
   tool additions get a dedicated real-model test before a model-backed run?
7. Package identity and distribution: `dsh-ds41f-mlx` unscoped for local
   installation, or a scoped registry package. **Settled after this draft:** the
   bundle moved to its own repository,
   [github.com/kiojuvr/dsh-ds41f-mlx](https://github.com/kiojuvr/dsh-ds41f-mlx),
   and is installed with `dsh plugin --profile <profile> add
   github:kiojuvr/dsh-ds41f-mlx`.
8. Must one plugin support both package-fixed variants (`flash` and `flash-1017`)
   and multiple installations by endpoint, or is one Runtime per profile the
   contract?
9. Is the refusal handoff guidance (status command pointing at the retained
   conversation) sufficient, or should the plugin attempt session creation and
   summary seeding in a later phase?
10. Should the plugin enforce a `maxTokens` cap with an `llm/stream` policy wrapper
    (applying the cap even to caller-specified values), or keep the adapter's
    default semantics and document the effective-request invariant?
11. Should every installed-phase verification be required to run in a disposable
    profile/process? The P2 desktop crash came from a fixture defect, not the
    bundle, but it still exited the user's Host.
12. Is `provider.fallbackModelId` the right way to keep image capability before
    the first successful probe, or should admission fail until a probe succeeds?
    Should the 1 s failed-probe floor become a config field?
13. P3/P4/P5 are implemented, A5(e)/mid-history pass, and R3 is deferred. Should
    the next work be only the browser-rendered Plugin Manager check, or is a new
    phase (refusal-code UI, tool removal, other) wanted?

## 14. References

Runtime and incident:

- [Fresh Vision patch-admission incident](incidents/2026-11-20-fresh-vision-patch-admission.md)
- [Capabilities](capabilities.md), [Files bounds](harness-image-files.md),
  [ordinary API boundary](ordinary-api-boundary.md),
  [ordinary MTP serving](mtp-production-serving.md)
- [Runtime admission](runtime-admission.md), [verification](verification.md)
- [Harness Files compatibility](flash-1017-harness-files-compatibility.md)
- [Implementation policy](implementation-plan.md)
- Deployment evidence: [f2233ae image E2E](../artifacts/production-fresh-vision-f2233ae/report.md),
  [4d4a9df promotion](../artifacts/production-4d4a9df/report.md),
  [stale Files-id recovery](../artifacts/stale-file-id-recovery/report.md),
  [Harness rc.1 compatibility](../artifacts/harness-rc1-compatibility/report.md)
- Client-side spike: [P1 import/observability report](../artifacts/dsh-ds41f-mlx-p1/report.md)
  and the disposable fixture `artifacts/dsh-ds41f-mlx-p1/spike-plugin/`
- P2 implementation: [bundle source](https://github.com/kiojuvr/dsh-ds41f-mlx/blob/main/index.js),
  [P2 report](../artifacts/dsh-ds41f-mlx-p2/report.md), [fake-server harness](../artifacts/dsh-ds41f-mlx-p2/harness-plugin/index.js)
- P2 crash incident (fixture defect, not the bundle):
  [crash evidence](../artifacts/dsh-ds41f-mlx-p2/evidence/incident-crash-20261129/)
- P3 implementation: [planner](https://github.com/kiojuvr/dsh-ds41f-mlx/blob/main/src/grid.js),
  [estimator](https://github.com/kiojuvr/dsh-ds41f-mlx/blob/main/src/estimate.js),
  [P3 report](../artifacts/dsh-ds41f-mlx-p3/report.md),
  [A1 fixture generator](../tools/generate_dsh_ds41f_mlx_grid_fixture.py)

Harness implementation references (installed 0.2.2-rc.5, read-only):

- `@deepseek-ai/dsh-llm`: `src/index.ts` (`llm/stream` waterfall, adapter
  registry), `src/types.ts` (request/chunk/failure vocabulary), `src/error.ts`
- `@deepseek-ai/dsh-agent`: `src/runtime-types.ts` (`agent/request-error`)
- `@deepseek-ai/dsh-llm-deepseek`: `src/index.ts` (exports), `src/host.ts`
  (provider registration), `src/adapter.ts` (fetch line 142, non-2xx line 155,
  internal Files retry line 162), `src/serialize.ts`, `src/transport.ts`
  (error mapping), `src/image-tokens.ts` (`deepSeekRequestImageDimensions`
  line 132, `deepSeekImageTokens` line 147), `src/request-files.ts`
  (`retry` line 135), `src/defaults.ts`, `src/config.ts`
- `@deepseek-ai/dsh-compaction-image-offload`: `README.md` (recovery and
  selection contract)
- `@deepseek-ai/dsh-llm-retry`: `README.md` (retry boundary)
- `@deepseek-ai/dsh-base`: `cordis.patch.yml` (mounted retry/offload rows)

Runtime implementation references:

- [paired_checkpoint.py](../ds41f_mlx/serving/paired_checkpoint.py)
  (`acquire` line 240; `get_computed_blocks` with image ranges line 250)
- [capacity.py](../ds41f_mlx/serving/capacity.py),
  [capacity_rejection.py](../ds41f_mlx/capacity_rejection.py),
  [multimodal.py](../ds41f_mlx/runtime/multimodal.py),
  [processing.py](../ds41f_mlx/model_execution/processing.py),
  [config.py](../ds41f_mlx/model_execution/config.py),
  [server.py](../ds41f_mlx/serving/server.py),
  [production_mtp.py](../ds41f_mlx/serving/production_mtp.py),
  [messages_admission.py](../ds41f_mlx/serving/messages_admission.py)
