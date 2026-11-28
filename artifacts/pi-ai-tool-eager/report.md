# pi-ai `eager_input_streaming` tool marker: bounded no-op admission

**Scope: checkout fix and model-free verification; no deployment, restart or
production request.** The finding `fnd_0mx00akl2hyd1atzn` said the shipped pi-ai
Messages transport still cannot stream a transcript that declares tools: every
tool declaration carries `eager_input_streaming: true`, which Messages admission
rejected as an unsupported field. This record admits the documented boolean as a
validated no-op, proves conversion and rendering are unchanged, and drives the
shipped client past the field error to the Runtime's normal actionable refusal.

Environment: macOS 26.5.2, Apple M3 Ultra 512 GiB. Checkout
`/Volumes/SDXC-512/ds41f-mlx` at **`a895195`** (on top of `6801ffc` and `3ba6da5`)
with this change; installed Runtime `/Volumes/SDXC-512/ds41f-1017` (source
**`f2233ae`**, not changed here). Shipped DSH client **0.2.2-rc.5**, pi-ai
**1.3.0**, `@anthropic-ai/sdk` **0.129.0**, Node 24.5.0.

## 1. Cause

pi-ai's Anthropic Messages transport adds `eager_input_streaming: true` to every
tool declaration by default:

| Location | Content |
|---|---|
| `pi-ai/dist/api/anthropic-messages.js:142` | `supportsEagerToolInputStreaming: model.compat?.supportsEagerToolInputStreaming ?? true` |
| same, `:1324` | `...(supportsEagerToolInputStreaming ? { eager_input_streaming: true } : {})` inside `convertTools` |

The shipped envelope was captured live in
[`../pi-ai-cache-control/tool-request-body.json`](../pi-ai-cache-control/tool-request-body.json)
([`probe-tools.mjs`](../pi-ai-cache-control/probe-tools.mjs)): the request line is
`POST /v1/messages?beta=true` and the tool is
`{name, description, eager_input_streaming: true, input_schema, cache_control}`.
Messages admission allowlisted each tool's field set, so the request failed during
preparation with `unsupported Messages fields: eager_input_streaming`
([`../pi-ai-cache-control/tool-admission-rejection.txt`](../pi-ai-cache-control/tool-admission-rejection.txt)).

## 2. Change

`ds41f_mlx/serving/messages_admission.py` adds `eager_input_streaming(value)`:
only a JSON boolean is admitted (`true` or `false`); every non-boolean value
rejects. The field is admitted on every tool declaration, then ignored by
conversion.

The marker is a no-op rather than a negotiated behavior because the Runtime's
native Messages generator already emits tool_use input as fragmented
`input_json_delta` events (`docs/deepinfer-development.md`, native Messages
semantic ownership); pi-ai consumes those events through its normal
`partialJson` accumulation. The marker asks the server to stream input JSON
early instead of buffering it, it is not model input, and it neither selects a
different wire contract nor promises one. A non-boolean value still fails closed
so an unsupported streaming control cannot be claimed silently.

Docs: [capabilities](../../docs/capabilities.md#deepinfer-current-implementation),
[ordinary API boundary](../../docs/ordinary-api-boundary.md#ds41f-owned-constraints-and-rationale).

Tests: [`tests/test_messages_tool_eager_input_streaming.py`](../../tests/test_messages_tool_eager_input_streaming.py)
(17 tests): the exact shipped field set is admitted; native token ids and the
rendered prompt are byte-identical with and without the marker; both booleans are
admitted; integers, floats, strings, `null`, dicts and lists reject; unknown tool
fields still reject; a malformed `cache_control` still rejects alongside the
marker; the marker does not appear in the rendered prompt; and full HTTP ingress
admits the tool-carrying request while rejecting a string value with 400.

## 3. Verification

### Conversion and focused suites

```
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest \
  tests/test_messages_tool_eager_input_streaming.py \
  tests/test_messages_cache_control.py tests/test_recipe02_messages_serving.py \
  tests/test_recipe02_all_deferred.py tests/test_image_files.py \
  tests/test_http_encoded_soft_caps.py tests/test_files_quota_recovery.py \
  tests/test_m41_profile.py tests/test_ordinary_text_parts.py -q
# 377 passed
```

The exact captured shipped body
([`tool-request-body.json`](../pi-ai-cache-control/tool-request-body.json)) now
converts through `convert_messages` without error; before the change the same body
raised `ValueError: unsupported Messages fields: eager_input_streaming`.

### Shipped client against the real delivery path

One model-free ordinary server ran the **real** Scheduler, retirement, failure
record and HTTP/SSE delivery code from this checkout with native load/start/settle
stubbed ([`../deployed-client-verification/harness/server.py`](../deployed-client-verification/harness/server.py),
port 18612). The shipped pi-ai stream and `messages.create` were driven with a
`globalThis.fetch` wrapper that records the actual request line and JSON body
without modifying the client ([`capture.mjs`](capture.mjs)). The pi-ai transcript
is the prior 8-image fixture plus one tool declaration
([`context-tools.json`](context-tools.json));
the non-stream request is the harness `params.json` plus the same tool. Both
requests therefore carry `eager_input_streaming: true`.

| Run | Request | Before (HEAD `a895195`) | After |
|---|---|---|---|
| pi-ai stream | `POST /v1/messages?beta=true`, 47,597 bytes, `tool_count=1` | 400 `unsupported Messages fields: eager_input_streaming`, events `["error"]` | HTTP 200 SSE; error event `fresh_vision_patch_budget` (8 images / 38,272 patches / budget 36,864) |
| `messages.create` | `POST /v1/messages`, 47,419 bytes, `tool_count=1` | 400 same field error | HTTP 400 `fresh_vision_patch_budget` with the remedy |

The captured request bodies are identical before and after apart from the status:
the same `?beta=true` request line and the same tool object
`{name, description, eager_input_streaming: true, input_schema, cache_control}`.
The server logs make the same distinction: before, a `preparation`-stage
`ValueError` in `messages_admission.fields`; after, `fresh_vision_workload` /
`validate_workload` / `fresh_vision_patch_budget` with
`cache_outcome=no_candidate`. Each run made exactly one stream and one non-stream
request; no retry occurred.

Raw: [`client-before.json`](client-before.json), [`client-after.json`](client-after.json),
[`fetch-capture-before.jsonl`](fetch-capture-before.jsonl),
[`fetch-capture-after.jsonl`](fetch-capture-after.jsonl),
[`requests-before.jsonl`](requests-before.jsonl),
[`requests-after.jsonl`](requests-after.jsonl),
[`server-before.log`](server-before.log), [`server-after.log`](server-after.log).

## 4. What this establishes and does not

- Establishes: the standard boolean `eager_input_streaming` tool marker is
  admitted without changing the converted prompt in the placement pi-ai uses
  today; a non-boolean streaming control still fails closed; a tool-carrying pi-ai
  beta stream now passes ingress and Messages admission and receives the
  Runtime's normal actionable capacity refusal instead of a spurious field error.
- Does **not** establish: that a pi-ai tool-calling turn completes. The fixture is
  over the fresh-Vision budget by design, no model was loaded, and no
  `input_json_delta` fragment was observed from a real generation in this capture.
  Successful tool execution remains to be verified with a loaded model under the
  ordinary budget.
- Does **not** deploy: installed `f2233ae` still rejects the `?beta=true` marker,
  `cache_control` and `eager_input_streaming` (its tool allowlist is
  `name description input_schema defer_loading`). Deployment requires a new
  package and a Runtime restart, which clears the in-memory Files store; that
  remains an explicit deployment decision outside this record and interacts with
  `fnd_0mwzybjen3r0zzhq6`.

## Reproduce

```sh
PYTHON=/Volumes/SDXC-512/ds41f-1017/bin/python
CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
cd /Volumes/SDXC-512/ds41f-mlx
$PYTHON -m pytest tests/test_messages_tool_eager_input_streaming.py -q
DS41F_CHECKPOINT=$CHECKPOINT $PYTHON \
  artifacts/deployed-client-verification/harness/server.py \
  --checkout $PWD --port 18612 --log artifacts/pi-ai-tool-eager/requests-after.jsonl
node artifacts/pi-ai-tool-eager/capture.mjs 18612 > artifacts/pi-ai-tool-eager/client-after.json
```

The client tree is the read-only extraction under
[`../deployed-client-verification/harness/site/`](../deployed-client-verification/harness/site/);
`capture.mjs` writes its request capture beside itself. Replace the checkout with a
tree before this change to reproduce the 400.
