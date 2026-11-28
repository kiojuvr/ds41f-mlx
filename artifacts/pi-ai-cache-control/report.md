# pi-ai Messages prompt-cache breakpoints: bounded no-op admission

**Scope: checkout fix and model-free verification; no deployment, restart or
production request.** The finding `fnd_0mwzzokwhgn9jgm4e` said the shipped pi-ai
Messages transport still cannot stream after the `?beta=true` marker was admitted:
its beta stream attaches `cache_control` breakpoints and Messages admission
rejected them as unsupported fields. This record admits the documented ephemeral
shape as a no-op, verifies that conversion and rendering are unchanged, and drives
the shipped client past the point where it previously failed.

Environment: macOS 26.5.2, Apple M3 Ultra 512 GiB. Checkout
`/Volumes/SDXC-512/ds41f-mlx` at **`3ba6da5`** (on top of `6801ffc`); installed
Runtime `/Volumes/SDXC-512/ds41f-1017` (source **`f2233ae`**, not changed here).
Shipped DSH client **0.2.2-rc.5**, pi-ai **1.3.0**, `@anthropic-ai/sdk` **0.129.0**,
Node 24.5.0.

## 1. Cause

pi-ai's Messages transport marks the system prompt, the last tool declaration and
the last user/system content block with `cache_control` when caching is enabled
(default short retention; `ttl: "1h"` when long retention is supported):

| Location | Content |
|---|---|
| `pi-ai/dist/api/anthropic-messages.js:31-40` | `{type: "ephemeral"}` or `{type: "ephemeral", ttl: "1h"}` |
| same, `:947-952` | `system: [{type: "text", text, cache_control}]` |
| same, `:1218-1238` | last text/image/tool_result/tool_addition block of the last user/system message |
| same, `:1327` | last tool declaration |

Messages admission allowlisted each block's and tool's field set and rejected
anything else, so the stream body failed at preparation with a 400
`unsupported Messages fields: cache_control` before any capacity or native work
(the prior capture in [`../pi-ai-beta-query/`](../pi-ai-beta-query/report.md)).

## 2. Change

`ds41f_mlx/serving/messages_admission.py` adds `cache_control(value)`:
only a dict with `type == "ephemeral"` and at most an optional `ttl` of `5m` or
`1h` is admitted; every other dict key, type, TTL or non-dict value rejects. The
field is admitted on `system` text blocks, user content blocks (`text`, `image`,
`tool_use`, `tool_result`, `tool_addition`) and tool declarations, then ignored.
It never selects a breakpoint, reserves cache space or promises a hit: the
Runtime's automatic paired prefix cache remains the only reuse authority. Thinking
blocks still do not accept it.

`ds41f_mlx/serving/image_files.py` gives a file-ID image block the same bounded
shape rule while keeping its location/source restrictions unchanged.

Docs: [capabilities](../../docs/capabilities.md#deepinfer-current-implementation),
[ordinary API boundary](../../docs/ordinary-api-boundary.md#ds41f-owned-constraints-and-rationale)
and [Files/native Messages](../../docs/harness-image-files.md#native-post-v1messages-references).

## 3. Verification

### Conversion and HTTP admission

```
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_messages_cache_control.py -q
# 23 passed
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_recipe02_messages_serving.py -q
# 75 passed
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_image_files.py -q
# 46 passed (including 2 new File-ID HTTP cases)
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_http_encoded_soft_caps.py \
  tests/test_files_quota_recovery.py -q
# 49 passed
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_m41_profile.py \
  tests/test_ordinary_text_parts.py -q
# 154 passed
```

[`tests/test_messages_cache_control.py`](../../tests/test_messages_cache_control.py)
proves for every admitted placement that the native token ids and rendered prompt
are byte-identical to the same request without the breakpoint, that all supported
TTL forms are accepted, that malformed shapes and thinking-block placement reject,
and that the breakpoint does not appear in the rendered prompt. The HTTP cases
exercise the file-ID resolver with a valid breakpoint (200, prepared) and an
invalid one (400, not prepared).

### Shipped client against the real delivery path

One model-free ordinary server ran the **real** Scheduler, retirement, failure
record and HTTP/SSE delivery code from this checkout with native load/start/settle
stubbed ([`../deployed-client-verification/harness/server.py`](../deployed-client-verification/harness/server.py),
port 18611). The shipped pi-ai stream and `messages.create` were driven with a
`globalThis.fetch` wrapper that records the actual request line and JSON body
without modifying the client ([`capture.mjs`](capture.mjs)).

| Run | Captured message positions | Shipped pi-ai result |
|---|---|---|
| 8-image stream (fixture) | `messages[2].content[1]` | HTTP 200 SSE; error event `fresh_vision_patch_budget` with 8 images / 38,272 patches / budget 36,864 / `restored_frontier=null` / `no_candidate` |
| 8-image stream + leading system text | `system[0]`, `messages[2].content[1]` | same in-band refusal |
| 8-image non-stream (both) | — | HTTP 400 `fresh_vision_patch_budget` with the remedy |

The same base fixture previously terminated with `400 … unsupported Messages
fields: cache_control` on this checkout ([`../pi-ai-beta-query/capture-result.json`](../pi-ai-beta-query/capture-result.json)).
The request bodies are unchanged apart from the admitted field; the server log
shows both stream requests read the full 47,287/47,392-byte body and reached
`validate_workload`, and both non-stream requests the same. Each capture made
exactly one stream and one non-stream request; no retry occurred.

Raw: [`client-result-base.json`](client-result-base.json),
[`client-result-system.json`](client-result-system.json),
[`fetch-capture-base.jsonl`](fetch-capture-base.jsonl),
[`fetch-capture-system.jsonl`](fetch-capture-system.jsonl),
[`requests.jsonl`](requests.jsonl), [`server.log`](server.log).

## 4. What this establishes and does not

- Establishes: the documented `cache_control` shape is admitted without changing
  the converted prompt in every placement pi-ai uses today; a malformed or
  unsupported caching control still fails closed; the shipped pi-ai beta stream
  now passes ingress and Messages admission and receives the Runtime's normal
  actionable capacity refusal instead of a spurious field error.
- Does **not** establish: that pi-ai streaming completes a successful turn. The
  fixture is over the fresh-Vision budget by design, a sub-budget request would
  require native generation, and no model was loaded. It also does not establish
  pi-ai **tool** compatibility: a pi-ai request that declares tools additionally
  sends `eager_input_streaming: true` on every tool definition; the captured
  envelope is [`tool-request-body.json`](tool-request-body.json)
  ([`probe-tools.mjs`](probe-tools.mjs)) and the exact admission result is
  [`tool-admission-rejection.txt`](tool-admission-rejection.txt)
  (`unsupported Messages fields: eager_input_streaming`). That blocker is recorded
  as `fnd_0mx00akl2hyd1atzn` rather than widened into this change.
- Does **not** deploy: installed `f2233ae` still rejects the `?beta=true` marker
  and still rejects `cache_control`. Deployment requires a new package and a
  Runtime restart, which clears the in-memory Files store; that remains an
  explicit deployment decision outside this record.

## Reproduce

```sh
PYTHON=/Volumes/SDXC-512/ds41f-1017/bin/python
CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
cd /Volumes/SDXC-512/ds41f-mlx
$PYTHON -m pytest tests/test_messages_cache_control.py -q
DS41F_CHECKPOINT=$CHECKPOINT $PYTHON \
  artifacts/deployed-client-verification/harness/server.py \
  --checkout $PWD --port 18611 --log artifacts/pi-ai-cache-control/requests.jsonl
node artifacts/pi-ai-cache-control/capture.mjs 18611 \
  artifacts/deployed-client-verification/harness/context.json \
  artifacts/deployed-client-verification/harness/params.json > /tmp/base.json
node artifacts/pi-ai-cache-control/capture.mjs 18611 \
  artifacts/pi-ai-cache-control/context-system.json \
  artifacts/deployed-client-verification/harness/params.json > /tmp/system.json
```

The client tree is the read-only extraction under
[`../deployed-client-verification/harness/site/`](../deployed-client-verification/harness/site/);
`capture.mjs` writes its request capture beside itself.
