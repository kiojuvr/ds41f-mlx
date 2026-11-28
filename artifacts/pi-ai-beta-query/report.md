# pi-ai Messages streaming: beta query-marker admission

**Scope: checkout fix and model-free verification; no deployment, restart or production
request.** The finding `fnd_0mwyxz4q6raf4tkh2` said pi-ai's Messages transport cannot
reach the Runtime because it appends `?beta=true` and the ingress rejects every query
string with `unsupported_query`. This record fixes that specific blocker, verifies it
against the shipped client, and records what still blocks the client afterwards.

Environment: macOS 26.5.2, Apple M3 Ultra 512 GiB. Checkout
`/Volumes/SDXC-512/ds41f-mlx`; installed Runtime `/Volumes/SDXC-512/ds41f-1017`
(source `f2233ae…`); shipped DSH client **0.2.2-rc.5**, pi-ai **1.3.0**,
`@anthropic-ai/sdk` **0.129.0**.

## 1. Cause

`LocalBoundary` rejected any non-empty query string except the Files listing grammar
(`GET /v1/files`):

```python
if scope.get('query_string') and not file_list:
    return await deny(400, 'unsupported_query')
```

The shipped pi-ai Messages transport always streams through the Anthropic SDK's beta
namespace:

| Location | Content |
|---|---|
| `pi-ai/dist/api/anthropic-messages.js:447` | `client.beta.messages.create(params, requestOptions).asResponse()` |
| `@anthropic-ai/sdk/resources/beta/messages/messages.mjs:39` | `this._client.post('/v1/messages?beta=true', {…})` |

`?beta=true` is the SDK's own routing marker for its beta namespace. It is not request
input and no beta behavior is negotiated by this Runtime, so the marker is admitted
verbatim and ignored, while every other query form and every other route stays
fail-closed.

## 2. Change

`ds41f_mlx/serving/mtp_public.py`: the ordinary boundary admits exactly
`POST /v1/messages?beta=true` (`query_string == b'beta=true'`, `self.ordinary`); the
denial is unchanged for every other path/method/query. Docs
([`docs/harness-image-files.md`](../../docs/harness-image-files.md),
[`docs/capabilities.md`](../../docs/capabilities.md)) record the exception.

Tests ([`tests/test_http_encoded_soft_caps.py`](../../tests/test_http_encoded_soft_caps.py)):
the admitted form reaches the handler, and `beta=false`, `beta=1`, `beta`, `x=1`,
`beta=true&x=1`, `x=1&beta=true` and a duplicated marker are still denied with
`unsupported_query`, as are `POST /v1/chat/completions?beta=true` and
`GET /health|/v1/models?beta=true`.

## 3. Verification

### Ingress tests

```
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_image_files.py \
  tests/test_http_encoded_soft_caps.py tests/test_files_quota_recovery.py -q
# 93 passed
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_m41_profile.py \
  tests/test_ordinary_text_parts.py -q
# 154 passed
```

Before the change, `POST /v1/messages?beta=true` failed with
`error.code=unsupported_query`; after it, the same request returns 200 in the
model-free ordinary fixture.

### Shipped client (real transport)

Two model-free ordinary servers ran the **real** Scheduler/retirement/failure-record
and HTTP/SSE delivery code with native load/start/settle stubbed: one from this
checkout (fixed boundary) and one from the installed `f2233ae` wheel (unfixed
boundary). The shipped pi-ai stream and the shipped classifier were driven exactly as
in [`../deployed-client-verification/report.md`](../deployed-client-verification/report.md);
a `globalThis.fetch` wrapper captured the actual request line and JSON body without
modifying the client ([`capture.mjs`](capture.mjs)).

| Run | Request line (captured) | Shipped client result |
|---|---|---|
| pi-ai stream → checkout (fixed) | `POST /v1/messages?beta=true` | error event: `400 … unsupported Messages fields: cache_control` (`INVALID_REQUEST`, 1 request) |
| pi-ai stream → installed `f2233ae` (unfixed) | `POST /v1/messages?beta=true` | error event: `400 unsupported_query` (1 request, body never read) |
| direct `messages.create` → checkout | `POST /v1/messages` | `400 fresh_vision_patch_budget` refusal with capacity facts (1 request) |
| direct `messages.create` → installed | `POST /v1/messages` | `400 fresh_vision_patch_budget` refusal with capacity facts (1 request) |

Raw request logs: [`requests-new.jsonl`](requests-new.jsonl),
[`requests-old.jsonl`](requests-old.jsonl) (the model-free server records path,
status and body size, not the query string — the request line above is the captured
evidence). Client results: [`client-result.json`](client-result.json),
[`capture-result.json`](capture-result.json), request/body capture
[`fetch-capture.jsonl`](fetch-capture.jsonl).

Both stream requests carry pi-ai's cache breakpoint on the last text block
(`messages[2].content[1] = {"type":"text","text":"and now","cache_control":{"type":"ephemeral"}}`);
the non-streaming `messages.create` body does not. The fixed boundary reads the
47,287-byte body and the request reaches Messages admission; the unfixed boundary
denies it before the body (`body_bytes=0`).

## 4. What this establishes and does not

- Establishes: the exact Anthropic SDK beta marker no longer blocks the ordinary
  Messages endpoint, other query strings remain rejected, and the shipped pi-ai
  streaming transport now reaches Runtime Messages admission instead of dying at
  ingress (`unsupported_query` is gone from the fixed server's response).
- Does **not** establish: that pi-ai streaming can complete a turn. The beta stream
  also sends `cache_control: {"type":"ephemeral"}`, which the deliberate Messages
  field allowlist rejects (`messages_admission.py`); that is a separate
  compatibility decision recorded as its own finding.
- Does **not** deploy: installed `f2233ae` still rejects `?beta=true`. Deployment
  requires a new package and Runtime restart, which clears the in-memory Files store
  and can invalidate durable client histories; it is left to an explicit deployment
  decision.

## Reproduce

The client tree is extracted read-only from the installed app bundle; the servers and
payload scripts are the tracked harness under
[`../deployed-client-verification/harness/`](../deployed-client-verification/harness/).

```sh
PYTHON=/Volumes/SDXC-512/ds41f-1017/bin/python
HARNESS=artifacts/deployed-client-verification/harness
$PYTHON $HARNESS/extract_tree.py \
  /dsh/node_modules/@earendil-works/pi-ai/ /dsh/node_modules/@earendil-works/pi-telemetry/ \
  /dsh/node_modules/@anthropic-ai/ /dsh/node_modules/standardwebhooks/ \
  /dsh/node_modules/json-schema-to-ts/ /dsh/node_modules/partial-json/ \
  /dsh/node_modules/typebox/ /dsh/node_modules/@stablelib/ /dsh/node_modules/fast-sha256/
$PYTHON $HARNESS/extract.py \
  /dsh/node_modules/@deepseek-ai/dsh-llm-pi-ai/lib/index.js \
  /dsh/node_modules/@deepseek-ai/dsh-llm/lib/types/error.js \
  /dsh/node_modules/@deepseek-ai/dsh-llm/lib/types/retry-policy.js
$PYTHON $HARNESS/prepare.py

DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  $PYTHON $HARNESS/server.py --checkout "$PWD" --port 18511 \
  --log artifacts/pi-ai-beta-query/requests-new.jsonl &
(cd /tmp && DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  $PYTHON -I /Volumes/SDXC-512/ds41f-mlx/$HARNESS/server.py --port 18512 \
  --log /Volumes/SDXC-512/ds41f-mlx/artifacts/pi-ai-beta-query/requests-old.jsonl) &

node $HARNESS/client.mjs $HARNESS 18511 18512 $HARNESS/context.json $HARNESS/params.json \
  artifacts/pi-ai-beta-query/requests-new.jsonl artifacts/pi-ai-beta-query/requests-old.jsonl \
  $HARNESS/extracted/dsh/node_modules/@deepseek-ai > artifacts/pi-ai-beta-query/client-result.json

node artifacts/pi-ai-beta-query/capture.mjs 18511 18512 $HARNESS/context.json \
  $HARNESS/params.json > artifacts/pi-ai-beta-query/capture-result.json
```

The harness paths are the copies actually run on this host; the app-bundle path,
installed Python root and checkpoint path need editing on another machine.
