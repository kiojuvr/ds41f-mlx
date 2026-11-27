# Deployed-source and real-client verification of the fresh Vision refusal

**Scope: read-only against the deployed installation; no deployment, restart, or
production request.** This record checks two claims the 2026-11-20 incident could not
settle: which source identity the running `ds41f-1017` environment is, and what a real
Harness client does with the old and new rejection shapes. It does not close the
incident, does not change the installed Runtime, and does not measure capacity.

Environment: macOS 26.5.2, Apple M3 Ultra 512 GiB. Checkout under test
`7940e51`; deployed package under `/Volumes/SDXC-512/ds41f-1017`; Harness
DeepSeek Harness `0.2.2-rc.5` (direct DeepSeek Messages adapter
`@deepseek-ai/dsh-llm-deepseek` 0.2.2-rc.5, pi-ai 1.3.0, Electron 44.7.0,
Node 24.21.0).

## 1. Deployed source identity

The installed manifest (`ds41f.installed-admission.v3`) names source commit
`960036e9d831f25d1fa948e3d932cbce302427f1` ("Keep ordinary SSE alive during silent
native generation"). Every deployed Runtime Python file was compared against that
commit: **114 of 114 are byte-identical**, and no file differs (see
[`source-identity.json`](source-identity.json)).

The statements the incident record makes about the current source are therefore
statements about the deployed identity:

| Deployed location | Line | Content |
|---|---|---|
| `runtime/multimodal.py` | 79 | `aggregate image patch budget exceeded (fresh Vision workload)` |
| `serving/production_mtp.py` | 118 | one `historical_image` stage before both checks |
| `serving/server.py` | 373 | `raise RequestError(str(exc), 503)` for a runtime error |
| `observability.py` | 219 | `historical_image` in the finite failure stages |
| `serving/capacity.py` | 55 | `max_request_patches` published |

The deployed wheel contains **no** `capacity_rejection.py`, no `cache_outcome`
instrumentation in `paired_checkpoint.py`, no `RequestOutput.error_code`, and no
`fresh_workload_budget` capability key. The countermeasure commit is not deployed.

## 2. Which client the incident used

The historical Harness acceptance configuration
([`multimodal-runtime/phase4-e2e-evidence/effective-configuration.json`](../multimodal-runtime/phase4-e2e-evidence/effective-configuration.json))
names provider `baseURL: http://127.0.0.1:18083` and fields carried by the **direct
DeepSeek Messages adapter**, not pi-ai: `inputModalities`, `systemPromptUpdate`,
`toolUpdate`, `filesApiTimeoutMs`, `filePolicy`, `maxImageBytes`, and
`retryPolicy.maxRetries: 0`. That adapter is
`@deepseek-ai/dsh-llm-deepseek`, mounted in DSH as the `deepseek-official` route with
its API-key plugin, and it speaks native Messages without the Anthropic beta query.

The shipped client classifies a non-2xx or in-band error as follows
(`dsh-llm-deepseek/lib/index.js`):

| Case | Code |
|---|---|
| status 400/413 or `type: invalid_request_error` | `INVALID_REQUEST` |
| status >= 500 or `type: api_error` / `overloaded_error` | `SERVER` |
| a stream that ends without `message_stop` | `STREAM_CLOSED` |
| an abrupt transport failure (socket closed mid-stream) | `TRANSPORT` |

`dsh-llm-retry` retries only the provider-owned `retryableCodes`; its default set is
`EMPTY_RESPONSE, RATE_LIMIT, SERVER, TIMEOUT, TRANSPORT` with five retries. A 503 is
therefore retryable by default; `INVALID_REQUEST` is not.

## 3. Real-client run

Isolation: a new `$DSH_HOME` inside the workspace, a profile created from the shipped
`headless` template (`--from-default-profile headless`), and a `--patch` overlay that
points the `deepseek-official` route at the local server with
`reasoningEffort: off`, one `deepseek-flash` model, retry policy `maxRetries: 2`
([`provider-new.yml`](provider-new.yml), [`provider-old.yml`](provider-old.yml)).
Session-log and plugin-inventory request extensions and session-title generation
were disabled (the title generator otherwise adds an unrelated second request). The
client ran one task per server: `dsh --profile headless-e2e --patch … --json "Say OK."`.

Two model-free ordinary servers ran the **real** Scheduler, retirement, failure
record and HTTP/SSE delivery code: one from this checkout, one from the deployed
wheel (started with `-I` outside the checkout). Native load/start/settle were
stubbed, as in the repository tests. Because the headless task carries no image, the
scheduler admission itself was forced to the same patch-budget refusal for both
servers; the delivered error object and stream frames are produced by the normal
retirement and delivery paths, and the real admitted refusal path is asserted by
[`tests/test_fresh_vision_patch_admission.py`](../../tests/test_fresh_vision_patch_admission.py).
For the old server the forced refusal is a plain `ValueError`; its delivery path then
does exactly what the deployed code does with such an error.

| Server source | Requests | Stream | Client code | Client message |
|---|---|---|---|---|
| checkout `7940e51` | **1** | 200, `event: error` | `INVALID_REQUEST` | patch budget exceeded …; reduce the images … or start a new conversation |
| deployed `960036e` | **3** (1 + 2 retries) | 200, ended without `message_stop` | `TRANSPORT` | `DeepSeek Messages transport failed` |

Raw: [`headless-new.jsonl`](headless-new.jsonl), [`headless-old.jsonl`](headless-old.jsonl),
[`requests-new.jsonl`](requests-new.jsonl), [`requests-old.jsonl`](requests-old.jsonl).

The three old requests are byte-identical in size and shape (23,571-byte body with 23
tools), so the retry resubmitted the same input. The new refusal is recognized, is
not retried even with two retries available, and carries the remediation in the
message the user sees. The old stream error says nothing about the limit, the
workload, or what to do.

### Cross-check with the other shipped adapter

pi-ai 1.3.0's Anthropic Messages transport was also driven against both servers, on
the non-streaming path:

| Server | HTTP | pi-ai classification | Requests with `maxRetries: 2` |
|---|---|---|---|
| new | 400 with the refusal object | `INVALID_REQUEST` | **1** |
| old | 503 with the internal error | `SERVER` | **3** (1 + 2 retries) |

Raw: [`pi-ai-client-result.json`](pi-ai-client-result.json). pi-ai is not the
incident client, but this confirms the new 4xx is non-retryable for a second shipped
client too. That run also exposed a separate interoperability point: pi-ai's Messages
transport always calls the Anthropic SDK's `beta.messages.create`, which sends
`/v1/messages?beta=true`; the Runtime's ingress rejects any query string with
`unsupported_query`. The direct adapter recommended for this server does not send
that query.

## 4. What this does and does not establish

- Establishes: the deployed source identity, that the incident record's code-level
  statements describe it, that the real direct-adapter client recognizes the new
  refusal and does not resubmit it, and that the old delivery path is classified as
  a retryable transport failure by that client.
- Does not establish: that the incident's own twelve failures were automatic
  retries. The historical acceptance configuration used
  `retryPolicy.maxRetries: 0`, so that client would have stopped after one attempt;
  the incident's client settings and changes to its history were not captured.
  With any non-zero retry budget, however, the old failure class is exactly what
  resubmits identical input, and the new one is not.
- Does not establish: behavior of the deployed installation with the countermeasure
  installed (it is not installed), peak memory or capacity at the limit, or real
  Harness image requests for this refusal (the end-to-end task carried no image;
  image-carrying admission is covered by the repository tests).

## Reproduce

```sh
# 1. Extract the shipped client once (read-only app.asar reads).
python harness/asar.py >/dev/null                     # parses app.asar
python harness/extract_tree.py \
  /dsh/node_modules/@earendil-works/pi-ai/ /dsh/node_modules/@earendil-works/pi-telemetry/ \
  /dsh/node_modules/@anthropic-ai/ /dsh/node_modules/standardwebhooks/ \
  /dsh/node_modules/json-schema-to-ts/ /dsh/node_modules/partial-json/ \
  /dsh/node_modules/typebox/ /dsh/node_modules/@stablelib/ /dsh/node_modules/fast-sha256/
# 2. Isolated profile (never the user's profiles).
DSH_HOME=$PWD/dsh-home "$(command -v dsh)" --profile headless-e2e \
  --from-default-profile headless --dump-config >/dev/null
# 3. Start one model-free server per source, then run the real client.
DS41F_CHECKPOINT=<official-checkpoint> python harness/server.py \
  --checkout <checkout> --port 18511 --log requests-new.jsonl --force-capacity
DS41F_CHECKPOINT=<official-checkpoint> python -I harness/server.py \
  --port 18512 --log requests-old.jsonl --force-capacity
DSH_HOME=$PWD/dsh-home DS41F_LOCAL_KEY=local "$(command -v dsh)" --profile headless-e2e \
  --patch $PWD/provider-new.yml --approval-policy never --json "Say OK."
```

`harness/run_verify.py` starts both servers and runs the pi-ai cross-check; the
headless commands above were run directly. The harness files are the copies actually
run on this host, so the deployed Python root, checkpoint, and app-bundle paths are
as recorded there and need editing on another machine. `harness/client.mjs` imports
the extracted client tree from `harness/site`, which the extraction step creates.
