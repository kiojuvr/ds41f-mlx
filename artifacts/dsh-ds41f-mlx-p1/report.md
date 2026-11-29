# P1 spike — import resolution and event observability for `dsh-ds41f-mlx`

**Status: complete, post-review revised (2026-11-28).** This is the P1 spike
approved by the external review of the
[plugin specification](../../docs/dsh-ds41f-mlx-plugin-specification.md). It is
disposable evidence, not the plugin implementation. The fixture was installed into
the `desktop` profile, exercised, removed, and the profile was verified
byte-identical to its pre-spike state; the test sessions it created were removed.

**Review response.** The first submission of this report was reviewed and three
corrections were requested. This revision applies all three and re-ran the fixture:

| # | Review finding | Disposition |
| --- | --- | --- |
| 1 | The fixture logged sessions outside the test target (the `llm/stream` listener had no route filter; `session/event` covered all sessions; a `deepseek-official` session appeared at line 18), and stored up to 200 characters of failure text for any provider. | Every listener is now restricted to the allowlist of session ids this fixture creates; no failure or throw message text is recorded at all; the earlier mixed-scope raw logs were discarded (their causes remain in §9). The clean run's only session ids are its own two. |
| 2 | "4/4" showed event presence, not one-to-one attempt correspondence; timestamp lookup can reuse another attempt's events because all retry attempts share turn 1 / step 1. | The analysis now matches in record order with single use: one `agent/request` → one loop stream → one durable assistant event → its own retry events. The retry scenario adds a second normal turn after 500 → 500 → 200. The clean run reports one-to-one matching with no unmatched events. |
| 3 | The specification called `provider.maxTokens` an output "cap", but the fixture set 256 while the session-title request sent 4096. | P1 observed the adapter treats it as a **default**: an explicit caller `maxTokens` wins and is not capped by the model/connection value. The specification now says "default" and records that capping would require a policy wrapper. |

## 1. Question and verdict

| Question | Verdict | Evidence |
| --- | --- | --- |
| Can a profile-installed bundle reach the shipped DeepSeek transport, and is it the host's module copy? | **Yes, but not by a bare import.** Bare imports fail with `ERR_MODULE_NOT_FOUND`; `ctx.profileContext.installAnchor` + `createRequire` + dynamic `import()` loads the host's copy, and a `DeepSeekAdapter` from it registers and serves calls. | `final-run/result.json` → `imports`, `anchor`, `identity`; route served the scenario calls |
| Can one Harness stream call be tied to `(turn, step)` and to a retry decision? | **Yes, one-to-one in record order.** Every loop attempt matched exactly one stream, one durable assistant event at the same coordinates, and its own retry events; no stream, assistant event or retry event was left unmatched. The retry scenario ran a second normal turn (turn 2 / step 1) after the retried turn, with no retries. | `final-run/result.json` → `analysis.sessions`, `analysis.unmatched`, `analysis.verdict` |
| Does R1 (`X-Request-ID` on error responses) give the failure a request id? | **Yes, on the non-2xx path only.** The refusal failure carried `status: 400`, `code: INVALID_REQUEST` and `requestId` equal to the fake server's `X-Request-ID`; the separate `X-DS41F-Request-ID` header was ignored. | `final-run/events-*.jsonl` → `stream-exit`, `agent-request-error` |
| Can the plugin classify a ds41f refusal code from the mapped failure? | **No.** The adapter maps the 400 to `INVALID_REQUEST`; the provider code lives in `error.code` of the response body and is not carried on `LlmFailure`. Deterministic classification needs R3 or an adapter change. | adapter source; no refusal code on the failure |
| Is `provider.maxTokens` a default or a cap? | **A default.** Connection 256, model 256, yet the session-title request sent `max_tokens: 4096`; the request's explicit value won. | `final-run/events-*.jsonl` → `wire-request` for the title call |

## 2. Environment

| Fact | Value |
| --- | --- |
| Harness | Desktop 0.2.2-rc.5, profile `desktop`, Node 24.21.0, Electron 44.7.0 |
| Profile | `/Users/kioju/.dsh/profiles/desktop` (`startedBundles`: `@deepseek-ai/dsh-base`, `@deepseek-ai/dsh-web-app`) |
| Installation anchor | `.../app.asar/dsh/node_modules/@deepseek-ai/dsh/package.json` |
| Host environment | No `DSH_INSTALL_DIR` / `DSH_PROFILE_DIR` / `DSH_HOME` / `DSH_PROFILE`; only `DSH_CLIENT_VERSION`, `DSH_PRIMARY_RUNTIME`, `DSH_USER_AGENT_SUFFIX` |
| Fixture | `spike-plugin/` — one Host plugin, one bundle patch row |

## 3. Import resolution

| Attempt | Result |
| --- | --- |
| `import('@deepseek-ai/dsh-llm-deepseek')` from the plugin | `ERR_MODULE_NOT_FOUND` (resolved from the plugin's real path: the workspace directory, linked into the profile) |
| `import('@deepseek-ai/dsh-llm')` from the plugin | `ERR_MODULE_NOT_FOUND` |
| `ctx.profileContext.installAnchor` + `createRequire(...).resolve('@deepseek-ai/dsh-llm-deepseek/package.json')` | resolves to `.../app.asar/dsh/node_modules/@deepseek-ai/dsh-llm-deepseek/package.json` |
| Dynamic `import(pathToFileURL(.../lib/index.js))` of that package | succeeds; `DeepSeekAdapter.prototype instanceof LlmAdapter` is true, i.e. the adapter and the host share the `@deepseek-ai/dsh-llm` module instance |
| `ctx.llm.registerAdapter(['p1spike'], adapter)` | accepted; `prepareCall`/`stream` served five conversation attempts and two session-title calls |

The bare-import failure is expected: a profile-installed bundle lives in
`$DSH_PROFILE_DIR/node_modules`, so Node resolves its imports from the profile,
not from the dsh installation. The `profileContext` anchor is launcher-owned and
present in the Host; `resolveRetryPolicy`, `isAgentLoopRequest` and
`createUserMessage` are also exported from the anchor `dsh-llm`, so the plugin can
build a full `DeepSeekConnectionOptions` (including the already-resolved retry
policy) without declaring a dependency on shipped packages.

The installer linked the fixture into the profile (`link:` dependency) and did
not copy it. Reinstalling the same linked package loaded a **fresh module
generation** on each code revision without an app restart; this was observed. The
host-plugin documentation still warns that replacing an installed package may
require a restart, so the production plugin must not rely on hot replacement.

## 4. Observability

Two short-lived agents were created with `ctx.agents.create` on the `p1spike`
route. The fixture logged `llm/stream`, `agent/request`, `agent/request-error` and
every `session/event` (type/seq/turn/step/retryId/reason kind and code only; no
content) **for its own session ids only**. A retry scenario ran two turns: the
first turn's three attempts were 500, 500, 200; the second turn was a normal step.
A refusal scenario ran one turn whose first attempt received the 400 refusal body.

### 4.1 The link

```text
agent/request                 { agent, turn, step }        ← per attempt, before dispatch
  └─ llm/stream (loop=true)   { sessionId, provider, model, options object }
       └─ terminal finish     { outcome, failure { code, status, requestId } }
session/event:
  request/header              { header, reason, startsSeries? }   (not per attempt)
  assistant/attempt           { turn, step }                     ← failed attempt
  assistant/message           { turn, step, usage }              ← successful attempt
  llm/retry                   { retryId, turn, step, retry }     ← after a failed attempt
  llm/retry-started           { retryId, turn, step, retry }     ← before the retry attempt
```

The ordered matcher produced, for the retry session:

| Attempt | Coordinates | Stream outcome | Assistant event | retryScheduled | retryStarted |
| --- | --- | --- | --- | --- | --- |
| 1 | turn 1 / step 1 | `SERVER` 500 | `assistant/attempt` 1/1 | 1 | 0 |
| 2 | turn 1 / step 1 | `SERVER` 500 | `assistant/attempt` 1/1 | 1 | 1 |
| 3 | turn 1 / step 1 | `stop` | `assistant/message` 1/1 | 0 | 1 |
| 4 | turn 2 / step 1 | `stop` | `assistant/message` 2/1 | 0 | 0 |

The refusal session's single attempt matched `assistant/attempt` 1/1. The
verdict reports `orderedMatch: true`, `attemptsMatched: 5`, `retriesBound: 4`
(two scheduled + two started), and no unmatched stream/assistant/retry event in
either session.

`purpose` separates auxiliary calls: the title call was `loop: false`,
`purpose: session-title`, `thinking: disabled`, no tools, `max_tokens: 4096`, and
used the same route and session. A plugin policy must skip such calls.

`request/header` was logged once for the whole step even though there were three
attempts: it is a header snapshot, not an attempt record. Attempt identity comes
from `agent/request` + the durable assistant event + `llm/retry*`; the retry
events are ordered around the attempts they describe.

### 4.2 Consequences for the log

- At `llm/stream` time, turn/step are **not** available (`GenerateOptions` carries
  only `sessionId`).
- The record is finalized on the durable assistant event (`assistant/attempt` or
  `assistant/message`) that follows the stream in the same session, and the
  attempt coordinates come from the preceding `agent/request`.
- `llm/retry` binds to the attempt it follows; `llm/retry-started` binds to the
  attempt it precedes. The `retryId` is stable per step, so retries are counted by
  retry events, not by the id.
- Matching must be ordered and single-use per session, keyed by `sessionId`; a
  stream without a durable attempt event expires as `coordinates: unknown` rather
  than inheriting another attempt's coordinates. The P1 fixture enforces this.

## 5. Request id and refusal classification

- The fake 400 carried both `X-Request-ID: p1-reqid-refusal-1` and
  `X-DS41F-Request-ID: p1-ds41f-refusal-1`. The failure's `requestId` was
  `p1-reqid-refusal-1` — the standard header the DSH adapter reads — and the
  `X-DS41F-*` value was not read. This confirms R1 as designed: emitting
  `X-Request-ID` on error responses requires no DSH change.
- Success streams exposed no request id (the transport does not read response
  headers on success), confirming the scoped log field.
- The mapped failure is `INVALID_REQUEST`. The fixture intentionally records no
  failure message text, so classification cannot rely on it; the adapter source
  shows the provider `code` is dropped and the message is the body text. The
  runtime's real message is frozen text plus remediation. The log therefore
  records a fixed "refusal-suspect" class (status 400 + the remediation wording is
  not even needed) and correlates by request id; naming the specific code needs R3
  or an adapter change.

## 6. `maxTokens` semantics (review item 3)

The fixture configured `maxTokens: 256` on both the connection and the model. The
session-title request, which passes its own explicit value, sent
`max_tokens: 4096`. The adapter therefore treats the configured value as a
**default for requests that omit one**, not as a cap: an explicit caller value
wins. The plugin cannot enforce a lower cap without wrapping `llm/stream` and
rewriting/clamping the option, which is a policy feature outside P1/P2.

Consequence for the capacity invariant: `prompt + max_tokens ≤ 1,048,576` must be
evaluated with the **effective request value**, not only with the plugin's
default. The plugin can document and warn; the Runtime remains the enforcement
point.

## 7. Wire and call shape (fake server observations)

Conversation request (loop-built, `p1spike` route):

```text
keys: ["max_tokens","messages","model","output_config","stream","system","thinking","tools"]
model: p1-test   max_tokens: 128   toolCount: 10   hasSystem: true
thinking: enabled   output_config.effort: high
x-api-key header absent   anthropic-version: 2023-06-01
```

Session-title request on the same route:

```text
keys: ["max_tokens","messages","model","stream","system","thinking"]
thinking: disabled   max_tokens: 4096   no tools
```

This is the wire shape the plugin will inherit by reusing the shipped adapter;
only the route name, catalog, baseURL, budgets and retry policy differ.

## 8. Iteration log

| Attempt | Cause |
| --- | --- |
| 1 | assumed `DSH_INSTALL_DIR` in the Host; it is not set |
| 2 | used `ctx.agents` without declaring it in `inject`; the anchor already worked |
| 3 | exit records lacked `sessionId`; the analysis could not pair them; the title call also consumed the retry script |
| 4 (pre-review) | worked, but logged unrelated sessions and claimed timestamp pairing as one-to-one |
| 5 (this revision) | allowlist, no failure text, ordered single-use matching, second normal turn; clean run retained |

The raw logs of attempts 1–4 were discarded after review because they contained
records outside the fixture's session scope (attempt 1 failed before any listener
was installed; attempts 2–4 included the reviewing session). Only the clean run is
retained as evidence; the causes and the earlier observations remain documented
here and in the specification.

## 9. Cleanup verification

| Check | Result |
| --- | --- |
| Bundle rows removed | `remove_bundle` returned `application: applied`; the profile manifest no longer lists the fixture |
| Profile manifest / patch / lock / workspace | SHA-256 equals the pre-spike snapshot (`package.json`, `cordis.patch.yml`, `pnpm-lock.yaml`, `pnpm-workspace.yaml`) |
| Profile `node_modules/@kioju` | only the four pre-existing cognitive packages |
| Test sessions | two `session-p1-*` directories removed from `~/.dsh/sessions/--Volumes-SDXC-512-ds41f-mlx--/` |
| Evidence scope | the clean run's only session ids are its two `session-p1-*` ids; no `deepseek-official` record; the only `message` field is the module-not-found error in the import test |

## 10. What this changes in the specification

- §3.3 / §5.4: `ctx.profileContext.installAnchor` + `createRequire` + dynamic
  import; bare import fails and this is expected.
- §5.4: `provider.maxTokens` is a **default**, not a cap; explicit caller values
  win (session-title 4096 vs 256). Capping would need a policy wrapper.
- §5.6: `turn`/`step` are resolved by ordered single-use pairing; retries come from
  `llm/retry*`; `purpose` excludes auxiliary calls; unpaired records expire as
  `unknown`. No failure message text is recorded.
- §6: R1 confirmed end-to-end (adapter reads `X-Request-ID` on non-2xx); R3 gains
  importance because the provider code is not recoverable from the mapped failure.
- §10/§11: P1 complete. **P2 entry conditions:** the one-to-one ordered pairing
  regression (including a normal step after retries) passes, and the `maxTokens`
  semantics are settled as "default" in the specification (both are now recorded).
- §12: import risk downgraded; refusal-class limitation newly recorded.

## 11. Evidence and reproduction

Retained evidence: `evidence/final-run/` (`events-*.jsonl`, `result.json`,
`done.json`). Fixture: `spike-plugin/`.

```sh
# 1. install the fixture bundle (profile access required), target:
#    artifacts/dsh-ds41f-mlx-p1/spike-plugin
# 2. wait for evidence/final-run/done.json
# 3. remove the bundle and delete session-p1-* sessions
```

The fixture records only counts, dimensions, identifiers and fixed
classifications; it stores no prompt, message text, tool output, image bytes,
headers or credentials.
