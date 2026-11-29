# P2 — provider route, probe and content-free log for `dsh-ds41f-mlx`

**Status: P2 implementation complete after follow-up review; isolated fake-server
E2E PASS; not installed in the desktop profile.** This report supersedes the
crashed desktop-profile attempts of 2026-11-28/29, explains the Harness crash
those attempts caused and the fixture fix, and records the review-fixed
verification in a disposable `p2test` profile. Nothing was committed. Under the
[documentation policy](../../docs/documentation-policy.md) this file is unlisted,
source-scoped **EVIDENCE**, not a CURRENT contract.

### Follow-up review (2026-11-29)

| # | Finding | Disposition |
| --- | --- | --- |
| 1 | Confirmed attempts were never released from `state.attempts`; `MAX_SESSIONS` only bounds sessions, so a long conversation grows memory and `boundary()` scans every past attempt. The recorder was registered even with `log.enabled: false`. | `finalize()` now removes the attempt and keeps only open attempts plus `state.seq`; `dispose()`/`boundary()` iterate copies. With the log disabled, `index.js` registers no observation listeners at all. A 25-turn single-session regression asserts `attempts.length === 0` after every turn. |
| 2 | `retry.mode: always` and `retryableCodes: ['INVALID_REQUEST']` were accepted, but the shipped `always` policy ignores code selection and the retry bound; the "never resubmit a capacity refusal" contract held only at the default. | `normalizeConfig()` now rejects `retry.mode !== 'normal'` and any `retryableCodes` containing `INVALID_REQUEST` (case-insensitive) at activation. Unit tests cover both negatives; A3 gains the configuration negative. |
| 3 | A transient `/v1/models` failure replaced the whole snapshot, losing the last advertised model id; dispatch only read `current()` and did not refresh after the TTL, so a healthy Messages endpoint could reject the selected id with `UNKNOWN_MODEL`. | `ProbeCache` keeps `lastCatalog` separately from the latest snapshot; the provider builds connections and discovery from that catalog. Dispatch starts a non-blocking `ensureFresh('dispatch')` when stale. A new installed `catalog-retention` scenario fails only `/v1/models`, then sends the previously selected non-default id and succeeds. |
| 4 | The shard sort parsed the base file's date as its shard number, so pruning could delete a newer shard before the older base file; reopening a nearly full file bypassed the byte bound. | `shardNumber()` treats the base file as 0 and only matches the `-N` suffix; `openForAppend()` rechecks capacity after a restart/open and rotates first. Tests pin the newest-shard retention and the reopen-at-capacity behavior. |

## 1. What was delivered

| Deliverable | Path |
| --- | --- |
| Bundle source (`[P]` route, probe, `[L]` log) | [plugins/dsh-ds41f-mlx](../../plugins/dsh-ds41f-mlx/index.js) |
| Configuration normalization and defaults | [src/config.js](../../plugins/dsh-ds41f-mlx/src/config.js) |
| Host module anchor (`profileContext.installAnchor`) | [src/anchor.js](../../plugins/dsh-ds41f-mlx/src/anchor.js) |
| Lazy capability/readiness probe | [src/probe.js](../../plugins/dsh-ds41f-mlx/src/probe.js) |
| Provider route and admission | [src/provider.js](../../plugins/dsh-ds41f-mlx/src/provider.js) |
| Content-free projection (counts/dimensions/digest/failure class) | [src/projection.js](../../plugins/dsh-ds41f-mlx/src/projection.js) |
| Bounded JSONL ring | [src/attempt-log.js](../../plugins/dsh-ds41f-mlx/src/attempt-log.js) |
| Attempt/retry recorder | [src/recorder.js](../../plugins/dsh-ds41f-mlx/src/recorder.js) |
| Disposable fake-server harness | [harness-plugin/index.js](harness-plugin/index.js) |
| Unit tests (48 plugin + 4 harness, 52 total) | [unit-tests.txt](evidence/unit-tests.txt) |
| Isolated E2E result (58 checks) | [result.json](evidence/scratch-run/result.json) |
| Crash incident evidence | [incident directory](evidence/incident-crash-20261129/) |
| Profile cleanup verification | [cleanup-verification.json](evidence/cleanup-verification.json) |

P2 does **not** include the P3 vision estimate recorder, Plugin Manager
metadata/locales/icon/detail page, or the P4 `/ds41f-mlx` command. The package is
a usable bundle skeleton, not a released plugin.

## 2. Result

The isolated fake-server E2E installed the real bundle into a disposable
`p2test` profile (created from the shipped `web` template, with `@deepseek-ai/dsh-base`
and `@deepseek-ai/dsh-web-app`) and ran seven scenarios against an in-process fake
Messages Runtime:

| Acceptance | Checks | Result |
| --- | --- | --- |
| **A2** provider route / anchor / catalog / wire shape | 21 | **PASS** |
| **A3** refusal observability (client half) | 7 | **PASS** |
| **A6** log privacy, timestamps, modes, session scope | 9 | **PASS** |
| **A7** degradation (stopped; alive-not-ready) | 12 | **PASS** |
| **A9** ordered one-to-one attempt/retry pairing | 9 | **PASS** |

`done.json` reports `failures: 0`, and all five acceptance groups are true. The
run created 22 scoped plugin log records: 15 calls, 1 pre-stream failure and 6
probes (3 dispatch, 3 catalog).

### 2.1 A2 — route and wire

- Bare `import('@deepseek-ai/dsh-llm-deepseek')` from the profile-installed
  bundle failed with `ERR_MODULE_NOT_FOUND`; the
  `ctx.profileContext.installAnchor` + `createRequire` + dynamic import path
  loaded the host copy (`DeepSeekAdapter.prototype instanceof LlmAdapter`).
- `ctx.llm.listProviders()` contained `deepseek-official`, `deepseek-account`
  and `ds41f-mlx`; the official routes were untouched.
- The catalog came from the fake `/v1/models`: `ds41f-p2-model`,
  `context_length 1_048_576`, image modality, neutral `local` badge.
- `admit` rejected `not-advertised` with `UNKNOWN_MODEL`.
- The conversation request carried only the native Messages keys
  `max_tokens, messages, model, output_config, stream, system, thinking, tools`
  (`unknownKeys: []`), `thinking.type: enabled`, `output_config.effort: high`,
  `max_tokens: 128`, a non-empty tool list (1 tool in this composition), a session header, and no `x-api-key` or
  `authorization` header. The session-title request carried no tools.
- The successful loop call logged `turn 1 / step 1`, `outcome: ok`, confirmed
  coordinates; the title call logged `loop: false`, `purpose: session-title`,
  `turn/step: "unknown"` and `retry: "unknown"`.

- **Catalog retention after a transient models failure:** after a successful
  probe of `ds41f-p2-model`, the fake `/v1/models` was switched to 503 and the
  snapshot TTL was allowed to expire. `ctx.llm.listModels` still returned
  `ds41f-p2-model` from the last successful catalog, and a turn using that
  non-default id reached `/v1/messages` and completed. This pins review item 3.

### 2.2 A3 — refusal

The fake Runtime answered the first conversation request with HTTP 400, a
frozen-style message that contains **no** provider code, and both
`X-Request-ID: p2-reqid-refusal-1` and `X-DS41F-Request-ID: p2-ds41f-...`.

- The mapped failure was `INVALID_REQUEST` with status 400. No resubmission
  occurred (`conversationAttempts: 1`), and no `llm/retry` or
  `llm/retry-started` event fired.
- The plugin log recorded `INVALID_REQUEST`, status 400,
  `requestId: p2-reqid-refusal-1`, class `refusal-suspect`, and
  `retry.scheduled: false`; it contains no `fresh_vision_patch_budget` string.
  The specific ds41f refusal class still requires Runtime R3 or an adapter
  change; P2 does not claim it.

### 2.3 A6 — log hygiene

- The raw log contains neither the prompt canary (`P2_PROMPT_CANARY_WIRE`) nor
  the model-output canary (`P2_OUTPUT_CANARY`), and no provider refusal code.
- Records contain no `message`/`messages` field; session ids are restricted to
  the harness-created sessions (6 ids); all records are `call`/`failure`/`probe`.
- Probe records now carry `ts`; this was missing in the first run and is fixed.
- The log directory is 0700 and the file 0600. Rotation and pruning were
  verified by unit tests (`attempt-log.test.js`), not by the installed run:
  the base file is now shard 0, the newest shard survives `maxFiles` pruning,
  and reopening a file within `maxBytes - 5` rotates before writing.
- With `log.enabled: false`, `index.js` registers no recorder listeners at all;
  this path is code-reviewed rather than installed-run tested.
- The image-count/bytes fields and the no-image-content rule are covered by the
  unit test with a synthetic recorded image; the installed run was text-only.

### 2.4 A7 — degradation

- **Runtime stopped:** a turn used the cold-start fallback model
  `deepseek-v4.1-flash` and failed after exactly three transport attempts
  (`TRANSPORT`, class `transient`) with the retry pattern
  `scheduled:true/started:false → true/true → false/true`.
  No HTTP conversation request reached the fake server, and no crash occurred.
- **`/health` alive, not ready:** `/v1/models` still served a catalog; `admit`
  refused with `SERVER` before any conversation HTTP request. The plugin wrote a
  `kind: "failure"` record at `turn 1 / step 1` with `SERVER`,
  `retry: "unknown"`.

### 2.5 A9 — ordered pairing

The fake route answered `500, 500, 200`, followed by a second normal turn:

| seq | turn/step | outcome | failure / requestId | retry |
| --- | --- | --- | --- | --- |
| 1 | 1/1 | error | SERVER / `p2-reqid-retry-1` | scheduled, not started |
| 3 | 1/1 | error | SERVER / `p2-reqid-retry-2` | scheduled and started |
| 4 | 1/1 | ok | — | not scheduled, started |
| 5 | 2/1 | ok | — | not scheduled, not started |

The fake server saw four conversation attempts and the session saw two
`llm/retry` plus two `llm/retry-started` events. Every loop call matched exactly
one durable `assistant/attempt|message` event at the same coordinates. Title
calls were excluded by `loop: false` and `purpose: session-title`.

## 3. Crash incident and correction

The first installed attempt was in the user's `desktop` profile. The Harness
host exited three times (`~/Library/Logs/DeepSeek Harness/crash-2026-11-28T14-57-27-407Z-host.log`,
`…T15-06-45-089Z…`, `…T15-07-35-829Z…`). The user disabled the plugin. The
copied evidence is in [the incident directory](evidence/incident-crash-20261129/).

**Root cause (test fixture, not the production bundle).** The disposable fake
server's SSE helper referenced an out-of-scope variable:

```text
dsh: fatal load failure: ReferenceError: probeModelId is not defined
    at sse (.../harness-plugin/index.js:567:14)
    at handleFakeRequest (.../harness-plugin/index.js:671:5)
```

The async request handler was invoked with `void handleFakeRequest(...)`; the
rejection was unhandled, and the Host treats an unhandled load failure as fatal.
The production plugin's listeners all contain their own failures; none of the
crash logs names the plugin. The plugin did register the route, probe, retry and
refusal records in those runs.

**Corrections.**

1. `sse()` now takes the model id as a parameter and every call passes it.
2. The fake server wraps every request in a promise with a catch that records a
   content-free diagnostic and answers JSON 500 when headers are still open.
3. The harness `session/event` listener is guarded by a try/catch.
4. [fake-server.test.js](harness-plugin/test/fake-server.test.js) exercises the
   fake server (title, wire, refusal, retry) in four tests; this class of scope
   error now fails in unit tests instead of inside a Host.
5. Verification moved to a **disposable `p2test` profile and a separate `dsh web`
   process**, never the user's desktop app. The scratch profile was removed after
   the run; a separate process cannot take the desktop app down.

**A real plugin bug found by the incident.** In the crashed runs the
alive-not-ready failure produced no `kind: "failure"` record: `step/end` cleared
the pending attempt before `turn/end` could write it. The recorder now clears
coordination state only at the turn boundary, and
[recorder.test.js](../../plugins/dsh-ds41f-mlx/test/recorder.test.js) reproduces
the `step/end → turn/end` sequence. The isolated run then recorded it correctly.

**Not claimed:** the desktop-profile E2E. The isolated run is the P2 evidence.
The desktop profile was restored to a plugin-free state (see §5).

## 4. Design decisions applied in P2

| Decision | Reason |
| --- | --- |
| Implementation lives in this repository at `plugins/dsh-ds41f-mlx/` | Keeps bundle, tests, evidence and the Runtime specification together; distribution (Q7) remains open. |
| `provider.fallbackModelId` defaults to `deepseek-v4.1-flash` | Before the first successful probe, a catalog entry is still required so the transport does not silently treat the model as text-only and project images away. A successful probe replaces it. |
| Probe is lazy: activation + demand/TTL; failed snapshots reuse for 1 s | `options()` is synchronous and must never block a request. The first installed observation showed the GUI model selector calling `listModels` repeatedly; without a floor a stopped Runtime became a probe/log storm. |
| Probe records carry `ts` | The harness filters evidence by run start; untimestamped probe records could not be scoped and made A6's probe check fail. |
| Pre-stream failures are `kind: "failure"` records | `admit` failures never reach `llm/stream`; `turn/end` carries the mapped code, and the attempt coordinates come from `agent/request`. |
| Recorder keeps a pending attempt through `step/end` | The agent loop emits `step/end` before `turn/end` even when `prepareCall` threw. |
| Log unit is the Harness `ctx.llm.stream` call; `seq` is call order, file order is finalization order | Interleaved title calls finalize before a failed loop call's retry decision; `seq` preserves the call order needed for matching. |
| Readiness fail-fast only from a fresh probe snapshot | A stale "alive" must not block a Runtime that has since recovered; stale snapshots fall through to transport failure. |
| Confirmed attempts are removed; the session keeps only open attempts and `state.seq` | A long conversation must not grow the recorder or make `boundary()` scan history; a 25-turn regression asserts the open set stays empty. |
| The log-disabled path registers no observation listeners | No recording means no matching cost; the probe still runs for route readiness/catalog. |
| `retry.mode` is `normal` only; `INVALID_REQUEST` is not retryable | The shipped `always` mode ignores the code allowlist and the retry bound; a capacity refusal must never be resubmitted, not merely by default. |
| The last successful catalog is separate from the latest probe snapshot | One failed `/v1/models` request must not turn a healthy Messages endpoint into `UNKNOWN_MODEL`; dispatch also starts a non-blocking refresh when stale. |
| The daily base file is shard 0; reopen rechecks capacity | The previous sort treated the date as a shard number and could delete a newer file; the byte bound must also hold across restart. |
| No Schemastery `Config` export in P2 | The settings surface is P4; config is validated explicitly at activation and unknown keys are refused. |
| No locale/icon/detail page yet | P4. The package `description` is the fallback until then. |

## 5. Current profile and cleanup

- The desktop profile no longer contains the plugin, the harness or the P1
  spike: package.json, pnpm-lock.yaml and pnpm-workspace.yaml match the pre-P2
  snapshot; no `ds41f` reference remains in the manifest, patch or lock; the
  three local-link symlinks were removed. The desktop app was not restarted by
  this report.
- `cordis.patch.yml` differs from the pre-P2 hash because the user disabled the
  plugin in the desktop UI while diagnosing the crash. Its current content has
  no ds41f row. The hash difference is recorded in
  [cleanup-verification.json](evidence/cleanup-verification.json) rather than
  papered over.
- The scratch `p2test` profile was removed after each run; its manifests are
  preserved under [evidence/scratch-run/profile](evidence/scratch-run/profile/).
- All 35 `session-p2-*` sessions and 35 projection-cache files created across
  the crashed and isolated runs were removed; the 8 pre-existing sessions remain.
- The first isolated run is retained under
  [evidence/pre-review-run](evidence/pre-review-run/) so the pre-review
  behavior remains inspectable; the final run is `evidence/scratch-run`.
- The old `$DSH_HOME/logs/ds41f-mlx` directory was removed after copying its
  records into the incident evidence. The clean run logs live under
  [evidence/scratch-run/logs](evidence/scratch-run/logs/attempts-20261128.jsonl).

## 6. Reproduction

The exact run used the installation's bundled pnpm and a disposable profile.
The token-bearing `dsh web` URL is redacted from `host.log`.

```sh
# 1. create a disposable profile from the shipped web template
ELECTRON_RUN_AS_NODE=1 "$DSH_NODE_EXECUTABLE" \
  "$DSH_INSTALL_DIR/lib/bin.js" --profile p2test --from-default-profile web --dump-config

# 2. install the bundle and the harness (the bundled pnpm must be on PATH)
PATH="/path/to/pnpm-shim:$PATH" ELECTRON_RUN_AS_NODE=1 "$DSH_NODE_EXECUTABLE" \
  "$DSH_INSTALL_DIR/lib/bin.js" plugin --profile p2test add \
  "$PWD/plugins/dsh-ds41f-mlx" "$PWD/artifacts/dsh-ds41f-mlx-p2/harness-plugin"

# 3. boot the separate web process with the recorded overlay, in the background
ELECTRON_RUN_AS_NODE=1 "$DSH_NODE_EXECUTABLE" \
  "$DSH_INSTALL_DIR/lib/bin.js" --profile p2test \
  --patch "$PWD/artifacts/dsh-ds41f-mlx-p2/evidence/scratch-run/overlay.yml" \
  --no-open --port 0
# 4. wait for evidence/scratch-run/done.json, then stop the process
# 5. remove the p2test profile and any harness-created sessions
```

The overlay is [evidence/scratch-run/overlay.yml](evidence/scratch-run/overlay.yml);
it sets `log.dir` and the harness's `pluginLogDir` to the evidence directory so
the host home is not written.

## 7. Open questions for review

1. The desktop crash was a fixture defect, but it reached the Host because an
   async HTTP handler rejection was unhandled. Is the "all fixture callbacks
   contained; verify in a disposable profile" rule sufficient, or should the
   plugin specification name an isolated-profile test as mandatory for every
   installed phase?
2. `provider.fallbackModelId` is a new config field not in the reviewed
   specification. Is preserving image capability before the first probe the
   right tradeoff, or should a missing probe fail every request?
3. The 1-second failed-probe floor is a hardcoded constant. Should it be a
   config field (`runtime.probeFailureRetryMs`)?
4. The profile patch hash differs after the user disabled the plugin. Confirm
   that the current patch content is expected.
5. A3 remains client-half only until Runtime R1 (`X-Request-ID` on HTTP error
   responses) is deployed in P5; is that the intended reading of the P2 exit
   condition?
6. Are the four follow-up items considered closed by the code and evidence in
   this revision? Desktop reinstall remains withheld pending that confirmation
   and the patch-hash check.

## 8. Evidence index

- [Isolated E2E result](evidence/scratch-run/result.json) — 58 checks, 0 failures
- [Pre-review isolated run](evidence/pre-review-run/result.json) — 54 checks, 0 failures
- [Plugin attempt log](evidence/scratch-run/logs/attempts-20261128.jsonl) — 22 records
- [Harness event log](evidence/scratch-run/harness-events-1795879785550.jsonl)
- [Host stdout (token redacted)](evidence/scratch-run/host.log)
- [Overlay](evidence/scratch-run/overlay.yml)
- [Scratch profile manifests](evidence/scratch-run/profile/profile-package.json)
- [Unit tests](evidence/unit-tests.txt) — 52 pass (48 plugin + 4 harness)
- [Crash incident](evidence/incident-crash-20261129/) — three host crash logs,
  the pre-clean plugin log and the crashed-run harness events
- [Cleanup verification](evidence/cleanup-verification.json)
- [P1 report](../dsh-ds41f-mlx-p1/report.md)
- [Plugin specification](../../docs/dsh-ds41f-mlx-plugin-specification.md)
