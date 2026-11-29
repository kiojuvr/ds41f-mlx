# P3 — record-only vision estimator for `dsh-ds41f-mlx`

**Status: P3 closed after close-out review; implementation and real-Runtime A5 PASS.** A1
planner parity, A4 inertness, and the 58-check P2 regression all pass; the
real Flash-1017 Runtime was started, exercised with synthetic 1280×720 images and
stopped gracefully. No plugin/estimator-initiated offload exists (the shipped adapter keeps its own image-count/byte limit path). The desktop profile was not
touched and the work is not committed.

Under the [documentation policy](../../docs/documentation-policy.md) this file is
unlisted, source-scoped **EVIDENCE**, not a CURRENT contract.

## Follow-up review (2026-11-29)

| # | Finding | Disposition |
| --- | --- | --- |
| 1 | `prefixChanged` compared a whole structural digest; it did not detect a same-length system-prompt change, while ordinary history growth produced `true`, so A5(d) could pass without proving a system change. | Renamed to **`requestShapeChanged`** and documented as a structural request-shape comparison, not a content/prefix/cache claim. A5(d) is split: the changed-system request is accepted (and its system length verified to differ), while the shape-diff record is checked separately on an ordinary history change. |
| 2 | `overBudget` was `false` when the budget was unknown or when only a resolved subtotal was available. | Made tri-state: a known subtotal above the budget is `true`; a complete total at or below is `false`; no budget or an unresolved image below the budget is `null`. `unresolvedImageCount` is recorded. Unit tests cover both unknowns and the known-above-budget case. |
| 3 | Per-image estimator detail could make one record exceed `maxBytes`; with `maxBytes: 1024` an eight-image call recorded 1,182 bytes. | `AttemptLog` compacts an oversized record by dropping `estimator.images`, setting `imagesTruncated: true` and `imageDetailsOmitted: N` while retaining totals; if it still does not fit, the record is dropped and warned once. Tests pin the 1,024-byte result and the drop path. |
| 4 | `imageBytes` counted normalized attachment bytes, not bytes sent after the adapter's image-version preparation. | Renamed the estimator field to **`attachmentBytes`**; the call-level `imageBytes` short field is unchanged. The report no longer suggests it is wire bytes. |

### P3 close-out review (2026-11-29)

The reviewer accepted the real A5 evidence and asked for three corrections:

1. **R1 is non-2xx only.** A5(c)'s refusal is an SSE error after HTTP 200, so the
   client has no status or request id. That absence is expected, not a missing
   record; P4 status must say "not available (streaming refusal)".
2. **A5(c) auto-check could match an old Runtime failure.** The harness now
   snapshots `/ds41f/status` failures before and after the cold turn, selects only
   the newly added record, and requires exactly
   `fresh_vision_patch_budget`, `covered_images 0`, `fresh_patches 38,272`,
   `patch_budget 36,864`, `cache_outcome no_candidate`. It counts the cold
   session's `image/offload` events instead of searching the whole plugin log.
   The saved run pre-dates this hardening, so a post-hoc strict verification from
   its Runtime log is retained; no model restart was performed.
3. **A5(d) scope.** Only acceptance of a different **initial** system prompt is
   verified (2,752 → 2,838 chars). A mid-history `systemPromptUpdate: in-history`
   change was not exercised here; it and A5(e) later passed in the separate
   [A5(e) report](../dsh-ds41f-mlx-a5e/report.md).

## 1. What was delivered

| Deliverable | Path |
| --- | --- |
| Runtime planner port (`planImageGrid`) | [src/grid.js](../../plugins/dsh-ds41f-mlx/src/grid.js) |
| Per-occurrence sent/planned estimate | [src/estimate.js](../../plugins/dsh-ds41f-mlx/src/estimate.js) |
| Recorder integration (`estimator`, `requestShapeChanged`) | [src/recorder.js](../../plugins/dsh-ds41f-mlx/src/recorder.js) |
| Oversized-record compaction | [src/attempt-log.js](../../plugins/dsh-ds41f-mlx/src/attempt-log.js) |
| `vision.mode: off \| record` config, record needs the log sink | [src/config.js](../../plugins/dsh-ds41f-mlx/src/config.js) |
| A1 fixture from the installed Runtime planner | [test/fixtures/plan-image-grid.json](../../plugins/dsh-ds41f-mlx/test/fixtures/plan-image-grid.json) |
| Fixture generator | [tools/generate_dsh_ds41f_mlx_grid_fixture.py](../../tools/generate_dsh_ds41f_mlx_grid_fixture.py) |
| A1/A4 tests | [test/grid.test.js](../../plugins/dsh-ds41f-mlx/test/grid.test.js), [test/estimate.test.js](../../plugins/dsh-ds41f-mlx/test/estimate.test.js) |
| Real-Runtime A5 harness | [a5/harness-plugin](a5/harness-plugin/index.js) |
| A5 evidence and result | [a5/evidence/result.json](a5/evidence/result.json) |
| P3 integration run (record mode, P2 suite) | [evidence/scratch-run/result.json](evidence/scratch-run/result.json) |
| Unit tests (62 plugin + 4 harness = 66) | [evidence/unit-tests.txt](evidence/unit-tests.txt) |

## 2. What the estimator records

For each retained image occurrence in `options.messages` (tool-result messages
included, `offloaded` excluded):

1. **Sent dimensions** from the shipped transport target
   (`resolveRequestImageTarget`), which handles the source grid,
   `imagePixelBudget` and the per-side cap.
2. **Runtime-planner dimensions** from `planImageGrid`: pad to 14 px, enlarge
   below 544×544, shrink to 1,024 tokens if needed.
3. **Patches** `(plannedHeight / 14) · (plannedWidth / 14)`.

The call record carries `estimator` with per-occurrence `sent`, `planned`,
`patches`, `attachmentBytes`; `imageCount`; `attachmentBytes`; `totalPatches`;
`budgetPatches`; `overBudget`; `unresolvedImageCount`; `incomplete`. A failed
attachment is `{index, error: "unresolved"}` and does not fail the call.

`requestShapeChanged` compares the current structural request digest with the
previous conversation call in the same session. It is **not** a system-content
comparison and **not** a cache prediction: a same-length system change is
invisible to it, appended history changes it, and session-title calls do not
advance the state. This is why A5(d) verifies system-change acceptance and shape
recording as two separate facts.

`overBudget` is tri-state:

| Situation | Value |
| --- | --- |
| known subtotal already above `budgetPatches` | `true` |
| all images resolved and total at or below budget | `false` |
| budget unknown, or unresolved image below budget | `null` |

`vision.mode: record` requires `log.enabled: true`: the estimator writes into the
attempt log and has no other output. This is validated at activation.

## 3. A1 — planner parity

The fixture is generated from the **installed** Runtime's
`ds41f_mlx.model_execution.processing.plan_image_grid` (interpreter
`/Volumes/SDXC-512/ds41f-1017/bin/python -I`). `grid.test.js` passes all ten
cases and pins the worked values:

| Case | Planner input | Planned | Patches |
| --- | --- | --- | --- |
| 1280×720 | 1280×720 | 1288×728 | 4,784 |
| 1000×1000 | 1000×1000 | 1008×1008 | 5,184 |
| 300×300 floor | 300×300 | 546×546 | 1,521 |
| 4000×3000 solver | 4000×3000 | 1512×1134 | 8,748 |
| `imagePixelBudget 512²` | 682×384 | 728×420 | 1,560 |
| 10×10 floor | 10×10 | 546×546 | 1,521 |
| 4096×4096 cap | 4096×4096 | 1302×1302 | 8,649 |
| 100×5000 tall solver | 100×5000 | 112×5012 | 2,864 |
| 5000×100 wide solver | 5000×100 | 5012×112 | 2,864 |

The 4000×3000 row feeds the planner directly to exercise the token-cap solver;
the transport actually sends 1512×1134 for that source, which the planner pads
unchanged to the same 8,748 patches. A separate test confirms the transport helper
returns 1280×720 (source dimensions) for 1280×720 and 682×384 for a 512² budget;
neither is a patch count.

## 4. A4 — estimator inert

`estimate.test.js`, `recorder.test.js`, and `attempt-log.test.js` verify:

- Eight 1280×720 images record `totalPatches: 38,272`, `overBudget: true`,
  `budgetPatches: 36,864`, `attachmentBytes: 150,279`; no offload decision, no
  `IMAGE_OFFLOAD_REQUIRED`, no `image/offload`.
- The stream wrapper passes original chunks unchanged and calls the downstream
  source once.
- Offloaded images are excluded; tool-result images included; unresolved
  attachments yield `overBudget: null`, not a false "within budget".
- An oversized 1,024-byte log record keeps totals with `imagesTruncated: true`
  and `imageDetailsOmitted: 8`; a record still too large is dropped and warned.
- The record has no attachment id, name, media type or content.

## 5. Record-mode integration and P2 regression

A disposable `p2test` profile with `vision.mode: record` still passes the P2
fake-server suite **58 checks / 0 failures** (A2/A3/A6/A7/A9). Every conversation
call carries `estimator`; text-only fixtures show `imageCount: 0`,
`totalPatches: 0`, `overBudget: false`; `requestShapeChanged` is false on first
calls and true after history growth. The P2 suite run exercises the renamed
field; the oversized-record compaction is unit-tested rather than triggered there.

## 6. A5 — real Runtime E2E: PASS

Runtime: installed Flash-1017 at `/Volumes/SDXC-512/ds41f-1017`,
`DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`,
`mtp-serving-v1` on `127.0.0.1:8000`; started 2026-11-29 01:00 JST, `/health` ready,
and gracefully stopped through `POST /ds41f/control/shutdown` after the run.
Images: 16 deterministic 1280×720 PNGs
([manifest](a5/images/manifest.json)); model output was limited to 8 tokens and
reasoning was off.

| A5 | Result |
| --- | --- |
| **A5(a) warm same-session** | One image turn then text-only turn: both completed; second call `cacheRead 1,783`; `requestShapeChanged: true`. |
| **A5(b) cross-session seven-plus-one** | Session A processed seven images; a **forked child session** inherited that history, then sent one new image. The request completed with `cacheRead 6,281`; estimator recorded all eight history images `totalPatches 38,272`, `overBudget true`, and no failure. This is the cross-session counterexample: the seven historical images were restored, so only the new image was fresh. |
| **A5(c) cold eight-image refusal** | A seeded child history carried eight **new image identities** (never warmed) and a text-only turn. The Runtime streamed a capacity refusal: `rejection_code fresh_vision_patch_budget`, `image_count 8`, `fresh_patches 38,272`, `patch_budget 36,864`, `restored_frontier null`, `cache_outcome no_candidate`. The client mapped `INVALID_REQUEST` (status absent because the streaming status was committed before admission), classified it `refusal-suspect` from the remedy text, recorded the remedy, made one call, and issued no retry or offload. |
| **A5(d) changed initial system prompt** | A scoped section changed the generated initial system prompt (2,752 → 2,838 chars); the request completed. The first call records `requestShapeChanged: false`, confirming the field is not a system-content detector; A5(a) separately records a `true` shape change. |

All 19 A5 checks pass in the saved run. The harness stores no prompt, model output
or image bytes in evidence. The cold refusal's status/request-id absence is
expected for a streaming Runtime and **R1 cannot correlate it**; A3's P2 fake
tested the non-streaming 400 path where R1 does apply.

The saved-run strict verification ([strict-verification.json](a5/evidence/strict-verification.json))
extracts the exact Runtime failure: `covered_images 0`, `fresh_patches 38,272`,
`patch_budget 36,864`, `cache_outcome no_candidate`, and zero `image/offload`
events for the cold session. The hardened diff-based check is unit-tested in
[status-check.test.js](a5/harness-plugin/test/status-check.test.js); no A5 model
restart was performed.

## 7. Evidence index

- [A5 result](a5/evidence/result.json) — 19 checks, 0 failures, four scenarios
- [Saved-run strict verification](a5/evidence/strict-verification.json) — exact
  Runtime failure fields and zero offload events
- [A5 status-check tests](a5/harness-plugin/test/status-check.test.js) — diff and
  exact-field negatives
- [A5 plugin log](a5/evidence/logs/attempts-20261128.jsonl) — estimator and refusal records
- [A5 Runtime log](a5/evidence/runtime.log) — capacity rejection and graceful shutdown
- [A5 host log (token redacted)](a5/evidence/host.log)
- [A5 overlay](a5/overlay.yml), [images](a5/images/manifest.json)
- [A5 cleanup verification](a5/evidence/cleanup-verification.json)
- [P3 integration result](evidence/scratch-run/result.json) — P2 58 checks, record mode
- [Unit tests](evidence/unit-tests.txt) — 66 pass (62 plugin + 4 harness)
- [Planner fixture](../../plugins/dsh-ds41f-mlx/test/fixtures/plan-image-grid.json)
- [P2 report](../dsh-ds41f-mlx-p2/report.md)
- [Plugin specification](../../docs/dsh-ds41f-mlx-plugin-specification.md)

## 8. Cleanup

- The `p2test` profile, its 22 A5 sessions (30 projection-cache entries) and six
  P3-integration sessions (six cache entries), and the temporary pnpm shim were
  removed.
- The Runtime was gracefully stopped; ports 8000 and 18441 are free and no
  Runtime process remains.
- The desktop profile was not touched; it contains no `ds41f` references.
- `host.log` tokens are redacted; evidence contains no prompt or model output.
