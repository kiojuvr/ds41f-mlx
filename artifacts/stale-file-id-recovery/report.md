# Stale Files-API ids after a Runtime restart: one rejection names them all

**Scope: checkout fix and model-free verification; no deployment, no production
request, no Files persistence.** Finding `fnd_0mwzybjen3r0zzhq6` recorded that a
Runtime restart empties the process-local Files store while the client's durable
history and durable upload index still reference the old file ids, so resuming the
session fails during preparation. This record shows why the *shipped* client could
not recover from that state with its one stale-id retry, fixes the Runtime's
rejection to name every unresolved id, and drives the real shipped adapter
before/after against the real Runtime HTTP/Scheduler/delivery path.

Environment: macOS 26.5.2, Apple M3 Ultra 512 GiB. Checkout
`/Volumes/SDXC-512/ds41f-mlx` at **`b4fcaa7`**; installed Runtime
`/Volumes/SDXC-512/ds41f-1017` (source **`f2233ae`**, not changed here). Shipped
DSH client **0.2.2-rc.5** (`dsh-llm-deepseek` package inside the Desktop
`app.asar`), Electron's Node 24.5.0.

## 1. Cause

The Runtime is a host for the official Messages API whose Files API is
process-local: a graceful shutdown clears the mapping and a restart loses every
id. The client is not process-local: `dsh-llm-deepseek` persists its
attachment→file-id mappings in a durable index (`DSH_HOME/llm-deepseek/files-v3.json`)
and resumes durable history that still carries those ids. After a restart the
resumed request therefore contains stale ids.

The shipped adapter's bounded recovery is:

- `request-files.ts` `retry(detail)`: `staleMappings` invalidates every used image
  occurrence whose id **appears in the provider detail**, or all of them when none
  appears; then it allows exactly **one** retry per model request.
- the Runtime answered `404 file_not_found` naming only the **first** unresolved
  id, so the adapter invalidated and re-uploaded exactly one image and its single
  retry 404'd on the next stale id.

That is the observed incident sequence: first request 404, one replacement upload,
second request 404. Naming one id was deliberate for a single stale mapping, but a
restart makes every id in the history stale at once, so the minimal repair cannot
finish inside the one retry the client allows.

## 2. Change

`ds41f_mlx/serving/image_files.py` (`resolve_messages`) collected file references
during the structure walk and resolved them in one place:

- One `404 file_not_found` names **every** distinct unresolved id once, in request
  order, so the shipped adapter invalidates all of them in its single retry and
  re-uploads exactly the images whose mappings were dropped.
- Resolvable ids are never named, so the adapter never invalidates a live mapping.
- Received values longer than 96 characters are truncated with `…`; issued ids are
  37 characters (`file_` + 32 hex), so an admitted id is never abbreviated. The
  list is bounded by the existing 600-occurrence budget and the 16 MiB raw body.
- Base64 encoding now happens only after every reference resolves, so a rejected
  request no longer encodes image bytes it then discards; the aggregate encoded
  byte budget still charges each occurrence before its copy.

Docs: [Files API contract](../../docs/harness-image-files.md#native-post-v1messages-references),
[operations](../../docs/operations.md), and the
[2026-11-20 incident record](../../docs/incidents/2026-11-20-fresh-vision-patch-admission.md#separate-files-api-stale-id-finding-checkout-fix-not-deployed).

## 3. Runtime verification (model-free)

```
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_image_files.py -q
# 49 passed (3 new cases)
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_recipe02_messages_serving.py \
  tests/test_http_encoded_soft_caps.py tests/test_files_quota_recovery.py \
  tests/test_messages_cache_control.py tests/test_messages_tool_eager_input_streaming.py \
  tests/test_ordinary_text_parts.py tests/test_m41_profile.py -q
# 318 passed
```

[tests/test_image_files.py](../../tests/test_image_files.py) adds: a request with
two deleted ids plus a live id and a duplicate reports each unresolved id exactly
once and never the live one (`test_one_rejection_names_every_unresolved_file_id`);
after re-uploading both images the same request succeeds
(`test_reuploaded_bytes_recover_a_multi_id_stale_request`); a 4,096-character
received value is truncated to 96 characters (`test_unresolved_id_reporting_stays_bounded`).

## 4. Real shipped client before/after

[`run.sh`](run.sh) starts the model-free ordinary server
([`../deployed-client-verification/harness/server.py`](../deployed-client-verification/harness/server.py):
real Scheduler, retirement, failure record and HTTP/SSE delivery; native
load/start/settle stubbed, `--force-capacity` supplies the terminal non-file
outcome), runs [`drive.mjs`](drive.mjs), stops the server, starts it again, and
runs the same driver again.

`drive.mjs` imports only public exports of the shipped package
(`DeepSeekAdapter`, `DeepSeekFileStore`, `DeepSeekUploadIndex`) from the installed
`app.asar` and drives one Messages request with two 640×480 PNGs. The durable
upload index is a file path, so phase B reuses the ids phase A uploaded; the
in-between Runtime stop/start is a real new process with an empty Files store. The
attachment service is a minimal stub that returns the two image bytes; everything
else — serialization, Files resolution, stale-id classification, invalidation,
re-upload, retry and error mapping — is the shipped client.

| Phase | Installed `f2233ae` (before) | Checkout `b4fcaa7` (after) |
|---|---|---|
| A: upload two images | 2 files uploads, 1 Messages request, terminal `fresh_vision_patch_budget` refusal; durable index keeps both ids | same |
| A→B: Runtime stopped then started | Files store empty; index still holds both ids | same |
| B request 1 | `404 file_not_found`, detail names **one** stale id | `404 file_not_found`, detail names **both** stale ids |
| B client invalidation + upload | 1 replacement upload (only the named id) | 2 replacement uploads (both named ids) |
| B request 2 and terminal | `404 file_not_found` on the other stale id; client returns `INVALID_REQUEST` with that file error and the turn never reaches admission | request admitted; terminal `INVALID_REQUEST` with the intended `fresh_vision_patch_budget` remedy |
| B Messages requests / uploads | 2 / 1 | 2 / 2 |
| Index after B | 1 mapping (one stale id dropped, one kept) | 2 fresh mappings |

The after-run's first rejection body, verbatim:

```json
{"error":{"type":"invalid_request_error","code":"file_not_found","message":"file not found or expired: file_e92f63600a0a4a36b8c4ba9fe926e70f, file_3a98629e8e374046b7f2526ed69eac8f","param":null}}
```

The before-run's first rejection named `file_9ec1ee5a…` only and its second named
`file_fd020353…`; the after-run's retried request reached the Runtime's forced
`fresh_vision_patch_budget` refusal in both phases. The Runtime failure records
show the same distinction: the before server logs two preparation `FileError`s on
`image_files.snapshot` and stops there, while the after server logs one preparation
`FileError` on `image_files.resolve_messages` followed by a served
`fresh_vision_workload`/`CapacityRejection` record.

`messages`/`uploads` in the tables count the driver's observed `POST /v1/messages`
and `POST /v1/files` calls; both the client capture and the server request log
agree.

Raw: [`before/phase-b.json`](before/phase-b.json),
[`after/phase-b.json`](after/phase-b.json),
[`before/server-b.log`](before/server-b.log), [`after/server-b.log`](after/server-b.log),
[`before/server-requests-b.jsonl`](before/server-requests-b.jsonl),
[`after/server-requests-b.jsonl`](after/server-requests-b.jsonl), and each phase's
`upload-index.json`/`phase-a.json`.

## 5. What this establishes and does not

- Establishes: when a resumed history references several ids the Runtime no longer
  has, one rejection carries all of them; the shipped adapter invalidates exactly
  those mappings and recovers within its single stale-id retry; a live mapping is
  never invalidated by the report; the rejection stays bounded; and the retried
  request reaches admission instead of a file error.
- Establishes by the same run: the Runtime's own 404s are now usable by a client
  whose recovery is id-set based; the adapter's classification is unchanged
  (`code=file_not_found`, `providerRejectedFileId`), and the two-image case is
  exactly the incident's shape.
- Does **not** add Files persistence: a Runtime restart still loses every id, and
  the client must still re-upload from its durable attachments. If those attachment
  bytes are gone, the request still cannot be repaired.
- Does **not** deploy: installed `f2233ae` still names only the first id, so
  production keeps the observed behavior until a separate authorized package
  deployment. No Runtime was restarted for this record beyond the model-free
  harness process.
- Does **not** qualify a real-model turn, Windows, or multi-client behavior; the
  harness's native execution and capacity decision are stubbed as before.
- Does **not** recover the 2026-11-20 incident's uncaptured client state.

## Reproduce

```sh
cd /Volumes/SDXC-512/ds41f-mlx
/Volumes/SDXC-512/ds41f-1017/bin/python -m pytest tests/test_image_files.py -q
artifacts/stale-file-id-recovery/run.sh installed artifacts/stale-file-id-recovery/before
artifacts/stale-file-id-recovery/run.sh checkout  artifacts/stale-file-id-recovery/after
```
