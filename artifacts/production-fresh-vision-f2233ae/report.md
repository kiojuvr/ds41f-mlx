# Flash-1017 Production deployment + image E2E — PASS

**2026-11-28.** Authorized in-place Runtime-only update of
`/Volumes/SDXC-512/ds41f-1017` to source **`f2233ae`**, followed by a real-model
image-carrying end-to-end check through the official Harness client. No admission
limit, checkpoint, Recipe, native GLM, dependency or client setting changed. The
acceptance Runtime is gracefully stopped; the installed Runtime is the new source.
No push/merge/tag and no new persistent environment.

Closes the delivery half of the 2026-11-20 fresh Vision patch-admission incident:
the deployed Runtime returns the item-2 actionable refusal for the exact
image-history/cache-miss condition, and the real client does not resubmit it.

## 1. Source, build and candidate

- Source: clean `master` at `f2233ae88a50a9b62639b9551e9e4bf267a583fd`
  (items 1/2/4 countermeasures, item-3 candidate with production `eager`, tests,
  incident records). Worktree clean before build.
- Build (same publisher as prior promotions):

```sh
UV_CACHE_DIR=<workspace>/.deploy/uv-cache .venv/bin/python tools/build_execution_package.py \
  --output <workspace>/.deploy/wheels --checkpoint-variant flash-1017 --glm-profile native
```

- Wheel SHA256:
  **`2693bc4b69e2fe95c40ce7563c7313998640e8f1a5378941f70b0cb753c77a1c`**
  (477,762 bytes). Installed manifest provenance:
  `source_commit = f2233ae…`, profile `mtp`, GLM `native`.
- Candidate admission **before Production mutation**: disposable copy of the
  installed environment (`.deploy/candidate-env`) + `--no-deps --reinstall` of the
  wheel; `inspect_payload` PASS (flash-1017 / native), and all checkout
  `ds41f_mlx/*.py` bytes equal the installed candidate.

## 2. Preflight and rollback

- No Runtime/control listener or owned process: ports 8000, 18083, 18441 closed.
  No service was stopped for this change.
- New external rollback root:

```text
/Volumes/SDXC-512/ds41f-1017-fresh-vision-f2233ae-rollback-20261128T041534Z/
```

- `previous-runtime.tar.gz` SHA256
  **`6c1540daf2262f75a4d00ec93aeb87330bbc4b68cd08a80f89084171aeb0232a`**
  (212 entries). Independently extracted in the workspace and verified against the
  installed RECORD: **124/124 Runtime members match**, including RECORD, manifest,
  direct-origin metadata and generated entrypoints. Recipe is not in the archive,
  so restoration retains the corrected Recipe
  (`rollback-verification.json`).
- The prior `ds41f-1017-sse-960036e9-rollback-…` directory referenced by the old
  wheel's `direct_url` metadata is **absent from the volume** (observed before this
  operation; not deleted here). This new archive is therefore the usable rollback
  for the previous Runtime source.

Recovery, only after graceful shutdown:

```sh
ENV=/Volumes/SDXC-512/ds41f-1017
SAVE=/Volumes/SDXC-512/ds41f-1017-fresh-vision-f2233ae-rollback-20261128T041534Z
uv pip uninstall --python "$ENV/bin/python" ds41f-mlx
tar -xpf "$SAVE/previous-runtime.tar.gz" -C "$ENV"
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  "$ENV/bin/python" -I -m ds41f_mlx.ops inspect --profile mtp-serving-v1
```

## 3. Installation and identity

`uv pip install --python /Volumes/SDXC-512/ds41f-1017/bin/python --no-deps
--reinstall <wheel>` replaced only the Runtime package (137 RECORD members now;
124 before plus `capacity_rejection.py` and package metadata).

| Identity | Before | After |
|---|---|---|
| Runtime source | `960036e9` | **`f2233ae8`** |
| Runtime wheel | prior promoted wheel | `2693bc4b…` |
| Installed admission | PASS | **PASS** |
| Admitted execution identity | `1c2c5c38…` | **identical** |
| Recipe | 0.2.0 / native `93b814…` | **identical** |
| GLM | native | **identical** |
| Checkpoint | Flash-1017, 48 shards | **identical** |
| Python / deps | 3.13.15 / 90 distributions | **identical** |

`installed-inspect.json` reports `status=PASS`, `glm_profile=native`,
`identity_sha256=1c2c5c38…`, `context_tokens=1048576`,
`output_tokens=393216`, `body_bytes=16777216`. All 115 installed Runtime Python
files match the checkout (`installed-source-hashes.json`). No manifest was edited.

Started with:

```sh
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
DS41F_KV_ROOT=<workspace>/.deploy/kv \
  /Volumes/SDXC-512/ds41f-1017/bin/ds41f start --profile mtp-serving-v1 \
  --host 127.0.0.1 --port 8000
```

`/health` became `ready` in ~100 s with `model_ready=true`,
`fatal_error=null`, and the new capability projection:

```json
"fresh_workload_budget": {"patches": 36864, "pixels": null}
```

## 4. Image E2E through the official Harness client

Client: DeepSeek Harness **0.2.2-rc.5**, direct DeepSeek Messages adapter
(`dsh-llm-deepseek`), isolated `$DSH_HOME`, route `deepseek-official` pointed at
`http://127.0.0.1:8000`, model `deepseek-flash` with `inputModalities: [text,
image]`, `read_image` enabled, request extensions and session-title generation
disabled, provider retry policy **`maxRetries: 2`** (to expose any resubmission).

### 4.1 Vision actually executes (single image)

Task: `read_image` one 640×480 PNG, describe it. Harness events:

- tool result: `image/png image, 640x480 px` (4060 bytes);
- step 1: input 5,794 tokens / output 58; step 2: input 445, `cacheReadTokens 5852`
  (paired prefix restore);
- final answer: “bright green oval/ellipse centered on a magenta background, with
  the text `SMALL E2E IMAGE`” — the deployed Runtime's Vision + prefill/decode saw
  the real image. Evidence: `e2e/e2e-single.jsonl`.

### 4.2 Eight large images accumulate and reuse normally

Eight session turns, one `read_image` of a distinct 1280×720 PNG each, resumed via
`--session-id`. All eight turns completed; the last request after its tool result
restored `cacheReadTokens 12,400` and appended one fresh image
(833 new tokens). This exercises the paired-cache + fresh-Vision path under the
guard (per-request fresh work 4,784 patches). Evidence: `e2e/e2e-turn1..8.jsonl`.

### 4.3 Cold image history is refused actionably, without resubmission

Resumed the same session with a **changed top-level system prompt**
(`system-prompt.personaSuffix` overlay) so the Runtime cache lookup is a genuine
miss while the process (and its Files store) stays up — no restart and no stale
file ids. Request: 13,252 prompt tokens, **`cached_tokens = 0`**, 8 historical
images (38,272 patches), latest message text-only.

Runtime failure record (`status-cold3.json`):

| Field | Value |
|---|---|
| `category` / `stage` | `capacity_rejection` / `fresh_vision_workload` |
| `rejection_code` | `fresh_vision_patch_budget` |
| `capacity.image_count` / `total_patches` / `fresh_patches` | 8 / 38,272 / 38,272 |
| `capacity.fresh_frontier` / `patch_budget` | 0 / 36,864 |
| `capacity.restored_frontier` | **null** |
| `cache_outcome` | `no_candidate` |
| source | `ds41f_mlx.runtime.multimodal.validate_workload:111` |
| `native_started` / `runtime_fatal` | false / false |

Client result: `INVALID_REQUEST` with
`aggregate image patch budget exceeded (fresh Vision workload); reduce the images
in the conversation history, or start a new conversation with a text handoff`, exit
1. Access log: **exactly one** `POST /v1/messages` for the turn (count 35 → 36)
with `maxRetries: 2` available, so the identical input was **not** automatically
resubmitted. `/health` stayed `ready` with `fatal_error=null`; the Runtime recorded
one bounded record and no secondary failure. Evidence: `e2e/e2e-turn9.jsonl`,
`evidence/status-cold3.json`, `evidence/service-after-restart.log`.

### 4.4 A separate Files-API observation (not a countermeasure failure)

The first attempt at this scenario restarted the Runtime to clear the cache. The
restart also cleared the in-memory Files store, while the client's durable history
still referenced the old file ids: the adapter's first request returned HTTP 404
`FileError` during preparation, uploaded one replacement, and its single replacement
request also 404'd on another stale id. Those two preparation failures are retained
in the operator failure ring and are **unrelated to the patch-budget refusal**; the
successful 4.3 run avoided restart by changing the system prompt while keeping the
process and file ids alive. The restart/stale-file interaction is recorded as a
separate finding; it did not retry into the patch-budget path or alter the outcome.

## 5. Final state

- Installed Runtime: **`f2233ae`** (new capability and refusal contract live).
- Acceptance Runtime: gracefully retired via `/ds41f/control/shutdown`; log ends
  `shutdown complete; runtime retired`; ports 8000/18441 closed.
- Rollback archive retained and verified; the installed wheel is the new one.
- No admission limit, capacity change, checkpoint/Recipe/native/dependency change.
- Evidence: `evidence/` (identity, health, status, rollback, logs, access counts),
  `e2e/` (Harness JSONL, patches, session outputs).

## 6. Not claimed

- The incident's original client configuration/history changes remain uncaptured;
  this E2E uses synthetic images and an isolated profile, and the client retry
  policy is the test policy (`maxRetries: 2`), not the incident's.
- Chat Completions image E2E was not repeated here; the protocol shape is covered by
  the repository tests and the earlier model-free client verification.
- No capacity envelope replaces the 36,864-patch guard; item 3 measurements stand
  separately and production remains `vision_embedding_mode='eager'`.
- No full-release qualification claim: `release_qualified` remains false as before.
