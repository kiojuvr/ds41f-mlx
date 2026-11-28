# Flash-1017 Production promotion to `4d4a9df` + deployed admission/Files E2E — PASS

**2026-11-28.** Authorized (user request: "デプロイを進めてください") in-place
Runtime-only update of `/Volumes/SDXC-512/ds41f-1017` from source **`f2233ae`** to
**`4d4a9df`**, followed by a real-model deployed verification of the changed
boundaries. No admission limit, checkpoint, Recipe, native GLM, dependency or
client setting changed. The acceptance Runtime is gracefully stopped; the
installed Runtime is the new source. No push/merge/tag and no new persistent
environment.

This promotion consumes the checkout fixes from the preceding sessions:

| Source | Change carried into Production |
|---|---|
| `6801ffc` | Admit the pi-ai `POST /v1/messages?beta=true` marker on ordinary Messages ingress |
| `3ba6da5` | Admit pi-ai ephemeral `cache_control` breakpoints as no-ops |
| `73aaf75` | Admit pi-ai's `eager_input_streaming` tool marker as a no-op |
| `b4fcaa7` | Name every unresolved Files-API id in one `file_not_found` |
| `4a050a2`, `2cc16fc`, `4d4a9df` | Source-test profile pins, Files/operations documentation and evidence only |

## 1. Build and candidate

- Source: clean `master` at **`4d4a9dfea43fdc46b3e79a2e62c7d462a5a8fb91`**.
- Build (same publisher as prior promotions):

```sh
UV_CACHE_DIR=<workspace>/.deploy/uv-cache .venv/bin/python tools/build_execution_package.py \
  --output <workspace>/.deploy/wheels --checkpoint-variant flash-1017 --glm-profile native
```

- Wheel SHA256 **`7ca5c6783bf4355ee48e981c52ef2e61305b152c0de0549dd02c833535b888f0`**
  (479,039 bytes). Embedded manifest `provenance.source_commit = 4d4a9df…`,
  variant `flash-1017`, numerics `flash-1017-pre-woa-fp8-v1`, GLM `native`.
- The wheel manifest differs from the installed `f2233ae` manifest **only** in
  `provenance.source_commit`; `checkpoint`, `checkpoint_metadata`, `dependencies`,
  `payloads`, `tokenizer_sha256`, `files`, `semantic_native`, `glm` and
  `provenance.{overlays,native_build,recipe_source}` are byte-identical.
- Candidate: disposable copy of the installed environment (`.deploy/candidate-env`)
  + `--no-deps --reinstall` of the wheel; `inspect_payload` **PASS**
  (`flash-1017` / `flash-1017-pre-woa-fp8-v1` / native), and all **115** checkout
  `ds41f_mlx/*.py` files equal the installed candidate bytes.

## 2. Preflight and rollback

- No Runtime/control listener or owned process before the change: ports 8000,
  18083, 18441 closed; no `ds41f` process. No service was stopped for this change.
- New external rollback root:

```text
/Volumes/SDXC-512/ds41f-1017-4d4a9df-rollback-20261128T083119Z/
```

- `previous-runtime.tar.gz` SHA256
  **`7c743f8e3e82fc79b6221ab3e1e4b36cd4a32f549fb3320a8bebf1d7f690261f`**
  (211 entries: `ds41f_mlx/` and `ds41f_mlx-0.23.0.dist-info/`).
- Verified against the installed RECORD: **136/136 hashed members match**
  (125 package, 8 dist-info, 3 entrypoints); an independent extraction equals the
  installed tree (134 files). See [`evidence/rollback-verification.json`](evidence/rollback-verification.json).

Recovery, only after graceful shutdown:

```sh
ENV=/Volumes/SDXC-512/ds41f-1017
SAVE=/Volumes/SDXC-512/ds41f-1017-4d4a9df-rollback-20261128T083119Z
uv pip uninstall --python "$ENV/bin/python" ds41f-mlx
tar -xpf "$SAVE/previous-runtime.tar.gz" -C "$ENV/lib/python3.13/site-packages"
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  "$ENV/bin/python" -I -m ds41f_mlx.ops inspect --profile mtp-serving-v1
```

## 3. Installation and identity

`uv pip install --python /Volumes/SDXC-512/ds41f-1017/bin/python --no-deps
--reinstall <wheel>` replaced only the Runtime package.

| Identity | Before | After |
|---|---|---|
| Runtime source | `f2233ae8` | **`4d4a9dfe`** |
| Runtime wheel | prior promoted wheel | `7ca5c678…` |
| Installed admission | PASS | **PASS** |
| Admitted execution identity | `1c2c5c38…` | **identical** |
| Checkpoint / variant / numerics | Flash-1017 | **identical** |
| Recipe / GLM / dependencies | 0.2.0 / native / 90 distributions | **identical** |
| Installed Python files vs checkout | — | **115/115 identical** |

`ops inspect` after the change reports the same `identity_sha256`
(`1c2c5c385e9a5812880a9f5007a9b704edfecc6bf77b27d7a72c68dcabde1545`),
`glm_profile=native`, `release_qualified=false` (unchanged).
Evidence: [`installed-manifest-before.json`](evidence/installed-manifest-before.json),
[`installed-manifest-after.json`](evidence/installed-manifest-after.json),
[`installed-inspect-before.json`](evidence/installed-inspect-before.json),
[`installed-inspect-after.json`](evidence/installed-inspect-after.json),
[`installed-identity-after.json`](evidence/installed-identity-after.json).

Started with:

```sh
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
DS41F_KV_ROOT=<workspace>/.deploy/kv \
  /Volumes/SDXC-512/ds41f-1017/bin/ds41f start --profile mtp-serving-v1 \
  --host 127.0.0.1 --port 8000
```

`/health` became `ready` in ~85 s (second instance ~80 s) with `model_ready=true`,
`fatal_error=null`, `glm_profile=native`, `dependency_identity=1c2c5c38…`, and the
unchanged capability projection (`max_request_pixels=null`,
`source_pixel_validation=sequential_per_image`,
`fresh_workload_budget={patches: 36864, pixels: null}`). Evidence:
[`health-ready.json`](evidence/health-ready.json),
[`health-ready-b.json`](evidence/health-ready-b.json).

## 4. Deployed verification (real model)

### 4.1 The aggregate Files-API rejection is live

An independent Messages request with two unresolvable file ids returns one 404
naming both ([`stale-ids-404.json`](evidence/stale-ids-404.json)):

```json
{"error":{"type":"invalid_request_error","code":"file_not_found","message":"file not found or expired: file_aaaaaaaa…, file_bbbbbbbb…","param":null}}
```

### 4.2 Shipped DSH 0.2.2-rc.5 adapter: real Vision answer

The shipped `DeepSeekAdapter` (imported from the installed Desktop `app.asar`)
uploaded two 640×480 PNGs and received a real answer describing them
([`phase-a.json`](phase-a.json): 2 uploads, 1 Messages request, terminal
`completed`). This is the same custom driver used
in [the stale-id record](../stale-file-id-recovery/report.md).

### 4.3 Shipped pi-ai 1.3.0: all three admitted fields, real answer

A tool-carrying context with `cache_control` on the system/last block and
`eager_input_streaming` on the tool declaration produced a completed stream
(`start → text_start → text_delta → text_end → done`, no terminal error) and a
successful non-streaming `messages.create`
([`pi-ai-small-result.json`](pi-ai-small-result.json)). The captured request lines
show `POST /v1/messages?beta=true`, `tools[0].eager_input_streaming=true` and the
cache breakpoints ([`fetch-capture.jsonl`](fetch-capture.jsonl)). The 8-image
tool fixture still receives the actionable `fresh_vision_patch_budget` refusal
instead of a field rejection ([`pi-ai-result.json`](pi-ai-result.json)).

### 4.4 Restart clears the Files store; the shipped client recovers in one retry

The Runtime was gracefully stopped and started again (new process, empty Files
store). The DSH adapter resumed with its durable upload index, which still held
the two ids:

- request 1: `404 file_not_found` naming **both** ids
  ([`phase-b.json`](phase-b.json));
- the adapter invalidated both, re-uploaded both images, and the retried request
  returned a real answer (`200`, terminal `completed`);
- messages 2 / uploads 2, index ends with two fresh mappings;
- the Runtime failure record shows exactly one preparation `FileError` on
  `resolve_messages` (the expected first rejection), no other failures, and no
  resubmission loop ([`control-status-before-stop.json`](evidence/control-status-before-stop.json)).

## 5. Final state

- Installed Runtime: **`4d4a9df`** (admission-only changes live).
- Acceptance Runtime: gracefully retired via `/ds41f/control/shutdown` (two
  instances: 17:37 and 17:39 JST); log ends `shutdown complete; runtime retired`;
  ports 8000/18441 closed.
- Rollback archive retained and verified; the installed wheel is the new one.
- No admission limit, capacity change, checkpoint/Recipe/native/dependency change.
- Evidence: [`evidence/`](evidence/) (identity, health, status, rollback, request
  counts, access logs) and the client captures above.

## 6. Not claimed

- No capacity-envelope or admission-limit decision; the 36,864-patch guard and the
  sequential Flash-1017 pixel policy are unchanged. `release_qualified` remains
  false.
- No full Harness CLI/tool-path E2E was repeated; the changed boundaries were
  exercised through the shipped direct adapter and the shipped pi-ai transport.
- The pre-existing `LocalH11Protocol.connection_made` `setsockopt(SO_SNDBUF)`
  asyncio noise at startup appears in both new instances and in the previous
  deployment logs; it is not introduced by this promotion and did not affect
  readiness or any request.
- No push/merge/tag; no new persistent environment; the original incident's client
  state remains uncaptured.
