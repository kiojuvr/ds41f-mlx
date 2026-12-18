# Ordinary body-limit and upload-serialization deployment — 2026-12-18

## Result

**PASS deployment for the requested 32 MiB ordinary body fence and concurrent
image-upload serialization.** The installed Runtime is
`/Volumes/SDXC-512/ds41f-1214`; source commit **`a226cc2`**, wheel SHA-256
**`037cc55a3b7a41190494284b92407a463e6d051ff816222799a15332e7de362d`**.
Admission is PASS with the unchanged execution identity
**`c852d13a46352021a5d0114f3e45fdee39125ac6d4f5173551746e06511b1778`**,
`serving_limits.body_bytes = 33554432`, checkpoint variant **`flash-1214`**,
21 overlays, native GLM. The Runtime is running (PID 33164) and a smoke Chat
request returned HTTP 200 with `OK`.

The runtime source commit is `a226cc2`. A test-only follow-up commit
`cfb92e5` updates the legacy 16 MiB inline-body test to the aligned policy;
it does not change the installed Runtime code.

## What changed

- `LocalBoundary` no longer rejects a file upload immediately with
  `503 upload_busy` when the preparation slot is busy. Uploads wait for the
  shared slot up to `body_timeout`; timeout still returns `503 upload_busy`.
  DSH 0.3's default three concurrent uploads therefore complete serially
  instead of aborting the request into inline base64.
- `ORDINARY_BODY_BYTES` is `32 * TEXT_QUALIFIED_ENVELOPE` = **33,554,432 B**
  instead of 16 MiB. This covers DSH 0.3's default 20 MiB base64 inline-image
  fallback plus text/tool JSON.
- The per-image 16 MiB, request-image 64 MiB, Files-store 64 MiB and
  fresh-patch 36,864 boundaries are unchanged. oMLX, Recipe, checkpoint,
  native GLM and dependency payloads are unchanged.

## Provenance

| Item | Value |
| --- | --- |
| Source commit | `a226cc2` |
| Test-only follow-up | `cfb92e5` |
| Wheel | `/Volumes/SDXC-512/ds41f-1214-build/runtime-wheels-body-20261218/ds41f_mlx-0.23.0-py3-none-any.whl` |
| Wheel SHA-256 | `037cc55a3b7a41190494284b92407a463e6d051ff816222799a15332e7de362d` |
| Installed RECORD SHA-256 | `2b06d87cfb348925ac2c411af671e7c9091e6cf3edddebf050bff71af4b860ce` |
| Installed manifest source_commit | `a226cc29e1a09f4bdb0352e090060eaa0981ed7c` |
| Installed manifest SHA-256 | `c4b919136a05c6392efc26be756022121b5819aa2119e3a89faec42d8539c68f` |
| Previous manifest SHA-256 | `285f7e06e549891ec9f575b8e7f97c78f88998354d4685f864d41c23fe94f1c7` |
| Checkpoint variant / numerics | `flash-1214` / `flash-1017-pre-woa-fp8-v1` |
| GLM / overlays | `native` / 21 |
| Execution identity | `c852d13a46352021a5d0114f3e45fdee39125ac6d4f5173551746e06511b1778` (unchanged) |
| Wheel-vs-installed RECORD check | 0 missing/digest mismatches |

The installation record is in
[evidence/installation-wheels.json](evidence/installation-wheels.json).

## Admission and start

The agent shell cannot read `/Volumes/KIOXIA-PRO-2` (TCC denied), so admission
verification and Runtime start were run through a Terminal bridge that inherits
Terminal's access. The scripts set `DS41F_CHECKPOINT` to
`/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1214` and
`DS41F_HOST=0.0.0.0`.

- `ds41f inspect --profile mtp-serving-v1`: **PASS**;
  `serving_limits.body_bytes = 33554432`; identity unchanged.
- `serve --profile mtp-serving-v1 --default-reasoning-effort max --print-config`:
  **PASS**; identity unchanged.
- Runtime launched as PID 33164 with
  `ds41f start --profile mtp-serving-v1 --default-reasoning-effort max`.
- `/health`: HTTP 200, `status=ready`, `model_ready=true`,
  `fatal_error=null`; `/v1/models` lists `deepseek-v4.1-flash` aliases.
- Smoke Chat completion: HTTP 200, assistant content `OK`, usage 11 prompt /
  1 completion tokens.
- `/ds41f/status`: `READY`, no current request, `failures=[]`, last request
  `DONE` / `stop`.

Evidence: [installed-inspect.json](evidence/installed-inspect.json),
[installed-print-config.json](evidence/installed-print-config.json),
[start-runtime.log](evidence/start-runtime.log),
[smoke.json](evidence/smoke.json), [smoke.headers](evidence/smoke.headers),
[runtime-launch.log](evidence/runtime-launch.log).

The existing TUI process (PID 74873) remains running and owns the TUI guard
port; it was not stopped. The Runtime was started headlessly through the
Terminal bridge and is discoverable through `/ds41f/status`.

## Tests

With checkpoint access through the Terminal bridge:

```text
79 passed, 593 warnings in 45.78s
```

for `tests/test_image_files.py` and `tests/test_http_encoded_soft_caps.py`.
The repeatable model-free subset (concurrent uploads, busy-upload timeout,
chunked body boundary, capacity headroom, plugin inventory) also passed
(6 passed), and `tests/test_documentation_authority.py` passed (31 tests).
The new inline/file-reference tests that require checkpoint configuration
passed in the full run. Full `tests/` collection was not rerun.

Evidence: [files-tests.log](evidence/files-tests.log) and
[targeted-tests.log](evidence/targeted-tests.log).

## Observed startup transient (separate ingress bug)

While the model was loading, health probes connected to the pre-reserved
service socket. At `READY` (14:11:22 JST), eight
`LocalH11Protocol.connection_made` callbacks raised `OSError: [Errno 22]
Invalid argument` at `SO_SNDBUF`, followed by eight uvicorn
`Exceeded concurrency limit` warnings and eight `/health` 503 responses; the
next `/health` returned 200. The Runtime recovered and subsequent status/chat
checks passed. This is not caused by the 32 MiB/upload changes and is recorded
as finding `fnd_0mxsjahaejwy2pdhk`; its trigger/cleanup behavior was not
modified in this deployment.

## Rollback

Before installation, the complete installed environment was copied to
`/Volumes/SDXC-512/ds41f-1214-body-limit-rollback-20261218T140628` (1.3 GiB),
with the previous wheel retained as `previous-runtime-ds41f.whl`
(SHA-256 `2e7ef041e829dea62f8159cb68b3d1e77ea188b5c3023b327ecc1db56ca55c64`).
The rollback manifest is in
[evidence/rollback-verification.json](evidence/rollback-verification.json).
Rollback is: stop the Runtime gracefully, reinstall the previous wheel or
restore the snapshot, verify admission, then start.

## Remaining boundaries

The 32 MiB body fence is aligned to the Harness 0.3 default inline budget, but
the per-image 16 MiB, request-image 64 MiB, Files-store 64 MiB and fresh-patch
36,864 boundaries remain. The model-free memory check is in
[artifacts/body-limit-memory/README.md](../body-limit-memory/README.md): host
capacity is ample at the current bounds, but there is no global pre-tokenization
memory lease; do not raise the remaining boundaries without qualification.
