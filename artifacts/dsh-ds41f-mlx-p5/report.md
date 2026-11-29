# P5 — Runtime R1 non-2xx request-ID correlation

**Status: complete for R1.** The Runtime now sends `X-Request-ID` on non-2xx
responses, using the same `ds41f.diagnostic_id` as its Projection failure record.
A real Flash-1017 installed-runtime E2E produced an 8-image preparation 400 whose
plugin-log `requestId` exactly matches the Runtime failure record. Streaming SSE
refusals remain outside R1 by construction; R2/R3/R4 were not accepted in this
phase.

Under the [documentation policy](../../docs/documentation-policy.md) this file is
unlisted, source-scoped **EVIDENCE**, not a CURRENT contract.

## 1. What was implemented

| Piece | Change |
| --- | --- |
| Request-id source | `LocalBoundary` assigns `ds41f.diagnostic_id` at ordinary ingress (the same UUID already used by `Projection.begin`). |
| Non-2xx responses | `LocalBoundary.bounded_send` adds `X-Request-ID` at ordinary response start whenever status ≥ 400 and the ingress id exists. `RequestError`, `ValueError`, `ConversionError`, `FileError` and `queue_full` retain explicit headers as defense in depth. |
| Unhandled 500 | A generic `Exception` handler for ordinary MTP adds the ingress id to the framework-generated 500, which is emitted outside `LocalBoundary`. |
| Health 503 | The central response-start injection covers `/health` 503 (and any explicit non-2xx response) even without a Projection failure. |
| Boundary denials | Early ingress denials (host/path/query/content-type/body limits) carry the same header when an id exists. |
| Success paths | No `X-Request-ID` is added to 2xx responses. Streaming responses keep the existing `X-DS41F-Request-ID` header; R1 does not claim to correlate a 200-then-SSE refusal. |
| Content | The header is a random UUID only; no prompt, image or tool content is added. |

Files: [server.py](../../ds41f_mlx/serving/server.py),
[mtp_public.py](../../ds41f_mlx/serving/mtp_public.py).

## 2. Model-free tests

`tests/test_request_id_header.py` adds five checks:

1. a preparation failure returns 400 with a 32-hex `X-Request-ID` that matches
   the Projection failure's `request_id`;
2. boundary denial and an unknown route also carry an id;
3. a successful response has no `X-Request-ID`;
4. an injected unexpected preparation exception produces a 500 whose header
   equals the Projection failure id (client created with
   `raise_server_exceptions=False`);
5. `/health` 503 carries an id even though no Projection failure occurred.

The R1-related suite (`test_request_id_header.py`,
`test_runtime_capacity.py`, `test_request_failure_diagnostics.py`) passes
**27 tests** in the installed Python environment.

## 3. Real installed-runtime E2E

The R1 source was deployed to the installed Flash-1017 environment:

```text
/Volumes/SDXC-512/ds41f-1017/lib/python3.13/site-packages/ds41f_mlx/serving/
  server.py      f2661126cb11e40e6498692702f70d4ac7c058646340f7129e52df940bb6a5cd
  mtp_public.py  85f68005110d645a5313e742951e859b6e726a025222b4e1d2403f2eab69471f
```

Both hashes equal the repository source. The originals are retained at
[evidence/installed-before](evidence/installed-before). The Runtime was restarted
(the model loaded, `/health` ready), then stopped gracefully after the check.

Harness: an isolated `p2test` profile with a real `dsh web` process sent eight
current 1280×720 images through the plugin route. The Runtime rejected the
request during preparation (HTTP 400, `ValueError` at
`prepare_multimodal`) before native execution. Result: **8 checks, 0 failures**.

| Check | Result |
| --- | --- |
| failure, HTTP 400 | PASS |
| plugin-log requestId present | PASS |
| one call, no retry, no offload | PASS |
| log requestId = failure requestId | PASS (`41520cba29644820a34b075488a95c0e`) |
| Runtime failure record with same id | PASS (stage `preparation`) |

This is the first real-Runtime non-2xx correlation: the plugin's `LlmFailure`
carried the header value, and the Runtime's `/ds41f/status` failure ring carried
the same `request_id`.

## 4. P4 completion record

The P4 review's two remaining items are recorded:

- **Status observation scope.** `/ds41f-mlx` now labels counters **since
  activation**, prints the last refusal's age, and shows the text-handoff
  reminder when a refusal exists. `last refusal: none` explicitly says it is not
  a check of the retained JSONL. P4 installed checks are now **19**, with 74
  unit/fixture tests and 3 saved-A5 status regressions.
- **Plugin Manager rendering.** Locale files, detail documents, icon and the
  installed command are verified, but the rendered English/Japanese row, icon,
  detail page, light/dark contrast and 390 px layout remain **unverified**. This
  is a browser-only check and is not claimed by P5.

## 5. Boundaries and residual items

- R1 covers all ordinary **HTTP non-2xx** responses, including framework 500s
  and `/health` 503, via central response-start injection plus the generic 500
  handler. A streaming capacity refusal starts with HTTP 200 and has no client
  status/id; P3's A5(c) remains correctly outside this correlation.
- R3 (provider refusal code/capacity numbers in the mapped failure) was not
  accepted/implemented; the plugin still records `INVALID_REQUEST` and the fixed
  `refusal-suspect` class on this path. The separate A5(e) review recommends
  deferring R3 because R1 correlation plus the Runtime failure record has no
  current client consumer. R3 is refusal-reason visibility, not an SSE request-id
  mechanism; see [A5(e) report](../dsh-ds41f-mlx-a5e/report.md).
- R2 (boot identity), R4 (planner coefficients) and R5 (preflight offload fact)
  remain untouched.
- A5(e) mid-session tool addition and mid-history `systemPromptUpdate:
  in-history` were verified separately after P5 in the
  [A5(e) report](../dsh-ds41f-mlx-a5e/report.md).
- No desktop-profile install; no commit.

## 6. Evidence and cleanup

- [P5 result](evidence/result.json) — 8 checks, 0 failures
- [Plugin attempt log](evidence/logs/attempts-20261128.jsonl) — failure record with requestId
- [Runtime log](evidence/runtime.log) — 400 preparation failure
- [Host log (token redacted)](evidence/host.log)
- [Overlay](overlay.yml), [harness](harness-plugin/index.js)
- [Installed-before source](evidence/installed-before)
- [Cleanup verification](evidence/cleanup-verification.json)

The `p2test` profile, its P5 session/cache entry and temporary shim were removed.
The Runtime is stopped; ports 8000 and 18441 are free. The installed Runtime was
left with the R1 source so the fix is present for the next start; the desktop
profile was not touched.
