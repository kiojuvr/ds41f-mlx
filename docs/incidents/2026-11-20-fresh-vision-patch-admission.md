# 2026-11-20 initial investigation: consecutive rejections of requests with images in their history

**Status: resolved for the deployed runtime (2026-11-28), with the original history
changes still unknown.** We identified the condition that triggered the rejections
and reproduced it; we did not recover what changed after the preceding successful
request or the incident client's own configuration. The countermeasures were
deployed and verified end-to-end on the running environment: an image-carrying
Harness session with the same image-history/cache-miss condition now receives the
actionable refusal and is not resubmitted. The original investigation did not
restart the service, change limits or replay production requests; the later
authorized deployment and E2E are recorded separately. All times are JST.

**Deployed and verified.** Countermeasures 1, 2 and 4 are implemented in this checkout and now installed in `/Volumes/SDXC-512/ds41f-1017` as source `f2233ae`; item 3's chunked-embedding candidate is implemented and measured with the real model, and the 36,864-patch guard is retained ([item 3 measurement](#item-3-candidate-and-measurement)). The installed Runtime passed admission and an image-carrying Harness E2E: Vision executes for under-guard requests, and the cold 8-image history is refused with the bounded `fresh_vision_patch_budget` reason, remedy text and no automatic resubmission; see [deployment and image E2E](#deployed-and-verified). A read-only comparison had identified the previous deployed source `960036e` exactly, and a real Harness client recognised the new refusal while treating the old delivery path as a retryable transport failure ([deployed-source and real-client verification](#deployed-source-and-real-client-verification)). The incident's own client configuration and history changes were not captured, and no capacity envelope replaces the guard; no limit changed.

## Impact and observations

We conducted a read-only investigation of the running `ds41f-1017` environment (`mtp-serving-v1`, PID 60720). Sources were the public `/health` endpoint and the loopback operator API (`:18441/ds41f/status` and `/ds41f/logs`). Because log retention is limited, the table records the values needed to correlate events. It contains no prompts, images, or credentials.

| Observation | Evidence |
|---|---|
| Last success before the failures | Scheduler ID `36799231b5b9480f80d7f4dbc2974ba7`; `cached=550847 canonical=554030 published=True`. This does not establish that the next request belonged to the same conversation or shared the same prefix. |
| 13:54:44–13:55:44 | Twelve consecutive requests failed, each with a distinct request ID. The first was `cf80bb87711442188db0f372f1bccf4e`. All twelve recorded `stage=historical_image`, `ValueError`, and `validate_workload:79`, with `cached=0 published=False` at settlement. The records do not establish that these were twelve automatic retries of the same request. |
| Last failure | Request ID `bb1f0643b4194a95ab9adfaaceb6d6ff`, scheduler ID `7e81b49f6bc44be3b919e2cfd0e3523a`. The request had 557,498 input tokens and generated none; `native_started=false`, `runtime_fatal=false`. Log entries 4561–4564 recorded, in order, the rejection, request termination, settlement, and a Uvicorn `RuntimeError`. We have not verified the HTTP status or the error body the client saw. |
| Around 13:56 | `/health` reported `ready`, `model_ready=true`, and `fatal_error=null`, with no running or queued requests. These were request-level failures, not a service outage. |

## Immediate cause and open questions

Line 79 of the deployed [`MultimodalInput.validate_workload`](../../ds41f_mlx/runtime/multimodal.py) raises `aggregate image patch budget exceeded (fresh Vision workload)`. For each image whose start position is at or beyond `C`, the end of the restored prefix, the check counts `grid[0] × grid[1]` patches. It rejects the request if the sum **exceeds 36,864 patches**. This measures fresh Vision work, not source pixels, image count, or LLM input tokens. The [scheduler](../../ds41f_mlx/serving/production_mtp.py) runs the check after cache matching and before native generation starts. If `C=0`, even previously submitted images count toward the current request's workload.

The `cached=0` settlement and the point of failure are consistent with the cache providing no credit for historical images. We did not capture per-request image counts or patch totals, cache candidates or reasons for rejecting them, or the client type, settings, or changes to its history. History changes (including image offload or summarization), cache incompatibility, and cache eviction are possibilities to investigate, not established causes. We confirmed that the workload exceeded the limit; we did not observe an out-of-memory (OOM) failure.

## What earlier tests established

- The [fresh Vision hardware test](../../artifacts/fresh-vision-soft-caps/report.md) succeeded with five uncached images totaling 17,039,360 source pixels and **36,117 patches**. The limit removed was the one on total source pixels. A separate five-image case exceeded the patch limit and was rejected before model load; it demonstrates neither successful execution nor OOM above the limit.
- The same report examined buffer lifetimes. Input buffers can be released after each image, but the embeddings produced for all images remain live until prefill, alongside restored state and temporary prefill buffers. The current MTP implementation cannot reserve memory for all of these before Vision starts. The 36,864-patch limit is a conservative guard, not a physical memory threshold. [Verifying that cached historical images are excluded from the count](../../artifacts/cached-image-admission/report.md) is distinct from raising the limit on fresh work.
- The [Harness rc.1 tests](../../artifacts/harness-rc1-compatibility/report.md) verified the pre-submission image count control (`maxImagesPerRequest`), `image/offload`, and manual `/compact`. An image count limit does not guarantee a patch budget. We have not confirmed that Harness automatically reduced and resubmitted any request in response to these rejections.

## Workaround and criteria for a permanent fix

To resume work, start a new conversation with a text handoff and only the images needed. This does not recover the failed conversation history. Repeating the same request, restarting the service, or changing the limit is not in itself a fix.

1. **Explain the first failure.** In an isolated environment, use the same sequence of synthetic images to compare full prefix reuse, a partial match, no cache, and a modified history. Without retaining request bodies or images, correlate request IDs, image counts, total and fresh patch counts, cache candidate availability and rejection reasons, the actual `C`, and Harness offload/compact events. If the incident history cannot be reconstructed, distinguish reproduced conditions from inferences about the incident.
2. **Trace the rejection to the client.** For both streaming and non-streaming requests, verify what the client receives and what triggers resubmission. Consider reporting predictable capacity rejections separately from internal exceptions: tell the client the limit, the fresh workload, and that the input must be reduced. Do not rely on unconditional retries of identical input or on rerunning tools for recovery.
3. **Validate capacity separately before changing the limit.** Test not only full cache hits but also partial hits and cold-cache requests combining long text with images. Measure peak memory, available host memory, memory pressure, and swap from Vision through prefill and finalization. Compare checking resource availability up front with consuming embeddings in chunks. Test behavior just below the limit, safe rejection above it, resource release after cancellation, and successful handling of subsequent requests. Keep the existing guard until these checks pass.

To close the incident, reproduce and explain the failure path, verify that users receive an error they can act on, and retain boundary and regression tests for the chosen design. Increasing capacity is not a requirement for closure.

## Proposed countermeasures

**Items 1, 2 and 4 are implemented and deployed; item 3's candidate is
implemented and measured, and its guard is retained.** Nothing below assumes a
cause or changes the status above. Items are ordered by
how much of the incident's own evidence each one unlocks. Line numbers are this
checkout's; the deployed installation is a separate source identity, so each
code-level statement here needs the same confirmation the record already asks of
every other claim. See [implementation status](#implementation-status-source-only)
for what landed, what each acceptance item still lacks, and which decisions were
made while implementing.

### What the recorded evidence cannot distinguish

These are properties of the source as it stood when the incident was investigated,
not observations of the incident requests. Items 1, 2, 4 and 5 are the gaps the
[implemented countermeasures](#implementation-status-source-only) close; item 3
remains the path analysis the reproduction confirms.

1. **`cached=0` does not establish a cache miss.** `request.cached_tokens` is
   assigned at one place in [`_schedule_waiting`](../../ds41f_mlx/serving/production_mtp.py),
   after the workload checks. A request rejected by the patch budget settles with
   the upstream default whatever the restored frontier was. The first row of the
   correlation table is therefore consistent with both a miss and a large `C`.
2. **One stage name covers two rejections.** `historical_image` is set before both
   the coverage guard and the workload check, so it names the
   `historical image pair unavailable; image replay/re-encode forbidden` rejection
   and the patch-budget rejection equally. Only the message distinguishes them.
3. **The patch-budget message is reachable on one path only.** Preparation charges
   only the images the wire marks as non-historical, and a request whose total image
   patches stay within the limit never reaches the check. Above the limit a usable
   candidate that does not cover the historical images is refused by the admission
   callback before restoration, with the coverage error; a usable candidate that does
   cover them leaves exactly the non-historical set that preparation already
   accepted, so its own workload check cannot fail. The observed message therefore
   requires that no restoration be obtained at all: the admission callback, which is
   registered
   precisely because the total exceeds the limit, never runs, and an independent
   Messages request then skips the coverage guard and charges every image at a zero
   frontier. This narrows the open question rather than answering it. The failing
   requests should be Messages requests without a logical session whose cache lookup
   produced nothing usable, and three outcomes still have to be told apart: no
   candidate block, a candidate that could not be leased or had no payload, and a
   candidate whose restoration failed with no shorter fallback. A Chat Completions
   request, a production session, or a partial restoration would have reported a
   different message.
4. **The rejection is delivered as a retryable server error.** A scheduler rejection
   reaches a non-streaming client as HTTP 503 with type and code `internal_error`,
   because the delivery path re-raises it as a runtime error and the API boundary
   maps runtime errors to 503. A streaming request keeps its 200 response and the
   body ends without an error frame. Neither tells a client that repeating the same
   input cannot succeed, and 503 is the ordinary invitation to retry.
5. **The failure record carries no workload numbers.** The patch, frontier and
   pair-byte fields are in the published-field allowlist in
   [`observability.py`](../../ds41f_mlx/observability.py), but they are populated
   only inside the admission callback, which does not run on the path above. The
   failure record is also created before metrics are projected and does not copy
   them, so a rejection leaves no image count, total patches, fresh patches,
   candidate frontier, restored frontier or required image frontier.

### 1. Close the diagnostic gap

Acceptance: a rejected request leaves the rejection kind plus image count, total
patches, fresh patches, the candidate frontier and the restored frontier in the
bounded failure record, with no prompt, image, body, path or traceback added.

- Store an allowlisted numeric snapshot in the failure record when it is created,
  instead of relying on the metrics projection that runs afterwards.
- Keep the candidate frontier and the restored frontier as separate fields. A
  pre-restoration rejection must record the restored frontier as absent, not as
  zero, or the ambiguity above survives.
- Record a cache-outcome reason code that separates no candidate, a candidate with
  no usable payload or lease, a failed restoration and a refused candidate.
- Split `historical_image` into a coverage stage and a fresh-workload stage, and
  classify both as capacity rejections rather than `unexpected_exception`.
- Keep the delivery failure a separate, clearly secondary record so it is not read
  as a second fault.

### 2. Give the client an error it can act on (criterion 2)

Acceptance: a deterministic capacity rejection is not retryable-looking, both
protocols and both transports deliver the same machine-readable reason, and no
client resubmits the same input.

- Carry a structured payload from the Scheduler to the response instead of an
  exception type or message. The Scheduler currently keeps only the string form of
  the failure, the delivery path re-raises it as a runtime error, and the API
  boundary in [`server.py`](../../ds41f_mlx/serving/server.py) maps runtime errors to
  503, so reclassifying the exception alone reaches the client with no numbers and
  no remedy.
- Use separate codes for the patch budget and for insufficient coverage. Reducing
  the image set does not necessarily resolve a coverage rejection, so the two must
  not share one "required reduction" field.
- Publish only fields already safe for the bounded record, and define where they
  appear in each protocol's error object. The local profile replaces the message
  with the code, so a message-only remedy would be lost there.
- Return 4xx rather than 503, and emit an error event before closing a streaming
  response instead of ending it.
- Carry the remediation the workaround section already requires: reduce the images
  in the history, or start a new conversation with a text handoff.
- Confirm with real clients for Messages and Chat Completions that the rejection is
  recognized and that identical input is not resubmitted automatically.
- The capability metadata already publishes the patch limit and that historical
  images require a paired cache. Confirm the client reads it, and publish the
  fresh-workload budget as well if it does not; an image count limit cannot bound a
  patch budget.

### 3. Treat chunked embeddings as a candidate, not as a fix (criteria 1 and 3)

Acceptance: with the existing guard retained, chunking is shown not to split an
image across a boundary, and peak residency is measured where restoration, prefill
and checkpoint capture overlap. Replacing the guard is a separate decision that
follows from those measurements.

- Every fresh embedding is currently built before prefill and handed to one
  deferred append in [`internal_mtp.py`](../../ds41f_mlx/serving/internal_mtp.py), so
  a cumulative patch count stands in for simultaneous residency. Consuming them per
  chunk would bound residency by the chunk, and it is the change that could make a
  cold or partial request executable. It does not by itself remove the rejection
  path: whether an uncovered historical image may be re-encoded is a policy decision
  in the coverage guard and the admission callback, not a memory decision. The
  [earlier report](../../artifacts/fresh-vision-soft-caps/report.md) deferred the
  capacity work on the same grounds.
- The wired-limit lease is a limit set and restore, not a reservation, so acquiring
  it before Vision would not create an admission check. Replacing the fixed guard
  needs a measured envelope, not a reordering.
- Record the decision the current code leaves implicit: for an independent Messages
  request with no usable restoration, either reject with the item-2 coverage code or
  re-encode the uncovered images within the fresh budget. The code today permits the
  second and the guard enforces the first.

### 4. Reproduce and retain boundary tests (criteria 1 and 3)

- Matrix, split by the API shapes that exist: independent Chat Completions and
  independent Messages in both transports, and a production session in SSE only,
  which is its only supported shape. Synthetic images only; correlate request IDs,
  image counts, total and fresh patches, the candidate and restored frontiers and
  offload/compact events without retaining bodies or images.
- Separate the cache outcomes the reason code must distinguish, and the three
  candidate histories this record already lists: encoded-identity change (the cache
  key covers the digest and grid of every covered image), prefix change from
  offload, summarization or compaction, and eviction from the bounded retained root
  set.
- Decide whether a pre-native capacity rejection should leave a production session
  usable with a reduced input. Today the scheduler's publication path marks the
  session unrecoverable on any error, which conflates a capacity rejection with lost
  paired state.
- Retain tests at the limit minus one and plus one, on no restoration, on a full
  reuse, on the absence of 503, on the streaming error event, and on the numeric
  content of the failure record.

### Implementation status (source only)

This change set adds `ds41f_mlx/capacity_rejection.py` as the one bounded refusal
contract (codes, numeric workload facts, cache outcome, remediation) and the
regression module `tests/test_fresh_vision_patch_admission.py`. It does not deploy,
restart, or replay anything, and it changes no limit.

**Item 1 — diagnostic gap (acceptance met in source).** A refusal now leaves, in the
128-record failure projection:

| Field | Content |
|---|---|
| `category` / `rejection_code` | `capacity_rejection` plus `fresh_vision_patch_budget`, `fresh_vision_pixel_budget` or `historical_image_coverage` |
| `capacity.image_count` / `total_patches` / `fresh_patches` / `fresh_pixels` | the workload the decision actually used |
| `capacity.fresh_frontier` | the charge frontier that was applied |
| `capacity.candidate_frontier` | the last block the cache offered, absent when none |
| `capacity.restored_frontier` | null when no restoration was obtained, never zero |
| `capacity.required_image_frontier` / `patch_budget` / `pixel_budget` | the requirement and the unchanged limits |
| `cache_outcome` | `no_candidate`, `lease_unavailable`, `payload_unavailable`, `restore_failed`, `refused`, or a retained-lease variant |

The record is built from the refusal at creation; the later metrics projection is no
longer the only carrier. `historical_image` is split into
`historical_image_coverage` and `fresh_vision_workload`, and both are classified as
`capacity_rejection`, not `unexpected_exception`. A delivered refusal no longer adds
a second failure record; the regression asserts exactly one record per request. No
prompt, image, body, path, or traceback was added: the test includes a marker string
in the prompt and asserts it is absent from the whole snapshot.

**Item 2 — actionable client error (acceptance met in source for the delivery shape;
real-client confirmation missing).** The Scheduler now sets the existing
`RequestOutput.error_code` / `error_metadata` fields with the bounded refusal instead
of leaving only an exception string. Where the reason appears:

| Surface | Status | Reason |
|---|---|---|
| Non-streaming Messages and Chat Completions | 400 | `error`: `message`, `type: invalid_request_error`, `code`, `retryable: false`, `remediation`, `capacity`, `cache_outcome` |
| Streaming Messages | 200 (committed before admission) | one `event: error` frame with `{"type":"error","error":<the same fields>}`, then close without `message_stop` |
| Streaming Chat Completions | 200 (committed before admission) | one `{"error":<the same fields>}` data frame, then close without `[DONE]` |

A streaming response commits its status before the Scheduler lane has admitted the
request, and prefetching the first output before returning the response would remove
the SSE liveness the transport relies on during long prefill. The 4xx requirement is
therefore met on the non-streaming surfaces; the streaming surfaces carry the same
machine-readable reason in an error event and omit the success terminator, where the
recorded behavior ended a 200 stream with no error frame at all. Separate codes are
used for the patch budget, the pixel budget, and insufficient coverage, so a smaller
image set is not implied to fix coverage. The local singleton profile does not
execute the ordinary Scheduler path, so this refusal cannot occur there; the fields
are not message-derived, so the code-only message substitution cannot erase them.
The capability metadata now also publishes `fresh_workload_budget` (patches, and
pixels where aggregate pixel validation applies); `max_request_patches` and
`historical_images_require_paired_cache` were already present. A real Harness client
(DSH 0.2.2-rc.5's direct DeepSeek Messages adapter, the adapter the historical
acceptance configuration used) was then run against this checkout and the deployed
wheel: the new refusal reached it as `INVALID_REQUEST` with the remediation text and
was not resubmitted with two retries available, while the old delivery path produced
`TRANSPORT` and three identical requests. Not verified: that the client reads the
capability keys, or that the client would not resubmit under a different retry
policy; the incident client's own settings were not captured (the historical
acceptance file records `maxRetries: 0`).

**Item 4 — reproduction and retained tests (source reproduction done; deployed
comparison now done).** The module reproduces the incident's own signature — a
Messages request whose prior-turn occurrences are deferred at preparation, a genuine
`no_candidate` cache outcome, all eight images charged at a zero frontier, 38,272
fresh patches against 36,864 — and now yields 400 `fresh_vision_patch_budget` with
the numbers above, rather than the 503 the previous source produced. The matrix covers independent
Messages and Chat Completions in both transports and a production-session SSE turn
with synthetic images; it distinguishes no candidate, no payload, no lease, failed
restoration, and a refused candidate; and it keeps the three candidate histories
(encoded-identity change, prefix change, eviction) as real misses. Boundary tests
retain limit − 1 / limit / limit + 1, no restoration versus full reuse, the absence
of 503, the streaming error event, and the numeric failure-record content. The
`offload`/`compact` cases are prefix changes constructed at the token/cache boundary,
not observations of a Harness offload or compaction event; that correlation, and any
comparison against the deployed source identity, remain open.

**Decision made while implementing item 4.** A deterministic refusal before
`native_started` now leaves a production session's record intact (same
`request_count`, frontier, history, and retained pair) with `last_error` set to the
code. Previously any error marked the session `unrecoverable`, conflating a
capacity refusal with lost paired state. The refusal still cannot be converted into
a successful continuation by shrinking input in place — the session's canonical
history is fixed — so the remediation remains a new conversation with a text
handoff, and a reduced first turn is shown to be admissible by the test.

**Item 3 — chunked embeddings and residency (acceptance met in source, guard
retained).** The candidate is implemented but not selected in production: a
`MultimodalInput.encode_stream` producer encodes one complete image when a suffix
segment first needs it, merges only that segment's positional slice, and releases the
row after the segment that ends the span; P6 calls the release after each sealed
segment. Model-free tests show every image is encoded whole and exactly once even
when its span crosses a planned segment boundary, that chunked merging equals the
eager rows, and that failure/close releases sources and rows. Production remains
`vision_embedding_mode == 'eager'`.

With the guard retained, two real-model runs on Flash-1017 (mode order reversed
between runs) measured a 61,860-token cold request with seven spread 1280×720 images
(33,488 patches, seven P6 segments), a partial hit restoring 61,862 tokens plus two
fresh images, and a full reuse. MLX peak was unchanged (305.25 vs 305.23 GiB cold;
289.34 vs 289.35 GiB partial); chunked embedding residency fell from seven rows
(~41.4 MiB) to two rows (11.8 MiB); process footprint peak fell by ~10–14 GiB and the
host reserve proxy rose by ~10–14 GiB in the cold long-context case, consistently in
both mode orders. Host pressure free reached 25% (no swap) in both modes, driven by
the long-context cold request rather than embedding rows. An eighth large image
(38,272 patches) is still rejected before model load. The guard therefore stays: the
measured benefit does not provide the envelope a replacement needs. Full method,
evidence and caveats: [item 3 measurement record](../../artifacts/chunked-embedding-residency/report.md).

Decisions recorded while implementing item 3: keep the guard; keep chunking opt-in
for qualification rather than a production default; keep the coverage refusal rather
than re-encoding uncovered historical images (measured restoration overlap is
already host-tight, and re-encoding would add Vision work outside the fresh budget
without restoring the canonical identity/lease); the wired-limit lease remains a
set/restore, not an admission reservation.

Remaining for a future capacity change: measure a replacement envelope across
long-context prefills, partial restoration and checkpoint capture, not only
embedding rows; this record intentionally does not do that.

### Deployed-source and real-client verification

Read-only; no deployment, restart, or production request. Full method, evidence and
caveats are in the [verification record](../../artifacts/deployed-client-verification/report.md).

**Deployed source identity.** The installed manifest names commit
`960036e9d831f25d1fa948e3d932cbce302427f1`; all **114 of 114** deployed Runtime
Python files are byte-identical to that commit. The deployed line 79 of
`runtime/multimodal.py`, the single `historical_image` stage at
`serving/production_mtp.py:118`, and the 503 mapping at `serving/server.py:373` are
present exactly as the record described. The deployed wheel has no
`capacity_rejection.py`, no cache-outcome instrumentation, no
`RequestOutput.error_code`, and no `fresh_workload_budget`. The countermeasure commit
is not installed.

**Real client.** The historical acceptance configuration uses fields of the direct
DeepSeek Messages adapter (`@deepseek-ai/dsh-llm-deepseek`, mounted as
`deepseek-official`), which is what DSH 0.2.2-rc.5 ran against an isolated
`$DSH_HOME` profile with the provider pointed at a model-free ordinary server from
each source. With a two-retry provider policy:

| Server source | Requests | Client code | Client message |
|---|---|---|---|
| this checkout (`7940e51`) | **1** | `INVALID_REQUEST` | patch budget exceeded …; reduce the images … or start a new conversation |
| deployed (`960036e`) | **3** (1 + 2 retries) | `TRANSPORT` | `DeepSeek Messages transport failed` |

The old three requests are byte-identical, so the retry resubmitted the same input;
the new refusal is not retried and carries an actionable message. The shipped
classifier maps a 400 or `invalid_request_error` to `INVALID_REQUEST` and an abrupt
stream end to `TRANSPORT`, and the retry executor only repeats the provider's
retryable codes, which do not include `INVALID_REQUEST`. A pi-ai cross-check on the
non-streaming path reproduces the same retry difference (new 400: one request; old
503: three) and also shows that pi-ai's Messages transport is not the incident client
and cannot stream to this server because its beta request adds a query string.

What remains open: the deployed installation still runs the old delivery path; the
incident's own client settings and history changes were not captured, and the
historical acceptance file records `maxRetries: 0`, so the twelve recorded failures
are not proven to have been automatic retries; the end-to-end task carried no image,
so image-carrying admission is covered by the regression tests rather than by this
client run.

### Item 3 candidate and measurement

Full method, evidence and caveats: [chunked-embedding residency record](../../artifacts/chunked-embedding-residency/report.md).

- Candidate: `encode_stream` / `StreamingImageEmbeddings`, a P6 release hook, and an
  opt-in `vision_embedding_mode`; production stays eager and every admission limit is
  unchanged ([test_chunked_vision_embeddings.py](../../tests/test_chunked_vision_embeddings.py),
  5 passing; focused Vision/admission regression 210 passing plus two known
  environment-profile failures).
- Real-model measurement (two runs, mode order reversed): cold 61,860-token request
  with seven spread images and 33,488 patches; partial hit restoring 61,862 tokens
  plus two fresh images; full reuse. Chunked rows 2 / 11.8 MiB versus 7 / ~41.4 MiB;
  MLX peak unchanged; process footprint peak and host reserve improved by ~10–14 GiB
  in the cold case; no swap; pressure free reached 25%.
- Guard retained: a 38,272-patch request is rejected before model load. The
  measurements show embedding residency is not the peak driver and chunking alone
  does not justify replacing the guard.

### Deployed and verified

The new Runtime is installed in `/Volumes/SDXC-512/ds41f-1017` (source `f2233ae`,
wheel SHA256 `2693bc4b…`) with installed admission PASS, unchanged execution
identity/Recipe/native GLM/checkpoint/dependencies and a verified Runtime-only
rollback archive. The acceptance Runtime was started with the real Flash-1017
checkpoint, exercised through DSH 0.2.2-rc.5's direct Messages adapter and then
gracefully stopped.

- Under-guard image path: `read_image` of a real PNG reached the Runtime, the
  answer described the image correctly, and the follow-up restored the paired
  prefix (`cacheReadTokens 5,852`).
- Eight 1280×720 images accumulated across eight Harness turns with normal paired
  reuse. Resuming with a changed top-level system prompt produced a genuine cache
  miss (`cached_tokens=0`, 13,252 prompt tokens); the Runtime recorded
  `capacity_rejection` / `fresh_vision_workload` /
  `fresh_vision_patch_budget` with image_count 8, total and fresh patches 38,272,
  budget 36,864, restored frontier null and `no_candidate`.
- The client received `INVALID_REQUEST` with the remediation text and exit 1; the
  access log shows exactly one `POST /v1/messages` with `maxRetries: 2` available,
  so the identical input was not resubmitted. `/health` stayed ready with no fatal
  error.
- A separate first attempt that restarted the Runtime to clear cache hit stale
  Files-API ids (404 during preparation, one replacement attempt, still 404). That
  is an independent Files-persistence finding, not the patch-budget refusal; the
  successful run kept the process and file ids alive.

Full evidence: [deployment and image E2E record](../../artifacts/production-fresh-vision-f2233ae/report.md).

### Separate Files-API stale-id finding (deployed `4d4a9df`)

The restart/stale-id observation above is recorded as finding
`fnd_0mwzybjen3r0zzhq6` and handled separately from the patch-budget refusal.
With the installed `f2233ae` source a `file_not_found` named only the first
unresolved file ID. The shipped DSH 0.2.2-rc.5 adapter invalidates exactly the IDs
its provider detail names and permits one stale-ID retry per request, so a
resumed history holding two stale IDs spent that retry on a partial repair and the
second request still failed with 404. Checkout source names every unresolved ID in
one bounded `file_not_found`, so the same history is invalidated in full and the
retried request reaches the Runtime's normal refusal instead of a file error. This
was promoted to Production in source `4d4a9df` and verified against the running
Runtime with the shipped adapter and a real model: after a restart the Runtime
returned one rejection naming both stale IDs, the adapter re-uploaded both, and
the retried request produced a real answer
([promotion record](../../artifacts/production-4d4a9df/report.md)). File IDs stay
process-local: a Runtime restart still requires the client to re-upload the
images, and this does not add Files persistence.

Model-free before/after evidence with the real shipped adapter:
[stale Files-ID recovery](../../artifacts/stale-file-id-recovery/report.md).

### Future client-side proposal (recorded 2026-11-28, not implemented)

The deployed Runtime now answers the incident condition, but the investigation's
remaining blind spot is the client side. The following proposal is recorded only;
no Harness bundle, client log, Runtime protocol change or adapter change was made
in this session, and none should be read as current behavior.

**Proposal: a ds41f-specific DeepSeek Harness bundle with a content-free failure
log.** Three separable pieces:

1. **Client policy (A案).** A ds41f-scoped bundle that reads
   `/health`/`/v1/models` capability metadata (including `fresh_workload_budget`
   and `historical_images_require_paired_cache`), sizes image offload to the
   Runtime's fresh-workload budget, treats a likely cache miss (new session/prefix
   change) conservatively, surfaces `fresh_vision_patch_budget` and
   `historical_image_coverage` as a new-conversation-with-text-handoff action
   instead of an automatic retry, and recovers Files-API stale ids after a Runtime
   restart. The Runtime stays a standard Messages endpoint.
2. **Content-free client failure log (official-API request-log analogue).** A
   local-only, bounded JSONL ring under `$DSH_HOME/logs` recording: time,
   session/turn/step/attempt, effective provider/model/settings identity, HTTP
   status, provider `code`/`type`, Runtime request id, retry decisions
   (provider/agent/stale-file), usage and cache tokens, message count and image
   count/bytes, a normalized-history digest, and offload/compaction events. Never
   prompts, image bytes, tool output, credentials or headers. This is what would
   have answered the incident's open questions: whether the twelve failures were
   automatic retries, what changed in the history, and which error body was
   received.
3. **Correlation prerequisites.** The Runtime currently returns
   `X-DS41F-Request-ID` only on streaming responses; extending it to every response
   (and optionally the error object) is a small Runtime change. The direct DSH
   adapter also collapses provider errors to `INVALID_REQUEST` and drops the
   provider `code`, status and response headers; preserving them on the failure
   object is a small adapter change needed for deterministic plugin behavior.

Acceptance sketch for a later authorized session: content-free log tests and
rotation; a live under-guard image request, a cold eight-image refusal, and the
restart/stale-file case each traceable to the Runtime failure record by request id;
no prompt/image bytes in the log; and no automatic resubmission. Privacy and
retention are local-only and bounded by default; uploading such logs is a separate
decision. This proposal mitigates, but does not retroactively recover, the
2026-11-20 client state.

### Non-fixes

Unchanged: raising the limit, repeating the request, restarting the service and
re-running tools. The workaround is no longer needed for the deployed Runtime:
items 1 and 2 are installed and verified against a real image-carrying Harness
client.

### Suggested order

The minimal reproduction for item 4 was built first and landed as a regression test
in the same change set as items 1 and 2, so the next occurrence is decidable and
actionable. The deployed-source comparison, real-client verification, deployment
and image-carrying E2E are done for the delivery shape, and item 3's candidate is
measured with its guard retained. Any capacity change remains a separate decision.
