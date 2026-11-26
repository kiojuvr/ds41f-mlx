# 2026-11-20 initial investigation: consecutive rejections of requests with images in their history

**Status: unresolved.** We identified the condition that triggered the rejections. We do not yet know what changed after the preceding successful request, what error the client received, or which component should handle a permanent fix. We did not restart the service, change the configuration or limits, or replay production requests. All times are JST.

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
