# Current capabilities and limits

This page owns the current profile comparison and support boundaries. It describes
the checkout's implemented contracts and retained scoped evidence, **not fresh
qualification of every later HEAD or the currently installed package**. Deploy only
an explicitly qualified installed payload; see [operations](operations.md).
Architecture explains ownership; specialized documents explain endpoint semantics.

## DeepInfer current implementation

The unified Runtime on `master` supports official **original Flash, Flash-1017 and Flash-1214**
with Recipe **0.2.0**, one consolidated native semantic extension, and native GLM.
`--checkpoint-variant flash|flash-1017|flash-1214` selects the immutable package identity;
1017 remains the default. Wrong-checkpoint admission and cross-variant paired
state fail closed. Standard-OFF is retired from production; all OFF descriptions
and evidence retained later on this page are historical, not active capabilities.
The published original-Flash release and historical Recipe 0.1 installations remain separate;
[operations](operations.md#local-environment-layout) owns installation selection.
Bounded installed Chat/Messages and direct official Harness acceptance are recorded
in the [development record](deepinfer-development.md); neither renews release scope.

Ordinary `POST /v1/messages` uses official Recipe conversion, native Messages
semantic ownership/accumulation and JSON/SSE, not Messages-to-Chat translation.
It supports text/thinking/signatures, client tools, exact-ID results, in-history
system updates, Recipe-supported additions and inline base64 PNG/JPEG/WebP.
Successful streaming terminates with **`message_stop`**, not Chat's `[DONE]`.
Tool suffix delivery waits for canonical settlement; a `tool_use` stop reason or
argument-end observation alone never authorizes effects. Production sessions
remain **Chat-only**; Messages has no logical-session or persistence contract.
The Anthropic SDK's `?beta=true` marker on `POST /v1/messages` is admitted and
ignored, so the SDK's beta namespace can reach the endpoint; no beta behavior is
negotiated and other routes still reject query strings. The shipped pi-ai Messages
transport's standard `cache_control` breakpoints are likewise admitted on system
text blocks, tool declarations and user content blocks, with the documented
`{"type":"ephemeral"}` shape and optional `5m`/`1h` TTL, and likewise ignored: the
runtime's automatic paired prefix cache remains the only reuse authority, and no
breakpoint reserves, bounds or guarantees a cache hit. pi-ai's per-tool
`eager_input_streaming` boolean is also admitted and ignored: the native Messages
generator already emits fragmented `input_json_delta` events, so the marker changes
neither conversion nor the wire contract, while a non-boolean value still rejects.

Ordinary Messages additionally implements bounded image Files upload/list/delete and
user/tool-result file-ID resolution; see [Files API scope](harness-image-files.md).
Model-free verification is supplemented by [Gate F0](../artifacts/harness-files/gate-f0-report.md):
bounded real-model official Harness File-ID/nested-tool-result transport on macOS.
This is **not general Files lifecycle, complete upstream compatibility or Windows
execution qualification**. IDs/bytes are process-local, deployment-owned and
expiry-bounded, with no persistent attachment storage contract. Files lifetime
does not extend paired KV lifetime. Paginated listing enables the installed official
Harness's oldest-owned-file quota reclamation and single upload retry; see the
[scoped model-free qualification](../artifacts/files-http-soft-caps/quota-recovery/report.md).
Collection listing is now installed in Flash-1017 Production; the
[authorized retry](../artifacts/production-harness-alpha2-retry/report.md) verifies
upload/list/delete and actual File-ID Vision continuation. It does not repeat the
separate client quota-recovery campaign or change persistent Harness configuration.
Individual retrieval/download remain unsupported. Harness must explicitly set
`session-log-deepseek.enabled=false` and keep unsupported tool removal disabled
(`addition-only`). Disabling upload loses server-side event ingestion/acceptance
watermarks, not Harness's local Session persistence, Goal state or compaction.

Messages intentionally rejects documents, URL/path image sources, server/
web-search tools/results, tool-reference results, unknown extensions (including
Harness `dsh_session_log`), tool removal, constrained output,
thinking budgets, `tool_choice:any` and enforced serial selection.
Harness `dsh_plugin_packages` is accepted and ignored. Prompt-based
named selection is not constrained decoding. No Responses parity is added.
The source-retained Recipe 0.2 native patch/wheel now supports nonempty all-deferred
tool declarations: initial schemas remain empty and historical `tool_addition`
blocks activate definitions at their existing canonical positions. Native
conversion/encoding, exact-ID continuation and paired-token lookup checks are
recorded in the [focused correction report](../artifacts/harness-all-deferred/report.md).
The subsequent [isolated alpha.2 E2E acceptance](../artifacts/harness-alpha2-e2e/report.md)
also exercises genuine dynamic tool execution with all-deferred declarations.
Flash-1017 Production now loads the corrected Recipe after the
[successful authorized retry](../artifacts/production-harness-alpha2-retry/report.md):
real all-deferred Tool Call/exact-ID Result, native Messages SSE, Files/Vision
reconstruction and paired cached continuation pass. The
[earlier failed attempt](../artifacts/production-harness-alpha2-promotion/report.md)
remains historical evidence; no `tool_removal` support is added.

The [independent Harness 0.2.2-alpha.2 audit](../artifacts/harness-alpha2-compatibility/report.md)
preserves exact source/installed identities and capability-specific evidence.
Earlier retained actual Harness executions used **0.2.1-rc.2**. The later
[alpha.2 acceptance](../artifacts/harness-alpha2-e2e/report.md) executes the official
published **0.2.2-alpha.2** Web application and Native Messages provider against
isolated corrected Runtime/Recipe and the real Flash-1017 model: 26 native requests,
12 genuine exact-ID Tool Results, scoped plugin-registry changes, explicit/model
Skills and catalog replacement, browser-dispatched `/goal` through automatic round
completion, manual `/compact`, image offload/reacquisition and text cancellation
with healthy continuation. This is bounded configuration/workflow acceptance, not
universal alpha.2, Plugin-management, MCP, Goal or recovery qualification; official
artifact identities and the source-tag/binary-provenance distinction are in the
report. `addition-only` can deactivate tools by filtering declarations/history,
but does not support in-history removal and may change canonical prompt identity.
Removal-specific performance is unmeasured. Earlier automatic-compaction evidence
retains its own scope; this alpha.2 sample exercises manual compaction. The
[README profile patches](../README.md#using-deepseek-harness) distinguish protocol
requirements from these bounded acceptance settings and adjustable client policy.
Thinking OFF is the tested envelope, not a protocol requirement; non-`off` effort
must not conflict with provider `thinking: disabled`, including agent-default-model
or Session overrides. Other reasoning configurations are not thereby incompatible,
but do not inherit this Harness E2E qualification. The earlier
[authorized dynamic-tool implementation check](../artifacts/harness-dynamic-tools/report.md)
is **BLOCKED** at the authoritative removal-encoding gate: current official Recipe
still supplies no deactivation encoding. Its historical probes reproduced removal
rejection and the independent all-deferred failure. The later focused correction
fixes only all-deferred declarations in the source-retained native artifact and
reuses the exact alpha.2 projection; `tool_removal` remains explicitly rejected.
That correction alone did not establish interactive or agent lifecycle acceptance;
the later E2E report above supplies the newly demonstrated bounded scope.

The [rc.1 compatibility audit and real-model Web E2E](../artifacts/harness-rc1-compatibility/report.md)
qualifies the restricted Native Messages lane against official **0.2.2-rc.1**:
41 admitted requests, exact-ID Tools including harmless running-tool cancellation,
retained multiple images, offload, stale-ID reupload (also after a Harness restart),
manual compaction and one completed Goal round, with **15 exact-ID Tool pairs**.
**CLOSED — PASS within the verified Native Web / Native Messages compatibility scope**.
Broader Cordis/Plugin lifecycle behavior remains partially qualified;
`tool_removal` remains unsupported and Session-log upload remains disabled.
These limitations are not silently promoted to support, nor aggregated into a
PARTIAL verdict for the verified Native integration. No complete upstream feature
parity, Runtime/configuration fix or production promotion follows from this evidence.
Windows Desktop-specific behavior is outside this compatibility campaign and is not included in its verdict.
No Windows acceptance requirement remains.

## Profiles

| Capability | `mtp-serving-v1` | `mtp-singleton-v1` |
| --- | --- | --- |
| Selection | CLI default; either package-fixed checkpoint variant | Explicit; same MTP package |
| Physical execution | Pinned oMLX Target/DSpark, ProductionScheduler-owned | Bounded guarded singleton MTP |
| GLM distribution | Native default; portable explicit alternative | Same installed distribution |
| Ordinary APIs | Recipe 0.2 Chat Completions and native Messages, JSON/SSE; health/models | Specialized session API |
| Independent conversations/edits | Safe paired-prefix reuse or miss, including branches | Exact session extension/frozen fences |
| Active execution | One native-active generation; independent requests queue, not batch | One response lease/live session |
| Optional stateful Chat | 16 logical conversations; streaming only | One process-lifetime session |
| Function tools | Recipe-authoritative calls and exact-ID results | Pinned weather/dedicated-client contract |
| Sampling/reasoning | `generation-policy-v1` | Greedy/thinking-off contract |
| Native persistence/restore | Unsupported | Unsupported |
| Images | Resource-budgeted inline Chat/Messages and bounded Messages file IDs; paired continuation | Unsupported |
| Network | Loopback default; explicit trusted private LAN | Literal IPv4 loopback/exact Host |

These profiles do not grant each other API, persistence, image, concurrency or
application qualification. Historical retired OFF [API](api.md); current protocols:
[ordinary MTP](mtp-production-serving.md), [production logical sessions](production-sessions.md)
and [bounded singleton](mtp-local-release-candidate.md).
GLM selection is fixed by the installed distribution, not a request option or
performance inference. Native admission failure refuses startup, never switches
to portable. See [exact distribution admission](runtime-admission.md#glm-execution-distributions).
This bounded native promotion does not enlarge API/image/long-context qualification.

## Capacity, resource policy and defaults

| Boundary | Current contract |
| --- | --- |
| Text core | At most **1,048,576 total tokens**, or the smaller checkpoint-configured range |
| Ordinary MTP output | Integer **1..393,216**; omitted: **8192** non-thinking, **65,536** thinking low/high, **131,072** thinking max |
| Ordinary MTP total admission | Actual recipe prompt + requested output must fit the total envelope |
| Ordinary MTP body | **32 MiB** bounded JSON ingress; byte budget is not a token estimate |
| Ordinary paired cache | 18 complete immutable pairs shared with logical-session pins (16 conversations + two publication slots), plus reserved null block; ordinary lookup is exact root-tail matching over the **8 most recently registered tails**, while a pinned lease restores its exact pair by hash; upstream lookup/refcount/LRU, no separate eviction authority. Active/restored handles are additional |
| Production logical-session identities | 16 retained logical conversations, one native-active generation; 600-second nonbusy idle retirement (30-second sweep). 4096 non-reusable lifetimes/process and 65536 reserved application correlations/session; exhaustion fails closed |
| Singleton | **8192 total / 768 output**, 1 MiB body; its specialized limits remain unchanged |

The output ceiling is a capability, not mandatory generation or output-sized KV
preallocation. State grows with actual executed tokens. EOS, recipe completion,
tools and application cancellation can terminate far below it. Auto output in
Chat uses runtime budget calculation; it is not an unlimited-completion promise.
Thought/runaway loops, agent loops, timeouts and operator cost are separate policies.

First-party OFF core evidence actually reached the 1M consumed frontier; ordinary
MTP composes retained long-context execution/state evidence with affected serving
acceptance. This is **not** a new near-1M HTTP/agent endurance campaign or a claim
that arbitrary maximum-length workloads have been tested. The measured OFF
maintenance/document-ingestion class accepts long initial prefill latency.
Source-scoped evidence: [very-long text core](very-long-context-production-qualification.md)
and [ordinary serving](mtp-production-serving.md#long-context-promotion-evidence-and-retention).

## Generation controls

Ordinary MTP advertises **`generation-policy-v1`**. Request defaults:

| Parameter | Default |
| --- | --- |
| temperature / top_p | **1.0 / 1.0** |
| top_k / min_p | 0 / 0.0 |
| repetition / presence / frequency penalty | 1.0 / 0.0 / 0.0 |
| seed | null; best-effort, not a reproducibility guarantee |
| reasoning | Headless: Off / effort `none`; TUI Runtime launch: saved preference, initially `max` |

Explicit greedy uses temperature zero. Advertised reasoning efforts are `none`,
`low`, `high`, `xhigh`, `max`; `xhigh` is an accepted compatibility spelling for
canonical effective `high`, not an independent model effort. Recipe conversion
already maps `minimal` to `low` and `medium` to `high`; ds41f's post-conversion
`generation_policy.reasoning_policy` canonicalizes retained `xhigh` to `high`.
No thinking token-budget control is supported.
For Chat Completions, `--default-reasoning-effort` overrides
`DS41F_DEFAULT_REASONING_EFFORT` (headless fallback `none`). The TUI passes its
saved preference as that CLI option; the environment overrides the saved preference
on TUI startup, and Settings can change it for the next launch. Omitted or
explicit-null reasoning controls use the Runtime default; explicit non-null
`reasoning_effort` or `thinking`, including Off, takes precedence. The same null
fallback covers Messages `thinking` and `output_config.effort`. `/health`
advertises the effective default and the Recipe wire aliases in
`chat_defaults.reasoning_effort` and `generation_policy.reasoning`. This option
does not change the singleton's thinking-off contract. See
[operations](operations.md).
DeepInfer ordinary Recipe 0.2 additionally resolves nonthinking `top_p=1` and
thinking temperature `1` / minimum `top_p=.95`; these are official converted
settings, not a change to the retained original-Flash release's default evidence.

Sampling is request-owned. Retained session reasoning mode/effort is frozen and
changes reject; stateless reasoning is request-owned. Retained production sessions
also freeze tool declarations. Unsupported controls reject rather than silently
changing semantics.

External clients own workflow settings and tool-result continuation. An ordinary
request that omits fields gets defaults for **that request**, not hidden
inheritance of previous UI choices. Browser workflow snapshots are retired; the
TUI retains only Runtime launch default reasoning settings. See
[generation controls](generation-policy-investigation.md).

## Streaming, recovery and effects

- Recipe owns JSON/SSE projection; bytes, yields, `[DONE]` and HTTP success are not
  canonical-token acknowledgements or permission to replay a request.
- OFF stateful streaming uses demand-driven live recipe chunks and a bounded
  pending batch; final canonical `last_turn` publication is separate from delivery.
  Ordinary MTP streaming/outcomes have Scheduler-owned settlement semantics;
  neither is the other's transport or retry contract.
- Production logical sessions use expected-count/application-UUID correlations,
  not singleton sequence headers. Identical POSTs reject; GET observes canonical
  outcomes without execution. No automatic generation resend or native restore.
- Incomplete/unrepresentable tool or reasoning boundaries can be unrecoverable.
  Partial chunks do not authorize effects or invented transcript repair.
- Tools execute outside the runtime. Application reservations/known results do
  not promise crash-safe or distributed exactly-once side effects. Unknown outcomes
  remain fenced; process restart is not effect reconciliation.

## Bounded inline images

The separately qualified OFF Chat Completions core allows up to **four inline
single-frame PNG/JPEG/WebP images**, 16 MiB encoded bytes and 4M source pixels each,
processor-planned aspect ratios (no fixed 1:2–2:1 guard), high/default/auto detail, within **8192 expanded multimodal positions
including reserved output**. Remote/file URLs, low detail, animations, multimodal
Responses/Messages and excess context are outside this envelope.

New images are encoded once; retained old image identities/spans must remain exact.
Ordinary MTP removes the four-image and 8192-position development caps: actual
expanded prompt + requested output must fit the checkpoint context. Output remains
1..393,216 (Auto reserves the lesser of remaining context and that ceiling).
The independent [aspect-ratio Production correction](../artifacts/extreme-aspect-ratio/report.md)
removes the fixed 2:1 admission guard. An 8:1 Files-backed image and ordinary
tool-result paired continuation passed native acceptance; 4:1/1:4, 8:1/1:8 and
selected one-pixel shapes have model-free packing coverage only. The ordinary
checkout now follows the checkpoint Processor's per-image expanded-position limit
(**1024 for Flash-1017**), not the earlier portrait qualification value 1014.
The [per-image token-boundary correction](../artifacts/per-image-expanded-token-admission/report.md)
executes the reported 1582×1084 / 1016-position case and a Processor-planned
3024×588 / 1024-position image in an isolated native candidate, including paired
reuse. The subsequent [69689d5 Production installation](../artifacts/production-multimodal-69689d5/report.md)
passes the same boundary through installed HTTP Files/Messages; Production now
uses the Processor-defined limit. Other extreme 1024-position grids have geometry
coverage, not new native acceptance.

Per-image format/detail, planned geometry, 16 MiB and 4,194,304 pixels remain
independent of that Processor-defined position limit. Retired nonordinary/OFF
preparation/restore retains its separate 1014-position qualification guard. Ordinary requests admit at most **600 image occurrences**, matching
Harness rc.2's default request count, with an independent **64 MiB encoded-byte
residency** ceiling. Every occurrence is fully validated and identity-accounted.
Original Flash (`flash-original-woa-v1`) and non-ordinary/legacy paths retain the
aggregate **16,777,216 source-pixel** and **36,864 planned ViT-patch** fresh-work
ceilings at the verified paired frontier (or genuine miss). For ordinary
**Flash-1017 and Flash-1214** (`IMAGE_PRE_WOA`: `sequential_pixels=True`,
`sequential_patches=True`), current source defaults `ProductionMTPBackend` to
**chunked per-segment Vision embeddings** (`vision_embedding_mode = 'chunked'`,
`StreamingImageEmbeddings` + P6 `release_before`, measured in the
[chunked-embedding residency report](../artifacts/chunked-embedding-residency/report.md))
with a **128-entry / 1 GiB** content-addressed `VisionFeatureCache`, and removes
both the aggregate source-pixel cap and the cumulative 36,864 fresh-patch cap.
CPU decoding/normalization and ViT encoding execute strictly one image at a time,
and P6 releases consumed embedding rows after each sealed segment so live output
residency stays bounded by one P6 segment regardless of total image count;
per-image pixel/byte/token/single-frame limits, the 64 MiB encoded-byte and
600-occurrence ceilings, the 32 MiB JSON body fence, and the context envelope
remain intact. See the earlier [scoped pixel correction](../artifacts/fresh-vision-soft-caps/report.md)
for the original pixel-only step. Every source still receives full per-image validation/decoding,
one at a time; queued sources remain encoded bytes, not decoded images. Wire age
can defer early work charges but cannot authorize a cache hit or bypass the actual
fresh-work checks. The [historical-image aggregate fix](../artifacts/historical-image-aggregate-admission/report.md)
passed isolated native continuation with 20 occurrences / 16,955,588 source pixels;
the [b2f7654 Production installation](../artifacts/production-multimodal-b2f7654/report.md)
subsequently passed the same boundary through installed HTTP Files/Messages. Existing byte, occurrence,
body, context and cache limits are unchanged. For Flash-1017/1214, historical
patches beyond the legacy 36,864 threshold still validate complete paired layout
before restoration on a hit, while independent Messages requests with
`sequential_patches=True` can now reconstruct uncovered historical occurrences
both on `C = 0` misses and on whole-image-safe `C > 0` partial hits (instead of
failing with `fresh_vision_patch_budget` or `historical_image_coverage` when
a cache miss or partial prefix hit occurs). Chat Completions and Production
Sessions still require complete paired coverage for historical images. The independent
[paired-byte bugfix](../artifacts/paired-byte-qualification/report.md) removes the
qualification-only 12 MiB projected-pair and 192 MiB retained-root rejection.
Projection remains a structural validator and logical-byte measurement, not a
physical-memory reservation. Finite isolated native continuation reached 26,481
canonical positions with 38,272 historical patches; removing the cumulative patch
ceiling in chunked mode is model-free verified together with the earlier 7-image
real-model chunked measurement, not an arbitrary visual context or 600-image
endurance qualification. There is no new Vision context window or screenshot-count cap.
The deployed
[independent Messages rules](mtp-production-serving.md#paired-capture-and-restore)
admit actual C=0 misses or genuine whole-image-safe C>0 pairs, charging uncovered
occurrences fresh and verifying sources before native start. Native offload,
automatic compaction and reacquisition exercise this path in the finite C8 PASS;
see the [operational completion contract](multimodal-runtime-plan.md) and
[promoted installed acceptance](../artifacts/multimodal-runtime/production-completion.md).
C2 remains PARTIAL overall. These rules reuse ordinary MTP, not tool replay.

[Isolated qualification](../artifacts/cached-image-admission/report.md) executes
12 screenshot occurrences and cached continuations without admission overrides,
including native running cancellation. It separately measures maximum-body,
near-1M-position, 600-occurrence queued metadata; that is **not** 600-image model
execution. Harness's 600 is a request compatibility reference, not an execution
promise. Intersecting image spans still reject; no earlier paired state is
discarded to force a cold miss. Broader conditional-discount reconstruction
retains complete historical-coverage and supported-paired-layout requirements.

The existing **32 MiB entire JSON body**, **64 MiB retained Files allocation**,
queue serialization, checkpoint context/output and paired-cache residency limits
remain independent. Current source removes the default 128-entry Files ceiling,
charging encoded bytes plus Python metadata/mapping allocations to the existing
storage budget instead; optional operator count policy remains. This
[originally model-free correction](../artifacts/files-http-soft-caps/report.md)
is now installed by the [Production retry](../artifacts/production-harness-alpha2-retry/report.md). These are not full compatibility
with Harness's **128 MiB raw Files** budget; the 20 MiB represented inline-image
budget now fits inside the 32 MiB JSON body fence. In particular, Runtime 400
does **not** trigger official image offload. Official projection and
compaction can change the prefix and invalidate the pair; surviving historical
images require an independently compatible pair or the narrow independent
Messages C=0 / whole-image-safe C>0 source admission.
The [finite integrated E2E](../artifacts/multimodal-runtime/phase4-e2e-native.md)
passes nine-source/ten-read official acquisition, compatible reuse, four offloads,
automatic strict-shrink durable compaction, C=0 and whole-image-safe C>0
reconstruction, new-occurrence reacquisition and continuation. This is scoped
C1/C3/C4/C5/C8 and normal C6 evidence, not indefinite endurance or general recovery.
C2/C7 and broader C6/C9 remain PARTIAL. One loaded application/model per process
is supported; same-process model reclamation/reload is not qualified.
See [Files bounds](harness-image-files.md) and the
[compatibility assessment](../artifacts/harness-image-capacity/report.md).
600-occurrence key construction, queued metadata and official offload are
model-free tested; source-pixel, source-byte and body guards remain independent.
This does not qualify arbitrary maximum-context visual execution. Ordinary text
and legacy OFF limits are unchanged.

`/health` and `/v1/models` expose ordinary `vision_admission` resource bounds,
`implemented_total_tokens` and `expanded_capacity_model_execution: unverified`.
The ordinary Vision budget response uses `implemented_total_tokens`, not
`qualified_total_tokens`. Source/synthetic MLX tests cover >4 images and >8192
positions. DeepInfer has bounded real-model evidence for six images / 9,353 expanded
prompt positions with the earlier Recipe 0.1 package, then one small Chat image
and cached follow-up with Recipe 0.2. See the [scoped development evidence](deepinfer-development.md).
This is not maximum-capacity, long-context/memory or visual-quality qualification;
later bounded official Harness Files/Vision execution is recorded below, separate
from the historical Phase 3 inline-fallback result. Health's conservative
`unverified` field is not a claim that no bounded model case has ever passed.

Image identity is included in
upstream paired-cache hashes; after prefill only the existing target/DSpark pair
is executable authority. Prior-message images require compatible paired coverage
except for the narrow independent Messages source rules above. A genuine
whole-image-safe C>0 pair can reconstruct uncovered historical occurrences
(subject to the aggregate patch envelope on legacy profiles, or chunked per-segment
streaming on ordinary Flash-1017/1214); fresh last-message images retain safe-miss
prefill. Logical Chat lease loss never falls back to reconstruction. MTP requires
two terminal text tokens for the existing N-2 prompt capture/P5 handoff.
See [Vision/MTP seam audit](mtp-vision-integration.md) for delta acceptance scope.
The original Vision delta did not publish an installed package; subsequent local
MTP delivery is recorded in the [runtime closure](runtime-completeness.md).
OFF idle persistence and exact fresh-process restore do not re-run old images.
The original OFF receipt alone is not MTP qualification; the linked MTP delta
acceptance is separate. Neither is general visual-quality proof, larger-image/
context qualification or broadened release/R1 qualification. See [OFF API](api.md#bounded-multimodal-developmentcore-extension)
and [original image qualification](multimodal-production-qualification.md).

## Applications

- **Operator TUI:** Runtime Start/Stop, launch Settings, readiness, metrics/logs
  and diagnostics; [operator console](operator-chat.md),
  [live metrics and controls](operator-live-observability.md). Q leaves Runtime
  running. No conversations, Web control, Browser launcher or tool executor.
- **Browser Chat / acquisition / PDF:** retired, including the application server,
  assets, workflows, leases and effect ledger. These were not moved into Runtime.
  Bounded inline Runtime Vision and production logical sessions remain supported.
- **Ordinary clients/OpenCode:** standard Chat Completions and generic client-owned
  tools; no compulsory singleton session/fence protocol. Client acceptance is
  source/version-scoped, not a universal all-client compatibility certificate.
- **Official Harness 0.2.1-rc.2:** Multimodal-Runtime is operationally complete
  within the [declared Production envelope](multimodal-runtime-plan.md#supported-production-envelope):
  macOS/M3 Ultra 512 GB, Flash-1017, Recipe 0.2.0, native GLM/paired MTP,
  **Thinking OFF**, three current image occurrences, aggregate reconstruction
  patches within 36,864, automatic pressure/retention/summary cap 8192/1024/2048,
  ordinary output 1200 and generic retries zero. Other reasoning/output
  recommendations do not inherit this integrated qualification. Windows Harness
  qualification is post-closure operation, not an implementation blocker.
  Earlier direct native Messages text and actual read-only
  file-tool/result continuation passed with supported option exclusions; see
  [historical acceptance](operations.md#deepinfer-daily-operation-and-harness).
  A later **macOS/M3 Ultra 512 GB, Runtime 0.23.0 (`2fdea4f`), Recipe 0.2.0,
  original Flash-1017, Thinking OFF/native paired MTP/GLM** static Web task passed
  official write/edit → external host render → read_image/native Messages,
  with four explicitly grounded correction cycles and complete paired traces.
  Chromium stayed outside Seatbelt; actual PNGs used official Files-to-inline
  fallback. That historical run did not qualify Files API, Windows image,
  Chromium-inside-Seatbelt, cancellation or dynamic tool updates.
  [Phase 3 report](../artifacts/visual-feedback-loop/phase-3-report.md).
  Subsequently [Gate F0](../artifacts/harness-files/gate-f0-report.md) qualified a
  bounded real-model macOS File-ID/nested-tool-result path. The completed milestone's
  [repaired loop](../artifacts/repaired-visual-loop/report.md) records 27 native
  generations, six screenshot-verified correction cycles, seven distinct Vision
  encodes and 85 historical-image occurrence reuses. Eight distinct screenshots
  transferred through Files; the eighth was prepared but not encoded or executed.
  Independent visual evaluation improved 4/9 → 8/9, with a 29px grid discrepancy.
  Overall **PARTIAL**: request 28 (17,471 prompt positions, 2,600 reserved output,
  seven historical plus one fresh image, 38,272 aggregate / 4,784 fresh patches)
  rejected before inference at conditional paired-byte fallback. Which guard
  failed—12 MiB projected pair or 192 MiB retained roots—was not recorded. Its
  unarchived in-memory rejection trace is an evidence-retention gap, not demonstrated
  paired numerical corruption. The later [paired-byte bugfix](../artifacts/paired-byte-qualification/report.md)
  removed both qualification-era ceilings and diagnosed the separate Windows
  incident at that combined guard; its original exceeding operand also remains
  unknown. Neither correction retroactively completes this loop or qualifies
  Windows Harness workflows. This does not qualify eight-image execution,
  long-term arbitrary-image continuity or general Files/document lifecycle.
  Current checkpoint-specific setup is in
  [Using DeepSeek Harness](../README.md#using-deepseek-harness).
  This historical observation is not comprehensive Agent/Harness compatibility;
  no replacement Harness is bundled or process-managed by the TUI.
- **Rust:** raw OFF HTTP/SSE/process boundary; no Rust model/KV/parser owner and no
  claim of a supported Rust MTP application seam.

External clients retain native Chat Completions and Messages and generic
client-side function-tool protocols. Model-specific orchestration, history and
tool execution belong to those clients or a future dedicated Harness, not Runtime.
Do not mutate an admitted runtime environment to install application dependencies.

## Completion and unsupported scope

Ordinary MTP's paired restore and Scheduler/P5 settlement boundaries are closed for
the supported path. **READY_FOR_SCOPED_RELEASE** for the declared single-operator
local / explicitly trusted-private-LAN runtime, assessed at implementation
`79e96fdd3d12165caf40a885ef3773a768efbcda`; see the
[release assessment](runtime-completeness.md#general-local-runtime-release-assessment).
No broader scope or package promotion follows from that decision.
**Separate-machine trusted-LAN acceptance PASS**: the
[Windows-to-Mac evidence](remote-lan-windows-acceptance.md) records real LAN
health/models, ordinary Chat JSON/SSE and Mac operator correlation.
This remains a trusted-LAN / single-operator boundary; authentication, TLS,
Internet exposure and multi-user serving are unsupported.

Local default-MTP promotion is approved by the [runtime closure review](runtime-completeness.md).
No native MTP persistence/restart recovery, shared/batched MTP execution, sessionized Responses/Messages, cross-backend KV portability,
server-side arbitrary tools, distributed/crash-safe exactly-once effects,
Internet/multi-tenant security or above-checkpoint context claim is granted.
Ordinary trusted-LAN serving has no authentication or TLS; wildcard bind is not a
security boundary. Unsupported stateful stop-string rollback is not added.

A local seal, build success, inspect success, old receipt or directory name is not
fresh real-model/release acceptance. Full R1 verification, package publication,
and one-way release projection remain separate checkpoints;
see [implementation decisions](implementation-plan.md).
