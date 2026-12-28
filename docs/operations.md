# Production operations

The unified Runtime on `master` is **MTP-only**. Original Flash and Flash-1017 use
separate package-fixed installations with shared Recipe 0.2 Chat/Messages semantics.
Flash-1017 has received the authorized in-place Multimodal-Runtime promotion;
[completion and rollback](../artifacts/multimodal-runtime/production-completion.md)
record its exact installed payload and acceptance.
The [first corrected-Recipe promotion attempt](../artifacts/production-harness-alpha2-promotion/report.md)
was rolled back after a malformed acceptance fixture. The authorized
[2026-11-01 retry](../artifacts/production-harness-alpha2-retry/report.md) **passed**:
It installed the retained `87fc245` Runtime and corrected Recipe 0.2.0. The later
[authorized SSE heartbeat promotion](../artifacts/production-sse-heartbeat/report.md)
installed Runtime source **`960036e9`** in the same Production environment,
without changing Recipe, native GLM, checkpoint, dependencies or client settings.
The [authorized fresh-Vision refusal deployment](../artifacts/production-fresh-vision-f2233ae/report.md)
superseded it with Runtime source **`f2233ae8`**, actionable capacity refusals
(4xx/SSE reason and remedy), an unchanged 36,864-patch guard and a verified
image-carrying Harness E2E. The
[authorized pi-ai and Files-id promotion](../artifacts/production-4d4a9df/report.md)
then superseded that with Runtime source **`4d4a9dfe`**: the pi-ai `?beta=true`,
ephemeral `cache_control` and `eager_input_streaming` admissions plus the aggregate
unresolved Files-API id rejection, verified through the shipped direct adapter and
pi-ai transport including a Runtime restart. The
[authorized E11 decode-pipeline deployment](../artifacts/production-0af0910/report.md)
then installed Runtime source **`0af0910`**: ordinary `start` enables
`DecodePipeline(8)` by default (`--no-decode-pipeline` is the kill switch),
`/health` reports the pipeline counters, admission identity and the native,
Recipe and dependency payloads are unchanged, and the Runtime is left running on
`127.0.0.1:8000` with 315 evals / 0 failures after two real requests. Each step
gracefully stopped the acceptance Runtime and retained a verified Runtime-only
rollback; prior rollbacks are unchanged.
The [authorized WP-V1 head-overlay deployment](../artifacts/production-wpv1-20261202T151726Z/report.md)
then installed Runtime source **`c035f55`** with the five-overlay oMLX payload
(`head-weight-once` last): the only changed executable file is
`omlx/patches/deepseek_v41/head.py` (`4cc40064…` → `e53419fb…`), admission and
the `1c2c5c38…` identity are unchanged, and the checkpoint, numerics, Recipe,
native GLM and dependencies are identical. The deployment gate re-ran the
previously unverified items on the installed payload: cold TTFT within the
admitted payload's own run-to-run spread, **identical** MLX peak memory after
load and after an 8K request, bit-identical seeded high-thinking output and
image-request output, byte-identical capacity/vision/thinking code, an 8K
built A/B at **−7.45 / −7.50 %** per token with identical canonical tokens and
283-slot checkpoints, and an identical live two-turn session. The full
Runtime+oMLX rollback archive is retained at
`/Volumes/SDXC-512/ds41f-1017-wpv1-rollback-20261202T151726Z/`, and the Runtime
is left running on `127.0.0.1:8000` with 355 pipeline evals / 0 failures after
two real requests.
The [authorized capacity-freeze deployment](../artifacts/production-capacity-freeze-20261203T003817Z/report.md)
then installed Runtime source **`fa0eee4`** (ds41f wheel only): the oMLX head,
checkpoint, numerics, Recipe, native GLM, dependencies and the `1c2c5c38…`
identity are unchanged. A loaded Runtime now caches and freezes the admitted
checkpoint capacity document before model load, so a later loss of checkpoint
file access no longer turns `/health`, `/v1/models` or requests into 500;
startup admission still needs live access. The live gate made `config.json`
unreadable (mode 000) on the model-ready process and received 200 from health,
models and a Chat request, then restored the file mode and verified the content
hash. The ds41f-only rollback archive is retained at
`/Volumes/SDXC-512/ds41f-1017-capacity-freeze-rollback-20261203T003817Z/`, and
the Runtime is left running on `127.0.0.1:8000` with 0 pipeline failures.
The authorized **MLX main-HEAD promotion** then installed Runtime source
**`071ee4e`** on MLX / mlx-metal **`0.33.0.dev20261205+f581aec`**, built from
upstream `f581aec` (the `v0.32.5` tag `cfc675e9` is an ancestor), with the same
oMLX 0.7.0 + five overlays, the unchanged mlx-lm pin and a same-source rebuilt
GLM native extension; ds41f wheel **`2c00bb1d`**, manifest **`960919ff`** and
identity **`25a5352e…`**. The promotion gate was the 30/30-seam H5 conformance
receipt and the 8K/32K cold smoke. After promotion the installed interpreter
admission passes, `/health` reports the adopted dependency identity and native
GLM, and a real Chat request returned 200 with decode-pipeline counters 240
blocks / 30 attempts / 0 failures. The previous production venv is retained at
`/Volumes/SDXC-512/ds41f-1017-mlx0322-rollback-20261205T034928Z/` (16,441
files), and the Runtime is left running on `127.0.0.1:8000`; see the
[promotion report](../artifacts/production-mlx0325-20261205T035222Z/report.md).
The authorized **WP-A..E combined performance promotion** (`prod-2026-12-09-wpae`)
then installed Runtime source **`ff9297e`** with the ten-overlay oMLX 0.7.0
payload (`compressed-growth` through `prefill-fused`, oMLX wheel **`4289577e`**,
ds41f wheel **`01b5d694`**, manifest **`26ddbe9f`**) on the unchanged MLX
`0.33.0.dev20261205+f581aec`, mlx-lm, Recipe 0.2.0, native GLM, Flash-1017
checkpoint and execution identity **`25a5352e…`**. The promotion gate was the
30/30-seam H5 conformance receipt (`1f2348ce…`) and the 8K/32K cold smoke
(`6b32910d…`: `40.154 / 40.313 tok/s`, TTFT `16.105 / 36.728 s`, peak
`+0.290 / +0.428%`). After promotion the installed admission passes, `/health`
reports `status: ready` with `glm_profile: native` and `DecodePipeline(8)`, three
real Chat requests (including a 2,265-token paired-cache continuation) returned
HTTP 200 with 1,240 blocks / 155 attempts / 0 failures, and the acceptance
process gracefully retired via `SIGTERM`. The previous production venv is
retained untouched at
`/Volumes/SDXC-512/ds41f-1017-mlx0325-rollback-20261209T021656Z/` (16,519 files);
see the [promotion report](../artifacts/production-wpae-20261209T021656Z/report.md).
The authorized **holistic optimization promotion** (`prod-2026-12-10-holistic`)
then installed Runtime source **`1efdb01`** with the eleven-overlay oMLX 0.7.0
payload (`compressed-growth` through `holistic-dspark-decode`, oMLX wheel
**`592b686d`**, ds41f wheel **`185b1db9`**, manifest **`9e522146`**) on the
unchanged MLX `0.33.0.dev20261205+f581aec`, mlx-lm, Recipe 0.2.0, native GLM,
Flash-1017 checkpoint and execution identity **`25a5352e…`**. The promotion gate
was the 30/30-seam H5 conformance receipt (`4ee676bb…`) and the 8K/32K cold
smoke (`e5f72029…`: `44.498 / 44.579 tok/s`, TTFT `16.038 / 36.479 s`, peak
`+0.034 / +0.033%` vs `prod-2026-12-09-wpae`). After promotion the installed
admission passes, `/health` reports `status: ready` with `glm_profile: native`
and decode-only Engram-aware `DecodePipeline(8)` (`resolved_layers: [7, 23, 31]`),
four real requests (three Chat requests including a 2,163-token paired-cache
continuation plus a `/v1/messages` check) returned HTTP 200 with 1,600 blocks /
40 skipped prefill blocks / 120 attempts / 0 failures, and the acceptance
process gracefully retired via `SIGTERM`. The previous production venv is
retained untouched at
`/Volumes/SDXC-512/ds41f-1017-wpae-rollback-20261210T052448Z/` (16,528 files);
see the [promotion report](../artifacts/production-holistic-20261210T052448Z/report.md).
Standard-OFF production startup, admission and provisioning are retired. Historical
release receipts remain source-scoped evidence; the obsolete installations were
removed during the approved 2026-10-22 cleanup, not migrated or requalified.

The bundled Browser Chat application and Chat Server are retired. No bundled
replacement Harness exists. External clients use the existing native Chat
Completions and Messages APIs; successful inference does not establish
comprehensive Agent/Harness compatibility.

This page owns installation, publication and everyday operation. Use
[capabilities](capabilities.md) for profile support/limits,
[architecture](architecture.md) for state/execution ownership and
[implementation plan](implementation-plan.md) for development decisions.
Starting or inspecting a package is not fresh qualification of this checkout.

Current admission is [installed execution admission](runtime-admission.md), not
checkout provenance or a local environment seal. Historical M20/source-delivery
instructions are preserved in Git (`c1d1f716:docs/archive/operations-source-seal.md`)
and are not production launch instructions.

## Visual-session capacity and recovery

Ordinary image admission distinguishes Harness's 600 request occurrences from
fresh Vision work. Every image is still fully validated and charged against the
unchanged source-byte and per-image pixel guards. Current source defaults
ordinary `ProductionMTPBackend` to **chunked per-segment Vision embeddings**
(`vision_embedding_mode = 'chunked'`, releasing consumed embedding rows after
each sealed P6 segment) with an expanded **128-entry / 1 GiB**
`VisionFeatureCache`, and removes ordinary Flash-1017/1214's cumulative
36,864 fresh-patch rejection alongside the earlier
[scoped source-pixel correction](../artifacts/fresh-vision-soft-caps/report.md)
(retaining both aggregate limits on original Flash `flash-original-woa-v1` and
retaining per-image, 64 MiB encoded-byte, 600-occurrence, 32 MiB body, and
context-envelope bounds everywhere). On sequential-patch profiles, independent
Messages requests above 36,864 patches reconstruct uncovered images cleanly on
both `C = 0` misses and whole-image-safe `C > 0` partial hits, while Chat
Completions and Production Sessions still require complete paired coverage for
historical images; `/health` and `/v1/models` publish `max_request_patches: null`,
`patch_workload_validation: "chunked_per_segment"`, and
`vision_embedding_mode: "chunked"`. This Runtime-only Python update (source
`1b4f2a0`, wheel SHA-256 `e4cc1135…`, six changed Python modules plus
`provenance.source_commit`) is installed in `/Volumes/SDXC-512/ds41f-1214` with
`ds41f inspect --profile mtp-serving-v1` PASS and the **unchanged**
`4415b1f1ba6327ddbca7573550c596ea072b22a38b54e5204f16c7e231723dab` execution
identity (oMLX 40 overlays, MLX, Recipe 0.2.0, native GLM, and Flash-1214
checkpoint untouched); the verified Runtime-only rollback archive is retained at
`/Volumes/SDXC-512/ds41f-1214-chunked-vision-rollback-20261228T164200Z/previous-runtime-ds41f.tar.gz`
(SHA-256 `8d6ab873…`). The earlier Flash-1017 Production promotions
recorded above removed source pixels while keeping the eager 36,864 guard; see
the [chunked-embedding residency report](../artifacts/chunked-embedding-residency/report.md)
for the real-model Flash-1017 measurement. The independent
[paired-byte bugfix](../artifacts/paired-byte-qualification/report.md) removes the
old 12 MiB projected-pair / 192 MiB retained-root qualification ceilings.
Logical-byte diagnostics are not MLX allocations or process footprint; snapshots
and restores are not assumed free. Existing cache ownership/eviction remains.
The finite 26,481-position native qualification does not promise arbitrary
context, host load or image counts.
The installed isolated path demonstrates twelve screenshot occurrences without
admission overrides, paired continuity, native cancellation and fail-closed misses.
Maximum-body/near-1M-position queued metadata is model-free tested, not model
execution. Neither this nor Harness's count reference promises arbitrary visual
context or 600-image residency. Do not apply the older experiment's test override
to any installed Runtime. That historical qualification did not change Production;
the later Multimodal-Runtime promotion is recorded above.
The 32 MiB JSON body, 64 MiB encoded request residency, Files storage, context,
output, queue and paired-cache limits remain independent. Current source removes
only the default 128-entry Files ceiling and charges metadata/mapping allocations
as well as encoded bytes to a separate 64 MiB retained-storage budget. Optional
operator count policy remains. This [originally model-free correction](../artifacts/files-http-soft-caps/report.md)
is now installed in Production, including collection listing. The client-side
[bounded official Harness quota recovery](../artifacts/files-http-soft-caps/quota-recovery/report.md)
uses listing, oldest-owned deletion and one upload retry; the retry promotion
checks upload/list/delete and File-ID Vision, not a new Harness quota campaign.
Inline fallback still has to fit the ordinary body limit. See
[capability limits](capabilities.md#bounded-inline-images) and the
[compatibility assessment](../artifacts/harness-image-capacity/report.md).

The [historical-image aggregate source fix](../artifacts/historical-image-aggregate-admission/report.md)
was subsequently promoted with `Multimodal-Runtime` source `b2f7654` into the
existing `/Volumes/SDXC-512/ds41f-1017` installation. The
[installed acceptance and rollback record](../artifacts/production-multimodal-b2f7654/report.md)
verifies HTTP Files/Messages continuation with 20 occurrences / 16,955,588 source
pixels, then cached-only continuation, aligned paired settlement/publication,
zero replay/repack and graceful exit. Dependencies/checkpoint are unchanged;
encoded-byte, per-image, fresh-work and other independent limits remain. This
finite installation acceptance is not a new Harness/endurance campaign.

The [per-image expanded-token correction](../artifacts/per-image-expanded-token-admission/report.md)
was subsequently promoted as `Multimodal-Runtime` source `69689d5` into the same
Production environment. [Installation and rollback](../artifacts/production-multimodal-69689d5/report.md)
record installed HTTP Files/Messages acceptance of 1014/1016/1024-position images
and genuine paired continuations, plus safe fresh-budget refusal. Ordinary
per-image positions now follow the checkpoint Processor limit (1024 for
Flash-1017), not the old 1014 portrait qualification. Other resource limits,
dependencies, checkpoint assets and retired OFF qualification remain unchanged.

Do not expect a Runtime 400 to cause Harness offload. Official rc.2 offload is
triggered by its adapter's `IMAGE_OFFLOAD_REQUIRED`, not arbitrary HTTP errors.
Offload or automatic summary compaction changes canonical tokens. The promoted
Runtime selects an actually compatible complete pair or reconstructs independent
Messages at C=0 / a whole-image-safe C>0 prefix, with available current sources
and normal fresh-work admission. Removed occurrences need no obsolete bytes.
This is current-projection execution, not historical tool replay or uncertain
request retry. Logical Chat leases and broader conditional-discount refusals
remain unchanged.

The historical integrated **Thinking OFF acceptance configuration** is the
[executed Harness configuration](../artifacts/multimodal-runtime/phase4-e2e-evidence/effective-configuration.json):
Harness 0.2.1-rc.2, `deepseek-official` / native Messages, image count **3**,
quantum **1**, automatic pressure **8192**, retention **1024**, summary cap **2048**,
ordinary output **1200**, generic provider retries **0**, session-log upload off
and addition-only tools. The numeric bounds and retry choice are bounded rc.2
test choices, **not required or recommended production limits**; Session-log
disablement and avoiding removal are compatibility requirements. Output, image/offload, compaction and retry policy
remain client decisions within Runtime admission. Use current sources whose
aggregate reconstruction work fits **36,864 patches**; count three alone does not
ensure this. See the [2026-11-20 incident and open design questions](incidents/2026-11-20-fresh-vision-patch-admission.md) for a production refusal at this boundary. Other reasoning/output settings have not inherited integrated
qualification. See the [README profile patches](../README.md#using-deepseek-harness)
for route requirements, base-profile dependencies and provider/agent reasoning
conflict handling; the separate alpha.2 acceptance below used different bounds.
Headless rc.2 automatic pressure compaction is supported; `/compact` as task text is not
a human-command dispatch mechanism.

Keep one application/model lifetime per process and monitor physical reserve,
pressure and swap. Files are process-local/expiry-bounded (installed Production:
64 MiB retained allocations without a default count cap), not
purged by offload; inline fallback must fit the smaller Runtime body limit.
Unavailable attachment bytes require reattachment/operator action. A Runtime
restart still loses every file ID; checkout and installed Production report all
unresolved IDs in one `file_not_found` so the shipped adapter can invalidate them
within its single stale-ID retry
([Files contract](harness-image-files.md#native-post-v1messages-references)).
Summaries can
truncate or fail strict shrink without replacing history. Resource refusals are
not guaranteed automatic recovery. Stop and reconcile incomplete protocol or
uncertain effects; never resend an unsettled generation. Gracefully stop/restart
for model replacement; same-process model reclamation and native restart
persistence are not supported guarantees. C2/C7 and broader C6/C9 qualification
remain PARTIAL; see the [closure scope](multimodal-runtime-plan.md). Windows
Harness qualification is post-closure ordinary operational work.

## Local environment layout

The development repository is `/Volumes/SDXC-512/ds41f-mlx`; its internal
`.venv` is for development, not installed production execution. The persistent
installed Runtime environments for `master` are:

| Variant | Environment | State / evidence |
| --- | --- | --- |
| Original Flash (`flash`) | `/Volumes/SDXC-512/ds41f-0910` | Retained unchanged; 2026-10-22 cleanup snapshot only |
| Flash-1017 (`flash-1017`) | `/Volumes/SDXC-512/ds41f-1017` | Promoted in place to `4d4a9dfe` (2026-11-28); installed admission, image-carrying and pi-ai/Files admission E2E passed; acceptance process gracefully retired |

Flash-1017's current installed admission/acceptance is bound by the
[pi-ai and Files-id promotion](../artifacts/production-4d4a9df/report.md), following
the [fresh-Vision refusal deployment](../artifacts/production-fresh-vision-f2233ae/report.md),
the [Runtime-only heartbeat promotion](../artifacts/production-sse-heartbeat/report.md)
and the [corrected-Recipe retry](../artifacts/production-harness-alpha2-retry/report.md);
original Flash's older snapshot is **not fresh admission or qualification**.
Do not reprovision either existing environment. The Flash-1017 build directory
`/Volumes/SDXC-512/ds41f-1017-build` was removed; original Flash retains only
`/Volumes/SDXC-512/ds41f-0910-build/runtime-wheels` for publication provenance.
The former Flash-1017 package's recorded temporary wheel directory was no longer
present at promotion. A verified RECORD-owned rollback snapshot and the new wheel
are retained at the paths in the completion record.

Dependency source exports and build outputs are not installed Runtime execution
dependencies: provisioning copies packages, native assets and the Recipe tokenizer
into the selected environment. A missing build directory is **not** a reason to
recreate or modify an installed Runtime. Provision only into absent environment/build
targets; see [Provision / publish](#provision--publish). Keep disposable source-test
environments separate as specified in [source verification](verification.md).
[Environment consolidation](environment-consolidation.md) records cleanup scope.

### Historical installations and evidence

The following installations and the DeepInfer build were **removed on 2026-10-22**.
Their paths identify historical runs only, not available launch or provisioning targets:

- Previously qualified **original Flash**, MTP: `/Volumes/SDXC-512/ds41f-mlx_mtp-venv`
- Previously qualified **original Flash**, Standard-OFF: `/Volumes/SDXC-512/ds41f-mlx_off-venv`
- Historical **Flash-1017 branch**, Recipe 0.1.1: `/Volumes/SDXC-512/ds41f-flash1017-mtp-venv`
  (source `1dc9fda`; not the DeepInfer installation).
- **DeepInfer**, Flash-1017 / Recipe 0.2.0: `/Volumes/SDXC-512/ds41f-mlx_deepinfer-venv`.
  Independent build: `/Volumes/SDXC-512/ds41f-mlx_deepinfer-build`.

The first two formerly held the published scoped-local payloads from `0cd1428`;
DeepInfer had a separate bounded installed acceptance. Retained release packages,
receipts and historical path identities were not rewritten by cleanup. Historical
`m53r-*-venv` and `ds41f-generation-policy*-venv` paths likewise identify original
runs, not current launch instructions. Use only the matching current installation
and checkpoint; never run two servers on the same port.

## DeepInfer daily operation and Harness

For current checkpoint-specific Harness setup, see
[Using DeepSeek Harness](../README.md#using-deepseek-harness).
The bounded DeepInfer acceptance below is historical; its dedicated environment
and build were removed. Original commands/results remain in the
[development record](deepinfer-development.md), not as current launch instructions.
Current Flash-1017 operation uses `/Volumes/SDXC-512/ds41f-1017`; see
[Inspect / ordinary MTP launch](#inspect--ordinary-mtp-launch).

Wait for **READY** / `model_ready:true`; stop the owned process with graceful
SIGTERM and wait for retirement/port release. Harness is a separate client, not
another model server. Never start two Runtimes on port 8000. Historical acceptance
used isolated port 18047; the earlier direct Harness run used 18037. Those runs
are not current services.

In the original **text-only/read-only-tool acceptance**, official Harness
provider/CLI **0.2.1-rc.2** connected directly to `POST /v1/messages`
with model **`deepseek-flash`**, without an adapter. Its `llm-deepseek` config used
`baseURL: http://127.0.0.1:18037` (**without `/v1`**),
`apiKeyEnv: DS41F_LOCAL_API_KEY`, `thinking: disabled`,
`reasoningEffort: off`, `maxTokens: 256`; the model entry used
`inputModalities: [text]`, `contextWindow: 1048576`, `maxTokens: 256`,
`systemPromptUpdate: in-history`, `toolUpdate: addition-only`. A local placeholder
key satisfies the client; it does not add Runtime authentication.

Disable unsupported **`dsh_session_log`** upload through the Harness UI
(`session-log-deepseek.config.enabled: false`). This disables server-side event
ingestion/acceptance watermarks, not local Harness Session persistence, Goals or
compaction. **`dsh_plugin_packages`** is accepted and ignored. Do not send tool
removals; keep `addition-only`. The accepted run enabled only read-only filesystem
reads (`tool-fs`: read true; readImage/write/edit false), disabled other effectful
tools, and used Harness read-only permission/sandbox presets. Files/image transport
was outside that original test's accepted scope; document/URL image transport and
server tools remain unsupported, not automatically downgraded. Real Harness
image/Files workflows, cancellation and dynamic tool updates were **not exercised
in that test**. Read-only tool/result continuation passed; this is not unrestricted
Harness compatibility or deployment qualification. Original logs and independently
observed historical persistent-installation acceptance are distinguished in the
[development record](deepinfer-development.md).

The [alpha.2 source compatibility audit](../artifacts/harness-alpha2-compatibility/report.md)
does not replace this executed rc.2 baseline or authorize configuration changes.
`addition-only` supports deactivation through declaration/history reprojection, not
`tool_removal`; reuse is not guaranteed. The
[all-deferred correction](../artifacts/harness-all-deferred/report.md) is now
installed in Production, with real all-deferred exact-ID continuation and
Files/Vision JSON/SSE acceptance in the [authorized retry](../artifacts/production-harness-alpha2-retry/report.md).
It does not implement removal or expand alpha.2 qualification beyond the separate
bounded evidence. Keep Session-log upload disabled; no persistent Harness
configuration was changed.

Production's later Runtime-only heartbeat update emits standard SSE comments
(`: keepalive`) after 15 seconds of open-response wire silence, including native
prefill and withheld tool generation. Comments carry no tool authority and do not
change Recipe events or settlement. This prevents the verified inactivity failure,
not arbitrary absolute-duration deadlines or proxy/network failures. The existing
client timeout configuration remains unchanged. See the
[installed wire evidence and rollback](../artifacts/production-sse-heartbeat/report.md).

The subsequent [isolated alpha.2 native E2E acceptance](../artifacts/harness-alpha2-e2e/report.md)
uses the corrected source-delivered Recipe and real Flash-1017, with the official
published 0.2.2-alpha.2 Web application/provider. Genuine all-deferred tools,
Skills/catalog changes, browser-dispatched Goal/automatic-round completion and
manual compaction, image offload/reacquisition and text cancellation/continuation
pass the bounded workload. Its temporary profile, ports and installations are
acceptance fixtures, not current service locations or instructions to migrate
Production. The later authorized retry promotes the same corrected Recipe bytes,
without repeating or relabeling that isolated E2E. `tool_removal` and Session-log
upload remain unsupported. Exact execution identities,
configuration revisions, evidence and source-tag/binary-provenance limits belong
to that report.

The later [official rc.1 audit/E2E](../artifacts/harness-rc1-compatibility/report.md)
uses an isolated copy of the installed Runtime with unmodified official npm
**0.2.2-rc.1**. The campaign is **CLOSED — PASS within the verified Native Web /
Native Messages compatibility scope**: 41 real-model requests and 15 exact-ID Tool
pairs, including retained images, stale-ID recovery after Harness restart and
harmless Tool cancellation. No Runtime
production configuration change is required by those results; retain `addition-only`,
disabled Session-log upload, explicit route capacities and a Harness-supported Node
(>=24.9). Broader Plugin lifecycle behavior remains partially qualified;
`tool_removal` remains unsupported. Runtime-restart Files recovery and complete
upstream feature parity are not granted; this does not authorize promotion or
admission changes.
Windows Desktop-specific behavior is outside this compatibility campaign and is not included in its verdict.
Windows testing is not a pending closure dependency; no new campaign or phase is selected.

Later [Gate F0](../artifacts/harness-files/gate-f0-report.md) demonstrated bounded
real-model official File-ID/nested-tool-result transport on macOS. The
[repaired Visual Loop](../artifacts/repaired-visual-loop/report.md) subsequently
completed 27 native generations and six screenshot-verified correction cycles
through seven executed images; the eighth transferred/prepared image was rejected
before inference at conditional paired-byte fallback. Overall qualification is
**PARTIAL**, not general Files lifecycle, persistent attachment storage or arbitrary
multimodal continuity. See [capabilities](capabilities.md#applications) for evidence
limits. These isolated historical installations do not identify or requalify the
currently installed packages; the dated environment layout above remains separate.

The TUI manages only Runtime, **not Harness or Browser Chat**. From the
checkout, explicitly select the installed interpreter before launching the TUI:

```sh
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  DS41F_OPERATOR_RUNTIME_PYTHON=/Volumes/SDXC-512/ds41f-1017/bin/python \
  .venv/bin/python -m ds41f_mlx.ops
```

## Operator TUI and applications

After independent provisioning/admission, select the matching persistent
environment and checkpoint (original Flash shown):

```sh
export DS41F_ENV=/Volumes/SDXC-512/ds41f-0910
export DS41F_OPERATOR_RUNTIME_PYTHON="$DS41F_ENV/bin/python"
export DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-1/models/deepseek-ai/DeepSeek-V4.1-Flash
"$DS41F_ENV/bin/ds41f"
```

For Flash-1017, use `/Volumes/SDXC-512/ds41f-1017` and the matching
`/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017` checkpoint.
These launch examples do not establish provisioning or qualification.

Dashboard Start/Stop toggles use the canonical launcher and loopback graceful
control. Quit leaves the runtime running; reopening rediscovers live state.
TUI is solely an operator console: R Start/Stop LLM Runtime, S Settings,
D Diagnostics, Q Quit TUI. Readiness, status, metrics and logs remain available.
There is no Web Start/Stop, Open Browser, application listener or tool executor.
Runtime Settings includes **Default Reasoning: Max** on first TUI launch (unless
the environment explicitly supplies a default).
Press **S**, then **T** to cycle `none / low / high / xhigh / max`; the preference
is saved in `${XDG_CONFIG_HOME:-~/.config}/ds41f/operator.json` and applies on the
next **R Start**, not to an already running server. `DS41F_DEFAULT_REASONING_EFFORT`
overrides the saved preference on TUI startup.

Headless launches retain `none` unless configured explicitly:

```sh
export DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-1/models/deepseek-ai/DeepSeek-V4.1-Flash
/Volumes/SDXC-512/ds41f-0910/bin/python -I -m ds41f_mlx.serve \
  --profile mtp-serving-v1 --default-reasoning-effort max
# Alternatively, omit the CLI option and export DS41F_DEFAULT_REASONING_EFFORT=max.
```

For Chat Completions, the runtime fills omitted or explicit-null reasoning
controls before recipe conversion. Explicit non-null `reasoning_effort` or
`thinking` controls take precedence, including explicit Off; this is a default,
not forced reasoning. Messages applies the same default to a null `thinking`,
`output_config: {}` and a null `output_config.effort`. `/health` reports the
effective `chat_defaults.reasoning_effort` and the Recipe wire aliases.
Retained-session reasoning still cannot change mid-session. The singleton
qualification profile only permits `none`. These changes require updating the
installed runtime before restarting it; a source checkout change does not update
a running or provisioned environment.

Read [operator console](operator-chat.md) and [live observability](operator-live-observability.md)
for keys, readiness and metric meanings. Stop/transport
loss does not permit automatic generation resend. Protected native work must
settle before ownership is released. Unknown effect/lifecycle outcomes require
explicit application/operator decisions, not guessed retries.

For current-source operator validation before installation, run
`.venv/bin/python -m ds41f_mlx.ops` from this checkout. It controls the installed
MTP environment via an explicit
`DS41F_OPERATOR_RUNTIME_PYTHON="$DS41F_ENV/bin/python"` set before launching;
do not rely on legacy sibling-path discovery for the new layout. It never loads
the model in the operator environment. Q leaves Runtime running. Browser conversations, leases, effect
ledgers, Tool Loop, search/acquisition and PDF workflows were removed, not moved
into Runtime. Tool execution and conversation history belong to external clients.

## Network and shutdown

Default runtime bind is `127.0.0.1:8000`. Ordinary MTP can explicitly bind a private
interface or `--host 0.0.0.0`; singleton retains literal IPv4 loopback. Ordinary
trusted-LAN serving has no authentication/TLS and rejects browser Origin; wildcard
bind listens on every interface, so choose a private interface/firewall policy.
For OpenCode on another trusted LAN machine, export `DS41F_HOST=0.0.0.0`
(or a specific private interface) **before starting the TUI**, then start Runtime.
The default `127.0.0.1` bind cannot accept remote connections. From the client, check
`curl http://mac-studio:8000/health` and use `http://mac-studio:8000/v1` as the
OpenCode base URL (replace the hostname if needed). A single observed greeting
with public reasoning is a smoke check, not broad separate-machine direct-LAN
acceptance. See [private LAN](private-lan.md); no bundled Browser listener remains.

Use TUI Stop or graceful SIGTERM for the owned runtime process; wait for protected
native cleanup/retirement before replacement, package installation or model-asset
changes. Process-alive health is not model-ready health. Do not launch a second
model process to diagnose a busy one, or interpret a forced kill as session restore.

## Provision / publish

The historical single-operator local / explicitly trusted-private-LAN release was
**DS41F-SCOPED-LOCAL-20261015**, sourced from `0cd1428` (runtime implementation
`79e96fd`). The [authoritative release record](../release/scoped-local-20261015/release.json)
binds separate MTP/OFF native wheels, digests, inherited evidence and fresh installed
acceptance. Its original MTP/OFF installations were removed during cleanup; retained
release wheels and receipts remain available in the repository. All acceptance servers
are retired. This historical release does not identify the current installed unified
Runtime payloads, imply a source projection or expand qualified scope.

Use a locked provisioned environment. `python -m ds41f_mlx.mtp_setup --profile
mtp-singleton-v1 --venv /absolute/new-env --build-dir /absolute/new-build` builds
and installs a non-editable execution wheel; the resulting MTP package supports
both singleton and ordinary profiles. Select `--checkpoint-variant flash` for
original Flash or `--checkpoint-variant flash-1017` (default) for 1017. Use fresh,
separate environment/build directories for each. This provisioner is fresh-only,
not an upgrade command. The authorized Flash-1017 in-place wheel migration below
is distinct from provisioning. Standard-OFF selection is rejected. Never point production at a donor or
development checkout. Building a wheel is not acceptance; publishers must run
affected qualification before promoting it. Native recipe rebuilds and semantic
library changes require affected qualification, not a manifest refresh.

For the designated persistent destinations, the prospective provisioning commands
from this checkout are below. Run each only if its environment **and** build
directory are absent; do not rerun into occupied paths. These examples are not
provisioning or qualification receipts:

```sh
# Original Flash
/opt/homebrew/opt/python@3.13/bin/python3.13 -m ds41f_mlx.mtp_setup \
  --venv /Volumes/SDXC-512/ds41f-0910 \
  --build-dir /Volumes/SDXC-512/ds41f-0910-build --checkpoint-variant flash

# Flash-1017
/opt/homebrew/opt/python@3.13/bin/python3.13 -m ds41f_mlx.mtp_setup \
  --venv /Volumes/SDXC-512/ds41f-1017 \
  --build-dir /Volumes/SDXC-512/ds41f-1017-build --checkpoint-variant flash-1017
```

Use the matching external checkpoint shown in the
[Quick Start](../README.md#1-provision-the-mtp-runtime). Disposable source-test
provisioning remains separate under [source verification](verification.md).

Both package-fixed MTP checkpoint variants default explicitly to **GLM native**;
`third_party/mtp/execution-profiles.json` owns that provisioning/build default.
The exact three-member native archive and provenance receipt ship in
`third_party/mtp/glm-native.*`. Setup deliberately installs that frozen overlay;
operators do not rebuild it. Use `--glm-profile portable` at provisioning/package
construction for the separately admitted alternative. Native startup failure
never selects portable. Stop/settle before switching distributions and start new
sessions; no pair migration, replay or repack is introduced. OFF receipts such as
`release/execution-package-standard-off.json` remain historical only; their old
provisioning and persistence instructions do not apply to the unified runtime.

Installed identity inspection reports `glm_profile`; MTP startup/status/health
also expose it. OFF's legacy health model-ready field reflects lazy loading and
is not a GLM selected-path proof.
Native and portable have distinct manifests/digests and publication receipts:
`release/execution-package.json` and `release/execution-package-portable.json`.
See [GLM admission/provenance](runtime-admission.md#glm-execution-distributions).

For a wheel candidate, from the development checkout (use `flash` instead for
original Flash). Installation into an occupied Production environment requires
explicit migration authorization, idle/gracefully stopped owned processes,
verified dependency/native/checkpoint identity compatibility and retained rollback.
Do not run `mtp_setup` into that environment. The authorized Flash-1017 procedure
used this builder and `uv pip install --no-deps --reinstall` into its existing venv;
see the completion record for exact commands and rollback. Otherwise use a fresh,
isolated candidate:

```sh
/path/to/env/bin/python tools/build_execution_package.py --checkpoint-variant flash-1017 --output /absolute/new-wheels
uv pip install --python /path/to/new-env/bin/python --no-deps /absolute/new-wheels/ds41f_mlx-*.whl
```

Retain the produced wheel SHA, source/build provenance and qualification receipt
at publication. Deployment needs the installed package, dependencies, provisioned
recipe tokenizer and official external checkpoint, not source archives or scratch.
Stop the runtime before installation or asset changes. Keep installed payloads
static for the model lifetime. Do not manually edit/reseal admitted payloads.

A standard `uv pip install` of a local wheel leaves `archive_info` empty in
`direct_url.json`, so run the install-time recorder immediately after installing
a measured bridge wheel (before any benchmark run):

```sh
/path/to/new-env/bin/python tools/record_install_wheel.py \
  --venv /path/to/new-env \
  --wheel /absolute/new-wheels/ds41f_mlx-*.whl \
  --arm c \
  --record docs/performance-bridge-YYYYMMDD/installation-wheels.json
```

The recorder verifies the wheel payload against the installed `RECORD`, captures
the wheel SHA-256, the `direct_url.json` SHA-256 and the installed `RECORD` SHA-256,
and writes `wheel_digest_source: install-record`. The benchmark takes the same
record with `--installation-record` and refuses a wheel whose current SHA or
installed payload differs from the record.

## Inspect / ordinary MTP launch

```sh
# Flash-1017 example, only after independent provisioning/admission.
export DS41F_ENV=/Volumes/SDXC-512/ds41f-1017
export DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
"$DS41F_ENV/bin/ds41f" inspect --profile mtp-serving-v1
"$DS41F_ENV/bin/ds41f" start --profile mtp-serving-v1 --host 127.0.0.1 --port 8000
```

Module invocation must select installed code, even when the current directory is
an unrelated development checkout:

```sh
"$DS41F_ENV/bin/python" -I -m ds41f_mlx.ops start --profile mtp-serving-v1
```

Start the long-lived process from a shell or application that can read the
external checkpoint. macOS attributes the Runtime's file access to the launching
app, so restarting that app can revoke removable-volume access while the loaded
model keeps running. The current ordinary Runtime reads and freezes the admitted
checkpoint capacity metadata before model load, so a later revocation does not
turn `/health` or requests into 500s; startup admission still needs live access
and fails closed without it. If a newly started process reports a checkpoint
`PermissionError`, grant the launching application Full Disk Access or launch it
from Terminal.app.

`inspect` reports separate execution digest, host compatibility, provenance,
checkpoint byte verification and actual import origins. It fails closed on
payload, semantic asset, capability or ABI failure. No `WARNING` admits ordinary
startup. First installation hashes all weights; later checks use only a cache
bound to unchanged file identity. Unrelated Homebrew installation is not a reason
to reseal. A host ABI failure needs an actually compatible host; a semantic/native
payload failure needs an explicitly qualified package, not a bypass.

Ordinary `mtp-serving-v1` is the CLI default for `start`, `inspect` and `accept`;
TUI already selects it. Use the MTP installed package for omitted-profile local
operation. `--profile standard-off` is rejected by startup, operations, provisioning
and package construction.

Ordinary `start` enables the E11 decode pipeline by default: the model's lazy
target graph is handed to MLX every 8 layers (`DecodePipeline(8)`, scheduling
only). `/health` reports `decode_pipeline` (`interval`, `installed`, `blocks`,
`attempts`, `failures`, `threads`) so activation is observable without a request;
attempts grow by five per 40-layer verify pass. `--no-decode-pipeline` is the
bounded kill switch for a rollback or A/B check and is rejected for the singleton
profile. Historical OFF `quick/full` campaigns are no longer
operator CLI commands. No automatic fallback is performed on MTP failure. The [runtime closure](runtime-completeness.md)
records the promotion review; older installed wheels retain their old CLI defaults. Existing editable
or source-sealed environments must be migrated, not made usable with
`--no-validate`. The installed-admission migration's affected acceptance covers
ordinary MTP; historical OFF/R1 semantic evidence is retained, not relabeled as
new OFF deployment acceptance. Subsequent local MTP default publication and its
exact payload identity are recorded in the runtime closure; no OFF package was
republished for that decision.

Ordinary MTP also enables provenance-qualified strict Prefix Resume by default
(`DS41F_PREFIX_RESUME`, default `strict`; set `off` for the rollback/A-B kill
switch). It applies only to a non-session, text-only prompt when a donor
checkpoint has qualifying P6 8192-tile provenance; the write-time
`prefix-resume-guard` redirect preserves donor compressed KV/index_k entries.
The 36K edited-prefix qualification measured 17.389 s TTFT vs 43.958 s cold with
identical SSE. This is separate from the decode-only E11 pipeline above.

## Bounded production acceptance

Start an operator-owned ordinary server, then:

```sh
/path/to/env/bin/ds41f accept --profile mtp-serving-v1 \
  --runtime-url http://127.0.0.1:8000 --output /absolute/acceptance.json
```

This checks installed admission and real ordinary tools, paired continuation,
branching, SSE and malformed request refusal. It is not a long-context benchmark
or full general-runtime release declaration. Historical singleton/Reference
fixtures and development campaigns remain checkout qualification tools, not
installed startup authorities. See [ordinary operation/state ownership](mtp-production-serving.md)
for capacity, supported controls and trusted private-LAN constraints.

## Source qualification / promotion

Use targeted tests, relevant R1 protocol/state evidence and affected real-model
acceptance. Source commit/export/patch/compiler/SDK/lock inventories support
reproduction and audit. One-way source promotion is still checked by the promotion
tools. It does not require an installed runtime to equal today's checkout.
Do not run historical source-seal refresh commands after source edits.
