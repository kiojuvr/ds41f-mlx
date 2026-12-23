# ds41f-mlx

**Run the official DeepSeek-V4.1-Flash checkpoint locally on Apple Silicon.**

`ds41f-mlx` is a native runtime for the official **DeepSeek-V4.1-Flash** and
**Flash-1017** checkpoints on a **Mac Studio M3 Ultra with 512 GB unified
memory**, serving DeepSeek's official Recipe 0.2.0 message, tool and reasoning
semantics over Chat Completions and native Messages.

Each installation is built for exactly one checkpoint variant, selected during
provisioning with `--checkpoint-variant flash` or `flash-1017` (default). The
installed package fixes that checkpoint, its Recipe assets and its numerical
identity: requests cannot switch variants, and there is no cross-variant
fallback. Flash-1017 is the current Production installation; both variants
remain supported.

It exists to combine model fidelity, correct long-context state and practical
local inference performance—not to substitute a reduced or requantized model.

The normal serving path uses **MTP (multi-token prediction)** with coherent target
and draft-model state reuse. There is no supported non-MTP production fallback.

[Quick Start](#quick-start) · [Capabilities and limits](docs/capabilities.md) ·
[Operations](docs/operations.md) · [Documentation index](docs/README.md)

## Why ds41f-mlx?

**High-performance inference. Official model fidelity. Correct long-lived agent sessions.**

`ds41f-mlx` is built around the idea that inference performance, model fidelity, and runtime correctness should not come at the expense of one another.

Purpose-built for DeepSeek-V4.1-Flash on the Mac Studio M3 Ultra, it combines proven upstream technologies with cross-runtime and holistic execution optimizations.

- **Model fidelity** — Runs the original official checkpoints without weight requantization, preserving DeepSeek's model semantics and official Recipe behavior.
- **High-performance inference** — Optimizes prefill, speculative decoding, Metal kernels, memory access, and host-side orchestration as a coordinated execution system.
- **Long-lived agent sessions** — Maintains coherent target/draft state across continuation, branching, tool calls, cancellation, and canonical settlement, without hidden history replay or silent state reconstruction.
- **Native DeepSeek compatibility** — Supports native Messages, reasoning controls, tool semantics, multimodal inputs, and DeepSeek Harness workflows within its qualified scope.
- **Continuous optimization** — Uses a verified semantic baseline to evolve execution independently of model semantics, adopting proven techniques from upstream and other inference runtimes.

### Why lossless weights alone are not enough (1017 / 1214)

For **DeepSeek-V4.1-Flash-1017** and **Flash-1214**, practical output quality—especially on multi-turn reasoning, coding, and tool-using agent tasks—depends on **three layers working together**, not just unquantized weights:

1. **Weights and reference numerical boundaries** — Preserving the official FP8/UE8M0 weights without requantization *and* matching the 1017/1214 reference arithmetic boundaries (such as the `pre_woa` activation-quantization seam, shared indexer publication, Sinkhorn order, and official sampling rules).
2. **Protocol and Recipe encoding path** — Serving over **Native Messages (`POST /v1/messages`)** through official **Recipe 0.2.0** directly, rather than a generic Jinja template or a Messages-to-Chat translation layer. Recipe 0.2.0 enforces explicit special-token boundaries (distinguishing control tokens from ordinary text in user/tool outputs), preserves thinking blocks, signatures, checksummed `ET_`-encoded exact tool IDs, and nested image tool results, and resolves official reasoning/sampling defaults.
3. **Client and agent harness behavior** — Using a native-aware client such as **DeepSeek Harness** (`deepseek-official`) that round-trips thinking blocks, signatures, and exact tool IDs unmodified, appends changes via `in-history` system updates and `addition-only` (`tool_addition`) blocks instead of rewriting prior turns, and keeps prompt formatting aligned with how the model was trained.

Even with lossless weights, routing 1017/1214 through a generic OpenAI Chat Completions proxy or a client that strips signatures, rewrites tool IDs, or mutates history can noticeably degrade multi-turn reasoning and tool-calling reliability. `ds41f-mlx` is designed to preserve fidelity across all three layers end to end.

Built on the foundations of DeepSeek, DwarfStar, oMLX, and MLX, `ds41f-mlx` brings these technologies together into a specialized runtime optimized for real-world local agent workloads.

The goal is not another general-purpose inference server. It is to deliver high-performance, faithful DeepSeek inference for sustained local agent operation.

See [Architecture](docs/architecture.md), [Measured performance](#measured-performance), and [Acknowledgements](#acknowledgements).

## Highlights and key specifications

- **Long-context text:** up to **1,048,576 total tokens**, within the checkpoint's
  range, with prompt and requested output sharing that budget.
- **Chat Completions and native Recipe 0.2 Messages:** JSON and streaming SSE,
  generic client-side function tools, sampling and reasoning controls.
- **Conversation reuse:** safe paired-prefix reuse across ordinary requests,
  edits and branches; optional logical conversations on the same scheduler.
- **Bounded Vision:** inline images and process-local Messages Files within the
  resource limits below—not unrestricted multimodal inference.
- **Operator TUI:** Runtime control, readiness, diagnostics, metrics and logs.
- **Single-operator access:** loopback by default; explicitly trusted-private-LAN
  Runtime access is supported.

The following specifications describe the **ordinary default MTP path**:

| Specification | Supported boundary |
| --- | --- |
| Model / hardware | Official original Flash or Flash-1017, fixed per package / Apple M3 Ultra, 512 GB |
| Total text capacity | **1,048,576 tokens**, or the smaller checkpoint-configured range |
| Requested output | **1–393,216 tokens**; actual recipe prompt + requested output must fit |
| Output when omitted | **8192** without thinking; **65,536** with low/high thinking; **131,072** with max thinking |
| Execution concurrency | **One native-active generation**; independent ordinary requests may queue, not batch |
| Optional logical sessions | **16** retained conversations; streaming only; **600 s** nonbusy idle retirement |
| Request body | **32 MiB** JSON; covers Harness 0.3's 20 MiB inline-image budget; bytes are not a token estimate |
| Inline Vision | Ordinary MTP: expanded prompt + reserved output ≤ checkpoint context; resource-budgeted image count. Expanded capacity is not model-verified. [Bounds](docs/capabilities.md#bounded-inline-images) |
| Default endpoint | `http://127.0.0.1:8000/v1` |

These are **capability ceilings, not throughput or maximum-workload guarantees**.
Output state grows with executed tokens, not the requested output ceiling; EOS,
tool calls and cancellation may end generation much earlier. Image limits also
include **16 MiB encoded bytes and 4M source pixels per image**,
processor-planned geometry (no fixed aspect-ratio guard), and high/default/auto detail. See the
[complete profile and resource matrix](docs/capabilities.md) for admission,
retention and image-continuation rules.

## Requirements

- **Mac Studio M3 Ultra, 512 GB unified memory**, with an admitted Apple Silicon
  macOS host/native ABI. Other hardware and hosts are unsupported.
- The **official external DeepSeek-V4.1-Flash or Flash-1017 checkpoint** matching
  the package-fixed variant,
  including official SSD-backed Engram assets; configure its directory with `DS41F_CHECKPOINT`.
- A **locked, non-editable installed runtime environment**, with exact admitted
  dependencies, recipe tokenizer and numerical/native assets. The development
  `.venv` is not the production model environment.
- For repository provisioning: `uv`, the supported Homebrew Python **3.13.15**
  layout and native prerequisites. The current provisioner checks OpenCV
  **4.14.0** and host compatibility; this is not a generic `pip install` recipe.
  Follow [Operations](docs/operations.md) and
  [installed admission](docs/runtime-admission.md) for the full setup contract.

Keep model assets and installed payloads static while the runtime is running.
First inspection hashes all weights; later checks can reuse verification bound
to unchanged file identities.

## Quick Start

### 1. Provision the MTP runtime

The persistent Runtime paths are below. **Skip provisioning when the selected
installation already exists**: the reference Mac Studio keeps both installations,
and [Operations](docs/operations.md#local-environment-layout) records the current
layout. Run provisioning only when both its environment and build directory are
absent; never overwrite an existing installation. A removed build directory does
not mean the installed Runtime needs reprovisioning. For a fresh deployment, with
the provisioning prerequisites above satisfied, choose one variant:

Original Flash (`flash`):

```sh
export DS41F_ENV=/Volumes/SDXC-512/ds41f-0910
export DS41F_BUILD=/Volumes/SDXC-512/ds41f-0910-build
export DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-1/models/deepseek-ai/DeepSeek-V4.1-Flash
python3.13 -m ds41f_mlx.mtp_setup \
  --venv "$DS41F_ENV" --build-dir "$DS41F_BUILD" --checkpoint-variant flash
```

Flash-1017 (`flash-1017`):

```sh
export DS41F_ENV=/Volumes/SDXC-512/ds41f-1017
export DS41F_BUILD=/Volumes/SDXC-512/ds41f-1017-build
export DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
python3.13 -m ds41f_mlx.mtp_setup \
  --venv "$DS41F_ENV" --build-dir "$DS41F_BUILD" --checkpoint-variant flash-1017
```

Keep disposable [source-test environments](docs/verification.md) separate from
these persistent installations and their disposable provisioning builds.
The provisioner's default builds the shared MTP distribution with native GLM;
ordinary serving is the runtime default below. It installs a non-editable wheel
and locked dependencies. **Provisioning is not release acceptance:** see
[Operations → Provision / publish](docs/operations.md#provision--publish).
Do not replace this with an editable install or make unapproved changes to an
admitted environment. Authorized in-place wheel updates use the migration and
rollback procedure in Operations, never this fresh-only provisioner.
For an already provisioned installation, set `DS41F_ENV` to its environment and
skip this step.

### 2. Inspect and start

```sh
# Keep DS41F_ENV and DS41F_CHECKPOINT paired as selected above.
"$DS41F_ENV/bin/ds41f" inspect
"$DS41F_ENV/bin/ds41f" start
```

This starts ordinary MTP on loopback port 8000. Admission fails closed on payload,
semantic-asset or ABI failure; it does not switch backends. Wait for model-ready
health, not just a live process:

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

### 3. Send a request

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Explain paired-prefix reuse briefly."}],"max_tokens":256,"reasoning_effort":"none"}'
```

Use `"stream": true` for SSE. Stop via the operator TUI or graceful SIGTERM and
wait for native cleanup before replacing the process, package or assets.
[Operations](docs/operations.md) owns full installation, readiness, shutdown and
troubleshooting instructions; no validation bypass or automatic resend is supported.

## Using DeepSeek Harness

These are **Harness deployment recommendations**, not Runtime API restrictions:
both checkpoints implement Chat Completions and native Recipe 0.2 Messages.

| Checkpoint | Recommended Harness route | Protocol |
| --- | --- | --- |
| DeepSeek-V4.1-Flash-1017 / Flash-1214 (candidate) | `deepseek-official` | Native DeepSeek Messages |
| DeepSeek-V4.1-Flash (original) | Custom OpenAI provider through `dsh-llm-pi-ai` | OpenAI Chat Completions |

**Why route and client choice matter for accuracy:** For Flash-1017 and
Flash-1214, the `deepseek-official` Native Messages route is recommended not
just for feature compatibility, but for **inference fidelity**. Unlike generic
OpenAI Chat Completions adapters that flatten or normalize turns, the native
Messages + DeepSeek Harness path preserves thinking signatures, Recipe 0.2
exact tool IDs (including `ET_` empty-thinking markers and checksums),
`in-history` system updates, `addition-only` (`tool_addition`) tool updates,
and nested image tool results—while keeping the exact prefix intact for
paired-prefix KV reuse.

Start the correctly provisioned, checkpoint-fixed **`mtp-serving-v1`** Runtime;
verify **`model_ready: true`** at `/health`. For Windows-to-Mac access, explicitly
bind a trusted private LAN interface and use the Mac's reachable address (examples
below use `mac-studio`). Runtime has **no authentication or TLS**: never expose
port 8000 to the public Internet. See [operations](docs/operations.md) and
[private-LAN setup](docs/private-lan.md), rather than reprovisioning an existing install.

### Flash-1017: native DeepSeek Messages

Use provider **`deepseek-official`**, adapter
**`@deepseek-ai/dsh-llm-deepseek-api-key`**, and model **`deepseek-flash`**.
Its base URL has **no `/v1`** (unlike generic OpenAI-compatible clients).
Native Messages is verified within a bounded compatibility scope; see
[Harness compatibility status](#harness-compatibility-status) and
[Capabilities → Applications](docs/capabilities.md#applications).

This is a **profile patch, not a standalone configuration**: merge by entry ID
into an existing official Harness profile's `cordis.patch.yml`; retain its plugin
composition, presets and other entries.
The profile must already load the named provider, default-model and Session-log
plugins. The patch selects the local route and explicitly chooses Thinking OFF:

```yaml
- id: llm-deepseek
  name: '@deepseek-ai/dsh-llm-deepseek-api-key'
  config:
    baseURL: http://mac-studio:8000
    apiKeyEnv: DS41F_LOCAL_API_KEY
    thinking: disabled
    reasoningEffort: 'off'
    models:
      - id: deepseek-flash
        inputModalities: [text, image]
        systemPromptUpdate: in-history
        toolUpdate: addition-only
- id: agent-default-model
  name: '@deepseek-ai/dsh-agent-default-model'
  config:
    provider: deepseek-official
    model: deepseek-flash
    reasoningEffort: 'off'
- id: session-log-deepseek
  name: '@deepseek-ai/dsh-session-log-deepseek'
  config:
    enabled: false
```

Resolve `DS41F_LOCAL_API_KEY` to a **local-only placeholder** in Harness's credential
settings/environment; that suffices for today's unauthenticated Runtime. **Never
reuse or transmit a real DeepSeek API key over HTTP.** Disable **Settings → General →
Upload Session Log when using the official model API** (or the `enabled: false`
setting above): Runtime intentionally rejects `dsh_session_log`. Keep
**`plugin-package-inventory-deepseek` enabled** by default; Runtime accepts and
ignores `dsh_plugin_packages`.

**Compatibility requirements:** use the native Messages route and an admitted
model ID, disable Session-log upload, preserve native tool IDs/results and use
`addition-only` rather than unsupported in-history tool removal. Advertise image
input for image tools. The `models` list replaces the provider catalog, not a
per-ID merge; this single-model list avoids offering unsupported upstream IDs.
Runtime accepts `deepseek-flash`, `deepseek-v41-flash` and `deepseek-v4.1-flash`;
these are aliases for the provisioned checkpoint, not checkpoint selectors.

**Reasoning is a client choice, not a Thinking-OFF compatibility requirement.**
The provider rejects `thinking: disabled` combined with non-`off` effort, including
an effort supplied by `agent-default-model` or the selected Session/model.
Request-level effort takes precedence over the provider default. For OFF, align
those selections with `off` (as above) or remove conflicting overrides. For
`low`, `high` or `max`, remove `thinking: disabled` and align the provider,
agent-default-model and Session selections. Thinking ON is implemented but is
not covered by the verified Thinking-OFF scope.

### Original Flash: OpenAI Chat Completions

Use a separate custom route through **`@deepseek-ai/dsh-llm-pi-ai`**, not the
Flash-1017 `deepseek-official` configuration. Select **OpenAI Chat Completions**
(`openai-completions`), **not Anthropic Messages**, with **`/v1`** in the base URL.
Use an alias advertised by the selected Runtime's `/v1/models`; replace the example
model ID below if needed. This is also a **patch**, dependent on an existing
profile that loads `llm-pi-ai`, not a standalone profile. Merge this provider
into that entry's `providers` map without removing other providers, then select
`ds41f-local` and its model.
The context/output values shown are adjustable client declarations, not required
compatibility values or production recommendations:

```yaml
- id: llm-pi-ai
  name: '@deepseek-ai/dsh-llm-pi-ai'
  config:
    providers:
      ds41f-local:
        api: openai-completions
        baseURL: http://mac-studio:8000/v1
        apiKeyEnv: DS41F_LOCAL_API_KEY
        models:
          - id: deepseek-v4.1-flash
            contextWindow: 1048576
            maxTokens: 32768
```

### Harness compatibility status

The verified scope is official DeepSeek Harness **0.2.2-rc.1** on the Native Web /
Native Messages route: text, generic client tools with exact-ID results, paired
continuation, bounded inline images and process-local Files—including image
offload, reacquisition, manual and automatic compaction and retained images
across a Harness restart. In-history `tool_removal`, Session-log upload and
general Plugin/MCP lifecycle coverage remain unsupported or partial. This is not
complete upstream feature parity and requires no custom Harness; see
[Capabilities](docs/capabilities.md#applications) and
[qualification](docs/qualification.md) for the executed scope, and
[Current limitations](#current-limitations) for the Runtime boundary.

Long silent phases emit SSE keepalive comments, so an extended client timeout is
not a protocol requirement; absolute deadlines and network failures still apply.
Output/context reservations, image/offload policy, compaction, retries and
timeouts remain user-configurable within Runtime admission. Prompt plus reserved
output must fit.

## APIs and applications

### Compatible clients, tools and generation controls

Configure an OpenAI-compatible client with base URL
`http://127.0.0.1:8000/v1` and wire model ID `deepseek-v4.1-flash` (or an advertised
alias from `/v1/models`). Unified ordinary MTP serves Chat Completions and
native Recipe 0.2 Messages (`POST /v1/messages`), health and models. Responses
is not a supported production API. See [Messages capability exclusions](docs/capabilities.md#deepinfer-current-implementation)
and [Harness configuration](#using-deepseek-harness).
[OpenCode/client guidance](docs/mtp-production-serving.md#ordinary-function-tools-and-opencode)
is source/version-scoped, not a universal-client compatibility certificate.

Function tools execute **in the client/application**, not the model server. Send
completed assistant tool calls and matching ordered results on the next request;
partial tool deltas do not authorize effects or replay.

Ordinary MTP supports `generation-policy-v1`: temperature,
top-p/top-k/min-p, repetition/presence/frequency penalties and best-effort seed.
Defaults include temperature **1.0**, top-p **0.95**; temperature zero selects
greedy generation. Reasoning efforts are `none`, `low`, `high`, `max`, with `xhigh`
a compatibility alias for effective `high`. There is no thinking-token-budget
control. **Headless default is `none`; TUI Runtime launches initially default to
`max`**, then use the saved preference. Explicit client controls override the
runtime default; see [generation policy](docs/capabilities.md#generation-controls).

Ordinary stateless requests need no special session protocol and may reuse a
compatible paired prefix or miss safely. Optional
[logical sessions](docs/production-sessions.md) retain canonical conversation
identity and outcomes, freeze reasoning/tool declarations and use the same
single-active scheduler—not extra model workers or restart persistence.

### Operator TUI

Explicitly select the installed Runtime interpreter for this layout, then open
the operator console:

```sh
export DS41F_OPERATOR_RUNTIME_PYTHON="$DS41F_ENV/bin/python"
"$DS41F_ENV/bin/ds41f"
```

**R** controls Runtime, **S** opens Settings, **D** shows diagnostics, **Q** quits
while leaving Runtime running. The TUI owns control and observation, not
conversations or tool effects. For a custom environment layout, configure
`DS41F_OPERATOR_RUNTIME_PYTHON` as described in
[Operations](docs/operations.md#operator-tui-and-applications).

### Trusted-private-LAN use

The runtime defaults to loopback. Ordinary MTP may explicitly bind a private
interface (or `--host 0.0.0.0`); remote clients use `http://<mac-private-IP>:8000/v1`.
**The runtime has no authentication or TLS; wildcard bind is not a private
peer filter.** Use deliberate firewall policy; never port-forward it.

There is no bundled Browser proxy or application LAN listener. Review
[private-LAN operations](docs/private-lan.md) before exposing Runtime.

## Runtime profiles

Use **MTP** for speculative local inference and paired reuse. Checkpoint selection
is fixed during package construction, not by requests or a numerical environment
variable. Cross-variant checkpoint admission and paired-state restoration fail
closed. No automatic fallback, model switching or installation migration occurs.

| Profile | Role and distinctive boundary |
| --- | --- |
| `mtp-serving-v1` | Normal CLI/TUI default; Chat Completions and Recipe 0.2 Messages, bounded inline Vision, tools and paired reuse; optional logical sessions are Chat-only; no native restart restore |

Both checkpoint variants default to the **GLM native** execution distribution.
GLM portable is a separately admitted, explicitly provisioned alternative
(`--glm-profile portable`)—not a request option or fallback on native admission
failure. Distribution identity is distinct from serving profile.
See [Capabilities](docs/capabilities.md) and [distribution admission](docs/runtime-admission.md#glm-execution-distributions).

The specialized opt-in [`mtp-singleton-v1`](docs/mtp-local-release-candidate.md)
requires its dedicated session/fence client; its bounds do not apply to ordinary MTP.

## Measured performance

On a **Mac Studio M3 Ultra (512 GB)** running the **unquantized official
DeepSeek-V4.1-Flash-1214** checkpoint, `ds41f-mlx` sustains **~990–1,080 tok/s**
cold prompt processing across 32K–200K contexts and **53–69 tok/s** single-request
generation all the way to 200K. On a warm multi-turn continuation at **200K**
(99.99 % paired-prefix cache hit), TTFT drops from **187.2 s to 0.523 s**
(**70.7 tok/s** generation, **2.333 s** end-to-end).

- **Benchmark:** unmodified [jundot/omlx](https://github.com/jundot/omlx)
  external benchmark (`code_python`, single cold requests over loopback Chat
  Completions, `max_tokens=128`, `temperature=0`, `reasoning_effort=none`),
  measured **2026-12-23** (twenty-eight-overlay update).
- **Environment:** candidate `ds41f-1214` (`mtp-serving-v1`, 28 oMLX 0.7.0
  overlays through `prefix-resume-guard`, native GLM, paired MTP,
  `MLX 0.33.0.dev20261205+f581aec`). This is a **candidate** campaign
  (`ds41f-1017` remains the promoted Production installation).
- **Details:** [Full report, raw wire logs, MTP cycle stats, and campaign comparisons](artifacts/omlx-external-benchmark-20261223-overlay28/report.md)
  · [Performance interpretation & historical series](docs/performance.md)

| Target prompt | Actual prompt / completion tokens | TTFT (s) | Processing estimate (tok/s) | Generation (tok/s) | End-to-end (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 1,161 / 128 | 2.590 | 448.3 | 53.4 | 4.987 |
| 4K | 4,513 / 128 | 8.352 | 540.3 | 67.1 | 10.260 |
| 8K | 8,306 / 128 | 14.551 | 570.8 | 69.0 | 16.406 |
| 16K | 15,915 / 128 | 18.238 | 872.6 | 66.8 | 20.154 |
| 32K | 31,035 / 128 | 29.537 | 1050.7 | 68.7 | 31.401 |
| 64K | 61,935 / 128 | 57.168 | 1083.4 | 56.5 | 59.434 |
| 128K | 121,764 / 64 | 117.504 | 1036.3 | 56.6 | 118.634 |
| 200K | 184,989 / 128 | 187.187 | 988.3 | 61.3 | 189.277 |

**How to read these numbers:**

- **Cold prompts vs. multi-turn reuse:** Every row above uses a fresh prompt
  with **0 cached tokens** (cold prefill). In multi-turn agent sessions,
  paired-prefix reuse processes only new tokens: a post-campaign follow-up turn
  on the same 200K context (**185,117 cached / 19 new tokens**) completed in
  **0.523 s TTFT** and **2.333 s end-to-end** at **70.7 tok/s**.
- **MTP acceptance variation:** Generation throughput depends on speculative
  MTP acceptance (**2.95–3.66 tokens/cycle**, **73.2–85.8 %** across these cold
  Python trials), so single-request speed fluctuates with prompt predictability
  and rises further on repetitive tasks such as code edits.
- **Methodology & scope:** Seven of the eight trials completed 128 tokens
  (`finish_reason=length`, `[DONE]`); the 128K trial ended naturally at 64
  tokens (`finish_reason=stop`), and the identical stored request stops at the
  same 64 tokens with the same content on the archived 25-overlay control. All
  eight trials reported `0` cached tokens. External TTFT includes
  HTTP/delivery overhead (`Processing estimate = actual prompt tokens / TTFT`,
  not native prefill throughput), and generation uses upstream's
  first-to-last-content span. Single observations—not an SLA or
  context-ceiling guarantee.
- **Compared with the 2026-12-22 v2 campaign:** cold TTFT **−2.4 to +4.1 %**
  (median **+1.2 %**), processing estimate **−4.0 to +2.4 %** (median
  **−1.2 %**), generation **−24.9 to +11.8 %** (median **−7.0 %**) and
  end-to-end **−0.3 to +16.3 %** (median **+0.6 %**), the last two over the
  seven length-matched sizes (the 128K early stop is excluded). This is a
  mixed single-run result, not a broad end-to-end speedup claim: acceptance
  varied (2.95–3.66 vs 2.56–4.41 tokens/cycle). The three added overlays'
  same-prompt qualification replay was byte-identical in 8/8 SSE texts at
  **45.29 vs 45.64 ms/cycle** over the same 316 cycles, and a 36K
  edited-prefix resume cut TTFT **2.53×** (17.389 s vs 43.958 s) with
  identical SSE.

## Current limitations

**Vision and Files are bounded, not general multimodal inference.** The supported
envelope is macOS/M3 Ultra 512 GB, Flash-1017, native GLM, paired MTP, Recipe
0.2.0 and Thinking OFF; the [Multimodal Runtime
contract](docs/multimodal-runtime-plan.md) and
[completion record](artifacts/multimodal-runtime/production-completion.md) record
its exact limits. Indefinite endurance, arbitrary numerical equivalence,
general durable Files storage, long-term arbitrary-image continuity, PDF ingestion
and Windows image workflows are not qualified. Runtime supports **bounded inline
Vision for both variants**; server-side tools, unsupported Messages extensions,
multi-active inference and restart-persistent KV-cache restoration are
unsupported, and parallel subagent workflows remain unqualified. Broad Windows
Harness compatibility for original Flash remains unqualified. See
[capability boundaries](docs/capabilities.md).

- Supported deployment is limited to the stated model/host and a single operator
  locally or on a trusted private LAN: no Internet/hostile-network security,
  multi-user service, distributed inference or multi-active/shared native batching.
- No MTP native persistence, restart recovery, transparent replay/resume or
  cross-backend KV portability. Logical conversations are not durable sessions.
- Messages supports bounded inline base64 images and process-local image Files
  upload/list/delete with File-ID resolution in current source and in the
  Flash-1017 Production installation. This is not PDF/document ingestion,
  persistent attachment storage or full official Files lifecycle compatibility,
  and is not general Harness compatibility or long-term arbitrary-image
  continuity qualification. There are no remote/file image URLs, low-detail
  images, animations or universal visual-quality claims. Prior-message images are
  reused only through compatible complete paired coverage or bounded Messages
  reconstruction from available sources; incompatible image reuse is refused
  rather than approximated. No historical tool replay or lost exact Chat-lease
  recovery.
- No sessionized Responses/Messages, arbitrary server-side tool executor,
  crash-safe/distributed exactly-once effects or universal-client compatibility.
  Partial SSE and HTTP success are not canonical-state acknowledgements or
  permission to retry uncertain effects.

The [capability matrix](docs/capabilities.md) owns the full exclusions and
process/session resource limits.

## Architecture and implementation

The official checkpoint and admitted semantic assets feed **official
`deepseek-recipe` conversion, encoding, parsing and JSON/SSE projection**.
`ds41f` adds admission, resource/lifecycle integration and canonical-state safeguards.

- **Ordinary MTP:** `ProductionScheduler` integrates the pinned oMLX physical
  proposal/verify/rollback/commit topology. Reusable checkpoints bind complete
  target state and DSpark rings at the same frontier; a target-only hit is not an
  MTP hit. Publication follows canonical settlement and native retirement.
- **Applications:** transport, transcripts and external tool effects are separate
  from executable model state. MLX/Metal and admitted native primitives remain
  dependencies; the native reference engine is not the production executor.

See [Architecture](docs/architecture.md), [session state](docs/session-state.md)
and [correctness](docs/correctness.md) for ownership, numerical fidelity and
failure semantics. Implementation lives in `ds41f_mlx/`; `native/` contains the
C++ reference core, `rust/` the bounded Rust integration, and `reference/R1/`
immutable semantic reference material.

## Acknowledgements

`ds41f-mlx` builds on substantial upstream work:

- **[DeepSeek](https://github.com/deepseek-ai)** — the official
  DeepSeek-V4.1-Flash checkpoint, architecture and reference implementation define
  the model semantics this runtime aims to preserve. Official
  [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) provides message,
  tool and reasoning conversion, encoding and response projection.
- **[DwarfStar](https://github.com/antirez/ds4)** — prefill execution topology,
  lifetime/sweep design and long-context implementation ideas materially informed
  the ds41f prefill path; it is not the model-math or checkpoint-format authority.
- **[oMLX](https://github.com/jundot/omlx)** — qualified MLX numerical/decode/MTP
  implementation work and the pinned physical execution topology underpin the
  ordinary MTP path.
- **[MLX](https://github.com/ml-explore/mlx)** — Apple Silicon tensor, GPU,
  compilation and runtime primitives underlying model execution.

Formal attribution and source identity are documented in
[Provenance](docs/provenance.md) and the
[third-party source manifests and licenses](third_party/mtp/README.md).
Derived model code retains its [component attribution](ds41f_mlx/model_execution/README.md)
and MIT/Apache licenses; adapted prefill math retains its
[license notice](ds41f_mlx/prefill_fp8_mlx/OMLX_MATH_LICENSE).
These acknowledgements supplement, rather than replace, those notices and the
licenses supplied with upstream dependency distributions.

## Documentation map

| Need | Start here |
| --- | --- |
| Install, inspect, launch, stop, publish | [Operations](docs/operations.md) |
| Supported APIs, capacities, images and resource limits | [Capabilities](docs/capabilities.md) |
| Default MTP API/state and logical conversations | [Ordinary MTP](docs/mtp-production-serving.md), [logical sessions](docs/production-sessions.md) |
| Operator controls and networking | [Operator console](docs/operator-chat.md), [private LAN](docs/private-lan.md) |
| Structure, state and numerical fidelity | [Architecture](docs/architecture.md), [correctness](docs/correctness.md) |
| Release identity and measurement interpretation | [Released package record](release/scoped-local-20261015/release.json), [performance](docs/performance.md) |
| Qualification and development decisions | [Qualification](docs/qualification.md), [release review](docs/release-qualification.md), [implementation plan](docs/implementation-plan.md) |
| Specialist contracts and documentation ownership | [Full documentation index](docs/README.md), [documentation policy](docs/documentation-policy.md) |

Development checks and qualification procedures are documented in
[source verification](docs/verification.md) and [qualification](docs/qualification.md).
