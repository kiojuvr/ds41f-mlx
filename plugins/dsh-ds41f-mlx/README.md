# dsh-ds41f-mlx

A DeepSeek Harness plugin that adds your own **ds41f-mlx Runtime** as a
selectable model route, so Harness can talk to the Runtime without pretending
it is the public DeepSeek API.

English | [日本語インストール手順](docs/INSTALL.ja.md)

## What it gives you

- A model route named **`ds41f-mlx`**, shown in the model picker as
  `ds41f-mlx (local)` with a `local` badge, next to the official DeepSeek
  routes.
- Automatic discovery of the Runtime's model id, context length and
  text/image support through `GET /v1/models` and `GET /health`.
- A readiness check: a request is refused with a clear message while `/health`
  reports the Runtime as not ready, instead of failing deep inside a stream.
- A local, content-free attempt log: one JSONL record per model call, holding
  counts, sizes and identifiers only — never prompt text, images, tool
  arguments or credentials.
- A `/ds41f-mlx` status command for readiness, model, context, Vision patch
  budget and log counters.
- An optional record-only Vision estimator that reports how many patches an
  image request would need. It never offloads, retries or blocks anything.

## What it does not do

- It is **not** a runtime. It does not load or serve the model; `ds41f-mlx` has
  to be running somewhere reachable.
- It does **not** use your DeepSeek API key. No credential is sent on this
  route.
- It does **not** perform automatic image offload. The shipped DeepSeek adapter
  keeps its own image-count/byte limits, and the Runtime stays the only
  authority on admission.
- It does **not** upload anything. The attempt log stays on the Harness host.
- It does **not** replace the official `deepseek-official` route, your default
  model, compaction or the session log. It adds a separate route; the official
  one changes only if you edit its own settings (as step 2 below does).

## Requirements

| Requirement | Detail |
| --- | --- |
| ds41f-mlx Runtime | Running and reachable from the Harness host. The reference deployment serves port `8000`. The Runtime has **no authentication** — see [Security](#security). |
| DeepSeek Harness | `>=0.2.2-rc.3 <0.3.0` (declared in `package.json` as `engines.dsh`). |
| Git | On the Harness host, to clone and update the repository. |

The Runtime owns the machine it runs on, so the Harness that uses this plugin
usually runs on a **different host**. A loopback address is therefore never
assumed.

## Quick start

1. Clone the repository and add the bundle to a profile:

   ```powershell
   git clone https://github.com/kiojuvr/ds41f-mlx.git $env:USERPROFILE\src\ds41f-mlx
   dsh plugin --profile <profile> add `
     $env:USERPROFILE\src\ds41f-mlx\plugins\dsh-ds41f-mlx
   ```

2. Point the official DeepSeek connection at the Runtime: **Settings → Models →
   edit `DeepSeek (deepseek-official)` → Customized settings → Base URL**, and
   enter your Runtime (for example `http://192.168.68.55:8000`). The plugin
   reuses that endpoint, so there is only one URL to maintain.

   This also moves the official `deepseek-official` route to the Runtime. If you
   want that route to keep using the public API, leave it alone and give this
   plugin its own endpoint instead — see
   [Choosing the endpoint](#choosing-the-endpoint).

3. Restart DSH completely, then choose **`ds41f-mlx (local)`** in the model
   picker.

4. Ask something small (`Reply with OK.`) and run `/ds41f-mlx` to confirm the
   route is live.

Step-by-step instructions with verification and troubleshooting:
[INSTALL.md](docs/INSTALL.md) · [INSTALL.ja.md](docs/INSTALL.ja.md)

## Choosing the endpoint

The endpoint is resolved in this order:

| Order | Source | Result |
| --- | --- | --- |
| 1 | `runtime.baseURL` set on this plugin's row | Used as given. No Runtime check at activation. |
| 2 | Base URL of the official DeepSeek provider (Settings → Models) | Reused **only if it is not the public DeepSeek API**, and only after the endpoint answers as a ds41f-mlx Runtime. |
| 3 | Neither | Activation fails with an actionable message; there is no loopback fallback. |

Two details matter when the route does not appear:

- An inherited endpoint that answers but is **not** a ds41f-mlx Runtime (for
  example because the official connection still points at the public API) leaves
  the route **unmounted**, and logs one line at startup explaining why.
- An inherited endpoint that **does not answer at all** still mounts the route,
  so a Runtime you start later in the session is picked up normally.

To give this route its own endpoint, edit the profile override:

```text
%USERPROFILE%\.dsh\profiles\<profile>\cordis.patch.yml
```

```yaml
- id: ds41f-mlx
  config:
    runtime:
      baseURL: http://192.168.68.55:8000
```

## Verify

From the Harness host:

```powershell
Invoke-RestMethod http://192.168.68.55:8000/health
Invoke-RestMethod http://192.168.68.55:8000/v1/models
```

`/health` must report `status: ready` and `model_ready: true`; `/v1/models` must
list the model id (for example `deepseek-v4.1-flash`).

Then, in DSH, run `/ds41f-mlx`:

```text
ds41f-mlx local route
  endpoint: http://192.168.68.55:8000
  endpoint source: official DeepSeek connection "llm-deepseek"
  readiness: ready (probe 1m ago)
  model: deepseek-v4.1-flash
  context: 1,048,576 tokens
  fresh Vision patch budget: 36,864
  attempt log: C:\Users\<you>\.dsh\logs\ds41f-mlx
  observations (since activation): 2 calls, 0 failures, 0 refusal-suspect, 5 probes
  last call: ok at 2026-11-29T07:45:11.125Z (turn 1, step 1, model deepseek-v4.1-flash)
  last estimate: n/a
  last refusal: none (since activation; this is not a check of the retained log)
  patch estimator: off (no estimate recorded); never requests offload
```

`endpoint source` appears only when the endpoint was inherited; it names the
connection the URL came from.

## Configuration

Every value has a default; you normally only set `runtime.baseURL` (or nothing
at all). Overrides go in the profile's `cordis.patch.yml` under
`- id: ds41f-mlx`.

| Key | Default | What it does | Change it when |
| --- | --- | --- | --- |
| `runtime.baseURL` | official connection's `baseURL` | Messages root of the Runtime; the transport appends `/v1` and `/messages`. | This route needs a different endpoint than the official connection. |
| `provider.displayName` | `ds41f-mlx (local)` | Label of the provider group in the model picker. | You run several Runtimes and want to tell them apart. |
| `provider.modelId` | empty (use the probed id) | Forces the catalog id. | The Runtime advertises an id you need to override. |
| `vision.mode` | `off` | `record` writes the sent/planned image dimensions and patch estimate into the attempt log. Requires `log.enabled: true`. | You want to see how close image requests get to the patch budget. |
| `log.enabled` | `true` | Writes the content-free attempt log. | You want zero per-call bookkeeping. |
| `log.dir` | `$DSH_HOME/logs/ds41f-mlx` | Where the JSONL log lives. | You want it on another volume. |
| `log.maxBytes` / `log.maxFiles` | `8388608` / `5` | Ring bounds of the log. | You need a longer or shorter history. |
| `status.command` | `true` | Registers `/ds41f-mlx`. | You do not want the command. |
| `runtime.probeIntervalMs` / `probeTimeoutMs` | `15000` / `2000` | Probe cache TTL and one probe deadline. | A very slow Runtime needs a longer timeout. |
| `provider.maxTokens` | `131072` | **Default** output budget; an explicit caller value still wins. | Your sessions need a different default. |
| `provider.maxImagesPerRequest` / `maxInlineRequestImageBytes` | `600` / `12582912` | Transport-side image bounds, below the Runtime's 16 MiB body limit. | You hit those transport limits before the Runtime's own. |
| `provider.imagePixelBudget` | unset | Forwarded transport image target; changes the dimensions actually sent. | You want to send smaller images on purpose. |
| `retry.mode` / `maxRetries` / `retryableCodes` | `normal` / `2` / `TRANSPORT, SERVER` | Bounded retry policy. `INVALID_REQUEST` is never retried. | Rarely; the defaults are deliberate. |

`provider.maxTokens` is a default rather than a cap: the shipped transport lets
an explicit caller value (for example the session-title generator's 4096) win,
and the Runtime remains the enforcement point for
`prompt + effective max_tokens ≤ 1,048,576`.

## Troubleshooting

**The route is not in the model picker.**
Look at the DSH startup output for a line beginning
`ds41f-mlx: the local route is not mounted`. It names the endpoint that was
tried and the connection it came from. That endpoint answered, but not as a
ds41f-mlx Runtime. Point the official connection at the Runtime, or set
`runtime.baseURL` on this plugin's row.

**The route is there, but requests fail with "the local Runtime is not ready".**
`/health` is reachable but reports something other than `status: ready` with
`model_ready: true`. Start or warm the Runtime and retry.

**Connection refused or timeout.**
Check the host, the port and the firewall between the Harness host and the
Runtime host (TCP 8000 in the reference deployment).

**Where are the logs?**
`$DSH_HOME/logs/ds41f-mlx/` — on Windows, `%USERPROFILE%\.dsh\logs\ds41f-mlx\`.
One JSONL file per UTC day. Nothing is uploaded.

**I want to see what the Runtime advertises.**
`/ds41f-mlx` prints the model id, context length and fresh Vision patch budget
that were actually probed.

## Security

The ds41f-mlx Runtime has **no authentication**. Keep it on a trusted LAN, do
not port-forward it to the internet, and allow inbound TCP 8000 only from the
hosts that need it. This plugin sends no credential on the route, so anyone who
can reach the Runtime can use it.

## Limitations

- One Runtime per profile, with one fixed route name (`ds41f-mlx`).
- No automatic image offload. Large images are bounded by the shipped adapter
  and by the Runtime's own admission limits.
- A refusal that arrives inside a stream after HTTP 200 has no client-side
  status or request id; the log can correlate request ids only for non-2xx
  responses.
- The Vision estimator is arithmetic on a copy of the request metadata. It
  never changes the request, never retries and never blocks.
- The attempt log records sizes, counts and identifiers. It is not a transcript
  and cannot reproduce a prompt.

## Uninstall

```powershell
dsh plugin --profile <profile> remove dsh-ds41f-mlx
```

Remove the `ds41f-mlx` override row if you added one, then restart DSH. If you
also pointed the official DeepSeek connection at the Runtime, decide whether to
leave it there or restore the public API.

## Development

Model-free unit tests (Electron's Node can read the `app.asar` installation):

```sh
ELECTRON_RUN_AS_NODE=1 "$DSH_NODE_EXECUTABLE" --test plugins/dsh-ds41f-mlx/test/*.test.js
```

Verified on Windows DSH 0.2.2-rc.5 against a LAN Runtime: route registration,
`/ds41f-mlx`, and the Plugin Manager page in English and Japanese (light/dark,
390 px). The Plugin Manager shows the localized title and description from
`locale/*.json` and the detail page from `docs/DETAIL*.md` plus `docs/preview.svg`.

Phase evidence for earlier milestones lives under `artifacts/` in the repository
root (`dsh-ds41f-mlx-p2` through `-p5`, plus `-a5e`).
