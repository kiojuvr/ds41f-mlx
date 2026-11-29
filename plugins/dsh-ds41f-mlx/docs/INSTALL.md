# Install `dsh-ds41f-mlx`

This page walks a new user from zero to a working route. It takes about five
minutes and assumes the ds41f-mlx Runtime is already running on another machine.

English | [日本語](INSTALL.ja.md)

## Before you start

You need:

| Item | Check |
| --- | --- |
| A running ds41f-mlx Runtime | `Invoke-RestMethod http://<runtime-host>:8000/health` answers with `status: ready` and `model_ready: true`. |
| DeepSeek Harness `>=0.2.2-rc.3 <0.3.0` | `dsh --version` |
| Git on the Harness host | `git --version` |
| Network reachability | The Harness host can open TCP 8000 on the Runtime host. |

This bundle is a Harness plugin, **not** a Runtime. It never loads the model and
it never needs your DeepSeek API key.

Throughout this page, replace `<profile>` with the DSH profile you want to
change. If you are unsure, use the profile you start DSH with; the examples use
a dedicated profile so an existing setup stays untouched.

## Step 1 — Check the Runtime

From the Harness host:

```powershell
Invoke-RestMethod http://192.168.68.55:8000/health
Invoke-RestMethod http://192.168.68.55:8000/v1/models
```

You should see `status: ready`, `model_ready: true`, and a model entry such as
`deepseek-v4.1-flash`. If this fails, fix the Runtime or the network first — the
plugin cannot help before this works.

## Step 2 — Install the plugin

```powershell
git clone https://github.com/kiojuvr/ds41f-mlx.git $env:USERPROFILE\src\ds41f-mlx
dsh plugin --profile <profile> add `
  $env:USERPROFILE\src\ds41f-mlx\plugins\dsh-ds41f-mlx
```

The CLI initializes the profile on first use, then adds the local package to its
bundle list. Keep the clone at that path: the profile links to it, so moving or
deleting the clone breaks the plugin.

On macOS or Linux the same steps work with the obvious path changes:

```sh
git clone https://github.com/kiojuvr/ds41f-mlx.git ~/src/ds41f-mlx
dsh plugin --profile <profile> add ~/src/ds41f-mlx/plugins/dsh-ds41f-mlx
```

## Step 3 — Tell Harness where the Runtime is

The plugin reuses the endpoint of the official DeepSeek connection, so there is
normally nothing to configure here.

Open DSH and go to **Settings → Models → edit `DeepSeek (deepseek-official)` →
Customized settings → Base URL**, then enter your Runtime, for example
`http://192.168.68.55:8000`.

> **This also moves the official `deepseek-official` route to the Runtime.**
> If you want that route to keep using the public DeepSeek API, leave it alone
> and use the per-route override in the next section instead.

If you prefer to edit the profile directly, the same value lives in the loader
entry whose name is `@deepseek-ai/dsh-llm-deepseek-api-key` (usually id
`llm-deepseek`):

```text
%USERPROFILE%\.dsh\profiles\<profile>\cordis.patch.yml
```

```yaml
- id: llm-deepseek
  config:
    baseURL: http://192.168.68.55:8000
```

### Give this route its own endpoint instead

If you want the official connection to keep pointing at the public API while
this route talks to the Runtime, set the endpoint on the plugin's own row:

```yaml
- id: ds41f-mlx
  config:
    runtime:
      baseURL: http://192.168.68.55:8000
```

`id` targets the row the bundle inserted, so the package's own patch stays
untouched. For a disposable profile you can also pass the same file at launch:

```powershell
dsh --profile <profile> --patch C:\path\ds41f-mlx-remote.patch.yml
```

An explicit `runtime.baseURL` wins over the official connection and skips the
Runtime check at activation.

## Step 4 — Restart and select the route

Restart DSH completely (a page reload is not enough for a plugin install), then
open the model picker and choose:

- provider group **`ds41f-mlx (local)`**
- model **`DeepSeek-V4.1-Flash (ds41f-mlx)`**, marked `local` / `ローカル`

The model name follows whatever the Runtime advertises; `deepseek-v4.1-flash`
is the reference deployment.

## Step 5 — Verify

Send a short message such as `Reply with OK.`. A working route answers within a
few seconds.

Then run `/ds41f-mlx`:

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

What the important lines mean:

| Line | Meaning |
| --- | --- |
| `endpoint` | The Runtime URL this route uses. |
| `endpoint source` | Shown only when the URL was inherited; names the connection it came from. |
| `readiness` | Result of the latest `/health` probe, and how long ago it ran. |
| `model` / `context` | What `/v1/models` advertised. |
| `fresh Vision patch budget` | Patches the Runtime plans to allow for fresh images. |
| `observations` | Counters since DSH started, not for the whole retained log. |
| `last refusal: none` | No refusal was observed **since activation**; it is not a check of the retained log. |

## Updating

```powershell
git -C $env:USERPROFILE\src\ds41f-mlx pull
```

Restart DSH afterwards. The profile keeps pointing at the clone, so there is
nothing else to reinstall.

## Troubleshooting

### The route is not in the model picker

Check the DSH startup output for a line beginning:

```text
ds41f-mlx: the local route is not mounted; <url> (baseURL of the official DeepSeek
connection "<id>") does not answer as a ds41f-mlx Runtime.
```

That endpoint answered, but not as a ds41f-mlx Runtime — usually because the
official connection still points at `https://api.deepseek.com`. Either point
that connection at the Runtime (Step 3), or set `runtime.baseURL` on the plugin's
own row.

If the endpoint did not answer at all, the route stays mounted and simply reports
not-ready until the Runtime comes up.

### "no Runtime endpoint is configured"

Neither the plugin's row nor the official connection names an endpoint. Set one
of them (Step 3). There is deliberately no loopback default, because the Runtime
normally lives on another machine.

### "the local Runtime is not ready"

`/health` is reachable but reports something other than `status: ready` with
`model_ready: true`. Start or warm the Runtime, then retry.

### Connection refused or timeout

Check the host name, the port, and the firewall between the two machines. In the
reference deployment the Runtime listens on TCP 8000.

### Where are the logs?

`$DSH_HOME/logs/ds41f-mlx/` — on Windows,
`%USERPROFILE%\.dsh\logs\ds41f-mlx\`. One JSONL file per UTC day, bounded by
`log.maxBytes × log.maxFiles`. Nothing is uploaded.

## Uninstall

```powershell
dsh plugin --profile <profile> remove dsh-ds41f-mlx
```

Then remove the `ds41f-mlx` (and, if you added it, the `llm-deepseek`) override
row from the profile's `cordis.patch.yml` and restart DSH.

## Security

The ds41f-mlx Runtime has **no authentication**. Keep it on a trusted LAN, do not
port-forward it to the internet, and allow inbound TCP 8000 only from the hosts
that need it. This plugin sends no credential, so anyone who can reach the
Runtime can use it.

## Optional configuration

- `vision.mode: record` (requires `log.enabled: true`) adds the sent/planned
  image dimensions and the patch estimate to each call record. It never
  offloads, retries or blocks.
- `log.dir` defaults to the DSH home log directory; set an absolute path to move
  it.
- `status.command: false` disables `/ds41f-mlx`.
- The full key reference is in the [README](../README.md#configuration).

## Limitations at this release

- No automatic image offload; the shipped DeepSeek adapter keeps its own
  image-count/byte limit path, and the Runtime remains the admission authority.
- Request-id correlation covers ordinary HTTP non-2xx responses only. An SSE
  refusal that arrives after HTTP 200 has no client-side status or request id.
- One Runtime per profile, with one fixed route name.
