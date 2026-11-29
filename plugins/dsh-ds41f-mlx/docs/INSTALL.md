# Install `dsh-ds41f-mlx` on another machine

This bundle is installed from the shared GitHub repository; it is a Harness
plugin, not a Runtime. The Runtime is expected to be reachable on the LAN.

## Prerequisites

- DeepSeek Harness with the plugin/bundle CLI (`dsh`), version compatible with
  the package's `engines.dsh` (`>=0.2.2-rc.3 <0.3.0` at this release).
- Git on the DSH host.
- Network access from the DSH host to the Runtime's port (default 8000).

## Install from GitHub

Windows PowerShell (adjust the profile and clone path):

```powershell
git clone https://github.com/kiojuvr/ds41f-mlx.git $env:USERPROFILE\src\ds41f-mlx
dsh plugin --profile <profile> add `
  $env:USERPROFILE\src\ds41f-mlx\plugins\dsh-ds41f-mlx
```

The CLI adds the local package to the profile's bundle list. Keep the clone at
that path; to update, pull the repository and restart DSH:

```powershell
git -C $env:USERPROFILE\src\ds41f-mlx pull
```

Restart DSH after adding or updating the plugin.

## Point at the Runtime

The endpoint defaults to the `baseURL` configured for the official DeepSeek
connection (`llm-deepseek`). When that connection already points at the Runtime,
this plugin needs no endpoint setting of its own. If the inherited endpoint does
not answer as a ds41f-mlx Runtime — for example because the official connection
still points at the public API — the route is not mounted and the reason is
logged once at startup.

To use a different endpoint, edit the profile override:

```text
%USERPROFILE%\.dsh\profiles\<profile>\cordis.patch.yml
```

The file is a YAML array. Add (or merge) this entry:

```yaml
- id: ds41f-mlx
  config:
    runtime:
      baseURL: http://192.168.68.55:8000
```

`id` targets the row inserted by the bundle, so the package's own patch remains
untouched. The same override can be supplied at launch with `--patch` if the
profile is disposable:

```powershell
dsh --profile <profile> --patch C:\path\ds41f-mlx-remote.patch.yml
```

Restart DSH, then choose the **`ds41f-mlx (local)`** route and the Runtime's
advertised model (`deepseek-v4.1-flash` in the reference deployment).

## Verify

From the DSH host:

```powershell
Invoke-RestMethod http://192.168.68.55:8000/health
Invoke-RestMethod http://192.168.68.55:8000/v1/models
```

`/health` must report `status: ready` and `model_ready: true`. In DSH, run
`/ds41f-mlx`; it prints readiness, model/context, fresh Vision patch budget, log
counters (since activation), and the last refusal.

The ordinary Runtime has **no authentication**: use a trusted LAN, do not
port-forward it to the internet. If the Runtime host firewall blocks incoming
TCP 8000, allow it only for the trusted LAN.

## Optional configuration

- `vision.mode: record` (requires `log.enabled: true`) records the sent/planned
  image dimensions and patch estimate. It never offloads or blocks.
- `log.dir` defaults to the DSH home log directory; set an absolute path if
  desired.
- `/ds41f-mlx` is disabled with `status.command: false`.

## Uninstall

```powershell
dsh plugin --profile <profile> remove dsh-ds41f-mlx
```

Remove the `ds41f-mlx` override row if you added one, then restart DSH.

## Limitations at this release

- Automatic image offload is not part of the plugin; the shipped DeepSeek
  adapter's existing image-count/byte limit path remains.
- R1 request-id correlation covers ordinary HTTP non-2xx responses only; an SSE
  refusal after HTTP 200 has no client status/request id.
- A5(e) verifies a simultaneous mid-session tool addition and system-prompt
  change at the feature level; wire block type/order is not asserted.
- The Plugin Manager browser-rendered display was not visually verified in the
  build environment.
