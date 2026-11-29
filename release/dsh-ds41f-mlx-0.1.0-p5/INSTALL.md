# Install `dsh-ds41f-mlx` on another machine

This bundle is a Harness plugin, not a Runtime. The Runtime must be reachable on
the network; install the plugin in the profile that will use it.

## Prerequisites

- DeepSeek Harness with the bundle/plugin CLI (`dsh`), version compatible with
  the package's `engines.dsh` (`>=0.2.2-rc.3 <0.3.0` at this release).
- Network access from the DSH host to the Runtime's port (default 8000).
- The package tarball, e.g. `dsh-ds41f-mlx-0.1.0-p5.tgz`.

## Download

On this LAN, the bundle is served at **http://192.168.68.55:8081/**. PowerShell:

```powershell
Invoke-WebRequest http://192.168.68.55:8081/dsh-ds41f-mlx-0.1.0-p5.tgz -OutFile $env:USERPROFILE\Downloads\dsh-ds41f-mlx-0.1.0-p5.tgz
```

## Install

Windows PowerShell (replace the paths/profile):

```powershell
dsh plugin --profile <profile> add C:\Users\<you>\Downloads\dsh-ds41f-mlx-0.1.0-p5.tgz
```

The CLI installs the package and adds it to the profile's bundle list. Restart
DSH after the install.

## Point at the Runtime

The package default is `http://127.0.0.1:8000`, which is correct only when DSH
and the Runtime are on the same machine. For a remote Runtime, edit the profile
override:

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

If the Runtime host's firewall blocks incoming connections, allow TCP 8000 for
the trusted LAN. The ordinary Runtime has **no authentication**: use a trusted
LAN, do not port-forward it to the internet.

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
