# Commands and reproduction — 2026-12-03

Executed from `/Volumes/SDXC-512/ds41f-mlx`. The client ran from the repository
`.venv` with `OMLX_UPSTREAM=/tmp/omlx-client`; `run.py` loads the upstream
package from that path, not from the repository or the Runtime environment.
Relevant client versions: httpx 0.28.1, pydantic 2.13.5, psutil 7.2.2,
tokenizers 0.23.2, numpy 2.3.5. No MLX import is used by the client path.

## Upstream

```sh
git -C /tmp/omlx-client rev-parse HEAD
git -C /tmp/omlx-client status --short
shasum -a 256 \
  /tmp/omlx-client/omlx/admin/benchmark.py \
  /tmp/omlx-client/omlx/admin/external_api.py \
  /tmp/omlx-client/omlx/admin/bench_corpora/code_python.txt
```

The clone resolved to `17fce1d939f65a3cb92616862710c3007ea32b95` with a clean
tree; the three hashes match the 2026-11-01 campaign. No upstream source was
modified.

## Pre-run process state

The previous Production process (PID 25011) could no longer read the checkpoint
`config.json` under macOS System Policy after the DSH app lost removable-volume
access. `/health` and requests returned 500 from 08:38. It was stopped and the
same installed payload was started from Terminal.app (Full Disk Access):

```sh
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
DS41F_KV_ROOT=/Volumes/SDXC-512/ds41f-mlx/.deploy/kv \
nohup /Volumes/SDXC-512/ds41f-1017/bin/ds41f start --profile mtp-serving-v1 \
  --host 127.0.0.1 --port 8000 >> .deploy/terminal-bridge/runtime-20261203T084435.log 2>&1 &
```

New PID 38362; `/health` reported `status=ready`, `model_ready=true` after 85 s.
The installed payload, environment, admission identity and checkpoint were not
changed. The exact restart script and log are in `restart-production.log`.

## Benchmark

```sh
cd /Volumes/SDXC-512/ds41f-mlx
OMLX_UPSTREAM=/tmp/omlx-client .venv/bin/python \
  artifacts/omlx-external-benchmark-20261203/run.py \
  > artifacts/omlx-external-benchmark-20261203/execution.log 2>&1
```

`run.py` invokes upstream `_generate_external_prompt`, `_warmup_prompt_tokens`,
`ExternalAPIClient.stream_chat_completion` and `_run_external_single_test`
directly. The quick warmup and ordered single trials follow
`_run_external_benchmark`; there is no local engine, batch phase, admin server,
community upload, metric reimplementation or upstream source edit. Read-only
health checks between trials abort further requests if Production is not
idle/ready. The injectable HTTPX transport buffers original request/response
bytes; disk writes occur between timed trials. One run; no retries or repeated
measurement trials.

## Read-only settings and identity

```sh
/Volumes/SDXC-512/ds41f-1017/bin/python -I -B \
  artifacts/omlx-external-benchmark-20261203/settings.py \
  > artifacts/omlx-external-benchmark-20261203/effective-settings.json

# run from Terminal.app (checkpoint metadata access)
.venv/bin/python artifacts/omlx-external-benchmark-20261203/snapshot.py \
  artifacts/omlx-external-benchmark-20261203/identity.json 38362
gzip -n artifacts/omlx-external-benchmark-20261203/identity.json

ps -p 38362 -o pid,ppid,lstart,etime,command= \
  > artifacts/omlx-external-benchmark-20261203/server-process.txt
ps eww -p 38362 -o command= | tr ' ' '\n' | grep -E '^DS41F_' \
  > artifacts/omlx-external-benchmark-20261203/server-env.txt
```

`settings.py` performs conversion only, without generation, model loading or
configuration writes. `snapshot.py` is read-only and records the process,
installed inventory, checkpoint metadata hashes and operator settings.

## Post-matrix state check

```sh
OMLX_UPSTREAM=/tmp/omlx-client .venv/bin/python \
  artifacts/omlx-external-benchmark-20261203/warm_recheck.py
```

Not part of the published table; see the report.

## Verification

```sh
.venv/bin/python artifacts/omlx-external-benchmark-20261203/verify.py
.venv/bin/python tools/check_repository_self_containment.py
```

`verify.py` checks every published count against raw streamed usage, checks
`processing_tps`, the README table, and the final health/policy/identity state.
