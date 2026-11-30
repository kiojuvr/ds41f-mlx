"""Isolated measurement instance of the ordinary MTP Runtime (:8100).

This is temporary diagnostic scaffolding for the performance investigation, not
production code and not installed.  It reuses the *installed* ds41f_mlx payload
and the production HTTP application factory, so the request/prefill/decode/MTP/
settlement path measured here is the same one Production serves.  Differences
from `ds41f_mlx.serve`:

  * no operator control socket (the launcher's Control() binds fixed port 18441,
    which the running Production Runtime already owns, so a second launcher
    process is impossible);
  * RuntimeConfig.enable_diagnostics is true, so create_app registers the
    in-process trace route (the HTTP route itself is refused by LocalBoundary,
    which is why evidence is also mirrored to JSONL by a monitor thread);
  * a daemon monitor thread appends newly settled serving traces and periodic
    process/cache samples to JSONL.  It only reads backend attributes.

Nothing in ds41f_mlx is patched, monkeypatched, or reimplemented.
"""
import json
import os
import sys
import threading
import time

HOST = '127.0.0.1'
PORT = int(os.environ.get('BENCH_PORT', '8100'))
EVIDENCE = os.environ.get('BENCH_EVIDENCE_DIR', '/tmp/ds41f-perf-evidence')
PY = sys.executable


def _safe(value):
    """JSON-safe copy: unknown objects become their type name, cycle-safe."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value[:4096]]
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in list(value.items())[:512]}
    if hasattr(value, 'item'):  # numpy/scalar-like
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        try:
            return {'array_shape': list(value.shape), 'array_dtype': str(value.dtype)}
        except Exception:
            pass
    return f'<{type(value).__name__}>'


def trace_key(trace) -> str:
    """Stable identity for a settled serving trace.

    `session_traces` holds plain dicts built by ProductionScheduler._retire; the
    ids below are assigned before settlement and never reused within a process.
    """
    if isinstance(trace, dict):
        for name in ('response_id', 'scheduler_request_id', 'diagnostic_id'):
            value = trace.get(name)
            if value:
                return str(value)
    return 'obj:' + str(id(trace))


def pending_traces(hist, seen) -> list[tuple[str, object]]:
    """Traces present in the bounded history that have not been written yet."""
    out = []
    for item in hist:
        key = trace_key(item)
        if key not in seen:
            out.append((key, item))
    return out


def poll_once(fetch, seen, write) -> int:
    """One poll that survives a failed history read.

    A read failure must not be treated as an empty history: passing `[]` to
    `poll_traces` would prune `seen` to nothing and re-emit every trace the next
    time the read succeeds.
    """
    try:
        hist = list(fetch())
    except Exception:
        return 0
    return poll_traces(hist, seen, write)


def poll_traces(hist, seen, write) -> int:
    """One monitor step: write unfetched traces, then bound `seen` to history.

    `seen` is pruned to the ids still present in the history rather than cleared
    wholesale.  Clearing it would mark the entries the bounded deque still holds
    as unseen and re-emit them on the next poll even when nothing new settled
    (reproduced at the old 8,192-key threshold).
    """
    written = 0
    for key, item in pending_traces(hist, seen):
        write(item)
        seen.add(key)
        written += 1
    seen &= {trace_key(item) for item in hist}
    return written


def main() -> int:
    os.environ.setdefault('DS41F_CHECKPOINT',
                          '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
    os.environ.pop('DS41F_ENABLE_DIAGNOSTIC_ENDPOINTS', None)
    os.makedirs(EVIDENCE, exist_ok=True)

    from dataclasses import replace
    from ds41f_mlx.mtp_identity import config, inspect
    # Admission runs with the production environment and its production gate
    # (`mtp_identity.config` refuses diagnostics for the MTP profile).
    cfg = config(HOST, PORT, profile='mtp-serving-v1')
    report = inspect(cfg)
    with open(os.path.join(EVIDENCE, 'identity.json'), 'w') as fh:
        json.dump(report, fh, sort_keys=True)
    print('ADMISSION PASS identity=' + str(report.get('identity_sha256')), flush=True)
    # Only after admission succeeds does this measurement instance enable the
    # read-only trace surface.  enable_diagnostics is consumed solely by
    # create_app's route registration and apply_environment's export.
    cfg = replace(cfg, enable_diagnostics=True)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app

    cfg.apply_environment()
    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = report['identity_sha256']
    backend.glm_profile = report['glm_profile']
    app = create_app(backend=backend, runtime_config=cfg, profile='mtp-serving-v1')

    async def load_model() -> None:
        await backend._call(backend.load)

    app.router.add_event_handler('startup', load_model)

    traces_path = os.path.join(EVIDENCE, 'server-traces.jsonl')
    samples_path = os.path.join(EVIDENCE, 'server-samples.jsonl')

    def monitor() -> None:
        # session_traces is a deque(maxlen=32), so its LENGTH stops changing once
        # the run exceeds 32 requests.  Diff by trace identity instead of length,
        # otherwise request 33 onward is silently dropped.  Requests are
        # single-active and take seconds, so a 100 ms poll cannot overtake 32
        # settlements.
        seen: set[str] = set()
        t0 = time.time()
        with open(traces_path, 'a', buffering=1) as tf, open(samples_path, 'a', buffering=1) as sf:
            while True:
                time.sleep(0.1)
                now = time.time() - t0
                poll_once(lambda: backend.session_traces, seen,
                          lambda item: tf.write(json.dumps({'wall': now, 'trace': _safe(item)},
                                                          default=str) + '\n'))
                try:
                    stats = backend.checkpoints.paged.get_stats().to_dict()
                except Exception:
                    stats = None
                sf.write(json.dumps({'wall': now, 'rss': _rss(), 'cache': stats,
                                     'model_ready': getattr(backend, '_model', None) is not None}) + '\n')

    threading.Thread(target=monitor, daemon=True, name='bench-monitor').start()

    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, workers=1, proxy_headers=False, ws='none',
                loop='asyncio', limit_concurrency=8, backlog=8, timeout_keep_alive=5,
                h11_max_incomplete_event_size=16384)
    return 0


def _rss() -> int | None:
    try:
        import resource
        with open(f'/proc/{os.getpid()}/statm') as fh:  # linux only
            return int(fh.read().split()[1]) * 4096
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())], text=True)
        return int(out.strip()) * 1024
    except Exception:
        return None


if __name__ == '__main__':
    sys.exit(main())
