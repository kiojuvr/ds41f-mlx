"""E11 implementation trial — the injected decode pipeline on the served Runtime.

The acceptance matrix (run_e11.py) measured the scheduling change through the
WP-1 driver's in-process intervention.  This trial exercises the *implementation*
instead: a candidate payload is installed from the working tree, its
`ProductionMTPBackend` receives an explicit `DecodePipeline`, and the production
HTTP application (`create_app`) is served with uvicorn.  Every number therefore
comes from the path Production serves.

Two arms, one fresh process each (the candidate package must be admitted and
only one model may be resident):

  off  `ProductionMTPBackend(runtime_config=cfg)` — unchanged production.
  on   `ProductionMTPBackend(runtime_config=cfg, decode_pipeline=DecodePipeline(8))`

Per arm: one cold request per context (2K/8K/32K/128K, 64 greedy tokens at
temperature 0), the byte-identical request repeated (paired prefix hit), one
256-token request from the warm 8K prefix, and one live two-turn stateful
session at 8K.  Client timings come from the HTTP/SSE stream; server timings and
the canonical token sequence come from the settled serving trace.  The summary
compares canonical tokens, cached tokens and verify cycles across arms, checks
the experiment conditions (target length, generation, cold/warm cache state) and
reports server decode time and client wall time separately.

  python3 trial.py
      admit the candidate, run both arms into artifacts/wp-e11-trial/, summarise
  python3 trial.py --summarise-only --raw-dir artifacts/wp-e11-trial --out trial.json
  python3 trial.py --arm off --out /abs/receipt.json
      internal: one arm in this process (used by the runner)

The trial interpreter must be the candidate payload's
(`E11_CANDIDATE_PREFIX`, default /Volumes/SDXC-512/ds41f-1017-e11); the runner
spawns it with `-I`, so nothing from the checkout shadows the installed package.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location(
    'run_g3', HERE.parent / 'performance-wp2-depth-cap' / 'g3' / 'run_g3.py')
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)

CANDIDATE = Path(os.environ.get('E11_CANDIDATE_PREFIX', '/Volumes/SDXC-512/ds41f-1017-e11'))
PYTHON = CANDIDATE / 'bin' / 'python'
DEFAULT_CHECKPOINT = g3.DEFAULT_CHECKPOINT
RAW_ROOT = REPO / 'artifacts' / 'wp-e11-trial'
RUNS_ROOT = REPO / 'artifacts' / 'wp-e11-trial-runs'
HOST = '127.0.0.1'
INTERVAL = 8
GENERATION = 64
LONG_GENERATION = 256
TURN2 = 'Continue the implementation with the next function.'
CORPUS_DIR = Path('/tmp/omlx-client/omlx/admin/bench_corpora')
ARMS = ('off', 'on', 'control')
SCHEMA = 'ds41f.e11.trial.v1'
ARM_SCHEMA = 'ds41f.e11.trial.arm.v1'
RUN_SCHEMA = 'ds41f.e11.trial.run.v1'

# label, target prompt tokens, generation, cache expectation
LABELS = [
    ('cold-2k', 2048, GENERATION, 'cold'),
    ('warm-2k', 2048, GENERATION, 'warm'),
    ('cold-8k', 8192, GENERATION, 'cold'),
    ('warm-8k', 8192, GENERATION, 'warm'),
    ('cold-32k', 32768, GENERATION, 'cold'),
    ('warm-32k', 32768, GENERATION, 'warm'),
    ('cold-128k', 131072, GENERATION, 'cold'),
    ('warm-128k', 131072, GENERATION, 'warm'),
    ('warm-8k-long', 8192, LONG_GENERATION, 'warm'),
    ('session-turn1', 8192, GENERATION, 'cold'),
    ('session-turn2', 8192, GENERATION, 'session-warm'),
]
SPEC = {label: dict(target=target, generation=generation, cache=cache)
        for label, target, generation, cache in LABELS}
WARM_LABELS = [label for label, _, _, cache in LABELS if cache != 'cold']


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def load_corpus() -> str:
    for candidate in sorted(CORPUS_DIR.glob('*code*')) + sorted(CORPUS_DIR.glob('*')):
        if candidate.is_file():
            return candidate.read_text(errors='replace')
    raise SystemExit(f'no corpus under {CORPUS_DIR}')


def build_prompt_body(target_tokens: int, generation: int, corpus: str, prepare, tokenizer,
                      recipe_path: Path, checkpoint: Path) -> tuple[bytes, int]:
    """Scale the corpus until the prepared prompt is within 2 % of the target."""
    chars = target_tokens * 4
    best = None
    for _ in range(8):
        text = corpus * (chars // max(1, len(corpus)) + 1)
        request = dict(model='deepseek-v4.1-flash', stream=True,
                       messages=[dict(role='user', content=text[:chars])],
                       max_tokens=generation, temperature=0,
                       reasoning_effort='none')
        body = json.dumps(request, separators=(',', ':')).encode()
        prepared = prepare('chat_completions', body, tokenizer=tokenizer,
                           recipe_path=recipe_path, checkpoint=checkpoint, ordinary=True)
        got = len(prepared.token_ids)
        if best is None or abs(got - target_tokens) < abs(best[1] - target_tokens):
            best = (body, got)
        if abs(got - target_tokens) <= target_tokens // 50:
            return body, got
        chars = max(256, int(chars * target_tokens / max(1, got)))
    return best


def content_of(line: str) -> tuple[str, bool]:
    """Return (content, terminal) for one SSE data line."""
    data = line[6:].strip()
    if data == '[DONE]':
        return '', True
    try:
        event = json.loads(data)
    except ValueError:
        return '', False
    text = []
    for choice in event.get('choices') or []:
        delta = choice.get('delta') or {}
        if isinstance(delta.get('content'), str):
            text.append(delta['content'])
        message = choice.get('message') or {}
        if isinstance(message.get('content'), str):
            text.append(message['content'])
    return ''.join(text), False


async def stream_call(client, url: str, body: bytes, headers: dict | None = None):
    """One streamed request; client-side timings and content only."""
    import time as _time
    first = last = None
    parts = []
    start = _time.perf_counter()
    response = await client.send(
        client.build_request('POST', url, content=body,
                             headers={'content-type': 'application/json', **(headers or {})}),
        stream=True)
    try:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith('data: '):
                continue
            text, terminal = content_of(line)
            if terminal:
                break
            if text:
                now = _time.perf_counter()
                if first is None:
                    first = now
                last = now
                parts.append(text)
    finally:
        await response.aclose()
    end = _time.perf_counter()
    content = ''.join(parts)
    return dict(client_ttft_s=None if first is None else round(first - start, 6),
                client_generation_s=None if first is None or last is None else round(last - first, 6),
                client_e2e_s=round(end - start, 6),
                content_sha256=sha256_bytes(content.encode()),
                content_chars=len(content),
                content=content)


def request_row(label, trace, client, prompt_tokens, attempts_before, attempts_after,
                failures_delta):
    stats = trace.get('mtp_stats') or {}
    generated = trace.get('generated')
    decode_s = trace.get('decode_s')
    if not isinstance(generated, int) or generated <= 0:
        raise SystemExit(f'{label}: invalid settled generation: {generated!r}')
    if not isinstance(decode_s, (int, float)) or not math.isfinite(decode_s) or decode_s <= 0:
        raise SystemExit(f'{label}: invalid settled decode time: {decode_s!r}')
    canonical = trace.get('canonical_generated')
    if (not isinstance(canonical, list) or not canonical
            or any(type(token) is not int for token in canonical)):
        raise SystemExit(f'{label}: invalid canonical token list')
    return dict(
        label=label,
        kind=SPEC[label]['cache'],
        target=SPEC[label]['target'],
        generation=SPEC[label]['generation'],
        prompt_tokens=prompt_tokens,
        generated=generated,
        canonical=canonical,
        canonical_sha256=sha256_bytes(str(canonical).encode()),
        cached_tokens=trace.get('cached_tokens'),
        verify_cycles=stats.get('cycles'),
        backbone_ms=stats.get('backbone_ms'),
        accepts=stats.get('accepts'),
        prefill_handoff_s=None if trace.get('prefill_handoff_s') is None
        else round(trace['prefill_handoff_s'], 6),
        server_ttft_s=None if trace.get('first_canonical_s') is None
        else round(trace['first_canonical_s'], 6),
        server_decode_s=round(decode_s, 6),
        decode_ms_per_token=round(1000.0 * decode_s / generated, 3),
        async_attempts=attempts_after - attempts_before,
        async_failures=failures_delta,
        **{key: value for key, value in client.items() if key != 'content'})


async def wait_for_trace(backend, before: int, label: str, timeout_s: float = 60.0):
    import asyncio
    import time as _time
    deadline = _time.perf_counter() + timeout_s
    while _time.perf_counter() < deadline:
        traces = backend.serving_traces
        if len(traces) > before:
            return dict(traces[-1])
        await asyncio.sleep(0.02)
    raise SystemExit(f'{label}: settled serving trace did not appear')


def run_arm(arm: str, out: Path) -> int:
    """One model process: admit the candidate, serve, measure, write the receipt."""
    import asyncio
    import socket
    import uuid
    from dataclasses import replace
    from time import perf_counter

    if arm not in ARMS:
        raise SystemExit(f'unknown arm {arm!r}')
    import mlx.core as mx
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(HOST, profile='mtp-serving-v1')
    identity = inspect(cfg)
    from ds41f_mlx.serving.decode_pipeline import DecodePipeline
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import (create_app, load_v41_tokenizer,
                                          prepare_request)
    import ds41f_mlx

    package = Path(ds41f_mlx.__file__).resolve().parent
    pipeline = DecodePipeline(INTERVAL) if arm == 'on' else None
    backend = ProductionMTPBackend(runtime_config=cfg, decode_pipeline=pipeline)
    backend.dependency_identity = identity['identity_sha256']
    backend.glm_profile = identity['glm_profile']

    corpus = load_corpus()
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    bodies = {}
    for target in sorted({spec['target'] for spec in SPEC.values()}):
        bodies[target] = build_prompt_body(target, GENERATION, corpus, prepare_request,
                                           tokenizer, cfg.recipe_path, cfg.checkpoint_path)
    receipt = dict(
        schema=ARM_SCHEMA, arm=arm, identity=identity['identity_sha256'],
        checkpoint=str(cfg.checkpoint_path),
        candidate=dict(
            prefix=str(CANDIDATE), package=str(package),
            decode_pipeline_sha256=sha256_file(package / 'serving/decode_pipeline.py'),
            production_mtp_sha256=sha256_file(package / 'serving/production_mtp.py'),
            python=sys.version.split()[0]),
        interval=INTERVAL, pipeline=None, requests=[], load_s=None,
        targets={str(target): dict(body_sha256=sha256_bytes(body), prompt_tokens=tokens)
                 for target, (body, tokens) in bodies.items()},
        labels={label: dict(target=spec['target'], generation=spec['generation'],
                            cache=spec['cache']) for label, spec in SPEC.items()},
        pressure={}, error=None)

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        os.replace(tmp, out)

    def snapshot():
        return 0 if pipeline is None else pipeline.attempts, 0 if pipeline is None else pipeline.failures

    async def measure():
        import httpx
        import uvicorn
        from ds41f_mlx.serving.local_h11 import LocalH11Protocol

        sock = socket.socket()
        sock.bind((HOST, 0))
        sock.listen(8)
        port = sock.getsockname()[1]
        actual = replace(cfg, port=port)
        app = create_app(backend=backend, runtime_config=actual, profile='mtp-serving-v1')

        async def load_model():
            await backend._call(backend.load)

        app.router.add_event_handler('startup', load_model)
        server = uvicorn.Server(uvicorn.Config(
            app, lifespan='on', log_level='warning', workers=1, proxy_headers=False,
            ws='none', loop='asyncio', limit_concurrency=8, backlog=8,
            timeout_keep_alive=5, h11_max_incomplete_event_size=16384,
            http=LocalH11Protocol))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        started = perf_counter()
        while not server.started:
            if serving.done():
                await serving
            await asyncio.sleep(0.02)
        mx.synchronize()
        receipt['load_s'] = round(perf_counter() - started, 3)
        after_load = g3.rss_mb(os.getpid())
        receipt['pressure']['after_load_mb'] = None if after_load is None else round(after_load, 1)
        base = f'http://{HOST}:{port}'

        async with httpx.AsyncClient(base_url=base, timeout=httpx.Timeout(1800.0, connect=10.0)) as client:
            async def record(label, body, *, url, headers=None, prompt_tokens):
                before = len(backend.serving_traces)
                attempts_before, failures_before = snapshot()
                t0 = perf_counter()
                timing = await stream_call(client, url, body, headers)
                wall = perf_counter() - t0
                trace = await wait_for_trace(backend, before, label)
                attempts_after, failures_after = snapshot()
                row = request_row(label, trace, timing, prompt_tokens,
                                  attempts_before, attempts_after, failures_after
                                  - failures_before)
                row['client_wall_s'] = round(wall, 6)
                content = timing.pop('content', '')
                receipt['requests'].append(row)
                save()
                print(f'{arm} {label}: {row["decode_ms_per_token"]} ms/token, '
                      f'cached={row["cached_tokens"]}, cycles={row["verify_cycles"]}, '
                      f'e2e={row["client_e2e_s"]} s', flush=True)
                return row, content

            for target in (2048, 8192, 32768, 131072):
                body, prompt_tokens = bodies[target]
                suffix = {2048: '2k', 8192: '8k', 32768: '32k', 131072: '128k'}[target]
                await record(f'cold-{suffix}', body, url='/v1/chat/completions',
                             prompt_tokens=prompt_tokens)
                await record(f'warm-{suffix}', body, url='/v1/chat/completions',
                             prompt_tokens=prompt_tokens)
            long_body, long_tokens = bodies[8192]
            long_request = json.loads(long_body)
            long_request['max_tokens'] = LONG_GENERATION
            await record('warm-8k-long',
                         json.dumps(long_request, separators=(',', ':')).encode(),
                         url='/v1/chat/completions', prompt_tokens=long_tokens)

            created = await client.post('/v1/sessions', json={'id': f'e11-trial-{arm}'})
            created.raise_for_status()
            session_id = created.json()['id']
            body, prompt_tokens = bodies[8192]
            _, turn1_content = await record(
                'session-turn1', body, url=f'/v1/sessions/{session_id}/chat/completions',
                headers={'X-DS41F-Expected-Request-Count': '0',
                         'X-DS41F-Application-Request-ID': str(uuid.uuid4())},
                prompt_tokens=prompt_tokens)
            turn2_request = json.loads(body)
            turn2_request['messages'] = [
                dict(role='user', content=turn2_request['messages'][0]['content']),
                dict(role='assistant', content=turn1_content),
                dict(role='user', content=TURN2)]
            turn2_body = json.dumps(turn2_request, separators=(',', ':')).encode()
            prepared2 = prepare_request('chat_completions', turn2_body, tokenizer=tokenizer,
                                        recipe_path=cfg.recipe_path,
                                        checkpoint=cfg.checkpoint_path, ordinary=True)
            await record('session-turn2', turn2_body,
                         url=f'/v1/sessions/{session_id}/chat/completions',
                         headers={'X-DS41F-Expected-Request-Count': '1',
                                  'X-DS41F-Application-Request-ID': str(uuid.uuid4())},
                         prompt_tokens=len(prepared2.token_ids))
        after_run = g3.rss_mb(os.getpid())
        receipt['pressure']['after_run_mb'] = None if after_run is None else round(after_run, 1)
        server.should_exit = True
        try:
            await asyncio.wait_for(serving, timeout=120)
        except asyncio.TimeoutError:
            server.force_exit = True
            await asyncio.gather(serving, return_exceptions=True)

    try:
        mx.synchronize()
        asyncio.run(measure())
    except BaseException as exc:
        receipt['error'] = f'{type(exc).__name__}: {exc}'[:600]
        save()
        raise
    finally:
        receipt['pipeline'] = None if pipeline is None else pipeline.to_json()
        save()
        if pipeline is not None and pipeline.installed:
            pipeline.uninstall()
    return 0


def write_meta(raw_dir: Path, metas: dict) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = raw_dir / 'run-meta.json.tmp'
    tmp.write_text(json.dumps(dict(schema=RUN_SCHEMA,
                                   arms=[metas[k] for k in sorted(metas)]), indent=2) + '\n')
    os.replace(tmp, raw_dir / 'run-meta.json')


def load_meta(raw_dir: Path) -> dict:
    path = raw_dir / 'run-meta.json'
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {item['arm']: item for item in payload.get('arms', [])
            if isinstance(item, dict) and isinstance(item.get('arm'), str)}


def pending_meta(arm: str, raw_dir: Path) -> dict:
    return dict(arm=arm, output=g3.display_path(raw_dir / f'{arm}.json'),
                log=g3.display_path(raw_dir / f'{arm}.log'), status='running',
                exit_code=None, timed_out=False, timeout_s=None, wall_s=None,
                peak_rss_mb=None, python=str(PYTHON),
                command=[str(PYTHON), '-I', str(Path(__file__).resolve()), '--arm', arm,
                         '--out', g3.display_path(raw_dir / f'{arm}.json')])


def measure_arm(arm: str, raw_dir: Path, timeout_s: float) -> dict:
    out = raw_dir / f'{arm}.json'
    log = raw_dir / f'{arm}.log'
    cmd = [str(PYTHON), '-I', str(Path(__file__).resolve()), '--arm', arm, '--out', str(out)]
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.setdefault('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT)
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    peak = 0.0
    timed_out = False
    with log.open('w') as fh:
        fh.write('$ ' + ' '.join(cmd) + '\n\n')
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(REPO), env=env,
                                stdout=fh, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if time.perf_counter() > deadline:
                timed_out = True
                proc.kill()
                break
            value = g3.rss_mb(proc.pid)
            if value:
                peak = max(peak, value)
            time.sleep(1.5)
        proc.wait()
    wall = round(time.perf_counter() - t0, 1)
    meta = dict(arm=arm, output=g3.display_path(out), log=g3.display_path(log),
                status='finished', exit_code=proc.returncode, timed_out=timed_out,
                timeout_s=timeout_s, wall_s=wall,
                peak_rss_mb=round(peak, 1) if peak else None, python=str(PYTHON),
                command=[part.replace(str(REPO), '.') for part in cmd])
    print(f'{arm}: exit={proc.returncode} timed_out={timed_out} wall={wall}s',
          file=sys.stderr, flush=True)
    return meta


def _valid_receipt(receipt) -> bool:
    return (isinstance(receipt, dict) and receipt.get('schema') == ARM_SCHEMA
            and isinstance(receipt.get('requests'), list)
            and isinstance(receipt.get('candidate'), dict)
            and isinstance(receipt.get('identity'), str))


def _row_problem(row, spec) -> str | None:
    if not isinstance(row, dict) or not isinstance(row.get('label'), str):
        return 'row is not a labelled object'
    if row['label'] != spec['label']:
        return 'label mismatch'
    for key in ('generated', 'prompt_tokens', 'cached_tokens', 'verify_cycles',
                'decode_ms_per_token', 'client_e2e_s', 'async_attempts',
                'async_failures'):
        if key not in row:
            return f'missing {key}'
    if row['generated'] != spec['generation']:
        return f'generated {row["generated"]} != {spec["generation"]}'
    canonical = row.get('canonical')
    if (not isinstance(canonical, list) or not canonical
            or any(type(token) is not int for token in canonical)
            or len(canonical) != row['generated']):
        return 'invalid canonical token list'
    prompt_tokens = row.get('prompt_tokens')
    if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
        return 'invalid prompt token count'
    if abs(prompt_tokens - spec['target']) > max(64, spec['target'] // 50):
        return f'prompt {prompt_tokens} tokens is off target {spec["target"]}'
    cached = row.get('cached_tokens')
    if not isinstance(cached, int):
        return 'invalid cached_tokens'
    if spec['label'] == 'cold-2k' and cached != 0:
        return f'cold-2k was served {cached} cached tokens'
    if spec['cache'] == 'cold' and not 0 <= cached < prompt_tokens:
        return f'first request cached {cached} of {prompt_tokens} tokens'
    if spec['cache'] == 'warm' and cached != prompt_tokens - 2:
        return f'warm request cached {cached}, expected prompt-2'
    if spec['cache'] == 'session-warm' and not cached > 0:
        return 'session continuation has no cached prefix'
    cycles = row.get('verify_cycles')
    if not isinstance(cycles, int) or cycles <= 0:
        return 'invalid verify-cycle count'
    for key in ('decode_ms_per_token', 'client_e2e_s'):
        value = row[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            return f'invalid {key}'
    if not isinstance(row['async_attempts'], int) or not isinstance(row['async_failures'], int):
        return 'invalid async counters'
    return None


def summarise(metas: dict, raw_dir: Path) -> dict:
    """Compare the two required arms; the A/B/A control is optional evidence."""
    receipts = {}
    for arm in ARMS:
        try:
            receipts[arm] = json.loads((raw_dir / f'{arm}.json').read_text())
        except (OSError, ValueError):
            receipts[arm] = None
    control_meta = metas.get('control') or {}
    control_ran = bool(control_meta)
    raw = {arm: (dict(file=f'{arm}.json', sha256=sha256_file(raw_dir / f'{arm}.json'))
                 if receipts[arm] is not None else None) for arm in ARMS}
    context = dict(schema=SCHEMA, candidate_prefix=str(CANDIDATE), interval=INTERVAL,
                   raw=raw, candidate=None,
                   labels=[dict(label=label, target=target, generation=generation,
                                cache=cache) for label, target, generation, cache in LABELS],
                   runs={arm: metas.get(arm) or {} for arm in ARMS},
                   arms={}, rows=[], checks={}, effects={}, eligible=False, reason=None)
    checks = dict(
        run_succeeded=all(
            bool(metas.get(arm)) and metas[arm].get('status') == 'finished'
            and metas[arm].get('exit_code') == 0 and not metas[arm].get('timed_out')
            for arm in ('off', 'on')) and (not control_ran or (
                control_meta.get('status') == 'finished'
                and control_meta.get('exit_code') == 0
                and not control_meta.get('timed_out'))),
        receipts_present=all(_valid_receipt(receipts[arm]) for arm in ('off', 'on')),
    )
    if checks['receipts_present']:
        off, on = receipts['off'], receipts['on']
        context['candidate'] = dict(off['candidate'])
        control = receipts['control'] if _valid_receipt(receipts['control']) else None
        checks['candidate_identical'] = off['candidate'] == on['candidate']
        checks['identity_identical'] = off['identity'] == on['identity']
        checks['pipeline_off_absent'] = off.get('pipeline') is None and (
            control is None or control.get('pipeline') is None)
        on_pipeline = on.get('pipeline')
        checks['pipeline_on_clean'] = (
            isinstance(on_pipeline, dict) and on_pipeline.get('interval') == INTERVAL
            and isinstance(on_pipeline.get('attempts'), int) and on_pipeline['attempts'] > 0
            and isinstance(on_pipeline.get('failures'), int) and on_pipeline['failures'] == 0
            and isinstance(on_pipeline.get('blocks'), int)
            and on_pipeline['blocks'] >= on_pipeline['attempts']
            and isinstance(on_pipeline.get('threads'), dict)
            and len(on_pipeline['threads']) == 1)
        if control_ran:
            checks['control_receipt_present'] = control is not None
        rows = {arm: {row.get('label'): row for row in receipts[arm].get('requests', [])
                      if isinstance(row, dict)}
                for arm in ('off', 'on', 'control') if receipts[arm] is not None}
        problems = {arm: {} for arm in ('off', 'on', 'control')}
        row_pairs = []
        for label, target, generation, cache in LABELS:
            spec = dict(label=label, target=target, generation=generation, cache=cache)
            for arm in ('off', 'on'):
                problem = _row_problem(rows[arm].get(label), spec)
                if problem:
                    problems[arm][label] = problem
            control_row = None
            if control is not None:
                problem = _row_problem(rows['control'].get(label), spec)
                if problem:
                    problems['control'][label] = problem
                else:
                    control_row = rows['control'][label]
            if not problems['off'].get(label) and not problems['on'].get(label) and (
                    control is None or control_row is not None):
                row_pairs.append((spec, rows['off'][label], rows['on'][label], control_row))
        checks['requests_complete'] = not any(problems.values())
        checks['canonical_identical'] = all(
            off_row['canonical'] == on_row['canonical']
            for _, off_row, on_row, _ in row_pairs)
        checks['cached_identical'] = all(
            off_row['cached_tokens'] == on_row['cached_tokens']
            for _, off_row, on_row, _ in row_pairs)
        checks['prompt_identical'] = all(
            off_row['prompt_tokens'] == on_row['prompt_tokens']
            for _, off_row, on_row, _ in row_pairs)
        checks['cycles_identical'] = all(
            off_row['verify_cycles'] == on_row['verify_cycles']
            for _, off_row, on_row, _ in row_pairs)
        checks['intervention_attempted'] = all(
            on_row['async_attempts'] > 0 and off_row['async_attempts'] == 0
            for _, off_row, on_row, _ in row_pairs)
        checks['intervention_clean'] = all(
            off_row['async_failures'] == 0 and on_row['async_failures'] == 0
            for _, off_row, on_row, _ in row_pairs)
        context['request_problems'] = problems
        for spec, off_row, on_row, control_row in row_pairs:
            label = spec['label']

            def change(before, after):
                if (isinstance(before, (int, float)) and isinstance(after, (int, float))
                        and math.isfinite(before) and math.isfinite(after) and before > 0):
                    return round(100.0 * (after - before) / before, 3)
                return None

            row = dict(
                label=label, cache=spec['cache'], target=spec['target'],
                generation=spec['generation'],
                prompt_tokens=off_row['prompt_tokens'],
                cached_tokens=off_row['cached_tokens'],
                verify_cycles=off_row['verify_cycles'],
                off_decode_ms_per_token=off_row['decode_ms_per_token'],
                on_decode_ms_per_token=on_row['decode_ms_per_token'],
                decode_delta_pct=change(off_row['decode_ms_per_token'],
                                        on_row['decode_ms_per_token']),
                off_client_ttft_s=off_row.get('client_ttft_s'),
                on_client_ttft_s=on_row.get('client_ttft_s'),
                ttft_delta_pct=change(off_row.get('client_ttft_s'),
                                      on_row.get('client_ttft_s')),
                off_client_e2e_s=off_row['client_e2e_s'],
                on_client_e2e_s=on_row['client_e2e_s'],
                e2e_delta_pct=change(off_row['client_e2e_s'], on_row['client_e2e_s']),
                off_client_generation_s=off_row.get('client_generation_s'),
                on_client_generation_s=on_row.get('client_generation_s'),
                generation_delta_pct=change(off_row.get('client_generation_s'),
                                            on_row.get('client_generation_s')),
                prefill_delta_pct=change(off_row.get('prefill_handoff_s'),
                                         on_row.get('prefill_handoff_s')),
                on_async_attempts=on_row['async_attempts'],
                canonical_sha256=off_row.get('canonical_sha256'))
            if control_row is not None:
                row.update(
                    control_decode_ms_per_token=control_row['decode_ms_per_token'],
                    control_client_e2e_s=control_row['client_e2e_s'],
                    decode_drift_pct=change(off_row['decode_ms_per_token'],
                                            control_row['decode_ms_per_token']),
                    e2e_drift_pct=change(off_row['client_e2e_s'],
                                         control_row['client_e2e_s']),
                    decode_delta_vs_control_pct=change(control_row['decode_ms_per_token'],
                                                       on_row['decode_ms_per_token']),
                    e2e_delta_vs_control_pct=change(control_row['client_e2e_s'],
                                                    on_row['client_e2e_s']))
            context['rows'].append(row)
        warm = [row for row in context['rows']
                if row['cache'] != 'cold' and row['generation'] == GENERATION]
        first = [row for row in context['rows'] if row['label'].startswith('cold-')]
        long = [row for row in context['rows'] if row['generation'] == LONG_GENERATION]
        context['effects'] = dict(
            warm_decode_delta_pct_median=_median([row['decode_delta_pct'] for row in warm]),
            warm_e2e_delta_pct_median=_median([row['e2e_delta_pct'] for row in warm]),
            long_decode_delta_pct=_median([row['decode_delta_pct'] for row in long]),
            long_e2e_delta_pct=_median([row['e2e_delta_pct'] for row in long]),
            first_ttft_delta_pct_median=_median([row['ttft_delta_pct'] for row in first]),
            first_prefill_delta_pct_median=_median([row['prefill_delta_pct'] for row in first]),
        )
        if control is not None:
            context['effects'].update(
                warm_decode_drift_pct_median=_median(
                    [row.get('decode_drift_pct') for row in warm]),
                warm_e2e_drift_pct_median=_median(
                    [row.get('e2e_drift_pct') for row in warm]),
                warm_decode_delta_vs_control_pct_median=_median(
                    [row.get('decode_delta_vs_control_pct') for row in warm]),
                warm_e2e_delta_vs_control_pct_median=_median(
                    [row.get('e2e_delta_vs_control_pct') for row in warm]),
            )
    context['checks'] = checks
    context['eligible'] = all(checks.values())
    if not context['eligible']:
        context['reason'] = 'failed: ' + ', '.join(key for key, value in checks.items() if not value)
    return context


def _median(values):
    values = [value for value in values if isinstance(value, (int, float))
              and math.isfinite(value)]
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[middle], 3)
    return round((ordered[middle - 1] + ordered[middle]) / 2.0, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', choices=ARMS, default=None,
                    help='internal: run one arm in this process')
    ap.add_argument('--out', default=None)
    ap.add_argument('--raw-dir', default=None)
    ap.add_argument('--arms', default='off,on',
                    help='arms to run this invocation (off,on,control)')
    ap.add_argument('--summarise-only', action='store_true')
    ap.add_argument('--timeout', type=float, default=3600.0)
    args = ap.parse_args()
    if args.arm:
        if not args.out:
            ap.error('--arm needs --out')
        return run_arm(args.arm, Path(args.out))
    if args.summarise_only:
        if not args.raw_dir:
            ap.error('--summarise-only needs --raw-dir')
        raw_dir = Path(args.raw_dir).resolve()
        metas = load_meta(raw_dir)
    else:
        raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else (
            RUNS_ROOT / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
        if not PYTHON.exists():
            raise SystemExit(f'trial interpreter not found: {PYTHON}')
        requested = [arm.strip() for arm in args.arms.split(',') if arm.strip()]
        unknown = [arm for arm in requested if arm not in ARMS]
        if unknown:
            ap.error(f'unknown arms: {unknown}')
        metas = load_meta(raw_dir)
        for arm in requested:
            metas[arm] = pending_meta(arm, raw_dir)
            write_meta(raw_dir, metas)
            metas[arm] = measure_arm(arm, raw_dir, args.timeout)
            write_meta(raw_dir, metas)
    context = summarise(metas, raw_dir)
    print(json.dumps(context, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(context, indent=2) + '\n')
        print('wrote', args.out, file=sys.stderr, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
