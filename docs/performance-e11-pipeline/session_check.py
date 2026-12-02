"""E11 live-session check — a two-turn stateful session, off vs on.

The acceptance matrix covers single requests at 64 tokens; this runs the stateful
session API: create a session, turn 1 (user prompt), turn 2 (same session, with
the assistant's turn-1 content and a follow-up), both at 64 greedy tokens.  Each
arm runs in its own process (the E11 intervention is `async_eval` every 8 layers
for the whole session), and the two runs are compared on:

  - the canonical token sequence of turn 1 and turn 2,
  - the turn-2 published checkpoint's slot hashes (via the slot_check schema).

  python3 session_check.py            # run both arms for the 8K prompt, ~6 min
  python3 session_check.py --summarise-only --raw-dir ... --out sessions.json
"""
import argparse
import datetime
import importlib.util
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location(
    'run_g3', HERE.parent / 'performance-wp2-depth-cap' / 'g3' / 'run_g3.py')
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)
_spec = importlib.util.spec_from_file_location('slot_check', HERE / 'slot_check.py')
slot_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(slot_check)

RUNS_ROOT = REPO / 'artifacts' / 'wp-e11-session'
TARGET = 8192
GENERATION = 64
INTERVAL = 8
SCHEMA = 'ds41f.e11.session.v1'
ARM_SCHEMA = 'ds41f.e11.session.arm.v1'
RUN_SCHEMA = 'ds41f.e11.session.run.v1'
TURN2 = 'Continue the implementation with the next function.'
CORPUS_DIR = Path('/tmp/omlx-client/omlx/admin/bench_corpora')


def run_arm(arm: str, out: Path, timeout_s: float) -> int:
    """The in-process half: run two session turns and write the arm receipt."""
    import mlx.core as mx
    from fastapi.testclient import TestClient
    # The executable-identity check must run before anything imports the
    # serving modules (which import transformers through the payload finder and
    # expose PosixPath search roots the check does not accept).
    from ds41f_mlx.mtp_identity import config, inspect
    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)

    corpus = ''
    for candidate in sorted(CORPUS_DIR.rglob('*code*')) + sorted(CORPUS_DIR.rglob('*')):
        if candidate.is_file() and candidate.suffix in ('.md', '.py', '.txt'):
            corpus = candidate.read_text(errors='replace')
            break
    if not corpus:
        raise SystemExit('no corpus found')
    prompt = corpus[:30000]

    receipt = dict(schema=ARM_SCHEMA, arm=arm, identity=identity['identity_sha256'],
                   target_tokens=TARGET, generation=GENERATION, turns=[])

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        os.replace(tmp, out)

    scope = None
    stats = None
    if arm == 'on':
        from unittest.mock import patch
        from omlx.patches.deepseek_v41 import language as lang
        original_block_call = lang.Block.__call__
        stats = {'attempts': 0, 'failures': 0, 'first_error': None}
        layers = {'seen': 0, 'total': 0}

        def async_block(self, *a, **kw):
            out_value = original_block_call(self, *a, **kw)
            layers['seen'] += 1
            layers['total'] += 1
            if layers['seen'] % INTERVAL == 0:
                try:
                    mx.async_eval(out_value)
                    stats['attempts'] += 1
                except Exception as exc:
                    stats['failures'] += 1
                    if stats['first_error'] is None:
                        stats['first_error'] = f'{type(exc).__name__}: {exc}'
            return out_value

        scope = patch.object(lang.Block, '__call__', async_block)
        scope.start()
        receipt['intervention'] = dict(site='Block.__call__ after each layer',
                                       interval=INTERVAL)
    try:
        created = client.post('/v1/sessions', json={'id': f'e11-session-{arm}'})
        if created.status_code != 200:
            raise SystemExit(f'session create: {created.status_code} {created.text[:400]}')
        session_id = created.json().get('id') or f'e11-session-{arm}'
        messages = [dict(role='user', content=prompt)]
        for turn in (1, 2):
            body = dict(model='deepseek-v4.1-flash', messages=messages, stream=True,
                        max_tokens=GENERATION, temperature=0, reasoning_effort='none')
            headers = {'X-DS41F-Expected-Request-Count': str(turn - 1),
                       'X-DS41F-Application-Request-ID': str(uuid.uuid4())}
            t0 = time.perf_counter()
            response = client.post(f'/v1/sessions/{session_id}/chat/completions',
                                   json=body, headers=headers)
            wall = time.perf_counter() - t0
            if response.status_code != 200:
                receipt['turns'].append(dict(turn=turn, status=response.status_code,
                                             error=response.text[:600], wall_s=round(wall, 3)))
                save()
                raise SystemExit(f'turn {turn}: {response.status_code} {response.text[:400]}')
            trace = dict(backend.serving_traces[-1])
            content_parts = []
            for line in response.text.splitlines():
                if not line.startswith('data: '):
                    continue
                data = line[6:].strip()
                if data == '[DONE]':
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                choice = (event.get('choices') or [{}])[0]
                delta = choice.get('delta') or {}
                if isinstance(delta.get('content'), str):
                    content_parts.append(delta['content'])
                if isinstance((choice.get('message') or {}).get('content'), str):
                    content_parts.append(choice['message']['content'])
            content = ''.join(content_parts)
            receipt['turns'].append(dict(
                turn=turn, status=200, wall_s=round(wall, 3),
                canonical_generated=list(trace.get('canonical_generated') or ()),
                generated=trace.get('generated'),
                cached_tokens=trace.get('cached_tokens'),
                prompt_tokens=trace.get('prompt_tokens'),
                verify_chains=trace.get('mtp_stats', {}).get('cycles'),
                decode_ms_per_token=round(
                    1000.0 * trace['decode_s'] / trace['generated'], 3)
                if trace.get('generated') else None,
                content_sha=__import__('hashlib').sha256(content.encode()).hexdigest(),
                canonical_sha=__import__('hashlib').sha256(
                    str(list(trace.get('canonical_generated') or ())).encode()).hexdigest()))
            save()
            messages = messages + [
                dict(role='assistant', content=content),
                dict(role='user', content=TURN2),
            ]
    finally:
        if scope is not None:
            scope.stop()
    if stats is not None:
        receipt['intervention'].update(attempts=stats['attempts'],
                                       failures=stats['failures'],
                                       first_error=stats['first_error'])
    # The session's turn-2 checkpoint: the newest payload has the most tokens.
    scheduler = getattr(backend, 'scheduler', None)
    authority = getattr(scheduler, 'checkpoints', None) if scheduler is not None else None
    payloads = getattr(authority, '_payloads', {}) if authority is not None else {}
    if not payloads:
        receipt['slots'] = None
        save()
        raise SystemExit('session produced no published checkpoint')
    key = max(payloads, key=lambda k: len(payloads[k].tokens))
    cp = payloads[key]
    receipt['slots'] = dict(request='turn-2', tokens=len(cp.tokens),
                            prompt_tokens=receipt['turns'][-1].get('prompt_tokens') or 0,
                            target_layers=len(cp.target),
                            slots_per_layer=len(cp.target[0].cache) if cp.target else 0,
                            rings=len(cp.rings), slots=slot_hashes(cp))
    save()
    return 0


def slot_hashes(cp) -> list:
    import hashlib
    import numpy as np
    import mlx.core as mx
    out = []
    for li, layer in enumerate(cp.target):
        for si, arr in enumerate(layer.cache):
            if arr is None:
                out.append(dict(kind='target', layer=li, slot=si, none=True))
                continue
            a = mx.array(arr)
            raw = a.view(mx.uint8)
            mx.eval(raw)
            digest = hashlib.sha256()
            digest.update(str(list(a.shape)).encode())
            digest.update(str(a.dtype).encode())
            digest.update(np.asarray(raw, dtype=np.uint8).tobytes())
            out.append(dict(kind='target', layer=li, slot=si, shape=list(a.shape),
                            dtype=str(a.dtype), sha256=digest.hexdigest()))
    for ri, ring in enumerate(cp.rings):
        keys = ring.keys
        if keys is None:
            out.append(dict(kind='ring', ring=ri, none=True))
            continue
        a = mx.array(keys)
        raw = a.view(mx.uint8)
        mx.eval(raw)
        digest = hashlib.sha256()
        digest.update(str(list(a.shape)).encode())
        digest.update(str(a.dtype).encode())
        digest.update(np.asarray(raw, dtype=np.uint8).tobytes())
        out.append(dict(kind='ring', ring=ri, shape=list(a.shape), dtype=str(a.dtype),
                        sha256=digest.hexdigest()))
    return out


def measure_arm(label: str, raw_dir: Path, timeout_s: float) -> dict:
    out = raw_dir / f'{label}.json'
    log = raw_dir / f'{label}.log'
    cmd = [g3.PYTHON, '-I', str(Path(__file__).resolve()), '--arm', label,
           '--out', str(out)]
    env = dict(os.environ)
    env.setdefault('DS41F_CHECKPOINT', g3.DEFAULT_CHECKPOINT)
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
    meta = dict(label=label, output=g3.display_path(out), log=g3.display_path(log),
                status='finished', exit_code=proc.returncode, timed_out=timed_out,
                timeout_s=timeout_s, wall_s=wall,
                peak_rss_mb=round(peak, 1) if peak else None, python=g3.PYTHON,
                command=[c.replace(str(REPO), '.') for c in cmd])
    print(f'{label}: exit={proc.returncode} timed_out={timed_out} wall={wall}s',
          file=sys.stderr, flush=True)
    return meta


def write_meta(raw_dir: Path, metas: dict) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = raw_dir / 'run-meta.json.tmp'
    tmp.write_text(json.dumps(dict(schema=RUN_SCHEMA,
                                   contexts=[metas[k] for k in sorted(metas)]), indent=2) + '\n')
    os.replace(tmp, raw_dir / 'run-meta.json')


def load_meta(raw_dir: Path) -> dict:
    path = raw_dir / 'run-meta.json'
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {m['label']: m for m in payload.get('contexts', [])
            if isinstance(m, dict) and isinstance(m.get('label'), str)}


def summarise(metas: dict, raw_dir: Path) -> dict:
    off_meta = metas.get('off') or {}
    on_meta = metas.get('on') or {}
    receipt_paths = {'off': raw_dir / 'off.json', 'on': raw_dir / 'on.json'}
    receipts = {}
    for arm, path in receipt_paths.items():
        try:
            receipts[arm] = json.loads(path.read_text())
        except (OSError, ValueError):
            receipts[arm] = None
    context = dict(schema=SCHEMA, target_tokens=TARGET, generation=GENERATION,
                   runs={'off': off_meta, 'on': on_meta},
                   arms={}, checks={}, eligible=False, reason=None)
    checks = dict(
        run_succeeded=all(
            bool(m) and m.get('status') == 'finished' and m.get('exit_code') == 0
            and not m.get('timed_out') for m in (off_meta, on_meta)),
        two_turns_each=all(
            receipts[arm] is not None and len(receipts[arm].get('turns', [])) == 2
            and all(t.get('status') == 200 for t in receipts[arm].get('turns', []))
            for arm in ('off', 'on')),
    )
    if checks['two_turns_each']:
        for arm in ('off', 'on'):
            turns = receipts[arm]['turns']
            context['arms'][arm] = dict(
                turns=[dict(turn=t['turn'], generated=t.get('generated'),
                            cached=t.get('cached_tokens'),
                            canonical=t.get('canonical_sha'),
                            decode_ms_per_token=t.get('decode_ms_per_token')) for t in turns],
                canonical_sha=[t.get('canonical_sha') for t in turns])
        checks['canonical_identical'] = all(
            receipts['off']['turns'][i].get('canonical_sha')
            == receipts['on']['turns'][i].get('canonical_sha') for i in range(2))
        slots = {arm: receipts[arm].get('slots') for arm in ('off', 'on')}
        intervention = (receipts['on'].get('intervention') or {})
        checks['intervention_clean'] = (
            isinstance(intervention.get('attempts'), int) and intervention['attempts'] > 0
            and isinstance(intervention.get('failures'), int)
            and intervention['failures'] == 0)
        if slots['off'] and slots['on']:
            comparison = slot_check.compare_dumps(slots['off'], slots['on'])
            context['slot_comparison'] = comparison
            checks['slots_identical'] = comparison['identical']
        else:
            context['slot_comparison'] = None
            checks['slots_identical'] = False
    context['checks'] = checks
    context['eligible'] = all(checks.values())
    if not context['eligible']:
        context['reason'] = 'failed: ' + ', '.join(k for k, v in checks.items() if not v)
    return context


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', choices=('off', 'on'), default=None,
                    help='internal: run one arm and write its receipt')
    ap.add_argument('--out', default=None)
    ap.add_argument('--raw-dir', default=None)
    ap.add_argument('--summarise-only', action='store_true')
    ap.add_argument('--timeout', type=float, default=1800.0)
    args = ap.parse_args()
    if args.arm:
        if not args.out:
            ap.error('--arm needs --out')
        return run_arm(args.arm, Path(args.out), args.timeout)
    if args.summarise_only:
        if not args.raw_dir:
            ap.error('--summarise-only needs --raw-dir')
        raw_dir = Path(args.raw_dir).resolve()
        metas = load_meta(raw_dir)
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else RUNS_ROOT / stamp
        metas = {}
        for arm in ('off', 'on'):
            metas[arm] = g3.pending_meta(arm, TARGET, raw_dir)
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
