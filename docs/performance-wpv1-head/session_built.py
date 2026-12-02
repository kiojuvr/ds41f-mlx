#!/usr/bin/env python3
"""WP-V1 live two-turn session — admitted head vs the built candidate head.

Runs the production application (`create_app`, `mtp-serving-v1`, E11
`DecodePipeline(8)` exactly as `ds41f_mlx.serve` installs it) and a stateful
two-turn session at 8K. Each arm is a fresh process; the only difference is the
BF16 vocabulary head:

  control    the admitted payload's `project_logits` (loaded from --built-head,
             never modified, injected into language/dspark before load)
  candidate  the built wheel's installed `project_logits` (untouched)

The summary compares the two turns' canonical token sequences, response content
hashes, prompt/cached accounting, verify cycle counts and the turn-2 published
283-slot checkpoint.

  python3 session_built.py --both --out artifacts/wpv1-head/session
  python3 session_built.py --arm control|candidate --built-head PATH --out FILE
  python3 session_built.py --summarise control.json candidate.json --out FILE
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
TURN2 = 'Continue the implementation with the next function.'
CORPUS_DIR = Path(os.environ.get('VERIFY_AUDIT_CORPUS_DIR',
                                 '/tmp/omlx-client/omlx/admin/bench_corpora'))
DEFAULT_HEAD = ('/Volumes/SDXC-512/ds41f-1017/lib/python3.13/site-packages/'
                'omlx/patches/deepseek_v41/head.py')


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_head_module(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('wpv1_session_head', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slot_hashes(cp):
    """Bit-preserving per-slot hash with layer/slot/ring position."""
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
        out.append(dict(kind='ring', ring=ri, shape=list(a.shape),
                        dtype=str(a.dtype), sha256=digest.hexdigest()))
    return out


def load_corpus():
    for candidate in sorted(CORPUS_DIR.glob('*code*')) + sorted(CORPUS_DIR.glob('*')):
        if candidate.is_file():
            return candidate.read_text(errors='replace')
    raise SystemExit(f'no corpus under {CORPUS_DIR}')


def run_arm(arm, out, built_head):
    import mlx.core as mx
    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect
    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)
    from ds41f_mlx.serve import DECODE_PIPELINE_INTERVAL
    from ds41f_mlx.serving.decode_pipeline import DecodePipeline
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer

    pipeline = DecodePipeline(DECODE_PIPELINE_INTERVAL)
    backend = ProductionMTPBackend(runtime_config=cfg, decode_pipeline=pipeline)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)

    from omlx.patches.deepseek_v41 import head as head_module
    if arm == 'control':
        control = load_head_module(built_head)
        from omlx.patches.deepseek_v41 import dspark as dspark_module
        from omlx.patches.deepseek_v41 import language as language_module
        language_module.project_logits = control.project_logits
        dspark_module.project_logits = control.project_logits
        head = dict(role='control', path=str(built_head), sha256=sha256_file(built_head))
    else:
        head = dict(role='candidate', path=str(Path(head_module.__file__)),
                    sha256=sha256_file(head_module.__file__))

    receipt = dict(schema='ds41f.wpv1.session.arm.v1', arm=arm,
                   identity=identity['identity_sha256'], head=head,
                   target_tokens=8192, generation=64, turns=[])
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        os.replace(tmp, out)

    prompt = load_corpus()[:30000]
    t0 = time.perf_counter()
    backend.load()
    mx.synchronize()
    receipt['model_load_s'] = round(time.perf_counter() - t0, 3)
    health = client.get('/health').json()
    receipt['decode_pipeline'] = health.get('decode_pipeline')
    created = client.post('/v1/sessions', json={'id': f'wpv1-{arm}'})
    if created.status_code != 200:
        raise SystemExit(f'session create: {created.status_code} {created.text[:400]}')
    session_id = created.json().get('id') or f'wpv1-{arm}'
    messages = [dict(role='user', content=prompt)]
    for turn in (1, 2):
        body = dict(model='deepseek-v4.1-flash', messages=messages, stream=True,
                    max_tokens=64, temperature=0, reasoning_effort='none')
        headers = {'X-DS41F-Expected-Request-Count': str(turn - 1),
                   'X-DS41F-Application-Request-ID': str(uuid.uuid4())}
        started = time.perf_counter()
        response = client.post(f'/v1/sessions/{session_id}/chat/completions',
                               json=body, headers=headers)
        wall = time.perf_counter() - started
        if response.status_code != 200:
            receipt['turns'].append(dict(turn=turn, status=response.status_code,
                                         error=response.text[:600]))
            save()
            raise SystemExit(f'turn {turn}: {response.status_code} {response.text[:400]}')
        trace = dict(backend.serving_traces[-1])
        parts = []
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
                parts.append(delta['content'])
        content = ''.join(parts)
        canonical = list(trace.get('canonical_generated') or ())
        receipt['turns'].append(dict(
            turn=turn, status=200, wall_s=round(wall, 3), generated=trace.get('generated'),
            prompt_tokens=trace.get('prompt_tokens'), cached_tokens=trace.get('cached_tokens'),
            canonical_generated=canonical,
            canonical_sha=hashlib.sha256(str(canonical).encode()).hexdigest(),
            content_sha=hashlib.sha256(content.encode()).hexdigest(),
            verify_chains=(trace.get('mtp_stats') or {}).get('cycles'),
            decode_ms_per_token=round(1000.0 * trace['decode_s'] / trace['generated'], 3)
            if trace.get('generated') else None))
        save()
        messages = messages + [dict(role='assistant', content=content),
                               dict(role='user', content=TURN2)]
    scheduler = getattr(backend, 'scheduler', None)
    authority = getattr(scheduler, 'checkpoints', None) if scheduler is not None else None
    payloads = getattr(authority, '_payloads', {}) if authority is not None else {}
    if payloads:
        key = max(payloads, key=lambda k: len(payloads[k].tokens))
        cp = payloads[key]
        receipt['slots'] = dict(request='turn-2', tokens=len(cp.tokens),
                                target_layers=len(cp.target),
                                slots_per_layer=len(cp.target[0].cache) if cp.target else 0,
                                rings=len(cp.rings), slots=slot_hashes(cp))
    else:
        receipt['slots'] = None
    save()
    print(json.dumps({k: receipt[k] for k in ('arm', 'head', 'model_load_s')}), flush=True)
    return 0


def signature(slots):
    if not slots:
        return None
    return [(s.get('kind'), s.get('layer'), s.get('slot'), s.get('ring'), s.get('none'),
             s.get('shape'), s.get('dtype'), s.get('sha256')) for s in slots]


def summarise(paths, out):
    receipts = [json.loads(Path(p).read_text()) for p in paths]
    by_arm = {r['arm']: r for r in receipts}
    if set(by_arm) != {'control', 'candidate'}:
        raise SystemExit(f'expected control and candidate receipts, got {sorted(by_arm)}')
    control, candidate = by_arm['control'], by_arm['candidate']
    turns = []
    for a, b in zip(control['turns'], candidate['turns']):
        turns.append(dict(
            turn=a['turn'],
            status_equal=a['status'] == b['status'] == 200,
            canonical_identical=a['canonical_generated'] == b['canonical_generated'],
            canonical_sha_equal=a['canonical_sha'] == b['canonical_sha'],
            content_sha_equal=a['content_sha'] == b['content_sha'],
            prompt_tokens_equal=a['prompt_tokens'] == b['prompt_tokens'],
            cached_tokens_equal=a['cached_tokens'] == b['cached_tokens'],
            generated_equal=a['generated'] == b['generated'],
            cycles_equal=a['verify_chains'] == b['verify_chains'],
            control_ms_per_token=a['decode_ms_per_token'],
            candidate_ms_per_token=b['decode_ms_per_token']))
    control_slots = signature(control.get('slots', {}).get('slots') if control.get('slots') else None)
    candidate_slots = signature(candidate.get('slots', {}).get('slots') if candidate.get('slots') else None)
    result = dict(
        schema='ds41f.wpv1.session.v1',
        identity=control['identity'],
        identity_matches=control['identity'] == candidate['identity'],
        control_head=control['head'], candidate_head=candidate['head'],
        decode_pipeline_control=control.get('decode_pipeline'),
        decode_pipeline_candidate=candidate.get('decode_pipeline'),
        turns=turns,
        slots=dict(
            control_count=len(control_slots or []),
            candidate_count=len(candidate_slots or []),
            identical=control_slots is not None and control_slots == candidate_slots),
        ok=bool(control['identity'] == candidate['identity']
                and all(t['status_equal'] and t['canonical_identical']
                        and t['content_sha_equal'] and t['prompt_tokens_equal']
                        and t['cached_tokens_equal'] and t['generated_equal']
                        and t['cycles_equal'] for t in turns)
                and control_slots is not None and control_slots == candidate_slots))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(ok=result['ok'],
                          turns=[{k: t[k] for k in ('turn', 'canonical_identical',
                                                    'content_sha_equal', 'cached_tokens_equal',
                                                    'cycles_equal')} for t in turns],
                          slots=result['slots']), indent=1))
    return 0 if result['ok'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--built-head', default=DEFAULT_HEAD)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--arm', choices=['control', 'candidate'])
    parser.add_argument('--both', action='store_true')
    parser.add_argument('--summarise', nargs=2, metavar=('CONTROL', 'CANDIDATE'))
    args = parser.parse_args()
    if args.summarise:
        if args.out is None:
            parser.error('--summarise requires --out')
        return summarise(args.summarise, args.out)
    if args.both:
        if args.out is None:
            parser.error('--both requires --out')
        raw_dir = args.out.parent / (args.out.stem + '-raw')
        for arm in ('control', 'candidate'):
            receipt = raw_dir / f'{arm}.json'
            subprocess.run([sys.executable, '-I', str(Path(__file__).resolve()),
                            '--arm', arm, '--built-head', args.built_head,
                            '--out', str(receipt)], check=True)
        return summarise([raw_dir / 'control.json', raw_dir / 'candidate.json'], args.out)
    if args.arm is None or args.out is None:
        parser.error('--arm and --out are required (or use --both / --summarise)')
    return run_arm(args.arm, args.out, args.built_head)


if __name__ == '__main__':
    raise SystemExit(main())
