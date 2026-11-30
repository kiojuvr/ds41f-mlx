"""WP-7 step 0: does context-copy ever propose on repeat-heavy turns?

Runs three representative prompts through the ordinary production path and reads
the context-copy counters from mtp_stats. No code change, no cache games: each
prompt is a fresh cold request and the model decodes greedily.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

CASES = [
    dict(label='verbatim-repeat',
         system='You repeat code exactly. Output only the code, no prose.',
         user=('Repeat the following function character for character, then stop.\n\n'
               '```python\n{FUNC}\n```')),
    dict(label='rename-edit',
         system='You are a careful refactoring engine. Output the complete file, no prose.',
         user=('Here is a module. Return the complete module with every occurrence of the '
               'identifier `beta` renamed to `gamma`, and nothing else changed.\n\n'
               '```python\n{MODULE}\n```')),
    dict(label='new-code',
         system='You write new code concisely.',
         user='Write a Python function that returns the nth Fibonacci number, iterative, with a docstring.'),
]
FUNC = '''def beta(rows, limit):
    total = 0
    for row in rows:
        if row.weight > limit:
            total += row.weight * 2
        else:
            total += row.weight
    return total'''
MODULE = '''class Parser:
    def __init__(self, beta, limit):
        self.beta = beta
        self.limit = limit
    def parse(self, beta_rows):
        out = []
        for beta_row in beta_rows:
            if beta_row.weight > self.limit:
                out.append(self.beta + beta_row.weight)
        return out


def build(beta_source, limit):
    parser = Parser(beta_source, limit)
    return parser.parse(beta_source.rows)'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--max-tokens', type=int, default=192)
    args = ap.parse_args()

    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)
    receipt = dict(schema='ds41f.wp7.copy.v1', identity=identity['identity_sha256'],
                   max_tokens=args.max_tokens, rows=[])
    out = Path(args.output)

    def save():
        out.write_text(json.dumps(receipt, indent=2) + '\n')

    for case in CASES:
        user = (case['user'].replace('{FUNC}', FUNC).replace('{MODULE}', MODULE))
        body = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=args.max_tokens,
                    temperature=0, reasoning_effort='none',
                    messages=[dict(role='system', content=case['system']),
                              dict(role='user', content=user)])
        t0 = time.perf_counter()
        response = client.post('/v1/chat/completions', json=body)
        wall = time.perf_counter() - t0
        if response.status_code != 200:
            receipt['rows'].append(dict(label=case['label'], status=response.status_code,
                                        error=response.text[:400]))
            save()
            continue
        trace = dict(backend.serving_traces[-1])
        stats = trace['mtp_stats']
        generated = len(trace.get('canonical_generated') or ())
        decode_s = float(trace.get('decode_s') or 0.0)
        receipt['rows'].append(dict(
            label=case['label'], status=200, wall_s=round(wall, 3),
            prompt_tokens=len(trace.get('prompt_token_ids') or ()),
            generated=generated, decode_s=round(decode_s, 4),
            tokens_per_s=round(generated / decode_s, 2) if decode_s else None,
            copy_proposed=stats.get('copy_proposed'), copy_verified=stats.get('copy_verified'),
            copy_accepted=stats.get('copy_accepted'),
            native_proposed=stats.get('native_proposed'),
            native_accepted=stats.get('native_accepted'),
            cycles=stats.get('cycles'), accepts=stats.get('accepts'),
            canonical=list(trace.get('canonical_generated') or ())[:32]))
        save()
        print(json.dumps(receipt['rows'][-1])[:500], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
