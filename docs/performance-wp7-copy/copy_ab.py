"""WP-7 step 1a: same verbatim request with context-copy on and off.

The earlier report compared different requests (a 53-token verbatim turn against
a 184-token new-code turn), so the speed difference was not attributable to
copying. This driver alternates the two modes on the SAME prompt in one process
and records the settling counters.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

FUNC = '''def beta(rows, limit):
    total = 0
    for row in rows:
        if row.weight > limit:
            total += row.weight * 2
        else:
            total += row.weight
    return total'''
PROMPT = ('Repeat the following function character for character, then stop.\n\n'
          '```python\n' + FUNC + '\n```')
SYSTEM = 'You repeat code exactly. Output only the code, no prose.'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--max-tokens', type=int, default=192)
    ap.add_argument('--pairs', type=int, default=2)
    args = ap.parse_args()

    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app
    from omlx.patches.mlx_lm_mtp import context_copy

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)
    receipt = dict(schema='ds41f.wp7.copy-ab.v1', identity=identity['identity_sha256'],
                   max_tokens=args.max_tokens, context_copy_default=bool(context_copy.ENABLED),
                   rows=[])

    def run(label: str, enabled: bool) -> dict:
        context_copy.ENABLED = enabled
        body = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=args.max_tokens,
                    temperature=0, reasoning_effort='none',
                    messages=[dict(role='system', content=SYSTEM),
                              dict(role='user', content=PROMPT)])
        t0 = time.perf_counter()
        response = client.post('/v1/chat/completions', json=body)
        wall = time.perf_counter() - t0
        trace = dict(backend.serving_traces[-1])
        stats = trace['mtp_stats']
        generated = len(trace.get('canonical_generated') or ())
        decode_s = float(trace.get('decode_s') or 0.0)
        return dict(label=label, copy_enabled=enabled, status=response.status_code,
                    wall_s=round(wall, 3), generated=generated, decode_s=round(decode_s, 4),
                    ms_per_token=round(1000.0 * decode_s / max(1, generated), 3),
                    cycles=stats.get('cycles'), accepts=stats.get('accepts'),
                    settled_per_cycle=round((stats.get('accepts') or 0) / max(1, stats.get('cycles') or 1), 3),
                    copy_proposed=stats.get('copy_proposed'),
                    copy_accepted=stats.get('copy_accepted'),
                    canonical=list(trace.get('canonical_generated') or ()))

    for pair in range(args.pairs):
        receipt['rows'].append(run(f'p{pair}-off', False))
        receipt['rows'].append(run(f'p{pair}-on', True))
        Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')

    off = [r for r in receipt['rows'] if not r['copy_enabled']]
    on = [r for r in receipt['rows'] if r['copy_enabled']]
    receipt['summary'] = dict(
        off_ms_per_token=round(statistics.median(r['ms_per_token'] for r in off), 3),
        on_ms_per_token=round(statistics.median(r['ms_per_token'] for r in on), 3),
        delta_pct=round(100.0 * (statistics.median(r['ms_per_token'] for r in on)
                                 - statistics.median(r['ms_per_token'] for r in off))
                        / statistics.median(r['ms_per_token'] for r in off), 2),
        off_settled_per_cycle=round(statistics.median(r['settled_per_cycle'] for r in off), 3),
        on_settled_per_cycle=round(statistics.median(r['settled_per_cycle'] for r in on), 3),
        off_canonical_stable=len({tuple(r['canonical']) for r in off}) == 1,
        on_canonical_stable=len({tuple(r['canonical']) for r in on}) == 1,
        off_on_identical=len({tuple(r['canonical']) for r in receipt['rows']}) == 1)
    Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['summary'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
