"""WP-7 step 1a: same verbatim request with context-copy on and off.

Design corrections after review: an unrelated warm-up request runs first, every
arm records whether the paired checkpoint was restored, cycles are counted from
the verify chain (so verify width per cycle can be checked), and the settling
metric is named for what it counts (accepted drafts).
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
WARM = 'Reply with the single word: ready.'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--max-tokens', type=int, default=192)
    ap.add_argument('--pairs', type=int, default=3)
    args = ap.parse_args()

    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app
    from omlx.patches.mlx_lm_mtp import context_copy
    import omlx.patches.mlx_lm_mtp.batch_generator as bg
    from unittest.mock import patch

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)
    receipt = dict(schema='ds41f.wp7.copy-ab.v2', identity=identity['identity_sha256'],
                   max_tokens=args.max_tokens, context_copy_default=bool(context_copy.ENABLED),
                   rows=[])
    widths = {'rows': []}

    original_chain = bg._run_verify_cycle_chain

    def chain(gen_batch, state, **kw):
        drafts = getattr(state, 'drafts', None)
        widths['rows'].append(int(drafts.shape[0]) + 1 if drafts is not None else 1)
        return original_chain(gen_batch, state, **kw)

    def post(body):
        t0 = time.perf_counter()
        response = client.post('/v1/chat/completions', json=body)
        return time.perf_counter() - t0, response

    # Unrelated warm-up: the first request in a process pays compilation, and a
    # review caught that the first off arm carried it.
    warm = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=8, temperature=0,
                reasoning_effort='none', messages=[dict(role='user', content=WARM)])
    warm_wall, warm_response = post(warm)
    receipt['warmup'] = dict(status=warm_response.status_code, wall_s=round(warm_wall, 3))

    def run(label: str, enabled: bool) -> dict:
        context_copy.ENABLED = enabled
        widths['rows'].clear()
        body = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=args.max_tokens,
                    temperature=0, reasoning_effort='none',
                    messages=[dict(role='system', content=SYSTEM),
                              dict(role='user', content=PROMPT)])
        wall, response = post(body)
        if response.status_code != 200:
            # Never read the previous request's trace through a failure.
            return dict(label=label, copy_enabled=enabled, status=response.status_code,
                        error=response.text[:300], request_wall_s=round(wall, 3))
        trace = dict(backend.serving_traces[-1])
        stats = trace['mtp_stats']
        generated = len(trace.get('canonical_generated') or ())
        decode_s = float(trace.get('decode_s') or 0.0)
        rows = list(widths['rows'])
        cycles = len(rows)
        return dict(label=label, copy_enabled=enabled, status=response.status_code,
                    request_wall_s=round(wall, 3), cached_tokens=trace.get('cached_tokens'),
                    generated=generated, decode_s=round(decode_s, 4),
                    ms_per_token=round(1000.0 * decode_s / max(1, generated), 3),
                    verify_cycles=cycles, verify_rows=rows,
                    verify_rows_total=sum(rows),
                    mean_verify_rows=round(statistics.fmean(rows), 3) if rows else None,
                    accepted_drafts=stats.get('accepts'),
                    accepted_drafts_per_cycle=round((stats.get('accepts') or 0) / max(1, cycles), 3),
                    canonical_tokens_per_cycle=round(generated / max(1, cycles), 3),
                    copy_proposed=stats.get('copy_proposed'),
                    copy_accepted=stats.get('copy_accepted'),
                    canonical=list(trace.get('canonical_generated') or ()))

    with patch.object(bg, '_run_verify_cycle_chain', chain):
        for pair in range(args.pairs):
            receipt['rows'].append(run(f'p{pair}-off', False))
            receipt['rows'].append(run(f'p{pair}-on', True))
            Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')

    off = [r for r in receipt['rows'] if not r['copy_enabled']]
    on = [r for r in receipt['rows'] if r['copy_enabled']]
    paired = [dict(pair=i, delta_pct=round(100.0 * (on[i]['ms_per_token'] - off[i]['ms_per_token'])
                                           / off[i]['ms_per_token'], 3),
                   off_cached=off[i]['cached_tokens'], on_cached=on[i]['cached_tokens'],
                   off_rows=off[i]['mean_verify_rows'], on_rows=on[i]['mean_verify_rows'],
                   same_cache_condition=(off[i]['cached_tokens'] == on[i]['cached_tokens']))
              for i in range(min(len(off), len(on)))]
    eligible = [p for p in paired if p['same_cache_condition']]
    receipt['summary'] = dict(
        off_ms_per_token=round(statistics.median(r['ms_per_token'] for r in off), 3),
        on_ms_per_token=round(statistics.median(r['ms_per_token'] for r in on), 3),
        median_paired_delta_pct=round(statistics.median(p['delta_pct'] for p in paired), 3),
        pairs_total=len(paired), pairs_eligible=len(eligible),
        median_delta_eligible_pct=(round(statistics.median(p['delta_pct'] for p in eligible), 3)
                                   if eligible else None),
        paired=paired,
        off_canonical_stable=len({tuple(r['canonical']) for r in off}) == 1,
        on_canonical_stable=len({tuple(r['canonical']) for r in on}) == 1,
        off_on_identical=len({tuple(r['canonical']) for r in receipt['rows']}) == 1,
        cached_tokens_by_arm={r['label']: r['cached_tokens'] for r in receipt['rows']})
    Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['summary'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
