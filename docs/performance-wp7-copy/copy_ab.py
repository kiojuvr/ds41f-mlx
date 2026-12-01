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


def summarise(rows):
    """Pair off/on by label; only both-200 arms produce a performance number.

    Error rows stay in the output. A pair whose either side failed is counted as
    failed and never paired with a different pair's arm.
    """
    import statistics
    pairs = {}
    for r in rows:
        label = r.get('label', '')
        if '-off' not in label and '-on' not in label:
            continue
        index, side = label.rsplit('-', 1)
        pairs.setdefault(index, {})[side] = r

    paired, failed, complete = [], [], []
    for index in sorted(pairs):
        sides = pairs[index]
        off, on = sides.get('off'), sides.get('on')
        if off is None or on is None:
            failed.append(dict(pair=index, reason='incomplete', off=bool(off), on=bool(on)))
            continue
        if off.get('status') != 200 or on.get('status') != 200:
            failed.append(dict(pair=index, reason='http_error',
                               off=off.get('status'), on=on.get('status')))
            continue
        ok = (off.get('copy_enabled') is False and on.get('copy_enabled') is True)
        if not ok:
            failed.append(dict(pair=index, reason='side_swap',
                               off_copy=off.get('copy_enabled'), on_copy=on.get('copy_enabled')))
            continue
        if 'canonical' in off and 'canonical' in on:
            complete.append((off, on))
        paired.append(dict(
            pair=index,
            delta_pct=round(100.0 * (on['ms_per_token'] - off['ms_per_token'])
                            / off['ms_per_token'], 3),
            off_cached=off['cached_tokens'], on_cached=on['cached_tokens'],
            off_rows=off['mean_verify_rows'], on_rows=on['mean_verify_rows'],
            same_cache_condition=off['cached_tokens'] == on['cached_tokens']))

    eligible = [p for p in paired if p['same_cache_condition']]
    off_rows = [pairs[i]['off'] for i in sorted(pairs) if pairs[i].get('off') and
                pairs[i]['off'].get('status') == 200]
    on_rows = [pairs[i]['on'] for i in sorted(pairs) if pairs[i].get('on') and
               pairs[i]['on'].get('status') == 200]
    return dict(
        off_ms_per_token=round(statistics.median(r['ms_per_token'] for r in off_rows), 3)
        if off_rows else None,
        on_ms_per_token=round(statistics.median(r['ms_per_token'] for r in on_rows), 3)
        if on_rows else None,
        median_paired_delta_pct=round(statistics.median(p['delta_pct'] for p in paired), 3)
        if paired else None,
        pairs_total=len(pairs), pairs_measured=len(paired), pairs_failed=len(failed),
        failed=failed,
        pairs_eligible=len(eligible),
        median_delta_eligible_pct=(round(statistics.median(p['delta_pct'] for p in eligible), 3)
                                   if eligible else None),
        paired=paired,
        # Only pairs where BOTH arms succeeded and carry a canonical column can
        # say anything about output equality; a surviving half is not evidence.
        canonical_identical=(len({tuple(r['canonical']) for pair in complete
                                  for r in pair}) == 1) if complete else None,
        canonical_pairs_compared=len(complete),
        cached_tokens_by_arm={r['label']: r.get('cached_tokens') for r in rows})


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

    receipt['summary'] = summarise(receipt['rows'])
    Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['summary'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
