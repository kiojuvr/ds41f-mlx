"""WP-7 step 1b: which region of decode does context-copy shorten?

Same verbatim prompt, copy on/off alternating, with timers around the verify
capture (graph build), native drafting, the copy lookup and the whole verify
chain. Diagnostic only; no production file changes.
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


PAIR_KEYS = ('ms_per_token', 'chain_ms_total', 'verify_submit_ms_total',
             'native_draft_ms_total', 'copy_lookup_ms_total', 'residency_ms',
             'verify_cycles', 'mean_verify_rows', 'verify_captures', 'cached_tokens',
             'generated', 'decode_s')


def summarise_pairs(rows, n_pairs):
    """Pair off/on by label; measure only pairs that are comparable.

    A pair is measured when both arms returned 200, both report the same
    cached_tokens, and both counted exactly as many verify captures as verify
    cycles (a missing capture would quietly under-count the pass).
    """
    pairs = []
    for i in range(n_pairs):
        by_label = {r['label']: r for r in rows
                    if r.get('label') in (f'p{i}-off', f'p{i}-on')}
        off, on = by_label.get(f'p{i}-off'), by_label.get(f'p{i}-on')
        if not off or not on or off.get('status') != 200 or on.get('status') != 200:
            pairs.append(dict(pair=i, eligible=False, reason='http_error'))
            continue
        if off['cached_tokens'] != on['cached_tokens']:
            pairs.append(dict(pair=i, eligible=False, reason='cache_mismatch',
                              off_cached=off['cached_tokens'], on_cached=on['cached_tokens']))
            continue
        counts = all(r['verify_captures'] == r['verify_cycles'] > 0 for r in (off, on))
        if not counts:
            pairs.append(dict(pair=i, eligible=False, reason='capture_mismatch',
                              off_captures=off['verify_captures'], off_cycles=off['verify_cycles'],
                              on_captures=on['verify_captures'], on_cycles=on['verify_cycles']))
            continue
        pairs.append(dict(pair=i, eligible=True, captures_match_cycles=True,
                          off_cached=off['cached_tokens'], on_cached=on['cached_tokens'],
                          off={k: off[k] for k in PAIR_KEYS},
                          on={k: on[k] for k in PAIR_KEYS},
                          delta={k: round(on[k] - off[k], 3) for k in PAIR_KEYS}))
    return pairs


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
    receipt = dict(schema='ds41f.wp7.regions.v1', identity=identity['identity_sha256'],
                   max_tokens=args.max_tokens, rows=[])
    probe = dict(verify_ms=[], chain_ms=[], native_draft_ms=[], copy_lookup_ms=[],
                 copy_calls=0, native_calls=0, chain_rows=[], in_chain=False, captures=0)

    originals = dict(capture=bg._call_backbone_captured,
                     chain=bg._run_verify_cycle_chain,
                     native=bg._chain_next_drafts,
                     copy=bg._context_copy_drafts)

    def timed(store):
        def wrap(original):
            def call(*a, **kw):
                t0 = time.perf_counter()
                try:
                    return original(*a, **kw)
                finally:
                    store.append((time.perf_counter() - t0) * 1000.0)
            return call
        return wrap

    def capture(*a, **kw):
        # The same function serves the one-token initialisation forward, so only
        # calls made from inside a verify chain count as pass time. This is the
        # graph-build portion only: the evaluation and sync happen after it.
        if not probe['in_chain']:
            return originals['capture'](*a, **kw)
        probe['captures'] += 1
        t0 = time.perf_counter()
        try:
            return originals['capture'](*a, **kw)
        finally:
            probe['verify_ms'].append((time.perf_counter() - t0) * 1000.0)

    def chain(gen_batch, state, **kw):
        drafts = getattr(state, 'drafts', None)
        probe['chain_rows'].append(int(drafts.shape[0]) + 1 if drafts is not None else 1)
        probe['in_chain'] = True
        t0 = time.perf_counter()
        try:
            return originals['chain'](gen_batch, state, **kw)
        finally:
            probe['chain_ms'].append((time.perf_counter() - t0) * 1000.0)
            probe['in_chain'] = False

    def native(*a, **kw):
        probe['native_calls'] += 1
        t0 = time.perf_counter()
        try:
            return originals['native'](*a, **kw)
        finally:
            probe['native_draft_ms'].append((time.perf_counter() - t0) * 1000.0)

    def copy(*a, **kw):
        probe['copy_calls'] += 1
        t0 = time.perf_counter()
        try:
            return originals['copy'](*a, **kw)
        finally:
            probe['copy_lookup_ms'].append((time.perf_counter() - t0) * 1000.0)

    def reset():
        for key in ('verify_ms', 'chain_ms', 'native_draft_ms', 'copy_lookup_ms', 'chain_rows'):
            probe[key].clear()
        probe['copy_calls'] = probe['native_calls'] = probe['captures'] = 0

    def post(body):
        t0 = time.perf_counter()
        response = client.post('/v1/chat/completions', json=body)
        return time.perf_counter() - t0, response

    warm = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=8, temperature=0,
                reasoning_effort='none', messages=[dict(role='user', content=WARM)])
    warm_wall, warm_response = post(warm)
    receipt['warmup'] = dict(status=warm_response.status_code, wall_s=round(warm_wall, 3))

    def prime():
        body = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=args.max_tokens,
                    temperature=0, reasoning_effort='none',
                    messages=[dict(role='system', content=SYSTEM),
                              dict(role='user', content=PROMPT)])
        context_copy.ENABLED = False
        wall, response = post(body)
        receipt['prime'] = dict(status=response.status_code, wall_s=round(wall, 3),
                                cached=(dict(backend.serving_traces[-1]).get('cached_tokens')
                                        if response.status_code == 200 else None))

    def run(label, enabled):
        context_copy.ENABLED = enabled
        reset()
        body = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=args.max_tokens,
                    temperature=0, reasoning_effort='none',
                    messages=[dict(role='system', content=SYSTEM),
                              dict(role='user', content=PROMPT)])
        wall, response = post(body)
        if response.status_code != 200:
            return dict(label=label, copy_enabled=enabled, status=response.status_code,
                        error=response.text[:300])
        trace = dict(backend.serving_traces[-1])
        stats = trace['mtp_stats']
        generated = len(trace.get('canonical_generated') or ())
        decode_s = float(trace.get('decode_s') or 0.0)
        def total(store):
            return round(sum(store), 3)
        return dict(label=label, copy_enabled=enabled, status=200,
                    request_wall_s=round(wall, 3), cached_tokens=trace.get('cached_tokens'),
                    generated=generated, decode_s=round(decode_s, 4),
                    ms_per_token=round(1000.0 * decode_s / max(1, generated), 3),
                    verify_cycles=len(probe['chain_rows']),
                    mean_verify_rows=round(statistics.fmean(probe['chain_rows']), 3)
                    if probe['chain_rows'] else None,
                    verify_captures=probe['captures'],
                    verify_submit_ms_total=total(probe['verify_ms']),
                    chain_ms_total=total(probe['chain_ms']),
                    native_draft_ms_total=total(probe['native_draft_ms']),
                    native_calls=probe['native_calls'],
                    copy_lookup_ms_total=total(probe['copy_lookup_ms']),
                    copy_calls=probe['copy_calls'],
                    residency_ms=round(decode_s * 1000.0 - total(probe['chain_ms']), 3),
                    copy_proposed=stats.get('copy_proposed'),
                    copy_accepted=stats.get('copy_accepted'),
                    canonical=list(trace.get('canonical_generated') or ()))

    with patch.object(bg, '_call_backbone_captured', capture), \
         patch.object(bg, '_chain_next_drafts', native), \
         patch.object(bg, '_context_copy_drafts', copy), \
         patch.object(bg, '_run_verify_cycle_chain', chain):
        prime()
        for pair in range(args.pairs):
            receipt['rows'].append(run(f'p{pair}-off', False))
            receipt['rows'].append(run(f'p{pair}-on', True))
            Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')

    receipt['pairs'] = summarise_pairs(receipt['rows'], args.pairs)
    Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
