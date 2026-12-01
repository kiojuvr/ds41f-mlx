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
                 copy_calls=0, native_calls=0, chain_rows=[])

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

    def chain(gen_batch, state, **kw):
        drafts = getattr(state, 'drafts', None)
        probe['chain_rows'].append(int(drafts.shape[0]) + 1 if drafts is not None else 1)
        t0 = time.perf_counter()
        try:
            return originals['chain'](gen_batch, state, **kw)
        finally:
            probe['chain_ms'].append((time.perf_counter() - t0) * 1000.0)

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
        probe['copy_calls'] = probe['native_calls'] = 0

    def post(body):
        t0 = time.perf_counter()
        response = client.post('/v1/chat/completions', json=body)
        return time.perf_counter() - t0, response

    warm = dict(model='deepseek-v4.1-flash', stream=False, max_tokens=8, temperature=0,
                reasoning_effort='none', messages=[dict(role='user', content=WARM)])
    warm_wall, warm_response = post(warm)
    receipt['warmup'] = dict(status=warm_response.status_code, wall_s=round(warm_wall, 3))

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

    with patch.object(bg, '_call_backbone_captured', timed(probe['verify_ms'])(originals['capture'])), \
         patch.object(bg, '_chain_next_drafts', native), \
         patch.object(bg, '_context_copy_drafts', copy), \
         patch.object(bg, '_run_verify_cycle_chain', chain):
        for pair in range(args.pairs):
            receipt['rows'].append(run(f'p{pair}-off', False))
            receipt['rows'].append(run(f'p{pair}-on', True))
            Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
