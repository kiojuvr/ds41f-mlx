"""WP-4 step 5b: three-condition comparison for a 4K cone.

Conditions:
  current            - the shipped path (no tail reservation, single append)
  reserved-ordinary  - the 128-row DSpark tail is reserved, bulk stays ordinary
  reserved-cone      - the tail is reserved and the C==0 bulk append is forced to
                       FINAL_ENCODER_DECODER

Every condition runs the same 4,000-token prompt with distinct nonces (so each
request is cold and the prepared length is equal), records the plans that were
actually emitted, and separates prefill from decode via the runtime's decode
clock. Diagnostic only: the reservation and the planner are patched in-process.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import statistics
import time
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / 'docs'


def load_corpus() -> str:
    for candidate in sorted(CORPUS_DIR.rglob('*code*')):
        if candidate.is_file() and candidate.suffix in ('.md', '.py', '.txt'):
            return candidate.read_text(errors='replace')
    raise SystemExit('no corpus found')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--tokens', type=int, default=4000)
    ap.add_argument('--generation', type=int, default=8)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--condition', required=True,
                    choices=('current', 'reserved-ordinary', 'reserved-cone'))
    ap.add_argument('--cone-min-rows', type=int, default=2541)
    ap.add_argument('--nonce', default='wp4-ab-')
    args = ap.parse_args()

    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer, prepare_request
    import ds41f_mlx.prefill_fp8_mlx.p6_append as p6

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)
    corpus = load_corpus()
    receipt = dict(schema='ds41f.wp4.cone-ab.v1', identity=identity['identity_sha256'],
                   condition=args.condition, tokens=args.tokens, generation=args.generation,
                   repeats=args.repeats, rows=[])
    plan_log = []

    def prepare(nonce: str, chars: int):
        body = nonce + corpus * (chars // max(1, len(corpus)) + 1)
        request = dict(model='deepseek-v4.1-flash', stream=False,
                       messages=[dict(role='user', content=body[:chars])],
                       max_tokens=args.generation, temperature=0, reasoning_effort='none')
        prepared = prepare_request('chat_completions', json.dumps(request).encode(),
                                   tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                                   checkpoint=cfg.checkpoint_path, ordinary=True)
        return len(prepared.token_ids), request

    def exact(nonce: str):
        lo, hi = max(64, args.tokens * 2), args.tokens * 8
        for _ in range(64):
            mid = (lo + hi) // 2
            got, request = prepare(nonce, mid)
            if got == args.tokens:
                return request
            if got < args.tokens:
                lo = mid + 1
            else:
                hi = mid - 1
            if lo > hi:
                break
        raise SystemExit(f'could not prepare exactly {args.tokens} tokens')

    if args.condition != 'current':
        original_tap = backend._prefill_tap_start

        def reserved(ids, frontier, rings):
            capacity = rings[0].max_size
            prompt_capture = len(ids) - 2
            if prompt_capture - capacity - frontier >= args.cone_min_rows:
                return prompt_capture - capacity
            return original_tap(ids, frontier, rings)

        backend._prefill_tap_start = reserved

    original_plan = p6.P6AppendPlanner.plan

    def wrapped_plan(self, *, C: int, T: int, deferral_enabled: bool = True):
        n = int(T) - int(C)
        if (args.condition == 'reserved-cone' and int(C) == 0
                and args.cone_min_rows <= n <= p6.P6_FINAL_TAIL_THRESHOLD):
            mode = p6.SegmentMode.FINAL_ENCODER_DECODER
            commands = p6._segment_commands(seq=0, count=n, mode=mode)
            segment = p6.P6SegmentPlan(0, 0, n, mode, commands, source_only=False,
                                       completes_decoder=True, ordinary_tail=False)
            plan_log.append(dict(C=int(C), T=int(T), modes=[mode.value], counts=[n]))
            return p6.AppendPlan(committed_frontier=0, target=int(T),
                                 capacity=self.capacity, segments=(segment,))
        out = original_plan(self, C=C, T=T, deferral_enabled=deferral_enabled)
        plan_log.append(dict(C=int(C), T=int(T),
                             modes=[s.mode.value for s in out.segments],
                             counts=[s.count for s in out.segments]))
        return out

    p6.P6AppendPlanner.plan = wrapped_plan
    try:
        warm = prepare('warm-', 600)[1]
        client.post('/v1/chat/completions', json=warm)
        for i in range(args.repeats):
            plan_log.clear()
            request = exact(f'{args.nonce}{i}-')
            prepared = prepare_request('chat_completions', json.dumps(request).encode(),
                                       tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                                       checkpoint=cfg.checkpoint_path, ordinary=True)
            input_sha = hashlib.sha256(
                json.dumps(list(map(int, prepared.token_ids))).encode()).hexdigest()
            t0 = time.perf_counter()
            response = client.post('/v1/chat/completions', json=request)
            wall = time.perf_counter() - t0
            if response.status_code != 200:
                receipt['rows'].append(dict(label=f'r{i}', status=response.status_code,
                                            error=response.text[:300]))
                continue
            trace = dict(backend.serving_traces[-1])
            decode_s = float(trace.get('decode_s') or 0.0)
            body = response.json()
            receipt['rows'].append(dict(
                label=f'r{i}', status=200, prompt_tokens=body['usage']['prompt_tokens'],
                input_sha256=input_sha,
                cached_tokens=trace.get('cached_tokens'),
                generated=len(trace.get('canonical_generated') or ()),
                canonical=list(trace.get('canonical_generated') or ()),
                request_wall_s=round(wall, 3), decode_s=round(decode_s, 4),
                prefill_proxy_s=round(wall - decode_s, 3),
                plans=list(plan_log)))
    finally:
        p6.P6AppendPlanner.plan = original_plan
        if args.condition != 'current':
            backend._prefill_tap_start = original_tap

    ok = [r for r in receipt['rows'] if r['status'] == 200]
    receipt['summary'] = dict(
        runs=len(ok),
        prefill_proxy_s_median=round(statistics.median(r['prefill_proxy_s'] for r in ok), 3) if ok else None,
        prefill_proxy_s=[r['prefill_proxy_s'] for r in ok],
        request_wall_s=[r['request_wall_s'] for r in ok],
        prompt_tokens=[r['prompt_tokens'] for r in ok],
        cached=[r['cached_tokens'] for r in ok],
        # Repeats use different nonces, so within-condition equality is not a
        # meaningful check; cross-condition comparison needs compare_conditions.py.
        canonical_identical_within_condition=None,
        plan_shapes=[[(p['C'], p['T'], p['modes'], p['counts']) for p in r['plans']] for r in ok])
    Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['summary'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
