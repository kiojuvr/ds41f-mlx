"""WP-4 step 0: does prefill throughput follow the planner's 8,322-token cliff?

Cold requests whose prepared prompt lengths straddle the first-append mode switch
(ordinary 40-layer sweep below the cliff, layer 20-39 cone above it). No
production file is modified; the app runs in-process via TestClient and the
model is released when the process exits.

Each request is cold by construction: the prompt begins with a unique nonce, so
the paired prefix cache cannot serve any of it.
"""
from __future__ import annotations

import argparse
import json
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
    ap.add_argument('--targets', default='8320,8321,8322,8324')
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--generation', type=int, default=1)
    args = ap.parse_args()
    targets = [int(t) for t in args.targets.split(',')]

    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    # inspect() checks that executable packages resolve to the installed payload.
    # It compares strings against the spec's search locations, and an already
    # imported module reports PosixPath entries, so it must run before the
    # serving imports (which import transformers). Order matters; do not move.
    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer, prepare_request

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)
    client = TestClient(app)

    receipt = dict(schema='ds41f.wp4.boundary.v1', identity=identity['identity_sha256'],
                   generation=args.generation, repeats=args.repeats, targets=targets, rows=[])
    out = Path(args.output)

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=2) + '\n')

    corpus = load_corpus()

    def prepare(nonce: str, chars: int):
        body = nonce + corpus * (chars // max(1, len(corpus)) + 1)
        request = dict(model='deepseek-v4.1-flash', stream=False,
                       messages=[dict(role='user', content=body[:chars])],
                       max_tokens=args.generation, temperature=0,
                       reasoning_effort='none')
        prepared = prepare_request('chat_completions', json.dumps(request).encode(),
                                   tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                                   checkpoint=cfg.checkpoint_path, ordinary=True)
        return len(prepared.token_ids), request

    def exact_request(target: int, nonce: str) -> dict:
        # The cliff is one token wide, so bisect the character count until the
        # prepared prompt is exactly the requested length.
        lo, hi = max(64, target * 2), target * 8
        best = None
        for _ in range(64):
            mid = (lo + hi) // 2
            got, request = prepare(nonce, mid)
            if best is None or abs(got - target) < abs(best[0] - target):
                best = (got, mid, request)
            if got == target:
                return request
            if got < target:
                lo = mid + 1
            else:
                hi = mid - 1
            if lo > hi:
                break
        raise SystemExit(f'could not prepare exactly {target} tokens (closest {best[0]})')

    warm_tokens, warm = prepare('warmup-nonce-', 800)
    t0 = time.perf_counter()
    response = client.post('/v1/chat/completions', json=warm)
    receipt['warmup'] = dict(tokens=warm_tokens, wall_s=round(time.perf_counter() - t0, 3),
                             status=response.status_code)
    save()

    for target in targets:
        for repeat in range(args.repeats):
            nonce = f'wp4-{target}-{repeat}-{int(time.perf_counter_ns()) % 10**9}-'
            request = exact_request(target, nonce)
            t0 = time.perf_counter()
            response = client.post('/v1/chat/completions', json=request)
            wall = time.perf_counter() - t0
            if response.status_code != 200:
                raise SystemExit(f'{target}: HTTP {response.status_code} {response.text[:400]}')
            body = response.json()
            trace = dict(backend.serving_traces[-1])
            prompt_tokens = body['usage']['prompt_tokens']
            decode_s = float(trace.get('decode_s') or 0.0)
            prefill_proxy = wall - decode_s
            row = dict(label=f'{target}-{repeat + 1}', requested=target,
                       prompt_tokens=prompt_tokens, cached_tokens=trace.get('cached_tokens'),
                       generated=len(trace.get('canonical_generated') or ()),
                       wall_s=round(wall, 3), decode_s=round(decode_s, 4),
                       prefill_proxy_s=round(prefill_proxy, 3),
                       prefill_tokens_per_s=round(prompt_tokens / max(1e-6, prefill_proxy), 1))
            receipt['rows'].append(row)
            save()
            print(json.dumps(row), flush=True)

    def summary(label: int) -> dict:
        rows = [r for r in receipt['rows'] if r['requested'] == label]
        return dict(target=label, runs=len(rows),
                    prefill_proxy_s_median=round(statistics.median(r['prefill_proxy_s'] for r in rows), 3),
                    prefill_tokens_per_s_median=round(statistics.median(r['prefill_tokens_per_s'] for r in rows), 1),
                    prompt_tokens=[r['prompt_tokens'] for r in rows],
                    cached_tokens=[r['cached_tokens'] for r in rows])
    receipt['summary'] = [summary(t) for t in targets]
    save()
    print(json.dumps(receipt['summary'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
