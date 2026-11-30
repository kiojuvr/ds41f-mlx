"""Baseline measurement driver for the ds41f-mlx performance investigation.

Reuses the unmodified upstream oMLX 0.7.3 external benchmark client at
17fce1d939f65a3cb92616862710c3007ea32b95 for prompt construction and streamed
timing (`ExternalAPIClient.stream_chat_completion`).  No benchmark algorithm is
reimplemented.  Additions are only:

  * a configurable generation length (512) instead of the upstream 128;
  * the same prompt replayed (warm paired hit) and extended by one turn
    (continuation) so cold / warm / continuation are separated;
  * an in-process server evidence stream written by bench_runtime_server.py
    (JSONL) that is correlated by prompt/completion token counts and order.

Client timings are the external HTTP view.  Server timings come from the
Runtime's own settlement trace and are never merged into one number.
"""
import argparse
import asyncio
import base64
import importlib
import json
import os
import sys
import time
import types
from pathlib import Path

import httpx

UPSTREAM = Path(os.environ.get('OMLX_UPSTREAM', '/tmp/omlx-client')).resolve()
# Never write next to the tracked evidence: a re-run must not overwrite the
# baseline it is being compared against.
OUT = Path(os.environ.get('BENCH_OUT_DIR') or time.strftime('rerun-%Y%m%dT%H%M%S'))
sys.path.insert(0, str(UPSTREAM))
import omlx  # noqa: E402

admin = types.ModuleType('omlx.admin')
admin.__path__ = [str(UPSTREAM / 'omlx/admin')]
sys.modules['omlx.admin'] = admin
b = importlib.import_module('omlx.admin.benchmark')
e = importlib.import_module('omlx.admin.external_api')

BASE = os.environ.get('BENCH_BASE_URL', 'http://127.0.0.1:8100')


def _stats(stats):
    return {k: v for k, v in vars(stats).items() if isinstance(v, (int, float, str, bool, type(None)))}


def _client_metrics(stats, wall_s):
    first = stats.first_content_time
    last = stats.last_content_time
    gen = (last - first) if (first is not None and last is not None) else None
    n = stats.completion_tokens
    return {
        'client_ttft_s': (first - stats.start_time) if first is not None else None,
        'client_generation_s': gen,
        'client_e2e_s': stats.end_time - stats.start_time if stats.end_time else None,
        'client_wall_s': wall_s,
        'completion_tokens': n,
        'prompt_tokens': stats.prompt_tokens,
        'cached_tokens': stats.cached_tokens,
        'generation_tok_s': (n / gen) if (gen and gen > 0 and n) else None,
        'itl_ms': (gen / (n - 1) * 1000.0) if (gen and gen > 0 and n and n > 1) else None,
    }


async def health(client):
    async with httpx.AsyncClient() as probe:
        response = await probe.get(f'{BASE}/health')
        response.raise_for_status()
        return response.json()


async def diagnostics(client):
    return None


async def one(client, label, messages, max_tokens, results, extra=None):
    before = await health(client)
    if before.get('active_requests') or before.get('queued_requests') or before.get('status') != 'ready':
        raise RuntimeError(f'runtime not idle/ready before {label}: {before.get("status")}')
    t0 = time.perf_counter()
    stats = await client.stream_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.0)
    wall = time.perf_counter() - t0
    after = await health(client)
    record = {'label': label, 'settings': {'max_tokens': max_tokens, 'temperature': 0.0},
              'raw_stats': _stats(stats), **_client_metrics(stats, wall),
              'health_before_req': None, 'health_after': {'prefix_cache': after.get('prefix_cache')}}
    if extra:
        record.update(extra)
    results.append(record)
    print(json.dumps({k: record[k] for k in
                      ('label', 'prompt_tokens', 'completion_tokens', 'cached_tokens',
                       'client_ttft_s', 'client_generation_s', 'generation_tok_s')}), flush=True)
    return record


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', default='2048,8192,32768,131072,200000')
    ap.add_argument('--generation', type=int, default=512)
    ap.add_argument('--profile', default='code_python')
    ap.add_argument('--out', default='client-results.json')
    ap.add_argument('--out-dir', default=None, help='new directory for this run; never the tracked one')
    args = ap.parse_args()
    if args.out_dir:
        global OUT
        OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    config = e.ExternalEndpointConfig(
        base_url=f'{BASE}/v1', model='deepseek-v4.1-flash',
        extra_body={'reasoning_effort': 'none'})
    client = e.ExternalAPIClient(config)
    results = []
    try:
        initial = await health(client)
        diag = await diagnostics(client)
        (OUT / 'runtime-health-initial.json').write_text(json.dumps(initial, indent=2) + '\n')
        if diag is not None:
            (OUT / 'diagnostics-initial.json').write_text(json.dumps(diag, indent=2) + '\n')

        # Official upstream quick warmup (approximate pp32, 8 tokens).
        prompt = b._generate_external_prompt(b._warmup_prompt_tokens('quick'), args.profile)
        await one(client, 'warmup', [{'role': 'user', 'content': prompt}], 8, results,
                  {'requested_pp': b._warmup_prompt_tokens('quick')})

        for pp in [int(x) for x in args.contexts.split(',')]:
            prompt = b._generate_external_prompt(pp, args.profile)
            cold_msgs = [{'role': 'user', 'content': prompt}]
            await one(client, f'pp{pp}.cold', cold_msgs, args.generation, results, {'requested_pp': pp})
            # Same wire request again: paired prefix hit (identical prompt).
            await one(client, f'pp{pp}.warm', cold_msgs, args.generation, results, {'requested_pp': pp})
            # One more conversational turn: genuine continuation over the same prefix.
            cont_msgs = [{'role': 'user', 'content': prompt},
                         {'role': 'assistant', 'content': 'BEGIN'},
                         {'role': 'user', 'content': 'Continue with one short sentence.'}]
            await one(client, f'pp{pp}.continue', cont_msgs, args.generation, results, {'requested_pp': pp})

        await health(client)
    finally:
        await client.aclose()
        (OUT / args.out).write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    asyncio.run(main())
