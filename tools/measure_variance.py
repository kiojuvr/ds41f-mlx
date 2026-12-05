#!/usr/bin/env python3
"""One fresh-process cold-cache sample for the measurement-variance study.

Runs one 8K/32K cold pair (order selectable), after a discarded warm-up, and
records the trace, token sequence, MTP acceptance, host therm/power state and
timings.  The 32K cold rate is the decision workload; the 8K is the reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def host_state() -> dict[str, str]:
    state = {'macos': platform.mac_ver()[0], 'python': platform.python_version()}
    for name, command in (('thermal', ['pmset', '-g', 'therm']),
                          ('power', ['pmset', '-g', 'batt'])):
        try:
            state[name] = subprocess.run(command, capture_output=True, text=True,
                                         timeout=10).stdout.strip()
        except Exception as exc:  # pragma: no cover - host tooling
            state[name] = f'unavailable: {exc}'
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--run-index', required=True, type=int)
    parser.add_argument('--pair', required=True, type=int)
    parser.add_argument('--position', required=True, type=int)
    parser.add_argument('--order', required=True, choices=('8k32k', '32k8k'))
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--cooldown-before', type=float, default=0.0)
    args = parser.parse_args()

    from fastapi.testclient import TestClient
    import mlx.core as mx
    import ds41f_mlx
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    # Match the canonical launch: admission precedes imports of the serving engine.
    identity = inspect(cfg)
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer, prepare_request
    load_started = time.perf_counter()
    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)

    def body(messages):
        request = dict(model='deepseek-v4.1-flash', messages=messages, max_tokens=256,
                       reasoning_effort='none')
        if args.seed is not None:
            request['seed'] = args.seed
        return request

    def sized_request(size):
        unit = (' Ledger: immutable checkpoints preserve committed state; independent '
                'branches retain coherent target and draft frontiers.\n')
        intro = f'Agent maintenance journal for workload {size}. Treat the ledger as reference data.\n'
        task = ('\nWrite a detailed engineering plan for maintaining this long-running agent '
                'session: explain checkpoint ownership, safe branching, cancellation, '
                'tool-result reconciliation, and incremental continuation. Give at least '
                'twenty numbered recommendations with explanations. Do not copy the ledger.\n')
        n = size // len(tokenizer.encode(unit))

        def make(count):
            return body([dict(role='user', content=intro + unit * count + task)])

        request = make(n)
        prepared = prepare_request('chat_completions', json.dumps(request).encode(),
                                   tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                                   checkpoint=cfg.checkpoint_path, ordinary=True)
        n += (size - len(prepared.token_ids)) // len(tokenizer.encode(unit))
        return make(n)

    receipt = {
        'schema': 'ds41f.measurement-variance.v1',
        'run_index': args.run_index, 'pair': args.pair, 'position': args.position,
        'order': args.order, 'seed': args.seed,
        'cooldown_before_s': args.cooldown_before,
        'start_utc': datetime.now(timezone.utc).isoformat(),
        'identity': identity,
        'installed_module': str(Path(ds41f_mlx.__file__).resolve()),
        'host': host_state(),
        'workload_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases': {},
    }
    try:
        with TestClient(app) as client:
            mx.synchronize()
            receipt['model_load_s'] = time.perf_counter() - load_started
            warmup_started = time.perf_counter()
            warmup = client.post('/v1/chat/completions', json=dict(
                model='deepseek-v4.1-flash',
                messages=[dict(role='user', content='Warm-up: reply with the single word ready.')],
                max_tokens=8, reasoning_effort='none'))
            warmup.raise_for_status()
            receipt['warmup'] = {
                'status': 'PASS', 'prompt_tokens': warmup.json()['usage']['prompt_tokens'],
                'wall_s': time.perf_counter() - warmup_started}
            health = client.get('/health').json()
            assert not health['fatal_error'] and not health['active_requests'] and not health['queued_requests']

            def run(label, request):
                started = time.perf_counter()
                response = client.post('/v1/chat/completions', json=request)
                wall = time.perf_counter() - started
                response.raise_for_status()
                result = response.json()
                trace = dict(backend.serving_traces[-1])
                assert trace['cache_published'] and not trace['cancelled']
                assert trace['prompt_replay'] == trace['full_cache_repack'] == 0
                assert trace['execution_sampling'] == 'stochastic'
                assert len(trace['canonical_generated']) == 256
                assert trace['cached_tokens'] == 0, (label, trace['cached_tokens'])
                stats = trace['mtp_stats']
                considered = stats['copy_verified'] + stats['native_verified']
                accepted = stats['copy_accepted'] + stats['native_accepted']
                proposed = stats['copy_proposed'] + stats['native_proposed']
                receipt['cases'][label] = {
                    'label': label,
                    'request_sha256': hashlib.sha256(
                        json.dumps(request, sort_keys=True).encode()).hexdigest(),
                    'response': result, 'trace': trace, 'wall_s': wall,
                    'measured_at': datetime.now(timezone.utc).isoformat(),
                    'derived': {
                        'prompt_tokens': result['usage']['prompt_tokens'],
                        'generated_tokens': len(trace['canonical_generated']),
                        'decode_tokens_per_s': len(trace['canonical_generated']) / trace['decode_s'],
                        'proposed_drafts': proposed, 'considered_drafts': considered,
                        'accepted_drafts': accepted,
                        'acceptance': accepted / considered if considered else None,
                    },
                    'mlx_process_cumulative_peak_bytes': mx.get_peak_memory(),
                }
                return result

            order = [('8192-cold', 8192), ('32768-cold', 32768)]
            if args.order == '32k8k':
                order.reverse()
            for label, size in order:
                run(label, sized_request(size))
            receipt['status'] = 'PASS'
    finally:
        backend.close()
        receipt['end_utc'] = datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
