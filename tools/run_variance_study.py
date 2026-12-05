#!/usr/bin/env python3
"""Run the predeclared 10-pair measurement-variance study.

One fresh process per run; 5 pairs with the 8K case first and 5 with the 32K
first; pairs 7-10 use a fixed request seed as the token-sequence sub-study.
Failures are recorded, not replaced; the analysis is fixed in advance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEASURE = ROOT / 'tools/measure_variance.py'
ANALYZE = ROOT / 'tools/analyze_variance.py'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--pairs', type=int, default=10)
    parser.add_argument('--cooldown', type=float, default=30.0)
    parser.add_argument('--python', default='/Volumes/SDXC-512/ds41f-1017/bin/python')
    parser.add_argument('--seed', type=int, default=20261205)
    parser.add_argument('--seed-pairs', default='2,4,7,9')
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    log = (output / 'study.log').open('a')
    seed_pairs = {int(item) for item in args.seed_pairs.split(',') if item.strip()}
    design = {
        'schema': 'ds41f.measurement-variance-design.v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'harness_sha256': hashlib.sha256(MEASURE.read_bytes()).hexdigest(),
        'python': args.python,
        'pairs': args.pairs,
        'cooldown_s': args.cooldown,
        'order': 'pairs 1-5 8K-first; pairs 6-10 32K-first',
        'seed': args.seed,
        'seed_pairs': sorted(seed_pairs),
        'seed_allocation': '2 seeded pairs per order; 2 in each half',
        'n_pairs_fixed': 10,
        'predeclared': {
            'statistic': 'paired median of within-pair rates; 95% bootstrap CI',
            'decision': 'median >= 3% and CI low > 0 (main test)',
            'n_pairs': 10,
            'control_spread': 'descriptive noise, not a threshold',
            'analysis': 'tools/analyze_variance.py',
            'stopping': 'fixed 10 pairs; failures recorded, not replaced',
        },
    }
    (output / 'design.json').write_text(json.dumps(design, indent=2) + '\n')

    env = os.environ.copy()
    env.pop('DS41F_ENV', None)
    env['DS41F_CHECKPOINT'] = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
    failures = 0
    previous_end = None
    for pair in range(1, args.pairs + 1):
        order = '8k32k' if pair <= args.pairs // 2 else '32k8k'
        seed = args.seed if pair in seed_pairs else None
        for position in (1, 2):
            run_index = 2 * (pair - 1) + position
            measured = output / f'run-{run_index:02d}-p{pair}-pos{position}.json'
            cooldown = 0.0
            if previous_end is not None:
                wait = args.cooldown - (time.time() - previous_end)
                if wait > 0:
                    time.sleep(wait)
                cooldown = time.time() - previous_end
            command = [args.python, str(MEASURE),
                       '--output', str(measured),
                       '--run-index', str(run_index), '--pair', str(pair),
                       '--position', str(position), '--order', order,
                       '--cooldown-before', f'{cooldown:.3f}']
            if seed is not None:
                command += ['--seed', str(seed)]
            print(f'[{datetime.now(timezone.utc).isoformat()}] run {run_index} pair {pair} '
                  f'position {position} order {order} seed {seed}', file=log, flush=True)
            completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                       text=True)
            previous_end = time.time()
            log.write(completed.stdout)
            log.write(completed.stderr)
            if completed.returncode != 0:
                failures += 1
                print(f'run {run_index} failed with {completed.returncode}', file=log, flush=True)
            log.flush()

    analysis = subprocess.run([sys.executable, str(ANALYZE), '--dir', str(output)],
                              cwd=ROOT, capture_output=True, text=True)
    log.write(analysis.stdout)
    log.write(analysis.stderr)
    log.flush()
    log.close()
    print(f'study complete: {args.pairs} pairs, {failures} failed runs', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
