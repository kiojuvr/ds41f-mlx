#!/usr/bin/env python3
"""Analyse the measurement-variance A/A study (predeclared in docs/measurement-design.md)."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path


def bootstrap_ci(values: list[float], seed: int = 20261205, resamples: int = 10000) -> list[float]:
    rng = random.Random(seed)
    medians = []
    for _ in range(resamples):
        sample = [values[rng.randrange(len(values))] for _ in values]
        medians.append(statistics.median(sample))
    medians.sort()
    return [medians[int(0.025 * resamples)], medians[int(0.975 * resamples) - 1]]


def ci_width(values: list[float]) -> float:
    low, high = bootstrap_ci(values)
    return high - low


def summarise(values: list[float]) -> dict:
    low, high = bootstrap_ci(values)
    return {
        'n': len(values),
        'median': statistics.median(values),
        'min': min(values), 'max': max(values),
        'stdev': statistics.stdev(values) if len(values) > 1 else 0.0,
        'ci95': [low, high], 'ci95_width': high - low,
        'values': values,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', required=True, type=Path)
    args = parser.parse_args()

    runs = []
    for path in sorted(args.dir.glob('run-*.json')):
        document = json.loads(path.read_text())
        if document.get('status') != 'PASS':
            continue
        cases = document.get('cases') or {}
        case32 = cases.get('32768-cold')
        case8 = cases.get('8192-cold')
        if not case32 or not case8:
            continue
        runs.append({
            'file': path.name,
            'run_index': document['run_index'],
            'pair': document['pair'],
            'position': document['position'],
            'order': document['order'],
            'seed': document.get('seed'),
            'rate32': case32['derived']['decode_tokens_per_s'],
            'rate8': case8['derived']['decode_tokens_per_s'],
            'acceptance32': case32['derived'].get('acceptance'),
            'tokens32': case32['trace']['canonical_generated'],
            'model_load_s': document.get('model_load_s'),
            'thermal': (document.get('host') or {}).get('thermal', ''),
            'power': (document.get('host') or {}).get('power', ''),
            'start_utc': document.get('start_utc'),
        })
    runs.sort(key=lambda item: item['run_index'])
    pairs = {}
    for run in runs:
        pairs.setdefault(run['pair'], []).append(run)

    deltas32, deltas8, pair_rows = [], [], []
    for pair_id in sorted(pairs):
        group = sorted(pairs[pair_id], key=lambda item: item['position'])
        if len(group) != 2:
            continue
        first, second = group
        delta32 = (second['rate32'] / first['rate32'] - 1.0) * 100.0
        delta8 = (second['rate8'] / first['rate8'] - 1.0) * 100.0
        deltas32.append(delta32)
        deltas8.append(delta8)
        pair_rows.append({
            'pair': pair_id, 'order': first['order'], 'seed': first.get('seed'),
            'rate32': [first['rate32'], second['rate32']], 'delta32_pct': delta32,
            'rate8': [first['rate8'], second['rate8']], 'delta8_pct': delta8,
            'tokens_equal': first['tokens32'] == second['tokens32'],
            'acceptance32': [first['acceptance32'], second['acceptance32']],
        })

    first_half = deltas32[:5]
    report = {
        'runs': len(runs),
        'pairs': len(deltas32),
        'pair_rows': pair_rows,
        'delta32': summarise(deltas32),
        'delta8': summarise(deltas8),
        'delta32_first5': summarise(first_half),
        'delta32_last5': summarise(deltas32[5:]),
        'within_pair_sd': statistics.stdev(deltas32) if len(deltas32) > 1 else 0.0,
        'order32': {
            order: summarise([run['rate32'] for run in runs if run['order'] == order])
            for order in sorted({run['order'] for run in runs})},
        'rate32_by_run': [run['rate32'] for run in runs],
        'rate8_by_run': [run['rate8'] for run in runs],
        'model_load_by_run': [run['model_load_s'] for run in runs],
        'seed_pairs': [row for row in pair_rows if row['seed'] is not None],
        'seed_token_equal_pairs': [row['pair'] for row in pair_rows
                                   if row['seed'] is not None and row['tokens_equal']],
        'thermal_values': sorted({run['thermal'] for run in runs}),
        'power_values': sorted({run['power'] for run in runs}),
        'delta32_sd_ratio': (statistics.stdev(deltas32) / abs(statistics.median(deltas32))
                             if len(deltas32) > 1 and statistics.median(deltas32) else None),
    }
    out = args.dir / 'analysis.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in (
        'runs', 'pairs', 'delta32', 'delta8', 'delta32_first5', 'delta32_last5',
        'order32', 'seed_token_equal_pairs', 'thermal_values', 'power_values')},
        indent=1)[:4000])
    print('analysis:', out)
    if len(deltas32) >= 2:
        print('32K A/A delta median %.3f%% CI [%.3f, %.3f] width %.3f' % (
            statistics.median(deltas32), *bootstrap_ci(deltas32), ci_width(deltas32)))
        print('5-pair CI width %.3f; 10-pair CI width %.3f' % (
            ci_width(first_half), ci_width(deltas32)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
