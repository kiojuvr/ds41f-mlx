#!/usr/bin/env python3
"""Aggregate the 2026-12-04 paired A/C public-MTP bridge.

This is the calculator behind `bridge.json`; it is not a gate.  It reads six raw
`ds41f.public-mtp-benchmark.v1` runs (three per arm), refuses anything that is not
the complete counterbalanced set, computes the statistics fixed in
`adoption_policy.performance`, and writes the receipt.  It never edits a raw run
and never widens a threshold.

Pairing (fixed before measurement): A1/C1, C2/A2, A3/C3.  The expected
chronological order is A1 < C1 < C2 < A2 < A3 < C3: AB / BA / AB, which is the
three alternating paired repetitions the policy asks for.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import statistics
from pathlib import Path

SCHEMA = 'ds41f.public-mtp-benchmark.v1'
CASE_LABELS = ['8192-cold', '32768-cold', '131072-cold', '262144-cold',
               '262144-continuation-1', '262144-continuation-2', '262144-continuation-3']
PRIMARY = '8192-cold'
LONG_CONTEXT = ['32768-cold', '131072-cold']
PAIR_ORDER = [('A', 1), ('C', 1), ('C', 2), ('A', 2), ('A', 3), ('C', 3)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def load(path: Path, arm: str, venv: str) -> dict:
    document = json.loads(path.read_text())
    require(document.get('schema') == SCHEMA, f'{path}: unexpected schema')
    require(document.get('status') == 'PASS', f'{path}: status is not PASS')
    module = str(document.get('installed_module', ''))
    require(module.startswith(venv.rstrip('/') + '/'),
            f'{path}: installed module {module!r} is not under {venv}')
    cases = document.get('cases')
    require(isinstance(cases, list), f'{path}: cases is not a list')
    require([case.get('label') for case in cases] == CASE_LABELS,
            f'{path}: unexpected case sequence')
    for case in cases:
        label = case['label']
        derived, trace = case.get('derived') or {}, case.get('trace') or {}
        require(derived.get('generated_tokens') == 256, f'{path}/{label}: not 256 generated tokens')
        rate = derived.get('decode_tokens_per_s')
        require(isinstance(rate, (int, float)) and math.isfinite(rate) and rate > 0,
                f'{path}/{label}: bad generation rate')
        ttft = trace.get('total_ttft_s')
        require(isinstance(ttft, (int, float)) and math.isfinite(ttft) and ttft > 0,
                f'{path}/{label}: bad TTFT')
        peak = case.get('mlx_process_cumulative_peak_bytes')
        require(isinstance(peak, int) and peak > 0, f'{path}/{label}: bad peak memory')
        if case.get('state') == 'cold':
            require(trace.get('cached_tokens') == 0, f'{path}/{label}: cold case had cached tokens')
        else:
            require(trace.get('cached_tokens', 0) >= 262000,
                    f'{path}/{label}: continuation did not reuse the prefix')
    return document


def value(run: dict, label: str, key: str):
    case = next(case for case in run['cases'] if case['label'] == label)
    if key == 'rate':
        return case['derived']['decode_tokens_per_s']
    if key == 'ttft':
        return case['trace']['total_ttft_s']
    if key == 'peak':
        return case['mlx_process_cumulative_peak_bytes']
    raise KeyError(key)


def spread(values: list[float]) -> float:
    return (max(values) - min(values)) / statistics.median(values) * 100.0


def paired(values_a: list[float], values_c: list[float], key) -> dict:
    deltas = [(key(c) / key(a) - 1.0) * 100.0 for a, c in zip(values_a, values_c)]
    return {'A': [key(v) for v in values_a], 'C': [key(v) for v in values_c],
            'paired_deltas_pct': deltas, 'paired_median_delta_pct': statistics.median(deltas)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm-a', nargs=3, required=True, type=Path, metavar='RUN')
    parser.add_argument('--arm-c', nargs=3, required=True, type=Path, metavar='RUN')
    parser.add_argument('--arm-a-venv', required=True)
    parser.add_argument('--arm-c-venv', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--skip-order-check', action='store_true',
                        help='skip the capture-mtime order check when replaying tracked copies '
                             '(the committed receipt records the capture order)')
    args = parser.parse_args()

    runs = {('A', 1): args.arm_a[0], ('A', 2): args.arm_a[1], ('A', 3): args.arm_a[2],
            ('C', 1): args.arm_c[0], ('C', 2): args.arm_c[1], ('C', 3): args.arm_c[2]}
    documents = {}
    for key, path in runs.items():
        arm, _ = key
        documents[key] = load(path, arm, args.arm_a_venv if arm == 'A' else args.arm_c_venv)

    all_documents = list(documents.values())
    for field, extract in (
            ('identity', lambda d: d['identity']['identity_sha256']),
            ('dependencies', lambda d: json.dumps(d['dependencies'], sort_keys=True)),
            ('harness', lambda d: d['workload_script_sha256']),
            ('platform', lambda d: (d['macos'], d['python']))):
        distinct = {json.dumps(extract(d), sort_keys=True) for d in all_documents}
        require(len(distinct) == 1, f'runs disagree on {field}')
    for label in CASE_LABELS:
        if not label.endswith('-cold'):
            # Retained-prefix continuations are built from each run's own stochastic
            # output, so their request bytes are expected to differ.
            continue
        requests = {json.dumps(next(c for c in d['cases'] if c['label'] == label)['request_sha256'])
                    for d in all_documents}
        require(len(requests) == 1, f'{label}: request bytes differ between runs')

    mtimes = {key: runs[key].stat().st_mtime for key in runs}
    if not args.skip_order_check:
        order = sorted(PAIR_ORDER, key=lambda key: mtimes[key])
        require(order == PAIR_ORDER,
                f'not the expected AB/BA/AB order: measured {order}, expected {PAIR_ORDER}')
    else:
        mtimes = {key: mtimes[key] for key in PAIR_ORDER}

    receipt = {
        'schema': 'ds41f.performance-bridge.v1',
        'recorded_utc': datetime.datetime.fromtimestamp(max(mtimes.values()), datetime.timezone.utc)
        .strftime('%Y-%m-%dT%H:%M:%SZ'),
        'policy': {
            'primary_metric': 'median end-to-end generation rate on 8192-cold',
            'repetitions': '3 alternating paired repetitions per arm; report median and min/max',
            'pairing': [list(key) for key in PAIR_ORDER],
            'minimum_effect': 'paired median improvement > max(1%, 2 x control run-to-run spread)',
            'control_spread': '(max(A) - min(A)) / median(A) * 100',
            'ttft_guardrail': 'paired median regression <= max(1%, 2 x control TTFT spread)',
            'peak_memory_guardrail': 'median regression <= 1%',
            'long_context': '32K and 128K reported separately',
        },
        'identity_sha256': all_documents[0]['identity']['identity_sha256'],
        'harness_sha256': all_documents[0]['workload_script_sha256'],
        'platform': {'macos': all_documents[0]['macos'], 'python': all_documents[0]['python'],
                     'dependencies': all_documents[0]['dependencies']},
        'runs': [],
        'cases': {},
        'guardrails': {},
        'performance_pass': False,
    }
    for key in PAIR_ORDER:
        path, document = runs[key], documents[key]
        receipt['runs'].append({
            'label': f'{key[0]}{key[1]}', 'arm': key[0], 'path': str(path.resolve()),
            'sha256': sha256(path), 'bytes': path.stat().st_size,
            'end_utc': datetime.datetime.fromtimestamp(mtimes[key], datetime.timezone.utc)
            .strftime('%Y-%m-%dT%H:%M:%SZ'),
            'source_commit': document.get('source_commit'),
        })

    for label in CASE_LABELS:
        rates_a = [value(documents[('A', i)], label, 'rate') for i in (1, 2, 3)]
        rates_c = [value(documents[('C', i)], label, 'rate') for i in (1, 2, 3)]
        rate_row = paired(rates_a, rates_c, lambda v: v)
        rate_row.update({
            'A_median': statistics.median(rates_a), 'A_min': min(rates_a), 'A_max': max(rates_a),
            'C_median': statistics.median(rates_c), 'C_min': min(rates_c), 'C_max': max(rates_c),
            'difference_of_medians_pct': (statistics.median(rates_c) / statistics.median(rates_a) - 1) * 100,
            'control_spread_pct': spread(rates_a),
            'minimum_effect_pct': max(1.0, 2.0 * spread(rates_a)),
        })
        receipt['cases'][label] = rate_row

        ttft_row = paired(
            [value(documents[('A', i)], label, 'ttft') for i in (1, 2, 3)],
            [value(documents[('C', i)], label, 'ttft') for i in (1, 2, 3)], lambda v: v)
        ttft_threshold = max(1.0, 2.0 * spread(ttft_row['A']))
        peak_row = paired(
            [value(documents[('A', i)], label, 'peak') for i in (1, 2, 3)],
            [value(documents[('C', i)], label, 'peak') for i in (1, 2, 3)], lambda v: v)
        receipt['guardrails'][label] = {
            'ttft': {**ttft_row, 'control_spread_pct': spread(ttft_row['A']),
                     'threshold_pct': ttft_threshold,
                     'pass': ttft_row['paired_median_delta_pct'] <= ttft_threshold},
            'peak_memory': {**peak_row, 'threshold_pct': 1.0,
                            'pass': peak_row['paired_median_delta_pct'] <= 1.0},
        }

    primary = receipt['cases'][PRIMARY]
    guardrails_pass = all(row['ttft']['pass'] and row['peak_memory']['pass']
                          for row in receipt['guardrails'].values())
    receipt['long_context'] = {label: {
        'paired_median_delta_pct': receipt['cases'][label]['paired_median_delta_pct'],
        'minimum_effect_pct': receipt['cases'][label]['minimum_effect_pct'],
        'pass': receipt['cases'][label]['paired_median_delta_pct']
        > receipt['cases'][label]['minimum_effect_pct'],
    } for label in LONG_CONTEXT}
    receipt['performance_pass'] = bool(
        primary['paired_median_delta_pct'] > primary['minimum_effect_pct'] and guardrails_pass)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(f"verdict performance_pass={receipt['performance_pass']} "
          f"guardrails_pass={guardrails_pass} primary_delta={primary['paired_median_delta_pct']:+.3f}% "
          f"threshold={primary['minimum_effect_pct']:.3f}%")
    for label in CASE_LABELS:
        row = receipt['cases'][label]
        print(f"{label:26s} A {row['A_median']:8.3f} C {row['C_median']:8.3f} "
              f"paired {row['paired_median_delta_pct']:+7.3f}% spread {row['control_spread_pct']:5.2f}% "
              f"threshold {row['minimum_effect_pct']:5.2f}%")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
