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

The six runs must be distinct byte streams: the same run cannot stand in for
another repetition.  `--raw-manifest` binds a replay to the tracked gzip copies
(label, gzip hash, JSON hash, capture time and capture path), so extracting the
bundle does not need the capture-time mtimes.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path

SHA = re.compile(r'[0-9a-f]{64}')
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
    parser.add_argument('--installation-record', required=True, type=Path,
                        help='tracked installation record of the measured venvs and wheels')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--raw-manifest', type=Path,
                        help='tracked raw/manifest.json; verifies label, gzip and JSON hashes, '
                             'and takes capture times/paths from it')
    parser.add_argument('--skip-order-check', action='store_true',
                        help='skip the capture-mtime order check when replaying copies without '
                             'a raw manifest (a manifest replay checks its own capture order)')
    args = parser.parse_args()

    runs = {('A', 1): args.arm_a[0], ('A', 2): args.arm_a[1], ('A', 3): args.arm_a[2],
            ('C', 1): args.arm_c[0], ('C', 2): args.arm_c[1], ('C', 3): args.arm_c[2]}
    documents = {}
    for key, path in runs.items():
        arm, _ = key
        documents[key] = load(path, arm, args.arm_a_venv if arm == 'A' else args.arm_c_venv)

    all_documents = list(documents.values())
    installation = json.loads(args.installation_record.read_text())
    require(installation.get('schema') == 'ds41f.bridge-installation-wheels.v1',
            'unexpected installation-record schema')
    arm_identity = {}
    for arm in ('A', 'C'):
        arm_docs = [documents[(arm, index)] for index in (1, 2, 3)]
        identities = {doc['identity']['identity_sha256'] for doc in arm_docs}
        dependencies = {json.dumps(doc['dependencies'], sort_keys=True) for doc in arm_docs}
        require(len(identities) == 1, f'arm {arm} runs disagree on the execution identity')
        require(len(dependencies) == 1, f'arm {arm} runs disagree on dependencies')
        arm_identity[arm] = identities.pop()
    for field, extract in (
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

    digests = {key: sha256(runs[key]) for key in runs}
    require(len(set(digests.values())) == len(digests),
            'duplicate run bytes: the six paired runs must be distinct')
    installation_arms = installation.get('arms')
    require(isinstance(installation_arms, dict) and set(installation_arms) == {'a', 'c'},
            'installation record must describe arms a and c')
    arm_wheels = {}
    for arm in ('A', 'C'):
        entry = installation_arms.get(arm.lower())
        require(isinstance(entry, dict), f'installation record arm {arm} is missing')
        wheel = str(entry.get('wheel_sha256', '')).strip()
        require(SHA.fullmatch(wheel) is not None, f'installation record arm {arm} wheel is not 64-hex')
        require(entry.get('identity_sha256') == arm_identity[arm],
                f'installation record arm {arm} identity differs from the runs')
        expected_runs = [digests[(arm, index)] for index in (1, 2, 3)]
        require(entry.get('run_sha256') == expected_runs,
                f'installation record arm {arm} run hashes differ from the measured runs')
        installed = str(entry.get('installed_module', '')).strip()
        require(installed.startswith(str(entry.get('venv', '')).rstrip('/') + '/'),
                f'installation record arm {arm} module is not under its venv')
        for index in (1, 2, 3):
            require(documents[(arm, index)].get('installed_module') == installed,
                    f'arm {arm} run {index} installed module differs from the installation record')
        arm_wheels[arm] = wheel

    if args.raw_manifest:
        manifest_path = args.raw_manifest
        manifest = json.loads(manifest_path.read_text())
        require(manifest.get('schema') == 'ds41f.performance-bridge-raw.v1',
                f'{manifest_path}: unexpected raw-bundle schema')
        entries = {entry.get('label'): entry for entry in manifest.get('runs', [])}
        require(set(entries) == {f'{arm}{index}' for arm, index in PAIR_ORDER},
                f'{manifest_path}: run labels are not A1,C1,C2,A2,A3,C3')
        for key in PAIR_ORDER:
            label = f'{key[0]}{key[1]}'
            entry = entries[label]
            gzip_path = manifest_path.parent / str(entry.get('file', ''))
            require(gzip_path.exists(), f'{label}: tracked raw {gzip_path} is missing')
            require(sha256(gzip_path) == entry.get('gzip_sha256'),
                    f'{label}: tracked gzip hash differs')
            require(digests[key] == entry.get('json_sha256'),
                    f'{label}: run bytes differ from the tracked manifest')
            require(str(entry.get('capture_path', '')).strip(),
                    f'{label}: manifest capture_path is missing')
            require(str(entry.get('end_utc', '')).strip(),
                    f'{label}: manifest end_utc is missing')
        ends = {key: entries[f'{key[0]}{key[1]}']['end_utc'] for key in PAIR_ORDER}
        require(sorted(PAIR_ORDER, key=lambda key: ends[key]) == PAIR_ORDER,
                'the tracked manifest does not record the AB/BA/AB capture order')
        recorded_utc = max(ends.values())
        paths = {key: entries[f'{key[0]}{key[1]}']['capture_path'] for key in PAIR_ORDER}
    else:
        mtimes = {key: runs[key].stat().st_mtime for key in runs}
        if not args.skip_order_check:
            order = sorted(PAIR_ORDER, key=lambda key: mtimes[key])
            require(order == PAIR_ORDER,
                    f'not the expected AB/BA/AB order: measured {order}, expected {PAIR_ORDER}')
        ends = {key: datetime.datetime.fromtimestamp(mtimes[key], datetime.timezone.utc)
                .strftime('%Y-%m-%dT%H:%M:%SZ') for key in PAIR_ORDER}
        recorded_utc = max(ends.values())
        paths = {key: str(runs[key].resolve()) for key in PAIR_ORDER}

    receipt = {
        'schema': 'ds41f.performance-bridge.v1',
        'recorded_utc': recorded_utc,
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
        'arms': {
            'a': {'wheel_sha256': arm_wheels['A'], 'identity_sha256': arm_identity['A']},
            'c': {'wheel_sha256': arm_wheels['C'], 'identity_sha256': arm_identity['C']},
        },
        'installation_wheels': {
            'path': str(args.installation_record),
            'sha256': sha256(args.installation_record),
        },
        'raw_bundle': ({
            'path': str(args.raw_manifest),
            'sha256': sha256(args.raw_manifest),
        } if args.raw_manifest else None),
        'harness_sha256': all_documents[0]['workload_script_sha256'],
        'platform': {'macos': all_documents[0]['macos'], 'python': all_documents[0]['python']},
        'runs': [],
        'cases': {},
        'guardrails': {},
        'performance_pass': False,
    }
    for key in PAIR_ORDER:
        path, document = runs[key], documents[key]
        receipt['runs'].append({
            'label': f'{key[0]}{key[1]}', 'arm': key[0], 'path': paths[key],
            'sha256': digests[key], 'bytes': path.stat().st_size,
            'end_utc': ends[key],
            'source_commit': document.get('source_commit'),
            'identity_sha256': document['identity']['identity_sha256'],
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
