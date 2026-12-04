"""Shared input validation for a paired public-MTP performance bridge.

The aggregation script and the adoption checker must reject the same malformed
runs: a failed run, a wrong case set, a wrong token/cache state, or a capture
order that is not AB/BA/AB.  Keeping the validation here means the checker cannot
accept evidence the aggregator would have rejected.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

CASE_LABELS = ['8192-cold', '32768-cold', '131072-cold', '262144-cold',
               '262144-continuation-1', '262144-continuation-2', '262144-continuation-3']
RUN_LABELS = ['A1', 'C1', 'C2', 'A2', 'A3', 'C3']
PAIR_ORDER = [('A', 1), ('C', 1), ('C', 2), ('A', 2), ('A', 3), ('C', 3)]


def validate_run(document: Any, arm: str, venv: str,
                 installation: dict[str, Any] | None = None,
                 run_sha256: str | None = None) -> None:
    """Raise ValueError unless one run is a successful, complete bridge capture."""
    if not isinstance(document, dict):
        raise ValueError('run is not an object')
    if document.get('schema') != 'ds41f.public-mtp-benchmark.v1':
        raise ValueError('unexpected run schema')
    if document.get('status') != 'PASS':
        raise ValueError('run status is not PASS')
    module = str(document.get('installed_module', ''))
    if not module.startswith(venv.rstrip('/') + '/'):
        raise ValueError('installed module is not under the measured venv')
    cases = document.get('cases')
    if not isinstance(cases, list):
        raise ValueError('run cases are not a list')
    if [case.get('label') for case in cases] != CASE_LABELS:
        raise ValueError('run does not contain the seven required cases in order')
    for case in cases:
        label = case['label']
        derived, trace = case.get('derived') or {}, case.get('trace') or {}
        if derived.get('generated_tokens') != 256:
            raise ValueError(f'{label}: run did not generate 256 tokens')
        rate = derived.get('decode_tokens_per_s')
        if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f'{label}: run generation rate is not finite and positive')
        ttft = trace.get('total_ttft_s')
        if not isinstance(ttft, (int, float)) or not math.isfinite(ttft) or ttft <= 0:
            raise ValueError(f'{label}: run TTFT is not finite and positive')
        peak = case.get('mlx_process_cumulative_peak_bytes')
        if not isinstance(peak, int) or peak <= 0:
            raise ValueError(f'{label}: run peak memory is missing')
        if case.get('state') == 'cold':
            if trace.get('cached_tokens') != 0:
                raise ValueError(f'{label}: cold run had cached tokens')
        elif trace.get('cached_tokens', 0) < 262000:
            raise ValueError(f'{label}: continuation did not reuse the prefix')
    if installation is not None:
        legacy = installation.get('legacy_run_sha256') or []
        recorded = document.get('installation')
        if recorded is None:
            if not run_sha256 or run_sha256 not in legacy:
                raise ValueError('run has no installation record and is not a listed legacy capture')
            return
        if run_sha256 and run_sha256 in legacy:
            raise ValueError('a run with an installation record cannot be a legacy capture')
        if not isinstance(recorded, dict) or recorded.get('status') != 'PASS':
            raise ValueError('run installation status is not PASS')
        if recorded.get('wheel_sha256') != installation.get('wheel_sha256'):
            raise ValueError('run installation wheel differs from the installation record')
        if recorded.get('direct_url_sha256') != installation.get('direct_url_sha256'):
            raise ValueError('run installation direct_url differs from the installation record')


def validate_order(end_utc_by_label: dict[str, str]) -> None:
    """Require strictly increasing UTC end times in the AB/BA/AB run order."""
    missing = set(RUN_LABELS) - set(end_utc_by_label)
    if missing:
        raise ValueError(f'missing run times: {sorted(missing)}')
    parsed = {}
    for label in RUN_LABELS:
        value = end_utc_by_label[label]
        try:
            parsed[label] = datetime.strptime(str(value), '%Y-%m-%dT%H:%M:%SZ').replace(
                tzinfo=timezone.utc)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{label}: end time is not a UTC timestamp') from exc
    for previous, current in zip(RUN_LABELS, RUN_LABELS[1:]):
        if not parsed[previous] < parsed[current]:
            raise ValueError('runs are not in the AB/BA/AB capture order '
                             '(end times must strictly increase)')


def validate_set(documents: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Validate the six runs as one campaign and return each arm's identity/deps."""
    missing = set(RUN_LABELS) - set(documents)
    if missing:
        raise ValueError(f'missing runs: {sorted(missing)}')
    harness = {documents[label].get('workload_script_sha256') for label in RUN_LABELS}
    if len(harness) != 1:
        raise ValueError('runs disagree on the benchmark harness')
    platform = {(documents[label].get('macos'), documents[label].get('python'))
                for label in RUN_LABELS}
    if len(platform) != 1:
        raise ValueError('runs disagree on the host platform')
    for label in CASE_LABELS:
        if not label.endswith('-cold'):
            continue
        requests = set()
        for run_label in RUN_LABELS:
            case = next((item for item in documents[run_label].get('cases') or []
                         if item.get('label') == label), None)
            if case is None:
                raise ValueError(f'{run_label}: missing {label}')
            requests.add(json.dumps(case.get('request_sha256')))
        if len(requests) != 1:
            raise ValueError(f'{label}: request bytes differ between runs')
    arms = {}
    for key, prefix in (('a', 'A'), ('c', 'C')):
        docs = [documents[f'{prefix}{index}'] for index in (1, 2, 3)]
        identities = {doc.get('identity', {}).get('identity_sha256') for doc in docs}
        dependencies = {json.dumps(doc.get('dependencies', {}), sort_keys=True) for doc in docs}
        if len(identities) != 1:
            raise ValueError(f'arm {prefix} runs disagree on the execution identity')
        if len(dependencies) != 1:
            raise ValueError(f'arm {prefix} runs disagree on dependencies')
        arms[key] = {'identity_sha256': next(iter(identities)),
                     'dependencies': json.loads(next(iter(dependencies)))}
    return arms
