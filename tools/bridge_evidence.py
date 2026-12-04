"""Shared input validation for a paired public-MTP performance bridge.

The aggregation script and the adoption checker must reject the same malformed
runs: a failed run, a wrong case set, a wrong token/cache state, or a capture
order that is not AB/BA/AB.  Keeping the validation here means the checker cannot
accept evidence the aggregator would have rejected.
"""
from __future__ import annotations

import math
from typing import Any

CASE_LABELS = ['8192-cold', '32768-cold', '131072-cold', '262144-cold',
               '262144-continuation-1', '262144-continuation-2', '262144-continuation-3']
RUN_LABELS = ['A1', 'C1', 'C2', 'A2', 'A3', 'C3']
PAIR_ORDER = [('A', 1), ('C', 1), ('C', 2), ('A', 2), ('A', 3), ('C', 3)]


def validate_run(document: Any, arm: str, venv: str,
                 installation: dict[str, Any] | None = None) -> None:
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
        recorded = document.get('installation')
        if recorded is None:
            if installation.get('legacy_runs') is not True:
                raise ValueError('run has no installation record and the installation record is not marked legacy')
            return
        if not isinstance(recorded, dict) or recorded.get('status') != 'PASS':
            raise ValueError('run installation status is not PASS')
        if recorded.get('wheel_sha256') != installation.get('wheel_sha256'):
            raise ValueError('run installation wheel differs from the installation record')
        if recorded.get('direct_url_sha256') != installation.get('direct_url_sha256'):
            raise ValueError('run installation direct_url differs from the installation record')
        if installation.get('legacy_runs') is True:
            raise ValueError('a run with an installation record cannot use a legacy installation record')


def validate_order(end_utc_by_label: dict[str, str]) -> None:
    """Raise ValueError unless the capture order is A1 < C1 < C2 < A2 < A3 < C3."""
    missing = set(RUN_LABELS) - set(end_utc_by_label)
    if missing:
        raise ValueError(f'missing run times: {sorted(missing)}')
    order = sorted(RUN_LABELS, key=lambda label: end_utc_by_label[label])
    if order != RUN_LABELS:
        raise ValueError(f'runs are not in the AB/BA/AB capture order: {order}')
