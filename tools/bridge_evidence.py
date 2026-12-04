"""Shared input validation for a paired public-MTP performance bridge.

The aggregation script and the adoption checker must reject the same malformed
runs: a failed run, a wrong case set, a wrong token/cache state, or a capture
order that is not AB/BA/AB.  Keeping the validation here means the checker cannot
accept evidence the aggregator would have rejected.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any

SHA = re.compile(r'[0-9a-f]{64}')
LEGACY_RUNS = {
    '9cfbf2c770f79dabfdffa34fa2e80b0948def62824ecb0ec7f52f23482695b78': ('A', '2f31bcd95087765ebee8e757c82fcd894c2941de37b9e583f957e4adbdbb28b6'),
    '54fbc244c6950faa5e65452d66f56f55481f2891680710de602a3573153d6319': ('A', '2f31bcd95087765ebee8e757c82fcd894c2941de37b9e583f957e4adbdbb28b6'),
    '96a8b054d2326c1ef3877e0e0bf8f3717e402a4ddc2cd01f79a51a0ed1390665': ('A', '2f31bcd95087765ebee8e757c82fcd894c2941de37b9e583f957e4adbdbb28b6'),
    '8413daa164f94191681cdf4df224ba7aa307a6289cf7a4948c3e0ba79465a823': ('C', 'd6185167097de6362ce59012d4791804bb084bca4f40a0bed69583134c039bad'),
    'a4262d40087b7194c451077c18e13fdfb3ed5bd5f2d33afbd8fc5ca96473efd7': ('C', 'd6185167097de6362ce59012d4791804bb084bca4f40a0bed69583134c039bad'),
    '2d319516463bab362cb989c8064d4deeff953ec25e24fb829d58b873ca626184': ('C', 'd6185167097de6362ce59012d4791804bb084bca4f40a0bed69583134c039bad'),
}
CASE_LABELS = ['8192-cold', '32768-cold', '131072-cold', '262144-cold',
               '262144-continuation-1', '262144-continuation-2', '262144-continuation-3']
RUN_LABELS = ['A1', 'C1', 'C2', 'A2', 'A3', 'C3']
PAIR_ORDER = [('A', 1), ('C', 1), ('C', 2), ('A', 2), ('A', 3), ('C', 3)]
PROMPT_TARGETS = {'8192-cold': 8192, '32768-cold': 32768, '131072-cold': 131072,
                  '262144-cold': 262144, '262144-continuation-1': 262144,
                  '262144-continuation-2': 262144, '262144-continuation-3': 262144}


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
        expected_state = 'cold' if label.endswith('-cold') else 'paired continuation'
        if case.get('state') != expected_state:
            raise ValueError(f'{label}: state is not {expected_state!r}')
        derived, trace = case.get('derived') or {}, case.get('trace') or {}
        if derived.get('generated_tokens') != 256:
            raise ValueError(f'{label}: run did not generate 256 tokens')
        target = PROMPT_TARGETS[label]
        prompt = derived.get('prompt_tokens')
        if not isinstance(prompt, int) or not (0.98 * target <= prompt <= 1.02 * target):
            raise ValueError(f'{label}: measured prompt length is outside the case range')
        generated = len(trace.get('canonical_generated') or [])
        if derived.get('generated_tokens') != generated:
            raise ValueError(f'{label}: generated-token count differs from the trace')
        decode_s = trace.get('decode_s')
        if not isinstance(decode_s, (int, float)) or not math.isfinite(decode_s) or decode_s <= 0:
            raise ValueError(f'{label}: decode seconds are missing')
        computed_rate = generated / decode_s
        rate = derived.get('decode_tokens_per_s')
        if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f'{label}: run generation rate is not finite and positive')
        if abs(rate - computed_rate) > max(1e-9, 1e-6 * abs(computed_rate)):
            raise ValueError(f'{label}: run generation rate differs from the trace')
        ttft = trace.get('total_ttft_s')
        if not isinstance(ttft, (int, float)) or not math.isfinite(ttft) or ttft <= 0:
            raise ValueError(f'{label}: run TTFT is not finite and positive')
        peak = case.get('mlx_process_cumulative_peak_bytes')
        if not isinstance(peak, int) or peak <= 0:
            raise ValueError(f'{label}: run peak memory is missing')
        if expected_state == 'cold':
            if trace.get('cached_tokens') != 0:
                raise ValueError(f'{label}: cold run had cached tokens')
        else:
            if trace.get('cached_tokens', 0) < 262000:
                raise ValueError(f'{label}: continuation did not reuse the prefix')
            if trace.get('remaining_suffix_tokens', 1024) >= 1024:
                raise ValueError(f'{label}: continuation retained too much suffix')
        response = case.get('response')
        if not isinstance(response, dict) or not isinstance(response.get('usage'), dict):
            raise ValueError(f'{label}: response usage is missing')
        usage = response['usage']
        if usage.get('prompt_tokens') != prompt:
            raise ValueError(f'{label}: prompt tokens differ from the response usage')
        if usage.get('completion_tokens') != generated:
            raise ValueError(f'{label}: completion tokens differ from the response usage')
        if (usage.get('prompt_tokens_details') or {}).get('cached_tokens') != trace.get('cached_tokens'):
            raise ValueError(f'{label}: cached tokens differ from the response usage')
        if trace.get('cache_published') is not True:
            raise ValueError(f'{label}: cache was not published')
        if trace.get('cancelled') is not False:
            raise ValueError(f'{label}: run was cancelled')
        if trace.get('execution_sampling') != 'stochastic':
            raise ValueError(f'{label}: run was not stochastically sampled')
        if trace.get('prompt_replay') != 0 or trace.get('full_cache_repack') != 0:
            raise ValueError(f'{label}: run replayed or repacked the prompt cache')
        target_offsets = trace.get('target_offsets')
        dspark_offsets = trace.get('dspark_offsets')
        if (not isinstance(target_offsets, list) or not target_offsets
                or not isinstance(dspark_offsets, list) or not dspark_offsets):
            raise ValueError(f'{label}: target or D-Spark offsets are missing')
        frontier = trace.get('canonical_frontier')
        if set(target_offsets) != {frontier} or set(dspark_offsets) != {frontier}:
            raise ValueError(f'{label}: target and D-Spark offsets do not each meet at the canonical frontier')
    if installation is not None:
        for key in ('wheel_sha256', 'direct_url_sha256', 'installed_record_sha256'):
            if not isinstance(installation.get(key), str) or not SHA.fullmatch(installation[key]):
                raise ValueError(f'installation record {key} is missing or malformed')
        recorded = document.get('installation')
        if recorded is None:
            legacy = LEGACY_RUNS.get(str(run_sha256))
            if (legacy is None or legacy[0] != arm
                    or installation.get('wheel_sha256') != legacy[1]):
                raise ValueError('run has no installation record and is not a fixed legacy capture')
            return
        if run_sha256 in LEGACY_RUNS:
            raise ValueError('a run with an installation record cannot be a fixed legacy capture')
        if installation.get('wheel_digest_source') not in ('direct_url', 'install-record'):
            raise ValueError('installation wheel digest is not an install-time digest')
        if not isinstance(recorded, dict) or recorded.get('status') != 'PASS':
            raise ValueError('run installation status is not PASS')
        if recorded.get('wheel_digest_source') not in ('direct_url', 'install-record'):
            raise ValueError('run wheel digest is not an install-time digest')
        for key in ('wheel_sha256', 'direct_url_sha256', 'installed_record_sha256'):
            if not isinstance(recorded.get(key), str) or not SHA.fullmatch(recorded[key]):
                raise ValueError(f'run installation {key} is missing or malformed')
            if recorded[key] != installation.get(key):
                raise ValueError(f'run installation {key} differs from the installation record')
        if recorded.get('wheel_record_matches') is not True:
            raise ValueError('run wheel payload does not match the installed payload')
        warmup = document.get('warmup')
        if not isinstance(warmup, dict) or warmup.get('status') != 'PASS':
            raise ValueError('run has no successful warm-up')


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
    for label in RUN_LABELS:
        document = documents[label]
        if not isinstance(document, dict):
            raise ValueError(f'{label}: run is not an object')
        harness_sha = document.get('workload_script_sha256')
        if not isinstance(harness_sha, str) or not SHA.fullmatch(harness_sha):
            raise ValueError(f'{label}: harness SHA-256 is missing or malformed')
        if not isinstance(document.get('macos'), str) or not document['macos'].strip():
            raise ValueError(f'{label}: macOS version is missing')
        if not isinstance(document.get('python'), str) or not document['python'].strip():
            raise ValueError(f'{label}: Python version is missing')
        identity = document.get('identity')
        if not isinstance(identity, dict) or not isinstance(identity.get('identity_sha256'), str) \
                or not SHA.fullmatch(identity['identity_sha256']):
            raise ValueError(f'{label}: execution identity is missing or malformed')
        dependencies = document.get('dependencies')
        if not isinstance(dependencies, dict) or not dependencies:
            raise ValueError(f'{label}: dependencies are missing')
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
            request_sha = case.get('request_sha256')
            if not isinstance(request_sha, str) or not SHA.fullmatch(request_sha):
                raise ValueError(f'{run_label}: {label} request SHA-256 is missing or malformed')
            requests.add(request_sha)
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
