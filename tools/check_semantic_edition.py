#!/usr/bin/env python3
"""Validate the versioned semantic edition, its execution ledger and pinned evidence.

Model-free by default.  The checker verifies schema and seam policy, the runtime
registration and dependency-lock cross-checks, and the hashes of evidence that is
present in the checkout. ``--checkpoint`` additionally re-hashes the small official
reference files and checkpoint metadata; the 48-shard byte check remains the
installed admission's job.

The semantic edition is immutable with respect to execution changes.  Adopted arms
and performance series live in the separate, append-only execution ledger, so an
identity-preserving rebuild never changes the semantic-edition hash.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import bridge_evidence  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v5.json'

KINDS = {'exact', 'specified', 'bounded', 'distributional', 'invariant', 'compatibility'}
COMPARISON = {
    'exact': {'bit-exact'},
    'specified': {'bit-exact', 'source-conformance'},
    'bounded': {'within-predeclared-tolerance'},
    'distributional': {'statistical'},
    'invariant': {'property'},
    'compatibility': {'pinned-execution'},
}
PROVIDERS = {'official-checkpoint', 'official-reference', 'official-format', 'official-derived-oracle'}
COMPAT_PROVIDERS = {'pinned-execution'}
TRIGGER_IDS = {
    'official-checkpoint-revision',
    'official-reference-revision',
    'official-deepinfer-semantics',
    'recipe-contract',
    'official-api-semantics',
}
REQUIRED_NON_TRIGGERS = {'mlx-version', 'mlx-metal-version', 'mlx-lm-revision', 'omlx-version', 'omlx-overlay'}
EXECUTION_TRIGGER_TOKENS = ('mlx', 'omlx', 'overlay', 'native-kernel', 'compiler', 'performance')
GAP_STATUSES = {'open', 'closed', 'waived'}
ADOPTION_PERFORMANCE_KEYS = {
    'primary_metric',
    'long_context_check',
    'repetitions',
    'minimum_effect',
    'guardrails',
    'single_change_design',
    'combined_design',
    'no_measurable_gain',
    'rebaseline',
}
# baseline-adoption-v5 retires the mandatory measurement design: upstream
# tracking is the adoption reason, the bridge is diagnostic and the local smoke
# is anomaly-only. The policy still has to state the design, the smoke and the
# combined verification it does require.
ADOPTION_PERFORMANCE_V5_KEYS = {
    'primary_metric',
    'long_context_check',
    'guardrails',
    'single_change_design',
    'combined_design',
    'statistic',
    'bridge_order',
    'adoption_reason',
    'verification',
    'smoke',
    'diagnostic_measurement',
    'upstream_wait',
}
SHA = re.compile(r'^[0-9a-f]{64}$')
REV = re.compile(r'^[0-9a-f]{40}$')
EDITION = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)+$')


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


GATE_RESULT_SCHEMA = 'ds41f.gate-result.v1'


def derive_gate_verdict(document: Any) -> bool | None:
    """Derive a gate verdict from a raw result document.

    Accepted shapes are a boolean top-level ``ok``, a ``status`` of PASS/FAIL (or
    OK), or a ``gates`` mapping of booleans.  Anything else is not a gate result.
    """
    if not isinstance(document, dict):
        return None
    ok = document.get('ok')
    if isinstance(ok, bool):
        return ok
    status = document.get('status')
    if isinstance(status, str):
        normalized = status.strip().upper()
        if normalized in {'PASS', 'OK'}:
            return True
        if normalized == 'FAIL':
            return False
    gates = document.get('gates')
    if isinstance(gates, dict) and gates and all(isinstance(value, bool) for value in gates.values()):
        return all(gates.values())
    return None
ADMISSION_SCHEMA = 'ds41f.admission-record.v1'


def derive_gate_status(document: Any) -> str | None:
    """Derive pass/fail/not_run from a gate result document."""
    if not isinstance(document, dict):
        return None
    status = document.get('status')
    if isinstance(status, str):
        normalized = status.strip().upper()
        if normalized in {'PASS', 'OK'}:
            return 'pass'
        if normalized == 'FAIL':
            return 'fail'
        if normalized in {'NOT_RUN', 'SKIP', 'SKIPPED'}:
            return 'not_run'
    ok = document.get('ok')
    if isinstance(ok, bool):
        return 'pass' if ok else 'fail'
    gates = document.get('gates')
    if isinstance(gates, dict) and gates and all(isinstance(value, bool) for value in gates.values()):
        return 'pass' if all(gates.values()) else 'fail'
    return None


def gate_result_errors(
    document: Any,
    *,
    seam: str,
    gate: str,
    semantic_edition: str,
    edition_sha256: str,
    identity_sha256: str,
    wheel_sha256: str,
) -> list[str]:
    """Validate the normalized gate-result envelope written at gate run time."""
    if not isinstance(document, dict):
        return ['gate result is not an object']
    problems: list[str] = []
    if document.get('schema') != GATE_RESULT_SCHEMA:
        problems.append('gate result schema is not ds41f.gate-result.v1')
    if document.get('seam') != seam:
        problems.append(f'gate result is for seam {document.get("seam")!r}, not {seam!r}')
    if document.get('gate') != gate:
        problems.append(f'gate result is for gate {document.get("gate")!r}, not {gate!r}')
    if document.get('semantic_edition') != semantic_edition:
        problems.append('gate result semantic_edition differs')
    if document.get('semantic_edition_sha256') != edition_sha256:
        problems.append('gate result semantic_edition_sha256 differs')
    if document.get('execution_identity_sha256') != identity_sha256:
        problems.append('gate result execution identity differs')
    if document.get('execution_wheel_sha256') != wheel_sha256:
        problems.append('gate result execution wheel differs')
    if not isinstance(document.get('ok'), bool):
        problems.append('gate result ok must be boolean')
    status = document.get('status')
    if status is not None and status not in {'pass', 'fail', 'not_run'}:
        problems.append('gate result status must be pass, fail or not_run')
    if not str(document.get('tool', '')).strip():
        problems.append('gate result tool is missing')
    return problems


def ledger_path(edition: dict[str, Any], edition_file: str | Path) -> Path:
    relative = edition.get('execution_ledger')
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError('edition.execution_ledger is missing')
    ledger = Path(relative)
    return ledger if ledger.is_absolute() else (Path(edition_file).resolve().parent / ledger)


def _require_sha(problems: list[str], value: Any, label: str) -> None:
    if not isinstance(value, str) or not SHA.fullmatch(value):
        problems.append(f'{label}: expected 64-hex sha256')


def _require_rev(problems: list[str], value: Any, label: str) -> None:
    if not isinstance(value, str) or not REV.fullmatch(value):
        problems.append(f'{label}: expected 40-hex revision')


def expand_seams(edition: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """All seam ids, including the fixture-family members."""
    seams: dict[str, dict[str, Any]] = {}
    for seam in edition.get('seams', []):
        if isinstance(seam, dict) and seam.get('id'):
            seams[seam['id']] = seam
    family = edition.get('fixture_family', {})
    for member in family.get('members', []) if isinstance(family, dict) else []:
        if isinstance(member, dict) and member.get('id'):
            seams[member['id']] = {
                'id': member['id'],
                'kind': family.get('kind', 'bounded'),
                'required_for_conformance': bool(member.get('required_for_conformance')),
                'fixture': member.get('fixture'),
                'consumer': member.get('consumer'),
                'gate': member.get('gate') or member.get('consumer') or member['id'],
                'gate_command': member.get('gate_command'),
                'gate_result_schema': member.get('gate_result_schema'),
                'execution_source': member.get('execution_source'),
                'expected_testcases': member.get('expected_testcases'),
                'fixture_sha256': member.get('fixture_sha256'),
                'consumer_sha256': member.get('consumer_sha256'),
                'checkpoint': member.get('checkpoint'),
            }
    return seams


def _validate_seam(seam: dict[str, Any], problems: list[str]) -> None:
    sid = seam.get('id')
    if not isinstance(sid, str) or not sid:
        problems.append('seam without id')
        return
    kind = seam.get('kind')
    if kind not in KINDS:
        problems.append(f'{sid}: unknown kind {kind!r}')
        return
    if not isinstance(seam.get('required_for_conformance'), bool):
        problems.append(f'{sid}: required_for_conformance must be boolean')
    if not str(seam.get('gate', '')).strip():
        problems.append(f'{sid}: gate id is missing')
    command = seam.get('gate_command')
    if command is not None and (not isinstance(command, str) or '{result}' not in command):
        problems.append(f'{sid}: gate_command must be a template containing {{result}}')
    if seam.get('required_for_conformance'):
        if not isinstance(command, str) or '{result}' not in command:
            problems.append(f'{sid}: a required seam needs a gate_command with {{result}}')
        if not str(seam.get('gate_result_schema', '')).strip():
            problems.append(f'{sid}: a required seam needs a gate_result_schema')
        expected = seam.get('expected_testcases')
        if seam.get('gate_node'):
            if (not isinstance(expected, list) or not expected
                    or not all(isinstance(name, str) and name.strip() for name in expected)):
                problems.append(f'{sid}: a pytest seam needs expected_testcases')
            elif len(set(expected)) != len(expected):
                problems.append(f'{sid}: expected_testcases contains duplicates')
    oracle = seam.get('oracle') or {}
    provider = oracle.get('provider')
    allowed = COMPAT_PROVIDERS if kind == 'compatibility' else PROVIDERS
    if provider not in allowed:
        problems.append(f'{sid}: oracle provider {provider!r} is not admissible for kind {kind}')
    if provider in COMPAT_PROVIDERS and kind != 'compatibility':
        problems.append(f'{sid}: a pinned-execution oracle is only admissible for a compatibility seam')
    if not str(oracle.get('reference', '')).strip():
        problems.append(f'{sid}: empty oracle reference')
    if seam.get('comparison') not in COMPARISON[kind]:
        problems.append(f'{sid}: comparison {seam.get("comparison")!r} is not admissible for kind {kind}')
    evidence = seam.get('evidence')
    if not isinstance(evidence, list) or not evidence:
        problems.append(f'{sid}: evidence must be a non-empty list')
    non_claims = seam.get('non_claims')
    if not isinstance(non_claims, list) or not non_claims:
        problems.append(f'{sid}: non_claims must be a non-empty list')
    if kind == 'invariant' and not str(seam.get('property', '')).strip():
        problems.append(f'{sid}: invariant seam needs a property')
    if kind == 'distributional' and not str(seam.get('test', '')).strip():
        problems.append(f'{sid}: distributional seam needs a test')
    if kind == 'compatibility':
        if seam.get('required_for_conformance') is not False:
            problems.append(f'{sid}: compatibility seams are never required for conformance')
        if not seam.get('pinned_behavior'):
            problems.append(f'{sid}: compatibility seam needs pinned_behavior')


def _validate_adoption_policy(policy: Any, problems: list[str]) -> None:
    if not isinstance(policy, dict):
        problems.append('adoption_policy must be an object')
        return
    version = str(policy.get('version', '')).strip()
    if not version:
        problems.append('adoption_policy.version is missing')
    correctness = policy.get('correctness') or {}
    if not isinstance(correctness, dict) or not str(correctness.get('rule', '')).strip():
        problems.append('adoption_policy.correctness.rule is missing')
    performance = policy.get('performance') or {}
    if not isinstance(performance, dict):
        problems.append('adoption_policy.performance must be an object')
        return
    upstream_tracking = version == 'baseline-adoption-v5'
    required = ADOPTION_PERFORMANCE_V5_KEYS if upstream_tracking else ADOPTION_PERFORMANCE_KEYS
    missing = required - set(performance)
    if missing:
        problems.append(f'adoption_policy.performance is missing {sorted(missing)}')
    guardrails = performance.get('guardrails') or {}
    if not isinstance(guardrails, dict) or not guardrails:
        problems.append('adoption_policy.performance.guardrails is missing')
    if upstream_tracking:
        if not str(performance.get('adoption_reason', '')).strip():
            problems.append('adoption_policy.performance.adoption_reason is missing')
        if not str(performance.get('smoke', '')).strip():
            problems.append('adoption_policy.performance.smoke is missing')
        verification = performance.get('verification') or {}
        if not isinstance(verification, dict) or not all(
                str(verification.get(key, '')).strip() for key in ('per_change', 'combined')):
            problems.append('adoption_policy.performance.verification must describe per_change and combined checks')
    elif not str(performance.get('minimum_effect', '')).strip():
        problems.append('adoption_policy.performance.minimum_effect is missing')


def _oracle_revision_problems(edition: dict[str, Any], root: Path) -> list[str]:
    revision = edition.get('oracle_revision')
    if revision is None:
        return []
    if not isinstance(revision, dict):
        return ['oracle_revision must be an object']
    problems: list[str] = []
    prior = revision.get('prior_edition') or {}
    path = prior.get('path')
    if not isinstance(path, str):
        problems.append('oracle revision prior edition path is missing')
    else:
        prior_path = root / path
        if not prior_path.exists():
            problems.append(f'oracle revision prior edition is missing: {path}')
        elif sha256_file(prior_path) != prior.get('sha256'):
            problems.append('oracle revision prior edition hash differs')
    git_revision = prior.get('revision')
    if not isinstance(git_revision, str) or not re.fullmatch(r'[0-9a-f]{40}', git_revision):
        problems.append('oracle revision prior edition Git revision must be 40-hex')
    for key in ('old_fixture_sha256', 'new_fixture_sha256'):
        if not isinstance(revision.get(key), str) or not SHA.fullmatch(revision[key]):
            problems.append(f'oracle revision {key} must be 64-hex')
    member = next((row for row in edition.get('fixture_family', {}).get('members', [])
                   if row.get('id') == revision.get('fixture')), None)
    if member is None:
        problems.append('oracle revision fixture member is missing')
    elif member.get('fixture_sha256') != revision.get('new_fixture_sha256'):
        problems.append('oracle revision new fixture hash differs from the member')
    return problems


def validate_edition(edition: dict[str, Any], root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    if edition.get('schema') != 'ds41f.semantic-edition.v1':
        problems.append('unexpected schema')
    if not isinstance(edition.get('edition'), str) or not EDITION.fullmatch(edition['edition']):
        problems.append('edition id must be lower-kebab-case')
    if edition.get('status') not in {'current', 'superseded'}:
        problems.append('status must be current or superseded')
    owner = edition.get('owner')
    if not isinstance(owner, str) or not (root / owner).exists():
        problems.append('owner document is missing')
    if not isinstance(edition.get('execution_ledger'), str) or not edition['execution_ledger'].strip():
        problems.append('execution_ledger pointer is missing')
    for mutable in ('execution_edition', 'performance_reference'):
        if mutable in edition:
            problems.append(f'{mutable} is mutable execution data; move it to the execution ledger')

    authorities = edition.get('authorities') or {}
    for key in ('model_data', 'model_semantics', 'recipe_contract', 'execution_architecture', 'protocol_semantics'):
        if key not in authorities:
            problems.append(f'authorities.{key} is missing')
    model_data = authorities.get('model_data') or {}
    if not isinstance(model_data, dict):
        problems.append('authorities.model_data must be an object')
        model_data = {}
    _require_rev(problems, model_data.get('revision'), 'authorities.model_data.revision')
    _require_sha(problems, model_data.get('inventory_sha256'), 'authorities.model_data.inventory_sha256')
    if model_data.get('shard_count') != 48:
        problems.append('authorities.model_data.shard_count must be 48')
    metadata = model_data.get('metadata') or {}
    for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json'):
        _require_sha(problems, metadata.get(name), f'authorities.model_data.metadata.{name}')

    semantics = authorities.get('model_semantics') or {}
    if not isinstance(semantics, dict):
        problems.append('authorities.model_semantics must be an object')
        semantics = {}
    files = semantics.get('files') or {}
    for name in ('inference/model.py', 'inference/kernel.py', 'inference/generate.py', 'inference/engram.py'):
        _require_sha(problems, files.get(name), f'authorities.model_semantics.files.{name}')
    lineage = (semantics.get('lineage') or {}).get('original_flash') or {}
    if files.get('inference/model.py') == lineage.get('inference/model.py'):
        problems.append('model_semantics must not reuse the original-Flash model.py as the 1017 authority')
    _require_rev(problems, lineage.get('revision'), 'authorities.model_semantics.lineage.original_flash.revision')

    contract = edition.get('numerical_contract') or {}
    if not isinstance(contract, dict):
        problems.append('numerical_contract must be an object')
        contract = {}
    if not isinstance(contract.get('profile'), str) or not contract['profile']:
        problems.append('numerical_contract.profile is missing')
    if contract.get('checkpoint_variant') != model_data.get('checkpoint_variant'):
        problems.append('numerical_contract.checkpoint_variant must match model_data')

    delta = edition.get('reference_delta')
    if not isinstance(delta, list) or not delta:
        problems.append('reference_delta must be non-empty')
        delta = []
    delta_ids: set[str] = set()
    for item in delta:
        if not isinstance(item, dict):
            problems.append('reference_delta entry must be an object')
            continue
        if not item.get('id'):
            problems.append('reference_delta entry without id')
            continue
        delta_ids.add(item['id'])
        for key in ('file', 'function', 'effect', 'gate'):
            if not str(item.get(key, '')).strip():
                problems.append(f"reference_delta.{item['id']}: {key} is missing")

    seams = edition.get('seams')
    if not isinstance(seams, list) or not seams:
        problems.append('seams must be a non-empty list')
        seams = []
    seen: set[str] = set()
    for seam in seams:
        if not isinstance(seam, dict):
            problems.append('seam entry must be an object')
            continue
        sid = seam.get('id')
        if sid in seen:
            problems.append(f'duplicate seam {sid}')
        seen.add(sid)
        _validate_seam(seam, problems)
    for item in delta:
        if item.get('gate') not in seen:
            problems.append(f"reference_delta.{item.get('id')}: gate {item.get('gate')!r} is not a seam")

    family = edition.get('fixture_family')
    if not isinstance(family, dict) or not isinstance(family.get('members'), list) or not family['members']:
        problems.append('fixture_family.members must be a non-empty list')
        family = {'members': []}
    for member in family['members']:
        if not isinstance(member, dict):
            problems.append('fixture member must be an object')
            continue
        mid = member.get('id')
        if not isinstance(mid, str) or not mid.startswith('fixture:'):
            problems.append('fixture member id must start with fixture:')
            continue
        if mid in seen:
            problems.append(f'duplicate seam {mid}')
        seen.add(mid)
        _require_sha(problems, member.get('fixture_sha256'), f'{mid}.fixture_sha256')
        if member.get('delta_impact') not in {'none', 'source-span-only', 'operation-affected'}:
            problems.append(f'{mid}: unknown delta_impact')
        if not isinstance(member.get('required_for_conformance'), bool):
            problems.append(f'{mid}: required_for_conformance must be boolean')
        if not str(member.get('gate', '')).strip():
            problems.append(f'{mid}: gate id is missing')
        command = member.get('gate_command')
        if command is not None and (not isinstance(command, str) or '{result}' not in command):
            problems.append(f'{mid}: gate_command must be a template containing {{result}}')
        if member.get('required_for_conformance'):
            if not isinstance(command, str) or '{result}' not in command:
                problems.append(f'{mid}: a required fixture needs a gate_command with {{result}}')
            if not str(member.get('gate_result_schema', '')).strip():
                problems.append(f'{mid}: a required fixture needs a gate_result_schema')
        if member.get('delta_impact') == 'operation-affected':
            if member.get('required_for_conformance'):
                problems.append(f'{mid}: an operation-affected fixture cannot be required as-is')
            if not member.get('covered_by'):
                problems.append(f'{mid}: operation-affected fixture needs covered_by')
        for tool in ('recorder', 'consumer'):
            if member.get(tool) and not (root / member[tool]).exists():
                problems.append(f'{mid}: {tool} {member[tool]} does not exist')
        if member.get('recorder'):
            _require_sha(problems, member.get('recorder_sha256'), f'{mid}.recorder_sha256')
        if member.get('consumer'):
            _require_sha(problems, member.get('consumer_sha256'), f'{mid}.consumer_sha256')

    gaps = edition.get('coverage_gaps')
    if not isinstance(gaps, list):
        problems.append('coverage_gaps must be a list')
    else:
        for gap in gaps:
            if not isinstance(gap, dict):
                problems.append('coverage_gaps entry must be an object')
                continue
            if gap.get('status') not in GAP_STATUSES:
                problems.append(f"coverage_gaps.{gap.get('id')}: status must be open, closed or waived")
            for sid in gap.get('seams', []):
                if sid not in seen:
                    problems.append(f"coverage_gaps.{gap.get('id')}: unknown seam {sid}")
            for sid in gap.get('closed_by', []):
                if sid not in seen:
                    problems.append(f"coverage_gaps.{gap.get('id')}: unknown closed_by seam {sid}")
            if gap.get('status') == 'closed' and not gap.get('closed_by'):
                problems.append(f"coverage_gaps.{gap.get('id')}: a closed gap needs closed_by")

    expanded = expand_seams(edition)
    for spec in contract.get('specified_arithmetic', []):
        if not isinstance(spec, dict):
            problems.append('specified_arithmetic entry must be an object')
            continue
        sid = spec.get('seam')
        if sid not in expanded:
            problems.append(f"specified_arithmetic.{spec.get('name')}: seam {sid!r} is not a seam")
        elif expanded[sid].get('kind') != 'specified':
            problems.append(f"specified_arithmetic.{spec.get('name')}: seam {sid!r} is not specified")
        elif not expanded[sid].get('required_for_conformance'):
            problems.append(f"specified_arithmetic.{spec.get('name')}: seam {sid!r} is not required")

    triggers = edition.get('change_triggers')
    if not isinstance(triggers, list) or not triggers:
        problems.append('change_triggers must be non-empty')
    else:
        for trigger in triggers:
            if not isinstance(trigger, dict):
                problems.append('change trigger must be an object')
                continue
            tid = trigger.get('id')
            if tid not in TRIGGER_IDS:
                problems.append(f'change trigger {tid!r} is not an official authority event')
            if any(token in str(trigger.get('description', '')).lower() for token in EXECUTION_TRIGGER_TOKENS):
                problems.append(f'change trigger {tid!r} describes an execution change')

    non_triggers = set(edition.get('non_triggers') or [])
    missing = REQUIRED_NON_TRIGGERS - non_triggers
    if missing:
        problems.append(f'non_triggers is missing {sorted(missing)}')

    _validate_adoption_policy(edition.get('adoption_policy'), problems)
    if not edition.get('non_claims'):
        problems.append('non_claims must be non-empty')

    problems.extend(_oracle_revision_problems(edition, root))
    return problems


BRIDGE_SCHEMA = 'ds41f.performance-bridge.v1'
BRIDGE_RUN_LABELS = bridge_evidence.RUN_LABELS
CONFORMANCE_SCHEMA = 'ds41f.semantic-conformance.v1'


def _bridge_json(problems: list[str], path: Path, label: str) -> dict[str, Any] | None:
    if not path.exists():
        problems.append(f'{label} is missing: {path}')
        return None
    try:
        document = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        problems.append(f'{label} is not readable JSON: {exc}')
        return None
    if not isinstance(document, dict):
        problems.append(f'{label} is not an object')
        return None
    return document


def _close(problems: list[str], label: str, actual: Any, expected: Any, tolerance: float = 0.001) -> None:
    try:
        matches = abs(float(actual) - float(expected)) <= tolerance
    except (TypeError, ValueError):
        matches = False
    if matches:
        return
    problems.append(f'{label} differs from the bridge receipt ({actual!r} vs {expected!r})')


ARM_PAYLOAD_FIELDS = ('identity_sha256', 'wheel_sha256', 'execution_manifest_sha256',
                     'source_commit', 'mlx', 'mlx_metal', 'mlx_lm', 'omlx',
                     'omlx_wheel_sha256', 'omlx_head_sha256', 'overlays',
                     'checkpoint_variant', 'numerical_profile')


def _ledger_diff_problems(previous: dict[str, Any], ledger: dict[str, Any]) -> list[str]:
    """The append-only rule: existing arms keep their payload; changes use a new arm."""
    problems: list[str] = []
    old_arms = {arm.get('id'): arm for arm in (previous.get('arms') or [])
                if isinstance(arm, dict) and isinstance(arm.get('id'), str)}
    new_arms = {arm.get('id'): arm for arm in (ledger.get('arms') or [])
                if isinstance(arm, dict) and isinstance(arm.get('id'), str)}
    for aid, old in old_arms.items():
        new = new_arms.get(aid)
        if new is None:
            problems.append(f'arm {aid} was removed; the ledger is append-only')
            continue
        for field in ARM_PAYLOAD_FIELDS:
            if old.get(field) != new.get(field):
                problems.append(f'arm {aid} changed {field}; register a new arm instead')
    for label, document in (('previous', previous), ('current', ledger)):
        ids = [entry.get('id') for entry in (document.get('performance_series') or [])
               if isinstance(entry, dict)]
        if len(ids) != len(set(ids)):
            problems.append(f'{label} performance_series ids are not unique')
    old_series = {entry.get('id'): entry for entry in (previous.get('performance_series') or [])
                  if isinstance(entry, dict) and isinstance(entry.get('id'), str)}
    new_series = {entry.get('id'): entry for entry in (ledger.get('performance_series') or [])
                  if isinstance(entry, dict) and isinstance(entry.get('id'), str)}
    for series_id, old in old_series.items():
        if series_id not in new_series:
            problems.append(f'performance series {series_id} was removed; series are append-only')
        elif new_series[series_id] != old:
            problems.append(f'performance series {series_id} changed; series are append-only')
    return problems


def _previous_ledger_problems(previous: Any) -> list[str]:
    """A supplied previous ledger must be a real ledger, not a skipped check."""
    if not isinstance(previous, dict):
        return ['previous ledger is not an object']
    problems: list[str] = []
    if previous.get('schema') != 'ds41f.execution-ledger.v1':
        problems.append('previous ledger has an unexpected schema')
    if not str(previous.get('edition', '')).strip():
        problems.append('previous ledger edition is missing')
    current = previous.get('current_arm')
    if not isinstance(current, str) or not current.strip():
        problems.append('previous ledger current_arm is missing')
    arms = previous.get('arms')
    if not isinstance(arms, list) or not arms:
        problems.append('previous ledger arms must be a non-empty list')
    else:
        ids = set()
        for index, arm in enumerate(arms):
            if not isinstance(arm, dict) or not isinstance(arm.get('id'), str) or not arm['id'].strip():
                problems.append(f'previous ledger arm {index} has no id')
                continue
            ids.add(arm['id'])
            if not isinstance(arm.get('status'), str) or not arm['status'].strip():
                problems.append(f'previous ledger arm {arm["id"]} has no status')
        if isinstance(current, str) and current.strip() and current not in ids:
            problems.append('previous ledger current_arm does not name an arm')
    return problems


def _h5_adoption_problems(ledger: dict[str, Any], edition: dict[str, Any],
                          edition_sha256: str | None,
                          previous_ledger: dict[str, Any] | None,
                          root: Path) -> list[str]:
    """H5 adoption: upstream tracking, combined verification and an anomaly smoke."""
    problems: list[str] = []
    if edition_sha256 is None:
        return ['a new adoption needs the current edition hash']
    if not isinstance(previous_ledger, dict):
        return ['a new adoption needs a previous ledger']
    adoption = ledger.get('adoption')
    if not isinstance(adoption, dict):
        return ['an H5 adoption must record adoption evidence']
    if adoption.get('policy') != 'baseline-adoption-v5':
        problems.append('an H5 adoption policy must be baseline-adoption-v5')
    if adoption.get('reason') != 'upstream-tracking':
        problems.append('an H5 adoption reason must be upstream-tracking')
    upstream = adoption.get('upstream') or {}
    if not isinstance(upstream, dict) or not re.fullmatch(
            r'[0-9a-f]{40}', str(upstream.get('commit', ''))):
        problems.append('an H5 adoption needs a pinned upstream 40-hex commit')
    current = ledger.get('current_arm')
    arms = {arm.get('id'): arm for arm in (ledger.get('arms') or []) if isinstance(arm, dict)}
    new_arm = arms.get(current)
    if not isinstance(new_arm, dict) or new_arm.get('status') != 'current':
        problems.append('an H5 adoption current arm is missing or not current')
    previous_current = previous_ledger.get('current_arm')
    if not previous_current or previous_current not in arms:
        problems.append('an H5 adoption must retain the previous current arm')
    verification = adoption.get('verification') or {}
    required = {'1017-mtp', 'index', 'conformance', 'identity', 'wheel-install', 'seams'}
    checks = {str(item) for item in (verification.get('checks') or [])}
    if not required.issubset(checks):
        problems.append('an H5 adoption verification must include the combined checks')
    conformance_rel = str(verification.get('conformance_receipt', '')).strip()
    conformance_digest = str(verification.get('conformance_receipt_sha256', '')).strip()
    if not conformance_rel or not conformance_digest:
        problems.append('an H5 adoption needs a conformance receipt and hash')
    else:
        _require_sha(problems, conformance_digest, 'H5 adoption conformance receipt')
        conformance_path = Path(conformance_rel)
        if not conformance_path.is_absolute():
            conformance_path = root / conformance_path
        conformance = _bridge_json(problems, conformance_path, 'H5 adoption conformance receipt')
        if conformance is not None:
            if sha256_file(conformance_path) != conformance_digest:
                problems.append('H5 adoption conformance receipt hash differs')
            if conformance.get('schema') != CONFORMANCE_SCHEMA:
                problems.append('H5 adoption conformance receipt has an unexpected schema')
            if conformance.get('semantic_edition') != edition.get('edition'):
                problems.append('H5 adoption conformance receipt edition differs')
            if conformance.get('semantic_edition_sha256') != edition_sha256:
                problems.append('H5 adoption conformance receipt edition hash differs')
            if conformance.get('verdict') != 'conforms':
                problems.append('H5 adoption conformance receipt is not conforms')
            for key in ('adoption_eligible', 'evidence_verified', 'coverage_complete'):
                if conformance.get(key) is not True:
                    problems.append(f'H5 adoption conformance receipt {key} is not true')
            execution = conformance.get('execution') or {}
            if execution.get('name') != current:
                problems.append('H5 adoption conformance execution name differs from the current arm')
            if isinstance(new_arm, dict):
                if execution.get('wheel_sha256') != new_arm.get('wheel_sha256'):
                    problems.append('H5 adoption conformance wheel differs from the current arm')
                if execution.get('identity_sha256') != new_arm.get('identity_sha256'):
                    problems.append('H5 adoption conformance identity differs from the current arm')
    smoke = adoption.get('smoke') or {}
    smoke_rel = str(smoke.get('receipt', '')).strip()
    smoke_digest = str(smoke.get('sha256', '')).strip()
    if not smoke_rel or not smoke_digest:
        problems.append('an H5 adoption needs a smoke receipt and hash')
    else:
        _require_sha(problems, smoke_digest, 'H5 adoption smoke receipt')
        smoke_path = Path(smoke_rel)
        if not smoke_path.is_absolute():
            smoke_path = root / smoke_path
        smoke_document = _bridge_json(problems, smoke_path, 'H5 adoption smoke receipt')
        if smoke_document is not None:
            if sha256_file(smoke_path) != smoke_digest:
                problems.append('H5 adoption smoke receipt hash differs')
            if smoke_document.get('status') != 'PASS':
                problems.append('H5 adoption smoke receipt is not PASS')
            cases = smoke_document.get('cases') or {}
            for label in ('8192-cold', '32768-cold'):
                case = cases.get(label)
                if not isinstance(case, dict):
                    problems.append(f'H5 adoption smoke is missing {label}')
                    continue
                trace = case.get('trace') or {}
                if trace.get('cached_tokens') != 0:
                    problems.append(f'H5 adoption smoke {label} is not cache-cold')
            if isinstance(new_arm, dict):
                identity = (smoke_document.get('identity') or {}).get('identity_sha256')
                if identity != new_arm.get('identity_sha256'):
                    problems.append('H5 adoption smoke identity differs from the current arm')
    return problems


def _adoption_transition_problems(ledger: dict[str, Any], edition: dict[str, Any],
                                  edition_sha256: str | None,
                                  previous_ledger: dict[str, Any] | None,
                                  root: Path) -> list[str]:
    """A change of current_arm is a new adoption and needs current-edition evidence."""
    if edition.get('adoption_policy', {}).get('version') == 'baseline-adoption-v5':
        return _h5_adoption_problems(ledger, edition, edition_sha256, previous_ledger, root)
    problems: list[str] = []
    if edition_sha256 is None:
        return ['a new adoption needs the current edition hash']
    bridge = ledger.get('bridge')
    if not isinstance(bridge, dict) or bridge.get('status') != 'measured':
        return ['a new adoption must record a measured bridge']
    measured = bridge.get('measured')
    if not isinstance(measured, dict):
        return ['a new adoption must record a measured bridge']
    current = ledger.get('current_arm')
    if measured.get('decision') != 'adopted':
        problems.append('a new adoption must record an adopted bridge')
    if measured.get('adopted_arm') != current:
        problems.append('a new adoption must name the current arm as adopted_arm')
    if measured.get('semantic_edition_sha256') != edition_sha256:
        problems.append('a new adoption must use a bridge bound to the current edition')
    adopted = measured.get('adopted_arm')
    old_series = {entry.get('id') for entry in (previous_ledger.get('performance_series') or [])
                  if isinstance(entry, dict)}
    if not any(isinstance(entry, dict) and entry.get('arm') == adopted
               and entry.get('id') not in old_series
               for entry in (ledger.get('performance_series') or [])):
        problems.append('a new adoption must add a performance series for the adopted arm')
    control = measured.get('control_arm') or {}
    previous_current = previous_ledger.get('current_arm') if isinstance(previous_ledger, dict) else None
    if previous_current is None:
        problems.append('a new adoption needs a previous current_arm')
        return problems
    if control.get('id') != previous_current:
        problems.append('a new adoption must measure the previous current arm as the control')
    else:
        previous_arm = next((arm for arm in (previous_ledger.get('arms') or [])
                             if isinstance(arm, dict) and arm.get('id') == previous_current), None)
        if previous_arm is None:
            problems.append('the previous current arm is not in the previous ledger')
        else:
            if control.get('wheel_sha256') != previous_arm.get('wheel_sha256'):
                problems.append('the bridge control wheel differs from the previous current arm')
            if control.get('identity_sha256') != previous_arm.get('identity_sha256'):
                problems.append('the bridge control identity differs from the previous current arm')
    return problems


def _close_list(problems: list[str], label: str, actual: Any, expected: list[float],
                tolerance: float = 0.001) -> None:
    try:
        values = [float(value) for value in actual]
        matches = len(values) == len(expected) and all(
            abs(got - want) <= tolerance for got, want in zip(values, expected))
    except (TypeError, ValueError):
        matches = False
    if not matches:
        problems.append(f'{label} differs from the measured values')


def _guardrail_pair(problems: list[str], label: str, row: Any, *, peak: bool) -> bool | None:
    if not isinstance(row, dict):
        problems.append(f'measured bridge guardrail {label} is missing')
        return None
    try:
        a = [float(value) for value in row['A']]
        c = [float(value) for value in row['C']]
        deltas = [(cv / av - 1.0) * 100.0 for av, cv in zip(a, c)]
        median_delta = statistics.median(deltas)
        if peak:
            spread = None
            threshold = 1.0
        else:
            spread = (max(a) - min(a)) / statistics.median(a) * 100.0
            threshold = max(1.0, 2.0 * spread)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        problems.append(f'measured bridge guardrail {label} is not computable')
        return None
    _close_list(problems, f'measured bridge guardrail {label}.paired_deltas_pct',
                row.get('paired_deltas_pct'), deltas)
    _close(problems, f'measured bridge guardrail {label}.paired_median_delta_pct',
           row.get('paired_median_delta_pct'), median_delta)
    if spread is not None:
        _close(problems, f'measured bridge guardrail {label}.control_spread_pct',
               row.get('control_spread_pct'), spread)
    _close(problems, f'measured bridge guardrail {label}.threshold_pct',
           row.get('threshold_pct'), threshold)
    computed = median_delta <= threshold
    if row.get('pass') is not computed:
        problems.append(f'measured bridge guardrail {label} pass differs from the measured values')
    return computed


def _guardrails(problems: list[str], receipt: dict[str, Any], measured: dict[str, Any]) -> bool:
    guardrails = receipt.get('guardrails')
    if not isinstance(guardrails, dict) or not guardrails:
        problems.append('measured bridge receipt has no guardrails')
        return False
    computed = True
    for case_label, row in guardrails.items():
        if not isinstance(row, dict):
            problems.append(f'measured bridge guardrail {case_label} is missing')
            computed = False
            continue
        ttft = _guardrail_pair(problems, f'{case_label}.ttft', row.get('ttft'), peak=False)
        peak = _guardrail_pair(problems, f'{case_label}.peak_memory', row.get('peak_memory'), peak=True)
        computed = computed and ttft is True and peak is True
    if isinstance(measured.get('guardrails_pass'), bool) and measured['guardrails_pass'] is not computed:
        problems.append('measured bridge guardrails_pass differs from the measured values')
    return computed


def _primary_performance(problems: list[str], receipt: dict[str, Any], measured: dict[str, Any],
                         primary: dict[str, Any], guardrails_ok: bool) -> bool | None:
    try:
        a = [float(value) for value in primary['A']]
        c = [float(value) for value in primary['C']]
        deltas = [(cv / av - 1.0) * 100.0 for av, cv in zip(a, c)]
        delta = statistics.median(deltas)
        spread = (max(a) - min(a)) / statistics.median(a) * 100.0
        threshold = max(1.0, 2.0 * spread)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        problems.append('measured bridge primary_8k is not computable')
        return None
    _close_list(problems, 'measured bridge primary_8k.paired_deltas_pct',
                primary.get('paired_deltas_pct'), deltas)
    _close(problems, 'measured bridge primary_8k.paired_median_delta_pct',
           primary.get('paired_median_delta_pct'), delta)
    _close(problems, 'measured bridge primary_8k.control_spread_pct',
           primary.get('control_spread_pct'), spread)
    _close(problems, 'measured bridge primary_8k.minimum_effect_pct',
           primary.get('minimum_effect_pct'), threshold)
    computed = bool(delta > threshold and guardrails_ok)
    if receipt.get('performance_pass') is not computed:
        problems.append('measured bridge receipt performance_pass differs from the measured values')
    if isinstance(measured.get('performance_pass'), bool) and measured['performance_pass'] is not computed:
        problems.append('measured bridge performance_pass differs from the measured values')
    return computed


def _preserved_edition(root: Path, digest: str) -> dict[str, Any] | None:
    """Return the archived edition whose file bytes hash to ``digest``."""
    directory = root / 'docs/semantic-edition/editions'
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob('*.json')):
        try:
            if sha256_file(path) != digest:
                continue
            document = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(document, dict):
            return document
    return None


BRIDGE_CASE_LABELS = bridge_evidence.CASE_LABELS
BRIDGE_LONG_CONTEXT = ['32768-cold', '131072-cold']


def _raw_value(document: dict[str, Any], label: str, key: str) -> float:
    for case in document['cases']:
        if case.get('label') == label:
            if key == 'rate':
                return len(case['trace']['canonical_generated']) / float(case['trace']['decode_s'])
            if key == 'ttft':
                return float(case['trace']['total_ttft_s'])
            if key == 'peak':
                return float(case['mlx_process_cumulative_peak_bytes'])
    raise KeyError(label)


def _raw_rate_metrics(a: list[float], c: list[float]) -> dict[str, Any]:
    deltas = [(cv / av - 1.0) * 100.0 for av, cv in zip(a, c)]
    median_a = statistics.median(a)
    spread = (max(a) - min(a)) / median_a * 100.0
    return {
        'A': a, 'C': c, 'A_median': median_a, 'A_min': min(a), 'A_max': max(a),
        'C_median': statistics.median(c), 'C_min': min(c), 'C_max': max(c),
        'paired_deltas_pct': deltas, 'paired_median_delta_pct': statistics.median(deltas),
        'difference_of_medians_pct': (statistics.median(c) / median_a - 1.0) * 100.0,
        'control_spread_pct': spread, 'minimum_effect_pct': max(1.0, 2.0 * spread),
    }


def _raw_guardrail_metrics(a: list[float], c: list[float], *, peak: bool) -> dict[str, Any]:
    deltas = [(cv / av - 1.0) * 100.0 for av, cv in zip(a, c)]
    median_delta = statistics.median(deltas)
    if peak:
        spread = None
        threshold = 1.0
    else:
        spread = (max(a) - min(a)) / statistics.median(a) * 100.0
        threshold = max(1.0, 2.0 * spread)
    return {'A': a, 'C': c, 'paired_deltas_pct': deltas,
            'paired_median_delta_pct': median_delta, 'control_spread_pct': spread,
            'threshold_pct': threshold, 'pass': median_delta <= threshold}


def _raw_bridge_evidence(problems: list[str], receipt: dict[str, Any], receipt_path: Path,
                         measured: dict[str, Any], root: Path) -> None:
    """Regenerate every case, guardrail and verdict from the hash-verified raw runs."""
    base = receipt_path.parent
    installation = receipt.get('installation_wheels')
    if not isinstance(installation, dict) or not installation.get('path') \
            or not installation.get('sha256'):
        problems.append('measured bridge receipt installation_wheels is missing')
        record = None
    else:
        record_path = Path(installation['path'])
        if not record_path.is_absolute():
            record_path = root / record_path
        if not record_path.exists() or sha256_file(record_path) != installation['sha256']:
            problems.append('measured bridge installation record is missing or differs')
            record = None
        else:
            record = json.loads(record_path.read_text())
            if not isinstance(record, dict) or record.get('schema') != 'ds41f.bridge-installation-wheels.v1':
                problems.append('measured bridge installation record has an unexpected schema')
                record = None
    raw = receipt.get('raw_bundle')
    if not isinstance(raw, dict) or not raw.get('path') or not raw.get('sha256'):
        problems.append('measured bridge receipt raw_bundle is missing')
        return
    manifest_path = Path(raw['path'])
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    if not manifest_path.exists() or sha256_file(manifest_path) != raw['sha256']:
        problems.append('measured bridge raw manifest is missing or differs')
        return
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get('schema') != 'ds41f.performance-bridge-raw.v1':
        problems.append('measured bridge raw manifest has an unexpected schema')
        return
    try:
        bridge_evidence.validate_order({entry['label']: entry['end_utc']
                                        for entry in manifest.get('runs') or []})
    except (KeyError, TypeError, ValueError) as exc:
        problems.append(f'measured bridge raw manifest: {exc}')
    receipt_runs = {run.get('label'): run for run in (receipt.get('runs') or [])
                    if isinstance(run, dict)}
    documents = {}
    for entry in manifest.get('runs') or []:
        label = entry.get('label')
        gzip_path = manifest_path.parent / str(entry.get('file', ''))
        if not gzip_path.exists() or sha256_file(gzip_path) != entry.get('gzip_sha256'):
            problems.append(f'raw run {label} gzip is missing or differs')
            continue
        data = gzip.decompress(gzip_path.read_bytes())
        if hashlib.sha256(data).hexdigest() != entry.get('json_sha256'):
            problems.append(f'raw run {label} bytes differ from the manifest')
            continue
        document = json.loads(data)
        documents[label] = document
        arm = 'A' if str(label).startswith('A') else 'C'
        record_entry = None
        if record is not None:
            record_entry = (record.get('arms') or {}).get(arm.lower())
        try:
            bridge_evidence.validate_run(document, arm,
                                         str((record_entry or {}).get('venv', '')),
                                         record_entry, entry.get('json_sha256'))
        except ValueError as exc:
            problems.append(f'raw run {label}: {exc}')
        run = receipt_runs.get(label)
        if run is None or run.get('sha256') != entry.get('json_sha256'):
            problems.append(f'raw run {label} differs from the receipt run hash')
        if run is not None and run.get('identity_sha256') != document['identity']['identity_sha256']:
            problems.append(f'raw run {label} identity differs from the receipt')
    if set(documents) != set(BRIDGE_RUN_LABELS):
        problems.append('raw bundle does not contain the six bridge runs')
        return
    try:
        bridge_evidence.validate_set(documents)
    except ValueError as exc:
        problems.append(f'measured bridge run set: {exc}')
    if record is not None:
        for arm_key, labels in (('a', ['A1', 'A2', 'A3']), ('c', ['C1', 'C2', 'C3'])):
            entry = (record.get('arms') or {}).get(arm_key)
            if not isinstance(entry, dict):
                problems.append(f'installation record arm {arm_key} is missing')
                continue
            arm = receipt.get('arms', {}).get(arm_key) if isinstance(receipt.get('arms'), dict) else None
            if not isinstance(arm, dict):
                continue
            if entry.get('wheel_sha256') != arm.get('wheel_sha256'):
                problems.append(f'installation record arm {arm_key} wheel differs from the receipt')
            if entry.get('identity_sha256') is not None \
                    and entry.get('identity_sha256') != arm.get('identity_sha256'):
                problems.append(f'installation record arm {arm_key} identity differs from the receipt')
            if entry.get('run_sha256') is not None \
                    and entry.get('run_sha256') != [receipt_runs[label].get('sha256') for label in labels]:
                problems.append(f'installation record arm {arm_key} run hashes differ from the receipt')
            installed = str(entry.get('installed_module', ''))
            venv = str(entry.get('venv', '')).rstrip('/') + '/'
            if not installed.startswith(venv):
                problems.append(f'installation record arm {arm_key} module is not under its venv')
            for label in labels:
                if documents[label].get('installed_module') != installed:
                    problems.append(f'raw run {label} installed module differs from the installation record')
    cases = receipt.get('cases')
    if not isinstance(cases, dict) or set(cases) != set(BRIDGE_CASE_LABELS):
        problems.append('measured bridge receipt must contain the seven required cases')
        return
    computed_cases = {}
    for label in BRIDGE_CASE_LABELS:
        a = [_raw_value(documents[f'A{index}'], label, 'rate') for index in (1, 2, 3)]
        c = [_raw_value(documents[f'C{index}'], label, 'rate') for index in (1, 2, 3)]
        expected = _raw_rate_metrics(a, c)
        computed_cases[label] = expected
        block = cases.get(label)
        if not isinstance(block, dict):
            problems.append(f'measured bridge receipt case {label} is missing')
            continue
        _close_list(problems, f'measured bridge case {label}.A', block.get('A'), expected['A'])
        _close_list(problems, f'measured bridge case {label}.C', block.get('C'), expected['C'])
        _close_list(problems, f'measured bridge case {label}.paired_deltas_pct',
                    block.get('paired_deltas_pct'), expected['paired_deltas_pct'])
        for key in ('A_median', 'A_min', 'A_max', 'C_median', 'C_min', 'C_max',
                    'paired_median_delta_pct', 'difference_of_medians_pct',
                    'control_spread_pct', 'minimum_effect_pct'):
            _close(problems, f'measured bridge case {label}.{key}', block.get(key), expected[key])
    guardrails = receipt.get('guardrails')
    if not isinstance(guardrails, dict) or set(guardrails) != set(BRIDGE_CASE_LABELS):
        problems.append('measured bridge receipt must contain guardrails for all seven cases')
        guardrails_ok = False
    else:
        guardrails_ok = True
        for label in BRIDGE_CASE_LABELS:
            row = guardrails.get(label)
            if not isinstance(row, dict):
                problems.append(f'measured bridge guardrail {label} is missing')
                guardrails_ok = False
                continue
            for key, peak in (('ttft', False), ('peak_memory', True)):
                block = row.get(key)
                a = [_raw_value(documents[f'A{index}'], label, 'ttft' if not peak else 'peak')
                     for index in (1, 2, 3)]
                c = [_raw_value(documents[f'C{index}'], label, 'ttft' if not peak else 'peak')
                     for index in (1, 2, 3)]
                expected = _raw_guardrail_metrics(a, c, peak=peak)
                if not isinstance(block, dict):
                    problems.append(f'measured bridge guardrail {label}.{key} is missing')
                    guardrails_ok = False
                    continue
                _close_list(problems, f'measured bridge guardrail {label}.{key}.A', block.get('A'), expected['A'])
                _close_list(problems, f'measured bridge guardrail {label}.{key}.C', block.get('C'), expected['C'])
                _close_list(problems, f'measured bridge guardrail {label}.{key}.paired_deltas_pct',
                            block.get('paired_deltas_pct'), expected['paired_deltas_pct'])
                _close(problems, f'measured bridge guardrail {label}.{key}.paired_median_delta_pct',
                       block.get('paired_median_delta_pct'), expected['paired_median_delta_pct'])
                _close(problems, f'measured bridge guardrail {label}.{key}.threshold_pct',
                       block.get('threshold_pct'), expected['threshold_pct'])
                if expected['control_spread_pct'] is not None:
                    _close(problems, f'measured bridge guardrail {label}.{key}.control_spread_pct',
                           block.get('control_spread_pct'), expected['control_spread_pct'])
                if block.get('pass') is not expected['pass']:
                    problems.append(f'measured bridge guardrail {label}.{key} pass differs from the raw runs')
                guardrails_ok = guardrails_ok and expected['pass']
    primary = computed_cases['8192-cold']
    computed_pass = bool(primary['paired_median_delta_pct'] > primary['minimum_effect_pct']
                         and guardrails_ok)
    if receipt.get('performance_pass') is not computed_pass:
        problems.append('measured bridge receipt performance_pass differs from the raw runs')
    if isinstance(measured.get('performance_pass'), bool) and measured['performance_pass'] is not computed_pass:
        problems.append('measured bridge performance_pass differs from the raw runs')
    summary = measured.get('primary_8k') or {}
    for key in ('paired_median_delta_pct', 'control_spread_pct', 'minimum_effect_pct'):
        _close(problems, f'measured bridge primary_8k.{key}', summary.get(key), primary[key])
    long_context = receipt.get('long_context')
    for label in BRIDGE_LONG_CONTEXT:
        expected = computed_cases[label]
        entry = (long_context or {}).get(label) if isinstance(long_context, dict) else None
        if not isinstance(entry, dict):
            problems.append(f'measured bridge long_context {label} is missing')
            continue
        _close(problems, f'measured bridge long_context {label}.paired_median_delta_pct',
               entry.get('paired_median_delta_pct'), expected['paired_median_delta_pct'])
        _close(problems, f'measured bridge long_context {label}.minimum_effect_pct',
               entry.get('minimum_effect_pct'), expected['minimum_effect_pct'])
        if entry.get('pass') is not (expected['paired_median_delta_pct'] > expected['minimum_effect_pct']):
            problems.append(f'measured bridge long_context {label} pass differs from the raw runs')


def _measured_bridge_problems(measured: Any, ledger: dict[str, Any], root: Path,
                              edition: dict[str, Any], edition_sha256: str | None = None) -> list[str]:
    """Cross-check a measured bridge summary against its receipt and candidate receipt."""
    problems: list[str] = []
    if not isinstance(measured, dict):
        return ['a measured bridge needs a measured record']
    for key in ('receipt', 'receipt_sha256', 'report', 'conformance_receipt',
                'conformance_receipt_sha256', 'semantic_edition', 'semantic_edition_sha256',
                'control_arm', 'candidate', 'decision', 'performance_pass', 'primary_8k',
                'long_context_paired_median_pct', 'guardrails_pass', 'reason'):
        if measured.get(key) in (None, ''):
            problems.append(f'measured bridge {key} is missing')
    if measured.get('decision') not in {'adopted', 'not_adopted'}:
        problems.append('measured bridge decision must be adopted or not_adopted')
    if not isinstance(measured.get('performance_pass'), bool):
        problems.append('measured bridge performance_pass must be a boolean')
    if not isinstance(measured.get('guardrails_pass'), bool):
        problems.append('measured bridge guardrails_pass must be a boolean')

    control = measured.get('control_arm')
    if not isinstance(control, dict):
        problems.append('measured bridge control_arm is missing')
        control = {}
    else:
        for key in ('id', 'wheel_sha256', 'identity_sha256'):
            if not str(control.get(key, '')).strip():
                problems.append(f'measured bridge control_arm {key} is missing')
        for key in ('wheel_sha256', 'identity_sha256'):
            if str(control.get(key, '')).strip():
                _require_sha(problems, control.get(key), f'measured bridge control_arm.{key}')
    candidate = measured.get('candidate')
    if not isinstance(candidate, dict):
        problems.append('measured bridge candidate is missing')
        candidate = {}
    else:
        for key in ('name', 'wheel_sha256', 'identity_sha256'):
            if not str(candidate.get(key, '')).strip():
                problems.append(f'measured bridge candidate {key} is missing')
        for key in ('wheel_sha256', 'identity_sha256'):
            if str(candidate.get(key, '')).strip():
                _require_sha(problems, candidate.get(key), f'measured bridge candidate.{key}')
    if control.get('id'):
        ledger_arm = next((item for item in (ledger.get('arms') or [])
                           if isinstance(item, dict) and item.get('id') == control.get('id')), None)
        if ledger_arm is None:
            problems.append('measured bridge control_arm is not in the ledger')
        else:
            if ledger_arm.get('wheel_sha256') != control.get('wheel_sha256'):
                problems.append('measured bridge control_arm wheel differs from the ledger arm')
            if ledger_arm.get('identity_sha256') != control.get('identity_sha256'):
                problems.append('measured bridge control_arm identity differs from the ledger arm')

    edition_id = str(edition.get('edition', '')).strip()
    measured_edition = str(measured.get('semantic_edition', '')).strip()
    measured_edition_sha = str(measured.get('semantic_edition_sha256', '')).strip()
    preserved_edition = None
    if measured_edition_sha:
        _require_sha(problems, measured_edition_sha, 'measured bridge semantic_edition_sha256')
        if edition_sha256 and measured_edition_sha == edition_sha256:
            if measured_edition and edition_id and measured_edition != edition_id:
                problems.append('measured bridge semantic_edition differs from the edition')
        elif edition_sha256:
            # A recorded bridge is historical once the edition moves: validate it
            # against the edition preserved at measurement time, never by rewriting
            # the record. Only a bridge pinned to the current edition is checked
            # against the current edition hash.
            preserved_edition = _preserved_edition(root, measured_edition_sha)
            if preserved_edition is None:
                problems.append('measured bridge semantic_edition_sha256 is neither the current '
                                'edition nor a preserved edition')
            elif measured_edition and preserved_edition.get('edition') \
                    and measured_edition != preserved_edition.get('edition'):
                problems.append('measured bridge semantic_edition differs from the preserved edition')
        elif measured_edition and edition_id and measured_edition != edition_id:
            problems.append('measured bridge semantic_edition differs from the edition')

    receipt_rel = str(measured.get('receipt', '')).strip()
    receipt_digest = str(measured.get('receipt_sha256', '')).strip()
    if receipt_rel and receipt_digest:
        _require_sha(problems, receipt_digest, 'measured bridge receipt_sha256')
        receipt_path = Path(receipt_rel)
        if not receipt_path.is_absolute():
            receipt_path = root / receipt_path
        receipt = _bridge_json(problems, receipt_path, 'measured bridge receipt')
        if receipt is not None:
            if sha256_file(receipt_path) != receipt_digest:
                problems.append('measured bridge receipt hash differs')
            if receipt.get('schema') != BRIDGE_SCHEMA:
                problems.append('measured bridge receipt has an unexpected schema')
            receipt_arms = receipt.get('arms')
            if not isinstance(receipt_arms, dict) or not all(
                    isinstance(receipt_arms.get(key), dict) for key in ('a', 'c')):
                problems.append('measured bridge receipt arms are missing')
            else:
                for arm_key, expected, label in (('a', control, 'control'), ('c', candidate, 'candidate')):
                    block = receipt_arms.get(arm_key) or {}
                    if expected:
                        if block.get('wheel_sha256') != expected.get('wheel_sha256'):
                            problems.append(f'measured bridge receipt arm {arm_key} wheel differs from the {label}')
                        if block.get('identity_sha256') != expected.get('identity_sha256'):
                            problems.append(f'measured bridge receipt arm {arm_key} identity differs from the {label}')
                    _require_sha(problems, block.get('wheel_sha256'),
                                 f'measured bridge receipt arm {arm_key} wheel_sha256')
                    _require_sha(problems, block.get('identity_sha256'),
                                 f'measured bridge receipt arm {arm_key} identity_sha256')
            if isinstance(measured.get('performance_pass'), bool) and                     receipt.get('performance_pass') != measured.get('performance_pass'):
                problems.append('measured bridge performance_pass differs from the receipt')
            cases = receipt.get('cases') or {}
            primary = cases.get('8192-cold') or {}
            summary = measured.get('primary_8k') or {}
            guardrails_ok = _guardrails(problems, receipt, measured)
            _primary_performance(problems, receipt, measured, primary, guardrails_ok)
            for key in ('paired_median_delta_pct', 'control_spread_pct', 'minimum_effect_pct'):
                _close(problems, f'measured bridge primary_8k.{key}', summary.get(key), primary.get(key))
            primary = cases.get('8192-cold') or {}
            summary = measured.get('primary_8k') or {}
            for key in ('paired_median_delta_pct', 'control_spread_pct', 'minimum_effect_pct'):
                _close(problems, f'measured bridge primary_8k.{key}', summary.get(key), primary.get(key))
            long_context = receipt.get('long_context') or {}
            long_summary = measured.get('long_context_paired_median_pct') or {}
            for ledger_key, case_label in (('32768', '32768-cold'), ('131072', '131072-cold')):
                _close(problems, f'measured bridge long_context.{ledger_key}',
                       long_summary.get(ledger_key),
                       (long_context.get(case_label) or {}).get('paired_median_delta_pct'))
            runs = receipt.get('runs')
            if not isinstance(runs, list) or len(runs) != 6:
                problems.append('measured bridge receipt must contain six runs')
            else:
                labels = [run.get('label') for run in runs if isinstance(run, dict)]
                if labels != BRIDGE_RUN_LABELS:
                    problems.append('measured bridge receipt run labels are not A1,C1,C2,A2,A3,C3')
                arms = [run.get('arm') for run in runs if isinstance(run, dict)]
                if arms.count('A') != 3 or arms.count('C') != 3:
                    problems.append('measured bridge receipt must contain three runs per arm')
                digests = [run.get('sha256') for run in runs if isinstance(run, dict)]
                if len(set(digests)) != 6:
                    problems.append('measured bridge receipt reuses run bytes')
                for digest in digests:
                    _require_sha(problems, digest, 'measured bridge receipt run sha256')
                receipt_arm_identity = {}
                if isinstance(receipt.get('arms'), dict):
                    for key in ('a', 'c'):
                        block = receipt['arms'].get(key)
                        if isinstance(block, dict):
                            receipt_arm_identity[key] = block.get('identity_sha256')
                for run in runs:
                    if not isinstance(run, dict):
                        continue
                    arm_key = {'A': 'a', 'C': 'c'}.get(run.get('arm'))
                    run_identity = run.get('identity_sha256')
                    _require_sha(problems, run_identity, 'measured bridge receipt run identity_sha256')
                    if arm_key and arm_key in receipt_arm_identity and \
                            run_identity != receipt_arm_identity[arm_key]:
                        problems.append(f'measured bridge receipt run {run.get("label")} identity differs from its arm')
    report_rel = str(measured.get('report', '')).strip()
    if report_rel:
        report_path = Path(report_rel)
        if not report_path.is_absolute():
            report_path = root / report_path
        if not report_path.exists():
            problems.append(f'measured bridge report is missing: {report_rel}')

    conformance_rel = str(measured.get('conformance_receipt', '')).strip()
    conformance_digest = str(measured.get('conformance_receipt_sha256', '')).strip()
    if conformance_rel and conformance_digest:
        _require_sha(problems, conformance_digest, 'measured bridge conformance_receipt_sha256')
        conformance_path = Path(conformance_rel)
        if not conformance_path.is_absolute():
            conformance_path = root / conformance_path
        conformance = _bridge_json(problems, conformance_path, 'measured bridge conformance receipt')
        if conformance is not None:
            if sha256_file(conformance_path) != conformance_digest:
                problems.append('measured bridge conformance receipt hash differs')
            if conformance.get('schema') != CONFORMANCE_SCHEMA:
                problems.append('measured bridge conformance receipt has an unexpected schema')
            if conformance.get('semantic_edition') != measured_edition:
                problems.append('conformance receipt semantic_edition differs from the bridge edition')
            if conformance.get('semantic_edition_sha256') != measured_edition_sha:
                problems.append('conformance receipt semantic_edition_sha256 differs from the bridge edition')
            if conformance.get('verdict') != 'conforms':
                problems.append('measured bridge conformance receipt is not conforms')
            for key in ('adoption_eligible', 'evidence_verified', 'coverage_complete'):
                if conformance.get(key) is not True:
                    problems.append(f'measured bridge conformance receipt {key} is not true')
            execution = conformance.get('execution') or {}
            if candidate:
                if execution.get('name') != candidate.get('name'):
                    problems.append('measured bridge conformance execution name differs from the candidate')
                if execution.get('wheel_sha256') != candidate.get('wheel_sha256'):
                    problems.append('measured bridge conformance wheel differs from the candidate')
                if execution.get('identity_sha256') != candidate.get('identity_sha256'):
                    problems.append('measured bridge conformance identity differs from the candidate')

    if receipt is not None:
        _raw_bridge_evidence(problems, receipt, receipt_path, measured, root)

    if measured.get('decision') == 'adopted':
        adopted_value = measured.get('adopted_arm')
        adopted = adopted_value.strip() if isinstance(adopted_value, str) else ''
        arms = ledger.get('arms') or []
        arm = next((item for item in arms if isinstance(item, dict) and item.get('id') == adopted), None)
        if not adopted:
            problems.append('an adopted bridge must name adopted_arm')
        elif arm is None:
            problems.append(f'adopted arm {adopted!r} is not in the ledger')
        else:
            if arm.get('status') != 'current':
                problems.append('adopted arm is not the current arm')
            if ledger.get('current_arm') != adopted:
                problems.append('adopted arm differs from ledger current_arm')
            if candidate and arm.get('wheel_sha256') != candidate.get('wheel_sha256'):
                problems.append('adopted arm wheel differs from the candidate')
            if candidate and arm.get('identity_sha256') != candidate.get('identity_sha256'):
                problems.append('adopted arm identity differs from the candidate')
        if measured.get('performance_pass') is not True:
            reason = str(measured.get('independent_reason', '')).strip()
            if len(reason) < 20:
                problems.append('a non-performance adoption needs an independent_reason')
    elif measured.get('decision') == 'not_adopted':
        if str(measured.get('adopted_arm', '') or '').strip():
            problems.append('a not-adopted bridge must not name an adopted arm')
        current = next((item for item in (ledger.get('arms') or [])
                        if isinstance(item, dict) and item.get('status') == 'current'), None)
        if candidate and current and current.get('wheel_sha256') == candidate.get('wheel_sha256'):
            problems.append('a not-adopted bridge leaves the candidate wheel current')
    return problems


def validate_ledger(ledger: dict[str, Any], edition: dict[str, Any], root: Path = ROOT,
                    edition_sha256: str | None = None,
                    previous_ledger: dict[str, Any] | None = None) -> list[str]:
    problems: list[str] = []
    if ledger.get('schema') != 'ds41f.execution-ledger.v1':
        problems.append('unexpected ledger schema')
    if ledger.get('edition') != edition.get('edition'):
        problems.append('ledger edition differs from the semantic edition')
    naming = ledger.get('naming')
    if not isinstance(naming, dict) or not all(str(naming.get(key, '')).strip() for key in ('key', 'display', 'rule')):
        problems.append('ledger naming block is incomplete')
    arms = ledger.get('arms')
    if not isinstance(arms, list) or not arms:
        problems.append('ledger arms must be non-empty')
        return problems
    ids: set[str] = set()
    current: list[str] = []
    for arm in arms:
        if not isinstance(arm, dict):
            problems.append('ledger arm must be an object')
            continue
        aid = arm.get('id')
        if not isinstance(aid, str) or not aid:
            problems.append('ledger arm without id')
            continue
        if aid in ids:
            problems.append(f'duplicate ledger arm {aid}')
        ids.add(aid)
        if arm.get('status') not in {'current', 'benchmarked', 'retired'}:
            problems.append(f'{aid}: status must be current, benchmarked or retired')
        if arm.get('status') == 'current':
            current.append(aid)
        _require_sha(problems, arm.get('identity_sha256'), f'{aid}.identity_sha256')
        if arm.get('checkpoint_variant') != edition['authorities']['model_data'].get('checkpoint_variant'):
            problems.append(f'{aid}: checkpoint_variant differs from the edition')
        if arm.get('numerical_profile') != edition['numerical_contract'].get('profile'):
            problems.append(f'{aid}: numerical_profile differs from the edition')
        for key in ('mlx', 'mlx_metal', 'mlx_lm', 'omlx', 'wheel_sha256', 'source_commit'):
            if not str(arm.get(key, '')).strip():
                problems.append(f'{aid}: {key} is missing')
        for key in ('wheel_sha256', 'execution_manifest_sha256', 'omlx_wheel_sha256', 'omlx_head_sha256'):
            if arm.get(key) is not None:
                _require_sha(problems, arm.get(key), f'{aid}.{key}')
        if not str(arm.get('evidence', '')).strip():
            problems.append(f'{aid}: evidence is missing')
        if not isinstance(arm.get('overlays'), list) or not arm['overlays']:
            problems.append(f'{aid}: overlays must be a non-empty list')
    if len(current) != 1:
        problems.append(f'ledger must contain exactly one current arm, found {len(current)}')
    if ledger.get('current_arm') not in ids:
        problems.append('ledger current_arm does not name an arm')
    elif current and ledger.get('current_arm') != current[0]:
        problems.append('ledger current_arm differs from the arm marked current')
    series = ledger.get('performance_series')
    if not isinstance(series, list) or not series:
        problems.append('ledger performance_series must be non-empty')
    else:
        for entry in series:
            if not isinstance(entry, dict) or not str(entry.get('id', '')).strip() or not str(entry.get('path', '')).strip():
                problems.append('performance_series entry needs id and path')
        series_ids = [entry.get('id') for entry in series if isinstance(entry, dict)]
        if len(series_ids) != len(set(series_ids)):
            problems.append('performance_series ids must be unique')
    bridge = ledger.get('bridge')
    if not isinstance(bridge, dict):
        problems.append('ledger bridge must be an object')
    else:
        if bridge.get('status') not in {'not_measured', 'measured'}:
            problems.append('ledger bridge.status must be not_measured or measured')
        if bridge.get('status') == 'measured':
            problems.extend(_measured_bridge_problems(bridge.get('measured'), ledger, root,
                                                      edition, edition_sha256))
        if not str(bridge.get('policy', '')).strip():
            problems.append('ledger bridge.policy is missing')
    if isinstance(previous_ledger, dict):
        problems.extend(_ledger_diff_problems(previous_ledger, ledger))
        if ledger.get('current_arm') != previous_ledger.get('current_arm'):
            problems.extend(_adoption_transition_problems(ledger, edition, edition_sha256, previous_ledger, root))
    return problems


def runtime_cross_checks(edition: dict[str, Any]) -> list[str]:
    """Cross-check the edition against the runtime's own retained registration."""
    problems: list[str] = []
    try:
        from ds41f_mlx import mtp_identity as identity
    except Exception as exc:  # pragma: no cover - environment dependent
        return [f'runtime identity import failed: {exc}']
    model_data = edition['authorities']['model_data']
    variant = identity.VARIANTS.get(model_data.get('checkpoint_variant'))
    if variant is None:
        problems.append('checkpoint variant is not registered in mtp_identity.VARIANTS')
    else:
        if model_data.get('revision') != variant.revision:
            problems.append('checkpoint revision differs from the registered variant')
        if variant.inventory_sha256 != model_data.get('inventory_sha256'):
            problems.append('inventory_sha256 differs from the registered variant')
        if variant.numerics != edition['numerical_contract'].get('profile'):
            problems.append('numerical profile differs from the registered variant')
        metadata = model_data.get('metadata') or {}
        for name, digest in {**variant.metadata, **variant.templates}.items():
            if metadata.get(name) != digest:
                problems.append(f'{name} hash differs from the registered variant')
        hashes = {'flash-1017': identity.FLASH_1017_HASHES,
                  'flash-1214': identity.FLASH_1214_HASHES}.get(variant.name)
        if hashes is not None and len(hashes) != model_data.get('shard_count'):
            problems.append(f'{variant.name} shard hashes length differs from shard_count')
    return problems


def lock_cross_check(ledger: dict[str, Any], root: Path = ROOT) -> list[str]:
    """The current reference arm must still be the pinned dependency lock."""
    problems: list[str] = []
    lock = root / 'third_party/mtp/requirements-normal-local.lock'
    if not lock.exists():
        return ['dependency lock is missing']
    lines = [line.strip() for line in lock.read_text().splitlines()]
    current = next((arm for arm in ledger.get('arms', [])
                    if isinstance(arm, dict) and arm.get('status') == 'current'), None)
    if current is None:
        return ['ledger has no current arm']
    pins = {}
    for line in lines:
        if line.startswith('mlx=='):
            pins['mlx'] = line.split('==', 1)[1]
        elif line.startswith('mlx-metal=='):
            pins['mlx-metal'] = line.split('==', 1)[1]
        elif line.startswith('mlx-lm @ '):
            pins['mlx-lm'] = line.rsplit('@', 1)[1]
    if pins.get('mlx') != current.get('mlx'):
        problems.append('lock mlx version differs from the current arm')
    if pins.get('mlx-metal') != current.get('mlx_metal'):
        problems.append('lock mlx-metal version differs from the current arm')
    commit = pins.get('mlx-lm', '')
    suffix = str(current.get('mlx_lm', '')).split('+g')[-1]
    if not suffix or not commit.startswith(suffix):
        problems.append('lock mlx-lm commit differs from the current arm')
    return problems


def evidence_checks(edition: dict[str, Any], root: Path = ROOT, require: bool = False) -> tuple[list[str], dict[str, Any]]:
    """Verify fixture and gate-tool bytes recorded in the fixture family."""
    problems: list[str] = []
    checked = skipped = 0
    for member in edition['fixture_family']['members']:
        mid = member['id']
        path = root / member['fixture']
        if not path.exists():
            if require:
                problems.append(f'{mid}: fixture is missing')
            else:
                skipped += 1
        else:
            checked += 1
            if sha256_file(path) != member['fixture_sha256']:
                problems.append(f'{mid}: fixture bytes differ from the pinned hash')
        for tool_key in ('recorder', 'consumer'):
            tool = member.get(tool_key)
            if tool:
                tool_path = root / tool
                if not tool_path.exists():
                    problems.append(f'{mid}: {tool_key} {tool} is missing')
                elif sha256_file(tool_path) != member[f'{tool_key}_sha256']:
                    problems.append(f'{mid}: {tool_key} bytes differ from the pinned hash')
    return problems, {'checked': checked, 'skipped': skipped}


def checkpoint_checks(edition: dict[str, Any], checkpoint: Path) -> list[str]:
    """Re-hash the small official reference files and the checkpoint metadata."""
    problems: list[str] = []
    if not checkpoint.is_dir():
        return [f'checkpoint directory is missing: {checkpoint}']
    semantics = edition['authorities']['model_semantics']['files']
    for relative, expected in sorted(semantics.items()):
        path = checkpoint / relative
        if not path.exists():
            problems.append(f'official reference file is missing: {relative}')
        elif sha256_file(path) != expected:
            problems.append(f'official reference file differs: {relative}')
    metadata = edition['authorities']['model_data']['metadata']
    for relative, expected in sorted(metadata.items()):
        path = checkpoint / relative
        if not path.exists():
            problems.append(f'checkpoint metadata file is missing: {relative}')
        elif sha256_file(path) != expected:
            problems.append(f'checkpoint metadata file differs: {relative}')
    return problems


def gate_tool_missing(edition: dict[str, Any], root: Path = ROOT) -> list[dict[str, str]]:
    """Required seams whose registered gate tool is not implemented/present."""
    missing: list[dict[str, str]] = []
    for sid, seam in expand_seams(edition).items():
        if not seam.get('required_for_conformance'):
            continue
        command = seam.get('gate_command') or ''
        match = re.match(r'\{python\}\s+(\S+)', command)
        if match and not (root / match.group(1)).exists():
            missing.append({'seam': sid, 'tool': match.group(1)})
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(DEFAULT_EDITION))
    parser.add_argument('--checkpoint', default=os.environ.get('DS41F_CHECKPOINT'))
    parser.add_argument('--out', help='write a JSON check receipt')
    parser.add_argument('--require-evidence', action='store_true', help='missing fixture files are errors')
    parser.add_argument('--require-gate-tools', action='store_true',
                        help='missing required gate tools are errors')
    parser.add_argument('--no-runtime', action='store_true', help='skip the runtime registration cross-check')
    parser.add_argument('--previous-ledger', help='trusted ledger before the change; enables the adoption-diff check')
    args = parser.parse_args()

    edition = load(args.edition)
    checks: dict[str, Any] = {'structure': validate_edition(edition)}
    try:
        ledger_file = ledger_path(edition, args.edition)
    except ValueError as exc:
        checks['structure'].append(str(exc))
        ledger_file = None
    previous_ledger = None
    previous_source = None
    mode = 'adoption-diff' if args.previous_ledger else 'history'
    if ledger_file is not None and ledger_file.exists():
        ledger = load(ledger_file)
        if args.previous_ledger:
            previous_path = Path(args.previous_ledger)
            if not previous_path.exists():
                checks['previous_ledger'] = [f'previous ledger is missing: {args.previous_ledger}']
                previous_source = 'invalid'
            else:
                try:
                    loaded_previous = load(previous_path)
                except (OSError, json.JSONDecodeError) as exc:
                    checks['previous_ledger'] = [f'previous ledger is not readable: {exc}']
                    previous_source = 'invalid'
                else:
                    previous_problems = _previous_ledger_problems(loaded_previous)
                    if previous_problems:
                        checks['previous_ledger'] = previous_problems
                        previous_source = 'invalid'
                    else:
                        previous_ledger = loaded_previous
                        previous_source = 'argument'
        checks['ledger'] = validate_ledger(ledger, edition,
                                           edition_sha256=sha256_file(Path(args.edition)),
                                           previous_ledger=previous_ledger)
        checks['lock'] = lock_cross_check(ledger)
    else:
        ledger = None
        name = ledger_file.name if ledger_file is not None else '<unresolved>'
        checks['ledger'] = [f'execution ledger is missing: {name}']
        checks['lock'] = ['not checked without the execution ledger']
    if not args.no_runtime:
        checks['runtime'] = runtime_cross_checks(edition)
    evidence, evidence_summary = evidence_checks(edition, require=args.require_evidence)
    checks['evidence'] = evidence
    checks['evidence_files'] = evidence_summary
    gate_missing = gate_tool_missing(edition)
    checks['gate_tools'] = [f"{row['seam']} -> {row['tool']}" for row in gate_missing] if args.require_gate_tools else []
    if args.checkpoint:
        checks['checkpoint'] = checkpoint_checks(edition, Path(args.checkpoint))
    else:
        checks['checkpoint'] = []
    checks['checkpoint_requested'] = bool(args.checkpoint)

    ok = all(not value for key, value in checks.items()
             if key not in ('evidence_files', 'checkpoint_requested'))
    receipt = {
        'schema': 'ds41f.semantic-edition-check.v1',
        'edition': edition.get('edition'),
        'edition_sha256': sha256_file(Path(args.edition)),
        'ledger_sha256': sha256_file(ledger_file) if ledger is not None else None,
        'mode': mode,
        'previous_ledger': previous_source,
        'checks': checks,
        'gate_tools_missing': gate_missing,
        'gate_tools_present': not gate_missing,
        'adoption_ready': bool(ok and not gate_missing),
        'ok': ok,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    if ok:
        print(f"PASS semantic edition {edition.get('edition')}: contract, ledger, seams and pinned evidence verified")
        for row in gate_missing:
            print(f"ADOPTION GATE NOT READY: {row['seam']} -> {row['tool']}")
        return 0
    print(f"FAIL semantic edition {edition.get('edition')}")
    for name, values in checks.items():
        if name in ('evidence_files', 'checkpoint_requested') or not values:
            continue
        for value in values:
            print(f'  {name}: {value}')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
