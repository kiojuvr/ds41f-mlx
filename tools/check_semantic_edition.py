#!/usr/bin/env python3
"""Validate the versioned semantic edition and its pinned authorities.

Model-free by default.  The checker verifies schema and seam policy, the runtime
registration and dependency-lock cross-checks, and the hashes of evidence that is
present in the checkout. ``--checkpoint`` additionally re-hashes the small official
reference files and checkpoint metadata; the 48-shard byte check remains the
installed admission's job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'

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
SHA = re.compile(r'^[0-9a-f]{64}$')
REV = re.compile(r'^[0-9a-f]{40}$')
EDITION = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)+$')


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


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
        seams[seam['id']] = seam
    family = edition.get('fixture_family', {})
    for member in family.get('members', []):
        seams[member['id']] = {
            'id': member['id'],
            'kind': family.get('kind', 'bounded'),
            'required_for_conformance': bool(member.get('required_for_conformance')),
            'fixture': member.get('fixture'),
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
    oracle = seam.get('oracle') or {}
    provider = oracle.get('provider')
    allowed = COMPAT_PROVIDERS if kind == 'compatibility' else PROVIDERS
    if provider not in allowed:
        problems.append(f'{sid}: oracle provider {provider!r} is not admissible for kind {kind}')
    if provider in COMPAT_PROVIDERS and kind != 'compatibility':
        problems.append(f'{sid}: a pinned-execution oracle is only admissible for a compatibility seam')
    reference = str(oracle.get('reference', '')).strip()
    if not reference:
        problems.append(f'{sid}: empty oracle reference')
    comparison = seam.get('comparison')
    if comparison not in COMPARISON[kind]:
        problems.append(f'{sid}: comparison {comparison!r} is not admissible for kind {kind}')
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
    if True:
        delta_ids: set[str] = set()
        for item in delta:
            if not isinstance(item, dict):
                problems.append('reference_delta entry must be an object')
                continue
            if not isinstance(item, dict) or not item.get('id'):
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
            for sid in gap.get('seams', []):
                if sid not in seen:
                    problems.append(f"coverage_gaps.{gap.get('id')}: unknown seam {sid}")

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

    execution = edition.get('execution_edition') or {}
    if not isinstance(execution, dict):
        problems.append('execution_edition must be an object')
        execution = {}
    reference = execution.get('reference') or {}
    if not isinstance(reference, dict):
        problems.append('execution_edition.reference must be an object')
        reference = {}
    _require_sha(problems, reference.get('identity_sha256'), 'execution_edition.reference.identity_sha256')
    if reference.get('numerical_profile') != contract.get('profile'):
        problems.append('execution_edition.reference.numerical_profile must match numerical_contract')
    if reference.get('checkpoint_variant') != model_data.get('checkpoint_variant'):
        problems.append('execution_edition.reference.checkpoint_variant must match model_data')
    for key in ('wheel_sha256', 'execution_manifest_sha256', 'omlx_head_sha256'):
        if reference.get(key) is not None:
            _require_sha(problems, reference.get(key), f'execution_edition.reference.{key}')
    benchmarked = reference.get('benchmarked_arm') or {}
    if benchmarked:
        if benchmarked.get('identity_sha256') != reference.get('identity_sha256'):
            problems.append('benchmarked_arm identity differs from the reference execution identity')
        _require_sha(problems, benchmarked.get('wheel_sha256'), 'execution_edition.reference.benchmarked_arm.wheel_sha256')
    performance = edition.get('performance_reference') or {}
    if not isinstance(performance, dict):
        problems.append('performance_reference must be an object')
        performance = {}
    if (performance.get('bridge') or {}).get('status') != 'required_before_rebaseline':
        problems.append('performance_reference.bridge.status must be required_before_rebaseline')
    if not edition.get('non_claims'):
        problems.append('non_claims must be non-empty')
    return problems


def runtime_cross_checks(edition: dict[str, Any]) -> list[str]:
    """Cross-check the edition against the runtime's own retained registration."""
    problems: list[str] = []
    try:
        from ds41f_mlx import mtp_identity as identity
    except Exception as exc:  # pragma: no cover - environment dependent
        return [f'runtime identity import failed: {exc}']
    model_data = edition['authorities']['model_data']
    if model_data.get('revision') != identity.CHECKPOINT_REVISION:
        problems.append('checkpoint revision differs from mtp_identity.CHECKPOINT_REVISION')
    variant = identity.VARIANTS.get(model_data.get('checkpoint_variant'))
    if variant is None:
        problems.append('checkpoint variant is not registered in mtp_identity.VARIANTS')
    else:
        if variant.inventory_sha256 != model_data.get('inventory_sha256'):
            problems.append('inventory_sha256 differs from the registered variant')
        if variant.numerics != edition['numerical_contract'].get('profile'):
            problems.append('numerical profile differs from the registered variant')
    if len(identity.FLASH_1017_HASHES) != model_data.get('shard_count'):
        problems.append('FLASH_1017_HASHES length differs from shard_count')
    metadata = model_data.get('metadata') or {}
    for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json'):
        if identity.CHECKPOINT.get(name) != metadata.get(name):
            problems.append(f'{name} hash differs from mtp_identity.CHECKPOINT')
    return problems


def lock_cross_check(edition: dict[str, Any], root: Path = ROOT) -> list[str]:
    """The reference execution must still be the pinned dependency lock."""
    problems: list[str] = []
    lock = root / 'third_party/mtp/requirements-normal-local.lock'
    if not lock.exists():
        return ['dependency lock is missing']
    lines = [line.strip() for line in lock.read_text().splitlines()]
    reference = edition['execution_edition']['reference']
    pins = {}
    for line in lines:
        if line.startswith('mlx=='):
            pins['mlx'] = line.split('==', 1)[1]
        elif line.startswith('mlx-metal=='):
            pins['mlx-metal'] = line.split('==', 1)[1]
        elif line.startswith('mlx-lm @ '):
            pins['mlx-lm'] = line.rsplit('@', 1)[1]
    if pins.get('mlx') != reference.get('mlx'):
        problems.append('lock mlx version differs from the reference execution')
    if pins.get('mlx-metal') != reference.get('mlx_metal'):
        problems.append('lock mlx-metal version differs from the reference execution')
    commit = pins.get('mlx-lm', '')
    suffix = str(reference.get('mlx_lm', '')).split('+g')[-1]
    if not commit.startswith(suffix) or not suffix:
        problems.append('lock mlx-lm commit differs from the reference execution')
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(DEFAULT_EDITION))
    parser.add_argument('--checkpoint', default=os.environ.get('DS41F_CHECKPOINT'))
    parser.add_argument('--out', help='write a JSON check receipt')
    parser.add_argument('--require-evidence', action='store_true', help='missing fixture files are errors')
    parser.add_argument('--no-runtime', action='store_true', help='skip the runtime registration cross-check')
    args = parser.parse_args()

    edition = load(args.edition)
    checks: dict[str, Any] = {}
    problems = checks.setdefault('structure', [])
    problems.extend(validate_edition(edition))
    if not args.no_runtime:
        checks['runtime'] = runtime_cross_checks(edition)
    checks['lock'] = lock_cross_check(edition)
    evidence, evidence_summary = evidence_checks(edition, require=args.require_evidence)
    checks['evidence'] = evidence
    checks['evidence_files'] = evidence_summary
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
        'checks': checks,
        'ok': ok,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    if ok:
        print(f"PASS semantic edition {edition.get('edition')}: schema, seams, authorities and pinned evidence verified")
        return 0
    print(f"FAIL semantic edition {edition.get('edition')}")
    for name, values in checks.items():
        if name == 'evidence_files' or not values:
            continue
        for value in values:
            print(f'  {name}: {value}')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
