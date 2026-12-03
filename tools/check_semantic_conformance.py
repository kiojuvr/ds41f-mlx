#!/usr/bin/env python3
"""Issue or template a semantic-conformance receipt for one execution edition.

This tool validates a candidate input and derives the verdict mechanically; it does
not execute the gates.  The gates remain the retained fixtures, tests and acceptance
tools named by each seam in the semantic edition.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402

DEFAULT_EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'
INPUT_SCHEMA = 'ds41f.semantic-conformance-input.v1'
RECEIPT_SCHEMA = 'ds41f.semantic-conformance.v1'
STATUSES = {'pass', 'fail', 'not_run'}
REQUIRED_EXECUTION = (
    'name',
    'identity_sha256',
    'checkpoint_variant',
    'numerical_profile',
    'mlx',
    'mlx_metal',
    'mlx_lm',
    'omlx',
)
SEMANTIC_KINDS = {'exact', 'specified', 'invariant', 'distributional'}


def evaluate(
    edition: dict[str, Any],
    edition_sha256: str,
    payload: dict[str, Any],
    recorded: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate the candidate input and derive the receipt.  Errors mean invalid input."""
    problems: list[str] = []
    seams = edition_checker.expand_seams(edition)
    if payload.get('schema') != INPUT_SCHEMA:
        problems.append(f'input schema must be {INPUT_SCHEMA}')
    if payload.get('semantic_edition') != edition.get('edition'):
        problems.append('input semantic_edition differs from the edition')
    execution = payload.get('execution') or {}
    for key in REQUIRED_EXECUTION:
        if not str(execution.get(key, '')).strip():
            problems.append(f'execution.{key} is required')
    if not edition_checker.SHA.fullmatch(str(execution.get('identity_sha256', ''))):
        problems.append('execution.identity_sha256 must be 64-hex')
    if execution.get('checkpoint_variant') != edition['authorities']['model_data'].get('checkpoint_variant'):
        problems.append('execution.checkpoint_variant differs from the edition')
    if execution.get('numerical_profile') != edition['numerical_contract'].get('profile'):
        problems.append('execution.numerical_profile differs from the edition')
    overlays = execution.get('overlays', [])
    if not isinstance(overlays, list):
        problems.append('execution.overlays must be a list when present')

    results = payload.get('results')
    if not isinstance(results, list):
        problems.append('results must be a list')
        results = []
    by_seam: dict[str, dict[str, Any]] = {}
    for result in results:
        if not isinstance(result, dict):
            problems.append('result entry must be an object')
            continue
        sid = result.get('seam')
        if sid not in seams:
            problems.append(f'unknown seam {sid!r}')
            continue
        if sid in by_seam:
            problems.append(f'duplicate result for seam {sid}')
            continue
        status = result.get('status')
        if status not in STATUSES:
            problems.append(f'{sid}: status must be pass, fail or not_run')
            continue
        if status != 'not_run' and not result.get('evidence'):
            problems.append(f'{sid}: {status} requires evidence')
        kind = seams[sid].get('kind')
        if kind in SEMANTIC_KINDS and 'tolerance' in result:
            problems.append(f'{sid}: a tolerance is not admissible for a {kind} seam')
        by_seam[sid] = result

    failures: list[str] = []
    missing: list[str] = []
    passed: list[str] = []
    optional_failures: list[str] = []
    rows: list[dict[str, Any]] = []
    for sid, seam in seams.items():
        required = bool(seam.get('required_for_conformance'))
        result = by_seam.get(sid)
        status = result.get('status') if result else 'not_run'
        row = {
            'seam': sid,
            'kind': seam.get('kind'),
            'required_for_conformance': required,
            'status': status,
        }
        if result and result.get('evidence'):
            row['evidence'] = result['evidence']
        rows.append(row)
        if required:
            if status == 'pass':
                passed.append(sid)
            elif status == 'fail':
                failures.append(sid)
            else:
                missing.append(sid)
        elif status == 'fail':
            optional_failures.append(sid)

    if failures:
        verdict = 'does_not_conform'
    elif missing:
        verdict = 'incomplete'
    else:
        verdict = 'conforms'
    semantic_failures = [sid for sid in failures if seams[sid].get('kind') in SEMANTIC_KINDS]
    numerical_failures = [sid for sid in failures if seams[sid].get('kind') not in SEMANTIC_KINDS]
    if problems:
        return None, problems
    receipt = {
        'schema': RECEIPT_SCHEMA,
        'recorded_utc': recorded or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'semantic_edition': edition.get('edition'),
        'semantic_edition_sha256': edition_sha256,
        'execution': execution,
        'verdict': verdict,
        'semantic_violation': bool(semantic_failures),
        'numerical_violation': bool(numerical_failures),
        'counts': {
            'required': len(seams) - sum(1 for seam in seams.values() if not seam.get('required_for_conformance')),
            'passed': len(passed),
            'failed': len(failures),
            'not_run': len(missing),
            'optional_failures': len(optional_failures),
        },
        'violations': {'semantic': semantic_failures, 'numerical': numerical_failures},
        'optional_failures': optional_failures,
        'results': rows,
        'coverage_gaps': edition.get('coverage_gaps', []),
    }
    return receipt, []


def template(edition: dict[str, Any]) -> dict[str, Any]:
    seams = edition_checker.expand_seams(edition)
    return {
        'schema': INPUT_SCHEMA,
        'semantic_edition': edition.get('edition'),
        'execution': {
            'name': '<checkpoint-variant>-<date>-<feature-tag>',
            'identity_sha256': '<mtp_identity.inspect identity_sha256>',
            'checkpoint_variant': edition['authorities']['model_data'].get('checkpoint_variant'),
            'numerical_profile': edition['numerical_contract'].get('profile'),
            'mlx': '',
            'mlx_metal': '',
            'mlx_lm': '',
            'omlx': '',
            'overlays': [],
            'wheel_sha256': '',
        },
        'results': [
            {
                'seam': sid,
                'required_for_conformance': bool(seam.get('required_for_conformance')),
                'status': 'not_run',
                'evidence': [],
            }
            for sid, seam in seams.items()
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(DEFAULT_EDITION))
    parser.add_argument('--input', help='candidate conformance input JSON')
    parser.add_argument('--out', help='write the conformance receipt JSON')
    parser.add_argument('--template', action='store_true', help='print a candidate input template and exit')
    args = parser.parse_args()

    edition = edition_checker.load(args.edition)
    edition_problems = edition_checker.validate_edition(edition)
    if edition_problems:
        print(f"FAIL semantic edition {edition.get('edition')} is invalid")
        for problem in edition_problems:
            print(f'  {problem}')
        return 1
    edition_sha = edition_checker.sha256_file(Path(args.edition))

    if args.template:
        if args.input:
            parser.error('--template does not take --input')
        print(json.dumps(template(edition), indent=2, sort_keys=False))
        return 0
    if not args.input:
        parser.error('--input is required unless --template is used')

    payload = edition_checker.load(args.input)
    receipt, problems = evaluate(edition, edition_sha, payload)
    if problems:
        print('FAIL conformance input is invalid')
        for problem in problems:
            print(f'  {problem}')
        return 1
    assert receipt is not None
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    counts = receipt['counts']
    print(
        f"PASS conformance receipt: verdict={receipt['verdict']} "
        f"required={counts['required']} passed={counts['passed']} "
        f"failed={counts['failed']} not_run={counts['not_run']}"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
