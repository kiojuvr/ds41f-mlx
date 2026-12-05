#!/usr/bin/env python3
"""Write a normalized ds41f.admission-record.v1 from an admission artifact.

The record is the only admission evidence the conformance gate accepts.  It is
derived from either a deployment-state JSON (after.status PASS, after identity,
wheel) or an inspect JSON (status PASS, identity) plus the wheel; it does not accept
a bare status declaration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not edition_checker.SHA.fullmatch(value):
        raise ValueError(f'{label} must be 64-hex')
    return value


def build(edition_file: str | Path, *, deployment_state: str | Path,
          inspect: str | Path | None = None, tool: str | None = None) -> dict[str, Any]:
    """Build the record from a verified installation record.

    The wheel and identity come from the deployment-state's after record; an inspect
    artifact is only accepted as a cross-check whose identity equals that record.
    """
    edition = edition_checker.load(edition_file)
    problems = edition_checker.validate_edition(edition)
    if problems:
        raise ValueError(f'invalid semantic edition: {problems}')
    variant = edition['authorities']['model_data'].get('checkpoint_variant')
    profile = edition['numerical_contract'].get('profile')
    state_path = Path(deployment_state)
    state = json.loads(state_path.read_text())
    after = state.get('after') or {}
    if after.get('status') != 'PASS':
        raise ValueError('deployment-state after.status is not PASS')
    identity = _require_sha(after.get('identity_sha256'), 'after.identity_sha256')
    wheel = _require_sha(state.get('ds41f_wheel_sha256') or after.get('wheel_sha256'),
                         'ds41f_wheel_sha256')
    record = {
        'schema': edition_checker.ADMISSION_SCHEMA,
        'status': 'PASS',
        'identity_sha256': identity,
        'wheel_sha256': wheel,
        'checkpoint_variant': variant,
        'numerical_profile': profile,
        'source': str(state_path),
        'source_sha256': _sha(state_path),
        'tool': tool or str(state_path),
    }
    if inspect:
        inspect_path = Path(inspect)
        inspect_document = json.loads(inspect_path.read_text())
        if inspect_document.get('status') != 'PASS':
            raise ValueError('inspect status is not PASS')
        if inspect_document.get('identity_sha256') != identity:
            raise ValueError('inspect identity differs from the installation record')
        record['inspect'] = str(inspect_path)
        record['inspect_sha256'] = _sha(inspect_path)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(ROOT / 'docs/semantic-edition/flash-1017-sem-v5.json'))
    parser.add_argument('--deployment-state', required=True)
    parser.add_argument('--inspect')
    parser.add_argument('--tool')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    try:
        record = build(args.edition, deployment_state=args.deployment_state,
                       inspect=args.inspect, tool=args.tool)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f'FAIL record admission: {exc}')
        return 1
    Path(args.out).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(f"PASS admission record: identity={record['identity_sha256'][:12]} wheel={record['wheel_sha256'][:12]}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
