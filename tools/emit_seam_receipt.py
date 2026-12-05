#!/usr/bin/env python3
"""Emit a ds41f.seam-receipt.v2 from actual gate result documents.

The emitter never accepts a pass/fail declaration.  It derives the verdict from
the gate result (`ok`, `status` or `gates`), pins the semantic-edition hash and the
candidate wheel, and records the hashed result files.  The conformance tool then
re-derives the same verdict from those files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402

SCHEMA = 'ds41f.seam-receipt.v2'


def emit(
    edition_file: str | Path,
    seam: str,
    identity_sha256: str,
    wheel_sha256: str,
    result_files: list[str],
    out: str | Path,
    tool: str,
    *,
    recorded_utc: str | None = None,
) -> dict[str, Any]:
    edition = edition_checker.load(edition_file)
    problems = edition_checker.validate_edition(edition)
    if problems:
        raise ValueError(f'invalid semantic edition: {problems}')
    seams = edition_checker.expand_seams(edition)
    if seam not in seams:
        raise ValueError(f'unknown seam: {seam}')
    gate = seams[seam].get('gate')
    if not gate:
        raise ValueError(f'seam has no gate id: {seam}')
    for label, value in (('identity_sha256', identity_sha256), ('wheel_sha256', wheel_sha256)):
        if not isinstance(value, str) or not edition_checker.SHA.fullmatch(value):
            raise ValueError(f'{label} must be 64-hex')
    if not str(tool).strip():
        raise ValueError('tool must not be empty')
    if not result_files:
        raise ValueError('at least one gate result is required')

    edition_sha256 = edition_checker.sha256_file(Path(edition_file))
    evidence = []
    verdicts = []
    for name in result_files:
        path = Path(name)
        if not path.exists():
            raise ValueError(f'gate result is missing: {name}')
        try:
            document = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f'gate result is not JSON: {name} ({exc})') from exc
        problems = edition_checker.gate_result_errors(
            document,
            seam=seam,
            gate=gate,
            semantic_edition=edition['edition'],
            edition_sha256=edition_sha256,
            identity_sha256=identity_sha256,
            wheel_sha256=wheel_sha256,
        )
        if problems:
            raise ValueError(f'gate result rejected: {name}: {problems}')
        verdicts.append(document.get('status') or ('pass' if document['ok'] else 'fail'))
        evidence.append({'path': str(path), 'sha256': edition_checker.sha256_file(path)})
    if len(set(verdicts)) != 1:
        raise ValueError('gate result files disagree on the verdict')
    status = verdicts[0]
    receipt = {
        'schema': SCHEMA,
        'seam': seam,
        'semantic_edition': edition['edition'],
        'semantic_edition_sha256': edition_sha256,
        'execution_identity_sha256': identity_sha256,
        'execution_wheel_sha256': wheel_sha256,
        'status': status,
        'result': {'ok': status == 'pass', 'status': status},
        'tool': tool,
        'recorded_utc': recorded_utc,
        'evidence': evidence,
        'non_claims': ['derived from normalized gate-result envelopes; the emitter does not execute the gate'],
    }
    Path(out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(ROOT / 'docs/semantic-edition/flash-1017-sem-v5.json'))
    parser.add_argument('--seam', required=True)
    parser.add_argument('--identity', required=True)
    parser.add_argument('--wheel', required=True)
    parser.add_argument('--result', action='append', required=True)
    parser.add_argument('--tool', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    try:
        receipt = emit(args.edition, args.seam, args.identity, args.wheel,
                        args.result, args.out, args.tool)
    except ValueError as exc:
        print(f'FAIL emit seam receipt: {exc}')
        return 1
    print(f"PASS emitted {receipt['schema']}: seam={receipt['seam']} status={receipt['status']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
