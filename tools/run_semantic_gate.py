#!/usr/bin/env python3
"""Run one semantic gate and wrap its result in a ds41f.gate-result.v1 envelope.

The runner executes the gate command, requires the command's JSON result to expose
a verdict, checks the exit code agrees with that verdict, and binds the result to
the seam, gate, edition hash, candidate identity and wheel.  This is the path from a
real gate output to the emitter; the raw result alone is never accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402

GATE_RESULT_SCHEMA = 'ds41f.gate-result.v1'


def derive_ok(document: Any) -> bool | None:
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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    edition_file: str | Path,
    seam: str,
    command: str,
    result_file: str | Path,
    out: str | Path,
    *,
    identity_sha256: str | None = None,
    wheel_sha256: str | None = None,
    admission_record: str | Path | None = None,
    tool: str | None = None,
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
    if admission_record:
        record = json.loads(Path(admission_record).read_text())
        if record.get('schema') != edition_checker.ADMISSION_SCHEMA or record.get('status') != 'PASS':
            raise ValueError('admission record is not a PASS ds41f.admission-record.v1')
        identity_sha256 = record.get('identity_sha256')
        wheel_sha256 = record.get('wheel_sha256')
    for label, value in (('identity', identity_sha256), ('wheel', wheel_sha256)):
        if not isinstance(value, str) or not edition_checker.SHA.fullmatch(value):
            raise ValueError(f'{label} must be 64-hex')
    if not str(command).strip():
        raise ValueError('command is required')

    completed = subprocess.run(command, shell=True, cwd=ROOT, capture_output=True, text=True)
    result_path = Path(result_file)
    if not result_path.exists():
        raise ValueError(f'gate result is missing after the command: {result_file}')
    try:
        document = json.loads(result_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f'gate result is not JSON: {result_file} ({exc})') from exc
    ok = derive_ok(document)
    if ok is None:
        raise ValueError(f'gate result has no derivable verdict: {result_file}')
    if (completed.returncode == 0) != ok:
        raise ValueError(
            f'gate exit code {completed.returncode} disagrees with the result verdict {ok}')
    envelope = {
        'schema': GATE_RESULT_SCHEMA,
        'seam': seam,
        'gate': gate,
        'semantic_edition': edition['edition'],
        'semantic_edition_sha256': edition_checker.sha256_file(Path(edition_file)),
        'execution_identity_sha256': identity_sha256,
        'execution_wheel_sha256': wheel_sha256,
        'tool': tool or command,
        'ok': ok,
        'detail': {
            'result': str(result_path),
            'result_sha256': _sha(result_path),
            'exit_code': completed.returncode,
            'stdout_tail': completed.stdout[-2000:],
            'stderr_tail': completed.stderr[-2000:],
        },
    }
    envelope_problems = edition_checker.gate_result_errors(
        envelope, seam=seam, gate=gate, semantic_edition=edition['edition'],
        edition_sha256=envelope['semantic_edition_sha256'],
        identity_sha256=identity_sha256, wheel_sha256=wheel_sha256)
    if envelope_problems:
        raise ValueError(f'envelope is invalid: {envelope_problems}')
    Path(out).write_text(json.dumps(envelope, indent=2, sort_keys=True) + '\n')
    return envelope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'))
    parser.add_argument('--seam', required=True)
    parser.add_argument('--command', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--identity')
    parser.add_argument('--wheel')
    parser.add_argument('--admission-record')
    parser.add_argument('--tool')
    args = parser.parse_args()
    try:
        envelope = run(args.edition, args.seam, args.command, args.result, args.out,
                       identity_sha256=args.identity, wheel_sha256=args.wheel,
                       admission_record=args.admission_record, tool=args.tool)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f'FAIL run semantic gate: {exc}')
        return 1
    print(f"PASS gate envelope: seam={envelope['seam']} gate={envelope['gate']} ok={envelope['ok']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
