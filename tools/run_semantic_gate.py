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
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402

GATE_RESULT_SCHEMA = 'ds41f.gate-result.v1'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    edition_file: str | Path,
    seam: str,
    result_file: str | Path,
    out: str | Path,
    *,
    identity_sha256: str | None = None,
    wheel_sha256: str | None = None,
    admission_record: str | Path | None = None,
    candidate_python: str | Path | None = None,
    candidate_inspect: str | Path | None = None,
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
    template = seams[seam].get('gate_command')
    if not template:
        raise ValueError(f'gate command is not registered for seam: {seam}')
    if not admission_record:
        raise ValueError('an admission record is required to bind the gate to an install')
    record = json.loads(Path(admission_record).read_text())
    if record.get('schema') != edition_checker.ADMISSION_SCHEMA or record.get('status') != 'PASS':
        raise ValueError('admission record is not a PASS ds41f.admission-record.v1')
    identity_sha256 = record.get('identity_sha256')
    wheel_sha256 = record.get('wheel_sha256')
    state_path = record.get('source')
    if not isinstance(state_path, str) or not state_path.strip():
        raise ValueError('admission record has no installation source')
    state = Path(state_path)
    if not state.is_absolute():
        state = ROOT / state
    if not state.exists():
        raise ValueError(f'admission source is missing: {state_path}')
    state_document = json.loads(state.read_text())
    installed = state_document.get('installed') or {}
    expected_manifest = installed.get('manifest_sha256')
    expected_commit = installed.get('source_commit')
    state_wheel = state_document.get('ds41f_wheel_sha256')
    if not isinstance(expected_manifest, str) or not isinstance(state_wheel, str):
        raise ValueError('admission source lacks manifest or wheel provenance')
    if wheel_sha256 != state_wheel:
        raise ValueError('admission wheel differs from the installation record')
    for label, value in (('identity', identity_sha256), ('wheel', wheel_sha256)):
        if not isinstance(value, str) or not edition_checker.SHA.fullmatch(value):
            raise ValueError(f'{label} must be 64-hex')
    if not candidate_inspect:
        raise ValueError('candidate inspect is required to bind the gate environment')
    inspect_path = Path(candidate_inspect)
    if not inspect_path.exists():
        raise ValueError(f'candidate inspect is missing: {candidate_inspect}')
    inspect_document = json.loads(inspect_path.read_text())
    if inspect_document.get('status') != 'PASS':
        raise ValueError('candidate inspect status is not PASS')
    if inspect_document.get('identity_sha256') != identity_sha256:
        raise ValueError('candidate inspect identity differs from the admission record')
    python = Path(candidate_python) if candidate_python else Path(sys.executable)
    if not python.exists():
        raise ValueError(f'candidate python is missing: {python}')
    probe = subprocess.run([str(python), '-I', str(ROOT / 'tools/probe_candidate_env.py')],
                           cwd=ROOT, capture_output=True, text=True)
    try:
        probe_document = json.loads(probe.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f'candidate probe did not return JSON: {probe.stdout[-300:]}') from exc
    if not probe_document.get('ok'):
        raise ValueError(f"candidate probe failed: {probe_document.get('error')}")
    origin = probe_document.get('origin')
    site = probe_document.get('site')
    if not isinstance(origin, str) or not isinstance(site, str) or not origin.startswith(site):
        raise ValueError('candidate probe origin is not under its site-packages')
    if probe_document.get('identity_sha256') != identity_sha256:
        raise ValueError('candidate probe identity differs from the admission record')
    probe_commit = probe_document.get('source_commit')
    probe_manifest = probe_document.get('manifest_sha256')
    if probe_manifest != expected_manifest:
        raise ValueError('candidate probe manifest differs from the installation record')
    if expected_commit and probe_commit != expected_commit:
        raise ValueError('candidate probe source commit differs from the installation record')
    result_path = Path(result_file)
    if result_path.exists():
        raise ValueError(f'gate result path must be fresh; it already exists: {result_file}')
    result_path.parent.mkdir(parents=True, exist_ok=True)
    info = seams[seam]
    consumer = info.get('consumer')
    if consumer:
        consumer_path = ROOT / consumer
        if not consumer_path.exists() or edition_checker.sha256_file(consumer_path) != info.get('consumer_sha256'):
            raise ValueError(f'registered consumer bytes differ from the edition: {consumer}')
    command = template.format(python=shlex.quote(str(python)),
                              result=shlex.quote(str(result_path)))
    env = dict(os.environ)
    env['DS41F_CANDIDATE_GATE'] = '1'
    completed = subprocess.run(command, shell=True, cwd=ROOT, capture_output=True, text=True, env=env)
    if not result_path.exists():
        raise ValueError(f'gate result is missing after the registered command: {result_file}')
    try:
        document = json.loads(result_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f'gate result is not JSON: {result_file} ({exc})') from exc
    status = edition_checker.derive_gate_status(document)
    if status is None:
        raise ValueError(f'gate result has no derivable verdict: {result_file}')
    ok = status == 'pass'
    info = seams[seam]
    fixture = info.get('fixture')
    if info.get('checkpoint') and not Path(str(info['checkpoint'])).exists():
        raise ValueError(f"registered fixture checkpoint is missing: {info['checkpoint']}")
    if fixture:
        fixture_path = ROOT / fixture
        expected_fixture_sha = info.get('fixture_sha256')
        if not fixture_path.exists():
            raise ValueError(f'registered fixture is missing: {fixture}')
        if expected_fixture_sha and edition_checker.sha256_file(fixture_path) != expected_fixture_sha:
            raise ValueError(f'registered fixture bytes differ from the edition: {fixture}')
        if 'fixture_sha256' in document and document.get('fixture_sha256') != expected_fixture_sha:
            raise ValueError('gate result fixture hash differs from the edition')
        if 'fixture' in document and Path(str(document.get('fixture'))).resolve() != fixture_path.resolve():
            raise ValueError('gate result fixture differs from the edition')
    if status != 'not_run' and (completed.returncode == 0) != ok:
        raise ValueError(
            f'gate exit code {completed.returncode} disagrees with the result verdict {status}')
    envelope = {
        'schema': GATE_RESULT_SCHEMA,
        'seam': seam,
        'gate': gate,
        'semantic_edition': edition['edition'],
        'semantic_edition_sha256': edition_checker.sha256_file(Path(edition_file)),
        'execution_identity_sha256': identity_sha256,
        'execution_wheel_sha256': wheel_sha256,
        'tool': command,
        'ok': ok,
        'status': status,
        'detail': {
            'result': str(result_path),
            'result_sha256': _sha(result_path),
            'exit_code': completed.returncode,
            'stdout_tail': completed.stdout[-2000:],
            'stderr_tail': completed.stderr[-2000:],
            'candidate_python': str(python),
            'candidate_origin': origin,
            'candidate_site': site,
            'candidate_source_commit': probe_commit,
            'candidate_identity_sha256': probe_document.get('identity_sha256'),
            'candidate_manifest_sha256': probe_manifest,
            'gate_consumer': consumer,
            'gate_consumer_sha256': edition_checker.sha256_file(ROOT / consumer) if consumer else None,
            'candidate_inspect': str(inspect_path),
            'candidate_inspect_sha256': _sha(inspect_path),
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
    parser.add_argument('--result', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--identity')
    parser.add_argument('--wheel')
    parser.add_argument('--admission-record')
    parser.add_argument('--candidate-python')
    parser.add_argument('--candidate-inspect', required=True)
    args = parser.parse_args()
    try:
        envelope = run(args.edition, args.seam, args.result, args.out,
                       identity_sha256=args.identity, wheel_sha256=args.wheel,
                       admission_record=args.admission_record,
                       candidate_python=args.candidate_python,
                       candidate_inspect=args.candidate_inspect)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f'FAIL run semantic gate: {exc}')
        return 1
    print(f"PASS gate envelope: seam={envelope['seam']} gate={envelope['gate']} ok={envelope['ok']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
