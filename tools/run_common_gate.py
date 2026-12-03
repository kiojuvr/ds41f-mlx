#!/usr/bin/env python3
"""Run the edition-registered common gate for one seam and write a normalized result.

Fixture seams run their registered consumer tool; test seams run their registered
pytest node; tool seams run their registered tool and read its JSON output. The
adapter writes a ``ds41f.common-gate.v1`` document with the seam, kind, raw result
provenance and verdict; the runner wraps it in the candidate-bound envelope.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    if os.environ.get('DS41F_CANDIDATE_GATE') == '1':
        sys.path.append(str(ROOT))
    else:
        sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402

COMMON_SCHEMA = 'ds41f.common-gate.v1'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _derive(document: Any) -> bool | None:
    return edition_checker.derive_gate_verdict(document)


def _pytest_testcase_counts(xml_path: Path) -> dict[str, int] | None:
    if not xml_path.exists():
        return None
    root = ET.parse(xml_path).getroot()
    counts = {'tests': 0, 'skipped': 0, 'failures': 0, 'errors': 0}
    for case in root.iter('testcase'):
        counts['tests'] += 1
        if case.find('failure') is not None:
            counts['failures'] += 1
        elif case.find('error') is not None:
            counts['errors'] += 1
        elif case.find('skipped') is not None:
            counts['skipped'] += 1
    return counts


def _pytest_suite_counts(xml_path: Path) -> dict[str, int] | None:
    if not xml_path.exists():
        return None
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
    counts = {'tests': 0, 'skipped': 0, 'failures': 0, 'errors': 0}
    for suite in suites:
        for key in counts:
            counts[key] += int(suite.get(key, 0))
    return counts


def _pytest_status(xml_path: Path) -> str:
    """Read the JUnit testcases; failures/errors outrank skips, which are not_run."""
    counts = _pytest_testcase_counts(xml_path)
    if counts is None:
        return 'fail'
    if counts['failures'] or counts['errors']:
        return 'fail'
    if counts['tests'] == 0 or counts['skipped'] > 0:
        return 'not_run'
    return 'pass'


def run(edition_file: str | Path, seam: str, out: str | Path) -> dict[str, Any]:
    edition = edition_checker.load(edition_file)
    problems = edition_checker.validate_edition(edition)
    if problems:
        raise ValueError(f'invalid semantic edition: {problems}')
    seams = edition_checker.expand_seams(edition)
    if seam not in seams:
        raise ValueError(f'unknown seam: {seam}')
    info = seams[seam]
    result_path = Path(out)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    document: dict[str, Any] = {'schema': COMMON_SCHEMA, 'seam': seam}
    if info.get('fixture'):
        consumer = info.get('consumer')
        if not consumer:
            raise ValueError(f'fixture seam has no consumer: {seam}')
        consumer = ROOT / consumer
        fixture = info.get('fixture')
        if not fixture:
            raise ValueError(f'fixture seam has no registered fixture: {seam}')
        fixture_path = ROOT / fixture
        if not fixture_path.exists():
            raise ValueError(f'registered fixture is missing: {fixture}')
        raw = result_path.with_suffix('.consumer.json')
        sidecar = Path(str(raw) + '.origin.json')
        for stale in (raw, sidecar):
            if stale.exists():
                stale.unlink()
        checkpoint = info.get('checkpoint')
        consumer_source = consumer.read_text()
        wrapper_args = [sys.executable, str(ROOT / 'tools/run_fixture_consumer.py'),
                        str(consumer), str(raw), str(fixture_path)]
        if checkpoint and '--checkpoint' in consumer_source:
            wrapper_args.append(str(checkpoint))
        completed = subprocess.run(wrapper_args, cwd=ROOT, capture_output=True, text=True)
        if not raw.exists():
            raise ValueError(f'consumer did not write a result: {consumer} ({completed.stderr[-500:]})')
        consumer_document = json.loads(raw.read_text())
        consumer_ok = _derive(consumer_document)
        if consumer_ok is None:
            raise ValueError(f'consumer result has no verdict: {consumer}')
        consumer_exit = completed.returncode
        status = 'pass' if (consumer_ok is True and consumer_exit == 0) else 'fail'
        origin_document = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        document.update({
            'ok': status == 'pass',
            'status': status,
            'kind': 'fixture',
            'detail': {
                'consumer': str(consumer),
                'consumer_sha256': _sha(consumer),
                'fixture': str(fixture_path.resolve()),
                'fixture_sha256': _sha(fixture_path),
                'consumer_exit_code': consumer_exit,
                'fixture_checkpoint': checkpoint if checkpoint and '--checkpoint' in consumer_source else None,
                'consumer_ok': bool(consumer_ok),
                'consumer_result': str(raw),
                'consumer_result_sha256': _sha(raw),
                'consumer_schema': consumer_document.get('schema'),
                'consumer_origin': origin_document.get('import_origin'),
                'consumer_site': origin_document.get('import_site'),
            },
        })
    elif info.get('gate_node'):
        node = info['gate_node']
        xml = result_path.with_suffix('.junit.xml')
        if xml.exists():
            xml.unlink()
        test_env = dict(os.environ)
        test_env.pop('DS41F_CANDIDATE_GATE', None)
        completed = subprocess.run([sys.executable, '-m', 'pytest', node, '-q',
                                    f'--junitxml={xml}'], cwd=ROOT, capture_output=True,
                                   text=True, env=test_env)
        status = _pytest_status(xml)
        head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True).stdout.strip() or None
        dirty = bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'],
                                    capture_output=True, text=True).stdout.strip())
        document.update({
            'ok': status == 'pass',
            'status': status,
            'kind': 'pytest',
            'detail': {
                'node': node,
                'exit_code': completed.returncode,
                'junit': str(xml),
                'junit_sha256': _sha(xml) if xml.exists() else None,
                'counts': _pytest_testcase_counts(xml),
                'suite_counts': _pytest_suite_counts(xml),
                'source_head': head,
                'source_dirty': dirty,
                'stdout_tail': completed.stdout[-2000:],
                'stderr_tail': completed.stderr[-2000:],
            },
        })
    else:
        raise ValueError(f'seam has no common gate implementation: {seam}')
    if os.environ.get('DS41F_CANDIDATE_GATE') == '1':
        import ds41f_mlx
        import sysconfig
        origin = Path(ds41f_mlx.__file__).resolve()
        site = Path(sysconfig.get_paths()['purelib']).resolve()
        if not origin.is_relative_to(site):
            raise ValueError(f'common gate loaded ds41f_mlx from {origin}, not {site}')
    document['execution_source'] = 'source_test' if info.get('gate_node') else 'installed_wheel'
    document['tool'] = f'{Path(sys.executable).name} {seam} common gate'
    result_path.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')
    return document


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'))
    parser.add_argument('--seam', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    try:
        document = run(args.edition, args.seam, args.out)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f'FAIL common gate: {exc}')
        return 1
    print(f"COMMON GATE: seam={document['seam']} kind={document['kind']} status={document['status']}")
    return 0 if document['status'] == 'pass' else (2 if document['status'] == 'not_run' else 1)


if __name__ == '__main__':
    raise SystemExit(main())
