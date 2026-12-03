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
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402

COMMON_SCHEMA = 'ds41f.common-gate.v1'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _derive(document: Any) -> bool | None:
    return edition_checker.derive_gate_verdict(document)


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
        raw = result_path.with_suffix('.consumer.json')
        if raw.exists():
            raw.unlink()
        completed = subprocess.run([sys.executable, str(consumer), '--out', str(raw)],
                                   cwd=ROOT, capture_output=True, text=True)
        if not raw.exists():
            raise ValueError(f'consumer did not write a result: {consumer} ({completed.stderr[-500:]})')
        consumer_document = json.loads(raw.read_text())
        ok = _derive(consumer_document)
        if ok is None:
            raise ValueError(f'consumer result has no verdict: {consumer}')
        document.update({
            'ok': ok,
            'kind': 'fixture',
            'detail': {
                'consumer': str(consumer),
                'consumer_result': str(raw),
                'consumer_result_sha256': _sha(raw),
                'consumer_schema': consumer_document.get('schema'),
            },
        })
    elif info.get('gate_node'):
        node = info['gate_node']
        completed = subprocess.run([sys.executable, '-m', 'pytest', node, '-q'],
                                   cwd=ROOT, capture_output=True, text=True)
        document.update({
            'ok': completed.returncode == 0,
            'kind': 'pytest',
            'detail': {
                'node': node,
                'exit_code': completed.returncode,
                'stdout_tail': completed.stdout[-2000:],
                'stderr_tail': completed.stderr[-2000:],
            },
        })
    elif info.get('gate_tool'):
        tool = ROOT / info['gate_tool']
        output = ROOT / info.get('gate_tool_output', '')
        if not info.get('gate_tool_output'):
            raise ValueError(f'tool seam has no gate_tool_output: {seam}')
        if output.exists():
            output.unlink()
        completed = subprocess.run([sys.executable, str(tool)], cwd=ROOT,
                                   capture_output=True, text=True)
        if not output.exists():
            raise ValueError(f'gate tool did not write its output: {output}')
        tool_document = json.loads(output.read_text())
        ok = _derive(tool_document)
        if ok is None:
            raise ValueError(f'gate tool result has no verdict: {tool}')
        document.update({
            'ok': ok,
            'kind': 'tool',
            'detail': {
                'tool': str(tool),
                'tool_result': str(output),
                'tool_result_sha256': _sha(output),
                'tool_schema': tool_document.get('schema'),
            },
        })
    else:
        raise ValueError(f'seam has no common gate implementation: {seam}')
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
    print(f"PASS common gate: seam={document['seam']} kind={document['kind']} ok={document['ok']}")
    return 0 if document['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
