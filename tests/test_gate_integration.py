"""Integration: a real gate -> gate-result envelope -> seam receipt -> conformance.

The index gate writes its own result JSON.  The common runner executes it and wraps
the result with the candidate identity, wheel, edition hash, seam and gate; the
emitter then produces the seam receipt the conformance tool consumes.  This is the
path the earlier unit tests skipped by constructing envelopes directly.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_semantic_conformance as conformance
from tools import check_semantic_edition as checker
from tools import emit_seam_receipt
from tools import run_semantic_gate
from tests.test_semantic_baseline import EDITION, IDENTITY, WHEEL, Workspace, _all_pass

ROOT = Path(__file__).resolve().parents[1]
SEAM = 'indexer-index-k-publication'


def test_real_index_gate_flows_through_runner_emitter_and_conformance(tmp_path):
    raw = tmp_path / 'index-gate.json'
    envelope = tmp_path / 'index-envelope.json'
    seam_receipt = tmp_path / 'index-seam-receipt.json'
    command = f'{shlex.quote(sys.executable)} {ROOT / "tools/check_index_publication_1017.py"} --out {raw}'
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/run_semantic_gate.py'),
         '--seam', SEAM, '--identity', IDENTITY, '--wheel', WHEEL,
         '--command', command, '--result', str(raw), '--out', str(envelope)],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, (completed.stdout, completed.stderr)

    document = json.loads(envelope.read_text())
    assert document['schema'] == 'ds41f.gate-result.v1'
    assert document['seam'] == SEAM
    assert document['ok'] is True
    assert document['gate'] == checker.expand_seams(checker.load(EDITION))[SEAM]['gate']

    emitted = emit_seam_receipt.emit(EDITION, SEAM, IDENTITY, WHEEL,
                                     [str(envelope)], seam_receipt, 'real index gate')
    assert emitted['status'] == 'pass'
    assert emitted['result'] == {'ok': True}

    edition = checker.load(EDITION)
    workspace = Workspace(tmp_path / 'workspace')
    payload = _all_pass(edition, workspace)
    payload['seam_receipts'] = [
        path for path in payload['seam_receipts']
        if json.loads(Path(path).read_text())['seam'] != SEAM
    ]
    payload['seam_receipts'].append(str(seam_receipt))
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'conforms'


def test_runner_refuses_a_result_without_a_verdict(tmp_path):
    raw = tmp_path / 'no-verdict.json'
    raw.write_text(json.dumps({'detail': 'no verdict'}))
    with pytest.raises(ValueError, match='no derivable verdict'):
        run_semantic_gate.run(
            EDITION, SEAM, f'{shlex.quote(sys.executable)} -c "pass"', raw,
            tmp_path / 'out.json', identity_sha256=IDENTITY, wheel_sha256=WHEEL)


def test_runner_refuses_an_exit_code_that_disagrees_with_the_verdict(tmp_path):
    raw = tmp_path / 'passed.json'
    raw.write_text(json.dumps({'ok': True}))
    command = f'{shlex.quote(sys.executable)} -c "import sys; sys.exit(1)"'
    with pytest.raises(ValueError, match='exit code'):
        run_semantic_gate.run(
            EDITION, SEAM, command, raw, tmp_path / 'out.json',
            identity_sha256=IDENTITY, wheel_sha256=WHEEL)
