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
    inspect = tmp_path / 'candidate-inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': IDENTITY}))
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/run_semantic_gate.py'),
         '--seam', SEAM, '--identity', IDENTITY, '--wheel', WHEEL,
         '--candidate-python', sys.executable, '--candidate-inspect', str(inspect),
         '--result', str(raw), '--out', str(envelope)],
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


COMMON_SEAM = 'fixture:rmsnorm'
ORIGINAL_FLASH = Path('/Volumes/KIOXIA-PRO-1/models/deepseek-ai/DeepSeek-V4.1-Flash')


def test_common_adapter_fixture_gate_flows_to_conformance(tmp_path):
    if not (ORIGINAL_FLASH / 'model-00003-of-00048.safetensors').exists():
        pytest.skip('original Flash checkpoint is not mounted')
    raw = tmp_path / 'rmsnorm-gate.json'
    envelope = tmp_path / 'rmsnorm-envelope.json'
    seam_receipt = tmp_path / 'rmsnorm-receipt.json'
    inspect = tmp_path / 'candidate-inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': IDENTITY}))
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/run_semantic_gate.py'),
         '--seam', COMMON_SEAM, '--identity', IDENTITY, '--wheel', WHEEL,
         '--candidate-python', sys.executable, '--candidate-inspect', str(inspect),
         '--result', str(raw), '--out', str(envelope)],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    document = json.loads(envelope.read_text())
    assert document['ok'] is True
    assert document['detail']['result'] == str(raw)
    raw_document = json.loads(raw.read_text())
    assert raw_document['schema'] == 'ds41f.common-gate.v1'
    assert raw_document['kind'] == 'fixture'

    emitted = emit_seam_receipt.emit(EDITION, COMMON_SEAM, IDENTITY, WHEEL,
                                     [str(envelope)], seam_receipt, 'rmsnorm common gate')
    assert emitted['status'] == 'pass'

    edition = checker.load(EDITION)
    workspace = Workspace(tmp_path / 'workspace')
    payload = _all_pass(edition, workspace)
    payload['seam_receipts'] = [
        path for path in payload['seam_receipts']
        if json.loads(Path(path).read_text())['seam'] != COMMON_SEAM
    ]
    payload['seam_receipts'].append(str(seam_receipt))
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'conforms'


def test_runner_refuses_a_preexisting_result_path(tmp_path):
    raw = tmp_path / 'existing.json'
    raw.write_text(json.dumps({'ok': True}))
    inspect = tmp_path / 'inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': IDENTITY}))
    with pytest.raises(ValueError, match='path must be fresh'):
        run_semantic_gate.run(
            EDITION, SEAM, raw, tmp_path / 'out.json',
            identity_sha256=IDENTITY, wheel_sha256=WHEEL,
            candidate_python=sys.executable, candidate_inspect=inspect)


def test_runner_refuses_a_seam_without_a_registered_command(tmp_path):
    with pytest.raises(ValueError, match='not registered'):
        run_semantic_gate.run(
            EDITION, 'fixture:attention-output-projection', tmp_path / 'raw.json', tmp_path / 'out.json',
            identity_sha256=IDENTITY, wheel_sha256=WHEEL)
