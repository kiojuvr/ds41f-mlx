"""Integration: a real gate -> gate-result envelope -> seam receipt -> conformance.

The index gate writes its own result JSON.  The common runner executes it and wraps
the result with the candidate identity, wheel, edition hash, seam and gate; the
emitter then produces the seam receipt the conformance tool consumes.  This is the
path the earlier unit tests skipped by constructing envelopes directly.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_semantic_conformance as conformance
from tools import check_semantic_edition as checker
from tools import emit_seam_receipt
from tools import run_common_gate
from tools import run_semantic_gate
from tests.test_semantic_baseline import EDITION, IDENTITY, WHEEL, Workspace, _all_pass

ROOT = Path(__file__).resolve().parents[1]
SEAM = 'indexer-index-k-publication'


def _fake_admission(tmp_path: Path):
    state_path = tmp_path / 'deployment-state.json'
    state_path.write_text(json.dumps({
        'after': {'status': 'PASS', 'identity_sha256': IDENTITY,
                  'ds41f_wheel_sha256': WHEEL},
        'installed': {'source_commit': 'a' * 40, 'manifest_sha256': 'b' * 64},
        'ds41f_wheel_sha256': WHEEL,
    }))
    record_path = tmp_path / 'admission.json'
    record_path.write_text(json.dumps({
        'schema': 'ds41f.admission-record.v1',
        'status': 'PASS',
        'identity_sha256': IDENTITY,
        'wheel_sha256': WHEEL,
        'checkpoint_variant': 'flash-1017',
        'numerical_profile': 'flash-1017-pre-woa-fp8-v1',
        'source': str(state_path),
        'source_sha256': hashlib.sha256(state_path.read_bytes()).hexdigest(),
        'tool': 'test',
    }))
    return record_path


def _fake_candidate_python(tmp_path: Path) -> Path:
    path = tmp_path / 'fake-python'
    real_python = Path('/Volumes/SDXC-512/ds41f-1017/bin/python')
    real = shlex.quote(str(real_python)) if real_python.exists() else shlex.quote(sys.executable)
    probe = json.dumps({
        'ok': True,
        'origin': '/tmp/fake/site-packages/ds41f_mlx/__init__.py',
        'site': '/tmp/fake/site-packages',
        'source_commit': 'a' * 40,
        'manifest_sha256': 'b' * 64,
        'identity_sha256': IDENTITY,
    })
    path.write_text("#!/bin/sh\nif [ \"$1\" = \"-I\" ]; then\n  echo '" + probe
                    + "'\n  exit 0\nfi\nexec " + real + " \"$@\"\n")
    path.chmod(0o755)
    return path


def test_real_index_gate_flows_through_runner_emitter_and_conformance(tmp_path):
    raw = tmp_path / 'index-gate.json'
    envelope = tmp_path / 'index-envelope.json'
    seam_receipt = tmp_path / 'index-seam-receipt.json'
    inspect = tmp_path / 'candidate-inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': IDENTITY}))
    candidate = _fake_candidate_python(tmp_path)
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/run_semantic_gate.py'),
         '--seam', SEAM, '--admission-record', str(_fake_admission(tmp_path)),
         '--candidate-python', str(candidate), '--candidate-inspect', str(inspect),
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
    assert emitted['result'] == {'ok': True, 'status': 'pass'}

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
    candidate = _fake_candidate_python(tmp_path)
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/run_semantic_gate.py'),
         '--seam', COMMON_SEAM, '--admission-record', str(_fake_admission(tmp_path)),
         '--candidate-python', str(candidate), '--candidate-inspect', str(inspect),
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
    candidate = _fake_candidate_python(tmp_path)
    with pytest.raises(ValueError, match='path must be fresh'):
        run_semantic_gate.run(
            EDITION, SEAM, raw, tmp_path / 'out.json',
            admission_record=_fake_admission(tmp_path),
            candidate_python=candidate, candidate_inspect=inspect)


def test_runner_refuses_a_worktree_python_without_the_installed_package(tmp_path):
    inspect = tmp_path / 'inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': IDENTITY}))
    with pytest.raises(ValueError, match='candidate probe failed'):
        run_semantic_gate.run(
            EDITION, SEAM, tmp_path / 'raw.json', tmp_path / 'out.json',
            admission_record=_fake_admission(tmp_path),
            candidate_python=sys.executable, candidate_inspect=inspect)


def test_runner_refuses_a_seam_without_a_registered_command(tmp_path):
    with pytest.raises(ValueError, match='not registered'):
        run_semantic_gate.run(
            EDITION, 'fixture:attention-output-projection', tmp_path / 'raw.json', tmp_path / 'out.json',
            identity_sha256=IDENTITY, wheel_sha256=WHEEL)


def test_pytest_skipped_required_case_is_not_run(tmp_path):
    xml = tmp_path / 'junit.xml'
    xml.write_text('<testsuites><testsuite tests="1" skipped="1" failures="0" errors="0">'
                   '<testcase classname="tests.test_x" name="test_a"><skipped/></testcase>'
                   '</testsuite></testsuites>')
    assert run_common_gate._pytest_status(xml) == 'not_run'
    xml.write_text('<testsuites><testsuite tests="1" skipped="0" failures="0" errors="0">'
                   '<testcase classname="tests.test_x" name="test_a"/></testsuite></testsuites>')
    assert run_common_gate._pytest_status(xml) == 'pass'
    xml.write_text('<testsuites><testsuite tests="1" skipped="0" failures="1" errors="0">'
                   '<testcase classname="tests.test_x" name="test_a"><failure/></testcase>'
                   '</testsuite></testsuites>')
    assert run_common_gate._pytest_status(xml) == 'fail'
    xml.write_text('<testsuites><testsuite tests="2" skipped="1" failures="1" errors="0">'
                   '<testcase classname="tests.test_x" name="test_a"><failure/></testcase>'
                   '<testcase classname="tests.test_x" name="test_b"><skipped/></testcase>'
                   '</testsuite></testsuites>')
    assert run_common_gate._pytest_status(xml) == 'fail'
    xml.write_text('<testsuites><testsuite tests="0" skipped="0" failures="0" errors="0"/></testsuites>')
    assert run_common_gate._pytest_status(xml) == 'not_run'


PROJECTION_SEAM = 'fixture:attention-output-projection-1017'
CHECKPOINT_1017 = Path('/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
INSTALLED_PYTHON = Path('/Volumes/SDXC-512/ds41f-1017/bin/python')
PROJECTION_FIXTURE = ROOT / 'docs/semantic-edition/fixtures/attention-output-projection-1017-official-reference-fixture.json'


def test_real_projection_gate_flows_to_conformance(tmp_path):
    if not (CHECKPOINT_1017.exists() and INSTALLED_PYTHON.exists() and PROJECTION_FIXTURE.exists()):
        pytest.skip('1017 checkpoint, installed runtime or projection fixture is not mounted')
    raw = tmp_path / 'projection.json'
    envelope = tmp_path / 'projection-envelope.json'
    seam_receipt = tmp_path / 'projection-receipt.json'
    inspect = tmp_path / 'candidate-inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': IDENTITY}))
    candidate = _fake_candidate_python(tmp_path)
    env = dict(os.environ)
    env['DS41F_CHECKPOINT'] = str(CHECKPOINT_1017)
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/run_semantic_gate.py'),
         '--seam', PROJECTION_SEAM, '--admission-record', str(_fake_admission(tmp_path)),
         '--candidate-python', str(candidate), '--candidate-inspect', str(inspect),
         '--result', str(raw), '--out', str(envelope)],
        cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)
    assert completed.returncode == 0, (completed.stdout, completed.stderr[-2000:])
    document = json.loads(envelope.read_text())
    assert document['ok'] is True
    raw_document = json.loads(raw.read_text())
    assert raw_document['fixture'] == str(PROJECTION_FIXTURE.resolve())
    assert raw_document['fixture_sha256'] == hashlib.sha256(PROJECTION_FIXTURE.read_bytes()).hexdigest()
    assert document['detail']['gate_consumer_sha256'] == checker.sha256_file(
        ROOT / 'tools/run_native_attention_output_projection_1017_against_official_reference.py')

    emitted = emit_seam_receipt.emit(EDITION, PROJECTION_SEAM, IDENTITY, WHEEL,
                                     [str(envelope)], seam_receipt, 'real projection gate')
    assert emitted['status'] == 'pass'
    edition = checker.load(EDITION)
    workspace = Workspace(tmp_path / 'workspace')
    payload = _all_pass(edition, workspace)
    payload['seam_receipts'] = [
        path for path in payload['seam_receipts']
        if json.loads(Path(path).read_text())['seam'] != PROJECTION_SEAM
    ]
    payload['seam_receipts'].append(str(seam_receipt))
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'conforms'


RUNTIME_HC_POST_TOOL = ROOT / 'tools/check_runtime_hc_post_against_fixture.py'
REVISED_HC_FFN_FIXTURE = ROOT / 'docs/semantic-edition/fixtures/hc-ffn-moe-subblock-official-reference-fixture-flash-1017.json'
CHECKPOINT_1017 = Path('/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
ARCHIVED_HC_FFN_FIXTURE = ROOT / 'docs/semantic-edition/fixtures/archive/hc-ffn-moe-subblock-official-reference-fixture-3eebd769.json'
CANDIDATE_PYTHON = Path('/Volumes/SDXC-512/ds41f-candidate-a9bc961/bin/python')


def test_candidate_runtime_hc_post_matches_the_revised_fixture(tmp_path):
    if not (CANDIDATE_PYTHON.exists() and REVISED_HC_FFN_FIXTURE.exists()):
        pytest.skip('candidate runtime or revised hc-ffn fixture is not mounted')
    out = tmp_path / 'runtime-hc-post.json'
    completed = subprocess.run(
        [str(CANDIDATE_PYTHON), str(RUNTIME_HC_POST_TOOL),
         '--fixture', str(REVISED_HC_FFN_FIXTURE), '--out', str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, (completed.stdout, completed.stderr[-2000:])
    record = json.loads(out.read_text())
    assert record['bit_exact'] is True
    assert record['max_bf16_ulp'] == 0
    assert record['runtime_module'].startswith('/Volumes/SDXC-512/ds41f-candidate-a9bc961/')


def test_candidate_runtime_hc_post_rejects_the_archived_fixture(tmp_path):
    if not (CANDIDATE_PYTHON.exists() and ARCHIVED_HC_FFN_FIXTURE.exists()):
        pytest.skip('candidate runtime or archived hc-ffn fixture is not mounted')
    out = tmp_path / 'runtime-hc-post-old.json'
    completed = subprocess.run(
        [str(CANDIDATE_PYTHON), str(RUNTIME_HC_POST_TOOL),
         '--fixture', str(ARCHIVED_HC_FFN_FIXTURE), '--out', str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 1
    record = json.loads(out.read_text())
    assert record['ok'] is False
    assert record['max_bf16_ulp'] > 1


EXPERT_PATH_TOOL = ROOT / 'tools/check_runtime_hc_ffn_expert_path.py'


def test_runtime_expert_path_tool_runs_against_the_fixture(tmp_path):
    if not (CANDIDATE_PYTHON.exists() and CHECKPOINT_1017.exists()
            and REVISED_HC_FFN_FIXTURE.exists()):
        pytest.skip('candidate runtime, 1017 checkpoint or fixture is not mounted')
    out = tmp_path / 'runtime-expert.json'
    completed = subprocess.run(
        [str(CANDIDATE_PYTHON), str(EXPERT_PATH_TOOL),
         '--fixture', str(REVISED_HC_FFN_FIXTURE), '--out', str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert completed.returncode in (0, 1), (completed.stdout[-2000:], completed.stderr[-2000:])
    record = json.loads(out.read_text())
    assert record['schema'] == 'ds41f.runtime-hc-ffn-expert-path.v1'
    assert record['fixture_sha256'] == hashlib.sha256(REVISED_HC_FFN_FIXTURE.read_bytes()).hexdigest()
    assert record['checkpoint'] == str(CHECKPOINT_1017)
    stages = {row['stage']: row for row in record['stages']}
    assert set(stages) >= {'routing', 'weighted_intermediate', 'w2_contribution',
                           'routed_sum', 'shared_expert', 'shared_merge', 'full_moe_output'}
    assert stages['routing']['ok'] is True
    assert record['first_difference'] in {None, *stages}
    assert record['ok'] is (record['first_difference'] is None)


def test_bf16_ulp_ordering_is_monotonic_across_the_sign_boundary():
    from tools import check_runtime_hc_ffn_expert_path as expert
    from tools import check_runtime_hc_post_against_fixture as hpost
    import numpy as np

    def bits(value):
        return np.array([value], np.uint16)

    def distance(tool, a, b):
        return int(abs(int(tool._ordered(bits(a))[0]) - int(tool._ordered(bits(b))[0])))

    for tool in (expert, hpost):
        assert distance(tool, 0xBF80, 0x4080) == 32768  # -1.0 vs +4.0
        assert distance(tool, 0x3F80, 0xBF80) == 32512  # +1.0 vs -1.0
        assert distance(tool, 0x0000, 0x8000) == 0      # +0.0 vs -0.0
        assert distance(tool, 0x3F80, 0x3F81) == 1      # adjacent values
        assert distance(tool, 0x3F80, 0x3F82) == 2


MTP_EXPERT_TOOL = ROOT / 'tools/check_runtime_hc_ffn_expert_path_mtp.py'


def test_runtime_mtp_expert_path_compares_the_actual_moe_output(tmp_path):
    if not (CANDIDATE_PYTHON.exists() and CHECKPOINT_1017.exists()
            and REVISED_HC_FFN_FIXTURE.exists()):
        pytest.skip('candidate runtime, 1017 checkpoint or fixture is not mounted')
    out = tmp_path / 'runtime-mtp-expert.json'
    completed = subprocess.run(
        [str(CANDIDATE_PYTHON), str(MTP_EXPERT_TOOL),
         '--fixture', str(REVISED_HC_FFN_FIXTURE), '--out', str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=1800)
    assert completed.returncode in (0, 1), (completed.stdout[-2000:], completed.stderr[-2000:])
    record = json.loads(out.read_text())
    assert record['schema'] == 'ds41f.runtime-hc-ffn-expert-path-mtp.v1'
    assert record['loader'] == 'omlx.patches.deepseek_v41.loading.load(preserve_mtp=True)'
    assert record['actual_moe_output'] == 'loaded MTP MoE __call__(x, image_mask=None)'
    assert record['checkpoint'] == str(CHECKPOINT_1017)
    stages = {row['stage']: row for row in record['stages']}
    assert set(stages) >= {'routing', 'weighted_intermediate', 'w2_contribution',
                           'routed_sum', 'shared_expert', 'shared_merge', 'full_moe_output'}
    assert stages['routing']['ok'] is True
    assert record['first_difference'] in {None, *stages}
    assert record['ok'] is (record['first_difference'] is None)
