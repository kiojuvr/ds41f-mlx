"""Model-free regressions for the semantic edition, ledger, seam receipts and receipt.

The conformance input is deliberately evidence-first: a seam receipt is a gate
artifact and every evidence file it names is hash-verified.  These tests cover the
refusals for missing files, hash drift and identity drift, not only happy paths.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_semantic_conformance as conformance
from tools import emit_seam_receipt
from tools import record_admission_record
from tools import check_semantic_edition as checker
from tools import bridge_evidence

ROOT = Path(__file__).resolve().parents[1]
EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'
H5_EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v5.json'
# The live ledger moves with the current semantic edition. The v1 historical
# record is kept as an edition+ledger pair so the v1 candidate receipts and the
# 2026-12-04 bridge remain verifiable without rewriting the live ledger.
V1_PAIR = ROOT / 'docs/semantic-edition/historical/flash-1017-sem-v1'
V1_EDITION = V1_PAIR / 'flash-1017-sem-v1.json'
V1_LEDGER = V1_PAIR / 'execution-ledger.json'
IDENTITY = 'a' * 64
WHEEL = 'b' * 64


@pytest.fixture(scope='module')
def edition():
    return checker.load(EDITION)


@pytest.fixture(scope='module')
def ledger(edition):
    return checker.load(V1_LEDGER)


@pytest.fixture(scope='module')
def current_edition():
    return checker.load(H5_EDITION)


@pytest.fixture(scope='module')
def current_ledger(current_edition):
    return checker.load(checker.ledger_path(current_edition, H5_EDITION))


def _mutated(edition, mutate):
    bad = copy.deepcopy(edition)
    mutate(bad)
    return bad


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_edition_is_valid(edition):
    assert checker.validate_edition(edition) == []


def test_preserved_v1_ledger_is_valid(edition, ledger):
    assert checker.validate_ledger(ledger, edition) == []


def test_current_edition_is_valid(current_edition):
    assert checker.validate_edition(current_edition) == []


def test_current_ledger_is_valid(current_edition, current_ledger):
    assert checker.validate_ledger(current_ledger, current_edition,
                                   edition_sha256=checker.sha256_file(H5_EDITION)) == []


def test_h5_edition_requires_the_smoke_adoption_policy():
    h5 = checker.load(H5_EDITION)
    for key in ('adoption_reason', 'smoke', 'verification'):
        bad = copy.deepcopy(h5)
        del bad['adoption_policy']['performance'][key]
        assert any(key in problem for problem in checker.validate_edition(bad)), key


def test_measured_bridge_policy_stays_required_before_v5(edition):
    bad = copy.deepcopy(edition)
    del bad['adoption_policy']['performance']['minimum_effect']
    assert any('minimum_effect' in problem for problem in checker.validate_edition(bad))
    h5 = checker.load(H5_EDITION)
    assert not any('minimum_effect' in problem for problem in checker.validate_edition(h5))


def test_runtime_registration_matches_the_edition(edition):
    assert checker.runtime_cross_checks(edition) == []


def test_dependency_lock_still_pins_the_current_arm(current_edition, current_ledger):
    assert checker.lock_cross_check(current_ledger) == []


def test_fixture_and_gate_tool_hashes(edition):
    members = edition['fixture_family']['members']
    if not any((ROOT / member['fixture']).exists() for member in members):
        pytest.skip('retained fixture evidence is not present in this checkout')
    problems, summary = checker.evidence_checks(edition, require=False)
    assert problems == []
    assert summary['checked'] > 0


def test_checkpoint_reference_hashes_when_the_snapshot_is_present(edition):
    checkpoint = Path(edition['authorities']['model_data']['recorded_snapshot'])
    if not checkpoint.is_dir():
        pytest.skip('recorded checkpoint snapshot is not mounted')
    assert checker.checkpoint_checks(edition, checkpoint) == []


def test_every_required_seam_has_a_gate_command(edition):
    seams = checker.expand_seams(edition)
    required = {sid: seam for sid, seam in seams.items() if seam.get('required_for_conformance')}
    assert required
    for sid, seam in required.items():
        assert isinstance(seam.get('gate_command'), str) and '{result}' in seam['gate_command'], sid
        assert str(seam.get('gate_result_schema', '')).strip(), sid


def test_fixture_gate_command_is_retained(edition):
    seam = checker.expand_seams(edition)['fixture:attention-output-projection-1017']
    assert 'run_native_attention_output_projection_1017_against_official_reference.py' in seam['gate_command']


def test_adoption_ready_requires_a_valid_edition(tmp_path):
    archived = (ROOT / 'docs/semantic-edition/editions/'
                'flash-1017-sem-v1-662b18520205afc6124b3d61e60731ce4c91b51737c07222603b1f2f9ad262fd.json')
    out = tmp_path / 'check.json'
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/check_semantic_edition.py'),
         '--edition', str(archived), '--require-evidence', '--out', str(out)],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 1
    receipt = json.loads(out.read_text())
    assert receipt['ok'] is False
    assert receipt['adoption_ready'] is False


def test_recheck_fails_when_the_receipt_is_missing(tmp_path):
    checkpoint = Path('/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
    if not checkpoint.exists() or not (ROOT / '.git').exists():
        pytest.skip('checkpoint or git repository is not mounted')
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/recheck_archived_edition.py'),
         '--checkpoint', str(checkpoint), '--receipt', str(tmp_path / 'missing.json')],
        cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 1
    record = json.loads(completed.stdout)
    assert record['ok'] is False
    assert record['receipt_missing'].endswith('missing.json')


def test_archived_edition_rechecks_at_its_revision(tmp_path):
    checkpoint = Path('/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
    if not checkpoint.exists() or not (ROOT / '.git').exists():
        pytest.skip('checkpoint or git repository is not mounted')
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/recheck_archived_edition.py'),
         '--checkpoint', str(checkpoint)],
        cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, (completed.stdout, completed.stderr[-2000:])
    record = json.loads(completed.stdout)
    assert record['ok'] is True
    assert record['revision'] == '36419f0db1e3bab86c8a04e49079ccf6ea0ed29a'
    assert record['edition_matches_worktree'] is True
    assert record['receipt_matches_archived'] is True
    assert record['checker_returncode'] == 0


def test_runtime_expert_gate_rejects_a_contradictory_stage(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    for row in raw_document['stages']:
        if row['stage'] == 'weighted_intermediate':
            row['ok'] = False
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-stage-contradiction.json')
    workspace.receipt(seam, edition, evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('recorded stage verdict contradicts the measurement' in problem for problem in problems)


def test_runtime_expert_gate_rejects_a_tolerance_breach_with_ok_true(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    for row in raw_document['stages']:
        if row['stage'] == 'weighted_intermediate':
            row['max_bf16_ulp'] = 9999
            row['ok'] = True
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-tolerance-breach.json')
    workspace.receipt(seam, edition, evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('recorded stage verdict contradicts the measurement' in problem for problem in problems)


def test_runtime_expert_gate_accepts_a_consistent_failure(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    document['ok'] = False
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['ok'] = False
    raw_document['first_difference'] = 'full_moe_output'
    for row in raw_document['stages']:
        if row['stage'] == 'full_moe_output':
            row['max_bf16_ulp'] = 9999
            row['ok'] = False
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-consistent-fail.json')
    workspace.receipt(seam, edition, status='fail', evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt is not None
    assert receipt['verdict'] == 'does_not_conform'
    assert receipt['adoption_eligible'] is False


def test_runtime_expert_gate_accepts_a_triage_only_failure(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['first_difference'] = None
    for row in raw_document['stages']:
        if row['stage'] == 'weighted_intermediate':
            row['max_bf16_ulp'] = 9999
            row['ok'] = False
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-triage-only-fail.json')
    workspace.receipt(seam, edition, evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt is not None
    assert receipt['verdict'] == 'conforms'


def test_runtime_expert_gate_rejects_missing_stage_evidence(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document.pop('stages', None)
    raw_document.pop('fixture_sha256', None)
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-missing-stages.json')
    workspace.receipt(seam, edition, evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('runtime Expert stages are missing' in problem for problem in problems)
    assert any('runtime Expert fixture hash differs from the edition' in problem for problem in problems)


def test_runtime_expert_gate_accepts_unavailable_diagnostics(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['stages'] = [row for row in raw_document['stages']
                              if row['stage'] in ('routing', 'full_moe_output')]
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-unavailable-diagnostics.json')
    workspace.receipt(seam, edition, evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt is not None
    assert receipt['verdict'] == 'conforms'


def test_runtime_expert_gate_rejects_an_unmeasured_gating_stage(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    for row in raw_document['stages']:
        if row['stage'] == 'full_moe_output':
            row['available'] = False
            row['ok'] = None
            row['max_bf16_ulp'] = -1
            row['shape_matches'] = True
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-unmeasured-gating.json')
    workspace.receipt(seam, edition, evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('gating stage full_moe_output is unavailable' in problem for problem in problems)
    assert any('gating stage full_moe_output has no verdict' in problem for problem in problems)


def test_candidate_evidence_bundle_is_verifiable_without_original_deploy(tmp_path):
    bundle = ROOT / 'docs/semantic-edition/receipts/candidate-7a0ecbc'
    manifest = json.loads((bundle / 'manifest.json').read_text())
    assert manifest['path_map']['rule']
    for entry in manifest['files']:
        assert _sha(bundle / entry['bundle']) == entry['sha256'], entry['bundle']
    receipt = ROOT / manifest['conformance_receipt']['path']
    assert _sha(receipt) == manifest['conformance_receipt']['sha256']
    original = ROOT / '.deploy/candidate-7a0ecbc'
    hidden = original.with_name('candidate-7a0ecbc.bundle-test-hidden')
    if original.exists():
        original.rename(hidden)
    try:
        out = tmp_path / 'bundle-conformance.json'
        completed = subprocess.run(
            [sys.executable, str(ROOT / 'tools/check_semantic_conformance.py'),
             '--edition', str(V1_EDITION), '--input', str(bundle / 'input.json'),
             '--path-map', str(bundle / 'manifest.json'),
             '--receipt-root', str(ROOT), '--evidence-root', str(ROOT), '--out', str(out)],
            cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert completed.returncode == 0, (completed.stdout[-3000:], completed.stderr[-3000:])
        document = json.loads(out.read_text())
        assert document['verdict'] == 'conforms'
        assert document['adoption_eligible'] is True
    finally:
        if hidden.exists():
            hidden.rename(original)


def _deploy_source_from_bundle(bundle: Path, target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for name in ('admission.json', 'deployment-state.json', 'candidate-inspect.json'):
        shutil.copy2(bundle / name, target / name)
    shutil.copytree(bundle / 'seams', target / 'seams')
    shutil.copy2(bundle / 'input.captured.json', target / 'input.json')
    return target


def _tracked_deploy_source(tmp_path: Path) -> Path:
    return _deploy_source_from_bundle(
        ROOT / 'docs/semantic-edition/receipts/candidate-7a0ecbc', tmp_path / 'deploy-source')


def _relocated_checkout(tmp_path: Path) -> Path:
    edition_document = json.loads(EDITION.read_text())
    relocated = tmp_path / 'relocated'
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    for name in ('tools', 'ds41f_mlx', 'docs', 'release'):
        shutil.copytree(ROOT / name, relocated / name, ignore=ignore)
    (relocated / 'third_party/mtp').mkdir(parents=True, exist_ok=True)
    for name in ('normal-local.json', 'requirements-normal-local.lock'):
        source = ROOT / 'third_party/mtp' / name
        if source.exists():
            shutil.copy2(source, relocated / 'third_party/mtp' / name)
    for member in edition_document['fixture_family']['members']:
        source = ROOT / member['fixture']
        target = relocated / member['fixture']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return relocated


def _run_bundler(source: Path, target: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / 'tools/bundle_candidate_evidence.py'),
         '--deploy-dir', str(source), '--bundle-dir', str(target), *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=300)


def test_bundler_refuses_an_existing_bundle(tmp_path):
    source = _tracked_deploy_source(tmp_path)
    target = tmp_path / 'bundle'
    target.mkdir()
    sentinel = target / 'keep.txt'
    sentinel.write_text('keep')
    completed = _run_bundler(source, target)
    assert completed.returncode != 0
    assert sentinel.read_text() == 'keep'


def test_bundler_builds_in_a_temporary_directory(tmp_path):
    tracked = ROOT / 'docs/semantic-edition/receipts/candidate-7a0ecbc'
    source = _tracked_deploy_source(tmp_path)
    target = tmp_path / 'new-bundle'
    completed = _run_bundler(source, target, '--capture-manifest', str(tracked / 'manifest.json'))
    assert completed.returncode == 0, (completed.stdout[-3000:], completed.stderr[-3000:])
    manifest = json.loads((target / 'manifest.json').read_text())
    assert manifest['path_map']['rule']
    assert manifest['captured_deploy_dir'] == str(source.resolve())
    tracked_manifest = json.loads((tracked / 'manifest.json').read_text())
    tracked_sources = {entry['bundle']: entry['source'] for entry in tracked_manifest['files']}
    captured = {entry['bundle']: entry['source'] for entry in manifest['files']}
    assert captured['admission.json'] == tracked_sources['admission.json']
    assert captured['seams/receipt-fixture_rmsnorm.json'] == tracked_sources['seams/receipt-fixture_rmsnorm.json']
    for entry in manifest['files']:
        assert _sha(target / entry['bundle']) == entry['sha256'], entry['bundle']
    original = ROOT / '.deploy/candidate-7a0ecbc'
    hidden = original.with_name('candidate-7a0ecbc.bundle-build-test-hidden')
    if original.exists():
        original.rename(hidden)
    try:
        out = tmp_path / 'built-conformance.json'
        completed = subprocess.run(
            [sys.executable, str(ROOT / 'tools/check_semantic_conformance.py'),
             '--edition', str(V1_EDITION), '--input', str(target / 'input.json'),
             '--path-map', str(target / 'manifest.json'),
             '--receipt-root', str(ROOT), '--evidence-root', str(ROOT), '--out', str(out)],
            cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert completed.returncode == 0, (completed.stdout[-3000:], completed.stderr[-3000:])
        document = json.loads(out.read_text())
        assert document['verdict'] == 'conforms'
    finally:
        if hidden.exists():
            hidden.rename(original)


def test_bundler_force_only_replaces_a_verified_bundle(tmp_path):
    source = _tracked_deploy_source(tmp_path)
    fake = tmp_path / 'fake'
    fake.mkdir()
    sentinel = fake / 'keep.txt'
    sentinel.write_text('keep')
    assert _run_bundler(source, fake, '--force').returncode != 0
    assert sentinel.read_text() == 'keep'
    schema_only = tmp_path / 'schema-only'
    schema_only.mkdir()
    (schema_only / 'manifest.json').write_text(json.dumps(
        {'schema': 'ds41f.candidate-evidence-bundle.v1', 'files': []}))
    (schema_only / 'extra.txt').write_text('extra')
    assert _run_bundler(source, schema_only, '--force').returncode != 0
    assert (schema_only / 'extra.txt').read_text() == 'extra'
    tampered = tmp_path / 'tampered'
    tampered.mkdir()
    (tampered / 'keep.txt').write_text('keep')
    (tampered / 'manifest.json').write_text(json.dumps({
        'schema': 'ds41f.candidate-evidence-bundle.v1',
        'files': [{'bundle': 'keep.txt', 'sha256': '0' * 64}]}))
    assert _run_bundler(source, tampered, '--force').returncode != 0
    nested = tmp_path / 'nested'
    assert _run_bundler(source, nested).returncode == 0
    (nested / 'sub').mkdir()
    (nested / 'sub' / 'manifest.json').write_text('{}')
    assert _run_bundler(source, nested, '--force').returncode != 0
    broken = tmp_path / 'broken'
    assert _run_bundler(source, broken).returncode == 0
    (broken / 'dangling').symlink_to(broken / 'missing')
    assert _run_bundler(source, broken, '--force').returncode != 0
    valid = tmp_path / 'valid'
    assert _run_bundler(source, valid).returncode == 0
    assert _run_bundler(source, valid, '--force').returncode == 0


def test_candidate_evidence_bundle_verifies_from_a_relocated_checkout(tmp_path):
    relocated = _relocated_checkout(tmp_path)
    bundle = relocated / 'docs/semantic-edition/receipts/candidate-7a0ecbc'
    out = tmp_path / 'relocated-conformance.json'
    completed = subprocess.run(
        [sys.executable, str(relocated / 'tools/check_semantic_conformance.py'),
         '--edition', str(relocated / 'docs/semantic-edition/historical/flash-1017-sem-v1/flash-1017-sem-v1.json'),
         '--input', str(bundle / 'input.json'),
         '--path-map', str(bundle / 'manifest.json'),
         '--receipt-root', str(relocated), '--evidence-root', str(relocated), '--out', str(out)],
        cwd=relocated, capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, (completed.stdout[-4000:], completed.stderr[-4000:])
    document = json.loads(out.read_text())
    assert document['verdict'] == 'conforms'
    assert document['adoption_eligible'] is True


def test_bundler_rebuilds_a_bundle_in_a_relocated_checkout(tmp_path):
    relocated = _relocated_checkout(tmp_path)
    tracked = relocated / 'docs/semantic-edition/receipts/candidate-7a0ecbc'
    source = _deploy_source_from_bundle(tracked, tmp_path / 'relocated-deploy-source')
    rebuilt = tmp_path / 'rebuilt-bundle'
    completed = subprocess.run(
        [sys.executable, str(relocated / 'tools/bundle_candidate_evidence.py'),
         '--deploy-dir', str(source), '--bundle-dir', str(rebuilt),
         '--capture-manifest', str(tracked / 'manifest.json')],
        cwd=relocated, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, (completed.stdout[-3000:], completed.stderr[-3000:])
    manifest = json.loads((rebuilt / 'manifest.json').read_text())
    tracked_manifest = json.loads((tracked / 'manifest.json').read_text())
    tracked_sources = {entry['bundle']: entry['source'] for entry in tracked_manifest['files']}
    assert manifest['captured_repo_root'] == tracked_manifest['captured_repo_root']
    for entry in manifest['files']:
        if entry['bundle'] in tracked_sources:
            assert entry['source'] == tracked_sources[entry['bundle']], entry['bundle']
    out = tmp_path / 'rebuilt-conformance.json'
    completed = subprocess.run(
        [sys.executable, str(relocated / 'tools/check_semantic_conformance.py'),
         '--edition', str(relocated / 'docs/semantic-edition/historical/flash-1017-sem-v1/flash-1017-sem-v1.json'),
         '--input', str(rebuilt / 'input.json'),
         '--path-map', str(rebuilt / 'manifest.json'),
         '--receipt-root', str(relocated), '--evidence-root', str(relocated), '--out', str(out)],
        cwd=relocated, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, (completed.stdout[-4000:], completed.stderr[-4000:])
    document = json.loads(out.read_text())
    assert document['verdict'] == 'conforms'
    assert document['adoption_eligible'] is True


def test_bundler_force_rejects_a_symlinked_manifest(tmp_path):
    source = _tracked_deploy_source(tmp_path)
    target = tmp_path / 'bundle'
    assert _run_bundler(source, target).returncode == 0
    external = tmp_path / 'external-manifest.json'
    shutil.copy2(target / 'manifest.json', external)
    (target / 'manifest.json').unlink()
    (target / 'manifest.json').symlink_to(external)
    assert _run_bundler(source, target, '--force').returncode != 0
    assert (target / 'manifest.json').is_symlink()


def test_bundler_force_rejects_a_symlinked_output(tmp_path):
    source = _tracked_deploy_source(tmp_path)
    real = tmp_path / 'real-bundle'
    assert _run_bundler(source, real).returncode == 0
    link = tmp_path / 'bundle-link'
    link.symlink_to(real)
    assert _run_bundler(source, link, '--force').returncode != 0
    assert link.is_symlink()
    assert (real / 'manifest.json').exists()


def test_runtime_seam_references_the_1017_fixture(edition):
    seam = next(row for row in edition['seams'] if row['id'] == 'hc-ffn-moe-subblock-runtime')
    assert 'hc-ffn-moe-subblock-official-reference-fixture-flash-1017.json' in seam['oracle']['reference']
    member = next(row for row in edition['fixture_family']['members']
                  if row['id'] == 'fixture:hc-ffn-moe-subblock')
    assert member['reference_revision'] == 'flash-1017-e5decd76'
    assert member['fixture'].endswith('hc-ffn-moe-subblock-official-reference-fixture-flash-1017.json')


def test_runtime_expert_gate_accepts_shape_mismatch_diagnostics(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-ffn-moe-subblock-runtime'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    for row in raw_document['stages']:
        if row['stage'] not in ('routing', 'full_moe_output'):
            row.update({'available': False, 'ok': None, 'shape_matches': False})
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'runtime-shape-mismatch-diagnostics.json')
    workspace.receipt(seam, edition, evidence=[entry])
    payload = workspace.input(edition)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt is not None
    assert receipt['verdict'] == 'conforms'


def test_gate_tool_missing_lists_a_broken_runtime_expert_path(edition):
    assert checker.gate_tool_missing(edition) == []
    broken = copy.deepcopy(edition)
    for seam in broken['seams']:
        if seam['id'] == 'hc-ffn-moe-subblock-runtime':
            seam['gate_command'] = '{python} tools/missing_expert_gate.py --out {result}'
    assert checker.gate_tool_missing(broken) == [
        {'seam': 'hc-ffn-moe-subblock-runtime', 'tool': 'tools/missing_expert_gate.py'}]


def test_checker_reports_structure_and_gate_tool_readiness_separately(edition):
    assert checker.gate_tool_missing(edition) == []
    base = subprocess.run([sys.executable, str(ROOT / 'tools/check_semantic_edition.py')],
                          cwd=ROOT, capture_output=True, text=True)
    assert base.returncode == 0, base.stdout + base.stderr
    assert 'PASS semantic edition' in base.stdout
    assert 'ADOPTION GATE NOT READY' not in base.stdout


def test_reference_pass_without_runtime_receipt_is_incomplete(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    payload['seam_receipts'] = [
        path for path in payload['seam_receipts']
        if json.loads(Path(path).read_text())['seam'] != 'hc-ffn-moe-subblock-runtime'
    ]
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt is not None
    assert receipt['verdict'] == 'incomplete'
    assert receipt['adoption_eligible'] is False
    # The reference-only fixture is optional; only the runtime seam is required.
    assert 'fixture:hc-ffn-moe-subblock' not in conformance.template(edition)['required_seams']


def test_reference_hc_ffn_check_is_not_a_required_runtime_gate(edition):
    seams = checker.expand_seams(edition)
    reference = next(m for m in edition['fixture_family']['members']
                     if m['id'] == 'fixture:hc-ffn-moe-subblock')
    assert reference.get('required_for_conformance') is False
    assert reference.get('reference_check_only') is True
    runtime = seams['hc-ffn-moe-subblock-runtime']
    assert runtime.get('required_for_conformance') is True
    assert 'check_runtime_hc_ffn_expert_path_mtp.py' in runtime['gate_command']
    assert runtime.get('gate_result_schema') == 'ds41f.runtime-hc-ffn-expert-path-mtp.v1'


def test_oracle_revision_preserves_the_prior_edition(edition):
    revision = edition['oracle_revision']
    prior = ROOT / revision['prior_edition']['path']
    assert prior.exists()
    assert _sha(prior) == revision['prior_edition']['sha256']
    archived_receipt = ROOT / revision['prior_edition']['receipts'][0]
    receipt = json.loads(archived_receipt.read_text())
    assert receipt['semantic_edition_sha256'] == revision['prior_edition']['sha256']
    member = next(m for m in edition['fixture_family']['members']
                  if m['id'] == revision['fixture'])
    assert member['fixture_sha256'] == revision['new_fixture_sha256']
    old = ROOT / 'docs/semantic-edition/fixtures/archive/hc-ffn-moe-subblock-official-reference-fixture-3eebd769.json'
    assert old.exists()
    assert _sha(old) == revision['old_fixture_sha256']
    assert revision['prior_edition']['revision'] == '36419f0db1e3bab86c8a04e49079ccf6ea0ed29a'
    assert revision['prior_edition']['recheck'] == 'python tools/recheck_archived_edition.py'


def test_projection_1017_fixture_is_required(edition):
    member = next(m for m in edition['fixture_family']['members']
                  if m['id'] == 'fixture:attention-output-projection-1017')
    assert member['required_for_conformance'] is True
    assert member['reference_revision'] == 'flash-1017-e5decd76'
    assert member['delta_impact'] == 'none'


def test_coverage_gaps_are_closed(edition):
    assert edition['coverage_gaps']
    assert all(gap['status'] == 'closed' for gap in edition['coverage_gaps'])
    assert all(gap.get('closed_by') for gap in edition['coverage_gaps'])


def test_semantic_edition_has_no_mutable_execution_fields(edition):
    assert 'execution_edition' not in edition
    assert 'performance_reference' not in edition
    assert edition['execution_ledger'] == 'execution-ledger.json'
    ledger_file = checker.ledger_path(edition, EDITION)
    assert ledger_file.name == 'execution-ledger.json'
    assert ledger_file.exists()


def _mutate_oracle(bad):
    bad['seams'][0]['oracle']['provider'] = 'mlx'


def _mutate_comparison(bad):
    bad['seams'][0]['comparison'] = 'within-predeclared-tolerance'


def _mutate_trigger(bad):
    bad['change_triggers'].append({'id': 'mlx-version', 'description': 'a new MLX version'})


def _mutate_non_triggers(bad):
    bad['non_triggers'].remove('mlx-version')


def _mutate_affected_required(bad):
    member = next(m for m in bad['fixture_family']['members']
                  if m['delta_impact'] == 'operation-affected')
    member['required_for_conformance'] = True


def _mutate_reference_reuse(bad):
    lineage = bad['authorities']['model_semantics']['lineage']['original_flash']
    bad['authorities']['model_semantics']['files']['inference/model.py'] = lineage['inference/model.py']


def _mutate_mutable_execution(bad):
    bad['execution_edition'] = {'reference': {}}


def _mutate_gap_status(bad):
    bad['coverage_gaps'][0]['status'] = 'forgotten'


def _mutate_specified_seam(bad):
    bad['numerical_contract']['specified_arithmetic'][0]['seam'] = 'not-a-seam'


@pytest.mark.parametrize('mutate,match', [
    (_mutate_oracle, 'oracle provider'),
    (_mutate_comparison, 'comparison'),
    (_mutate_trigger, 'not an official authority event'),
    (_mutate_non_triggers, 'non_triggers is missing'),
    (_mutate_affected_required, 'operation-affected'),
    (_mutate_reference_reuse, 'must not reuse'),
    (_mutate_mutable_execution, 'mutable execution data'),
    (_mutate_gap_status, 'status must be open'),
    (_mutate_specified_seam, 'is not a seam'),
])
def test_edition_fails_closed(edition, mutate, match):
    problems = checker.validate_edition(_mutated(edition, mutate))
    assert any(match in problem for problem in problems), problems


def test_two_current_arms_are_rejected(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['arms'][1]['status'] = 'current'
    assert any('exactly one current arm' in problem for problem in checker.validate_ledger(bad, edition))


def test_current_arm_mismatch_is_rejected(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['current_arm'] = 'not-an-arm'
    assert any('current_arm' in problem for problem in checker.validate_ledger(bad, edition))


def test_measured_bridge_without_record_is_rejected(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['status'] = 'measured'
    bad['bridge']['measured'] = None
    assert any('measured bridge' in problem for problem in checker.validate_ledger(bad, edition))


def test_measured_bridge_receipt_hash_is_verified(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['receipt_sha256'] = '0' * 64
    assert any('measured bridge receipt hash differs' in problem
               for problem in checker.validate_ledger(bad, edition))


def test_ledger_bridge_performance_pass_must_match_receipt(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['performance_pass'] = True
    problems = checker.validate_ledger(bad, edition)
    assert any('performance_pass differs from the receipt' in problem for problem in problems)


def test_ledger_bridge_adoption_needs_arm_and_independent_reason(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['decision'] = 'adopted'
    problems = checker.validate_ledger(bad, edition)
    assert any('adopted_arm' in problem for problem in problems)
    assert any('independent_reason' in problem for problem in problems)


def test_ledger_bridge_conformance_receipt_is_verified(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['conformance_receipt'] = 'docs/missing-conformance.json'
    bad['bridge']['measured']['conformance_receipt_sha256'] = '0' * 64
    problems = checker.validate_ledger(bad, edition)
    assert any('conformance receipt is missing' in problem for problem in problems)


def test_ledger_bridge_summary_numbers_must_match_receipt(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['primary_8k']['paired_median_delta_pct'] = 1.234
    problems = checker.validate_ledger(bad, edition)
    assert any('primary_8k.paired_median_delta_pct differs' in problem for problem in problems)


def test_ledger_bridge_conformance_receipt_edition_is_pinned(tmp_path, edition, ledger):
    receipt = json.loads((ROOT / ledger['bridge']['measured']['conformance_receipt']).read_text())
    receipt['semantic_edition'] = 'some-other-edition'
    receipt['semantic_edition_sha256'] = '0' * 64
    other = tmp_path / 'other-edition-conformance.json'
    other.write_text(json.dumps(receipt, indent=2) + '\n')
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['conformance_receipt'] = str(other)
    bad['bridge']['measured']['conformance_receipt_sha256'] = checker.sha256_file(other)
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('conformance receipt semantic_edition differs' in problem for problem in problems)
    assert any('conformance receipt semantic_edition_sha256 differs from the bridge edition'
               in problem for problem in problems)


def test_ledger_bridge_measured_edition_must_match(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['semantic_edition_sha256'] = '0' * 64
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('neither the current edition nor a preserved edition' in problem
               for problem in problems)


def test_ledger_bridge_performance_pass_is_recomputed(tmp_path, edition, ledger):
    receipt = json.loads((ROOT / ledger['bridge']['measured']['receipt']).read_text())
    receipt['performance_pass'] = True
    other = tmp_path / 'bridge-pass.json'
    other.write_text(json.dumps(receipt, indent=2) + '\n')
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['receipt'] = str(other)
    bad['bridge']['measured']['receipt_sha256'] = checker.sha256_file(other)
    bad['bridge']['measured']['performance_pass'] = True
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('receipt performance_pass differs from the measured values' in problem
               for problem in problems)
    assert any('measured bridge performance_pass differs from the measured values' in problem
               for problem in problems)


def test_ledger_bridge_guardrail_pass_is_recomputed(tmp_path, edition, ledger):
    receipt = json.loads((ROOT / ledger['bridge']['measured']['receipt']).read_text())
    receipt['guardrails']['8192-cold']['ttft']['pass'] = False
    other = tmp_path / 'bridge-guardrail.json'
    other.write_text(json.dumps(receipt, indent=2) + '\n')
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['receipt'] = str(other)
    bad['bridge']['measured']['receipt_sha256'] = checker.sha256_file(other)
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('guardrail 8192-cold.ttft pass differs from the measured values' in problem
               for problem in problems)


def _copy_bridge_evidence(root):
    target = root / 'docs/performance-bridge-20261204'
    target.mkdir(parents=True)
    shutil.copy2(ROOT / 'docs/performance-bridge-20261204/installation-wheels.json',
                 target / 'installation-wheels.json')
    shutil.copytree(ROOT / 'docs/performance-bridge-20261204/raw', target / 'raw')


def test_ledger_bridge_historical_edition_uses_the_preserved_edition(tmp_path, edition, ledger):
    current_sha = checker.sha256_file(EDITION)
    editions = tmp_path / 'docs/semantic-edition/editions'
    editions.mkdir(parents=True)
    (editions / f'flash-1017-sem-v1-{current_sha}.json').write_bytes(EDITION.read_bytes())
    _copy_bridge_evidence(tmp_path)
    bad = copy.deepcopy(ledger)
    measured = bad['bridge']['measured']
    measured['receipt'] = str(ROOT / measured['receipt'])
    measured['report'] = str(ROOT / measured['report'])
    measured['conformance_receipt'] = str(ROOT / measured['conformance_receipt'])
    next_edition = copy.deepcopy(edition)
    next_edition['recorded'] = '2026-12-05'
    assert checker.validate_ledger(
        bad, next_edition, root=tmp_path, edition_sha256='f' * 64) == []


def _current_arm_ledger(ledger):
    bad = copy.deepcopy(ledger)
    candidate = bad['bridge']['measured']['candidate']
    for arm in bad['arms']:
        if arm.get('status') == 'current':
            arm['status'] = 'retired'
    arm = copy.deepcopy(bad['arms'][0])
    arm.update({'id': 'candidate-7a0ecbc', 'status': 'current',
                'wheel_sha256': candidate['wheel_sha256'],
                'identity_sha256': candidate['identity_sha256'],
                'evidence': 'docs/performance-bridge-20261204/README.md'})
    bad['arms'].append(arm)
    bad['current_arm'] = 'candidate-7a0ecbc'
    measured = bad['bridge']['measured']
    measured['receipt'] = str(ROOT / measured['receipt'])
    measured['report'] = str(ROOT / measured['report'])
    measured['conformance_receipt'] = str(ROOT / measured['conformance_receipt'])
    return bad


def _adopted_ledger(ledger):
    bad = _current_arm_ledger(ledger)
    measured = bad['bridge']['measured']
    measured['decision'] = 'adopted'
    measured['adopted_arm'] = 'candidate-7a0ecbc'
    measured['independent_reason'] = ('Required platform security support; the measured cost is '
                                      'recorded in the bridge receipt.')
    bad['performance_series'].append({
        'id': 'bridge-candidate', 'path': 'docs/performance-bridge-20261204/README.md',
        'arm': 'candidate-7a0ecbc', 'note': 'candidate bridge series (test)'})
    return bad


def _h5_adopted_ledger(tmp_path, ledger, *, smoke_status='PASS',
                       conformance_edition='flash-1017-sem-v5',
                       smoke_identity='f' * 64,
                       upstream='f581aec46495d8a3a95d2c01f46e0b8b9faf842d'):
    conformance = {
        'schema': 'ds41f.semantic-conformance.v1',
        'semantic_edition': conformance_edition,
        'semantic_edition_sha256': checker.sha256_file(H5_EDITION),
        'verdict': 'conforms',
        'adoption_eligible': True,
        'evidence_verified': True,
        'coverage_complete': True,
        'execution': {'name': 'candidate-h5', 'wheel_sha256': 'e' * 64,
                      'identity_sha256': 'f' * 64},
    }
    conformance_path = tmp_path / 'conformance-h5.json'
    conformance_path.write_text(json.dumps(conformance) + '\n')
    smoke = {
        'schema': 'ds41f.measurement-variance.v1',
        'status': smoke_status,
        'identity': {'identity_sha256': smoke_identity},
        'cases': {'8192-cold': {'trace': {'cached_tokens': 0}},
                  '32768-cold': {'trace': {'cached_tokens': 0}}},
    }
    smoke_path = tmp_path / 'smoke-h5.json'
    smoke_path.write_text(json.dumps(smoke) + '\n')
    bad = copy.deepcopy(ledger)
    for arm in bad['arms']:
        if arm.get('status') == 'current':
            arm['status'] = 'retired'
    arm = copy.deepcopy(bad['arms'][0])
    arm.update({'id': 'candidate-h5', 'status': 'current', 'recorded': '2026-12-05',
                'wheel_sha256': 'e' * 64, 'identity_sha256': 'f' * 64,
                'mlx': '0.32.5', 'mlx_metal': '0.32.5',
                'evidence': 'docs/mlx-upgrade-0.32.5.md'})
    bad['arms'].append(arm)
    bad['current_arm'] = 'candidate-h5'
    bad['edition'] = 'flash-1017-sem-v5'
    bad['bridge'] = {'status': 'not_measured',
                     'policy': 'baseline-adoption-v5: performance measurement is diagnostic'}
    bad['adoption'] = {
        'policy': 'baseline-adoption-v5',
        'reason': 'upstream-tracking',
        'upstream': {'repository': 'ml-explore/mlx', 'commit': upstream},
        'verification': {
            'conformance_receipt': str(conformance_path),
            'conformance_receipt_sha256': checker.sha256_file(conformance_path),
            'checks': ['1017-mtp', 'index', 'conformance', 'identity',
                       'wheel-install', 'seams'],
        },
        'smoke': {'receipt': str(smoke_path), 'sha256': checker.sha256_file(smoke_path)},
    }
    return bad


def _validate_h5(h5, ledger, root):
    edition = json.loads(H5_EDITION.read_text())
    return checker.validate_ledger(
        h5, edition, edition_sha256=checker.sha256_file(H5_EDITION),
        previous_ledger=ledger, root=root)


def test_h5_adoption_with_upstream_evidence_is_allowed(tmp_path, ledger):
    h5 = _h5_adopted_ledger(tmp_path, ledger)
    assert _validate_h5(h5, ledger, tmp_path) == []


def test_h5_adoption_requires_evidence(tmp_path, ledger):
    h5 = _h5_adopted_ledger(tmp_path, ledger)
    del h5['adoption']
    assert any('must record adoption evidence' in problem
               for problem in _validate_h5(h5, ledger, tmp_path))


def test_h5_adoption_rejects_failed_smoke(tmp_path, ledger):
    h5 = _h5_adopted_ledger(tmp_path, ledger, smoke_status='FAIL')
    assert any('smoke receipt is not PASS' in problem
               for problem in _validate_h5(h5, ledger, tmp_path))


def test_h5_adoption_rejects_wrong_conformance_edition(tmp_path, ledger):
    h5 = _h5_adopted_ledger(tmp_path, ledger, conformance_edition='flash-1017-sem-v1')
    assert any('conformance receipt edition differs' in problem
               for problem in _validate_h5(h5, ledger, tmp_path))


def test_h5_adoption_rejects_short_upstream(tmp_path, ledger):
    h5 = _h5_adopted_ledger(tmp_path, ledger, upstream='deadbeef')
    assert any('40-hex' in problem for problem in _validate_h5(h5, ledger, tmp_path))


def test_h5_adoption_smoke_identity_must_match(tmp_path, ledger):
    h5 = _h5_adopted_ledger(tmp_path, ledger, smoke_identity='9' * 64)
    assert any('smoke identity differs' in problem
               for problem in _validate_h5(h5, ledger, tmp_path))


def test_adopted_bridge_at_the_current_edition_is_allowed(edition, ledger):
    bad = _adopted_ledger(ledger)
    assert checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION),
        previous_ledger=ledger) == []


def _bridge_with_receipt_mutation(tmp_path, ledger, mutate):
    receipt = json.loads((ROOT / ledger['bridge']['measured']['receipt']).read_text())
    mutate(receipt)
    path = tmp_path / 'bridge-mutated.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['receipt'] = str(path)
    bad['bridge']['measured']['receipt_sha256'] = checker.sha256_file(path)
    return bad


def test_bridge_receipt_arms_must_match_the_ledger_arms(tmp_path, edition, ledger):
    def mutate(receipt):
        receipt['arms']['a']['identity_sha256'] = '0' * 64
    bad = _bridge_with_receipt_mutation(tmp_path, ledger, mutate)
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('receipt arm a identity differs from the control' in problem for problem in problems)


def test_ledger_bridge_raw_cases_are_regenerated(tmp_path, edition, ledger):
    def mutate(receipt):
        primary = receipt['cases']['8192-cold']
        primary['A'] = primary['A'][:1]
        primary['C'] = primary['C'][:1]
        primary['paired_deltas_pct'] = primary['paired_deltas_pct'][:1]
        receipt['performance_pass'] = True
    bad = _bridge_with_receipt_mutation(tmp_path, ledger, mutate)
    bad['bridge']['measured']['performance_pass'] = True
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('case 8192-cold.A differs from the measured values' in problem
               for problem in problems)
    assert any('performance_pass differs from the raw runs' in problem for problem in problems)


def test_ledger_bridge_guardrails_are_complete(tmp_path, edition, ledger):
    def mutate(receipt):
        del receipt['guardrails']['32768-cold']
    bad = _bridge_with_receipt_mutation(tmp_path, ledger, mutate)
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('guardrails for all seven cases' in problem for problem in problems)


def test_ledger_bridge_installation_record_binds_the_wheels(tmp_path, edition, ledger):
    def mutate(receipt):
        receipt['arms']['a']['wheel_sha256'] = '0' * 64
    bad = _bridge_with_receipt_mutation(tmp_path, ledger, mutate)
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('installation record arm a wheel differs from the receipt' in problem
               for problem in problems)


def test_bridge_candidate_identity_must_match_the_ledger(edition, ledger):
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['candidate']['identity_sha256'] = 'e' * 64
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('receipt arm c identity differs from the candidate' in problem for problem in problems)
    assert any('conformance identity differs from the candidate' in problem for problem in problems)


def test_adopted_arm_identity_must_match_the_candidate(edition, ledger):
    bad = _adopted_ledger(ledger)
    arm = next(item for item in bad['arms'] if item.get('status') == 'current')
    arm['identity_sha256'] = 'e' * 64
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION), previous_ledger=ledger)
    assert any('adopted arm identity differs from the candidate' in problem for problem in problems)


def test_adoption_control_arm_must_be_the_previous_current(edition, ledger):
    bad = _adopted_ledger(ledger)
    bad['bridge']['measured']['control_arm']['id'] = 'prod-2026-12-03-e11-wpv1'
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION), previous_ledger=ledger)
    assert any('must measure the previous current arm as the control' in problem
               for problem in problems)


def test_removed_performance_series_is_rejected(edition, ledger):
    bad = copy.deepcopy(ledger)
    removed = bad['performance_series'].pop(0)['id']
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION), previous_ledger=ledger)
    assert any(f'performance series {removed} was removed' in problem for problem in problems)


def test_new_adoption_requires_a_new_performance_series(edition, ledger):
    bad = _adopted_ledger(ledger)
    bad['performance_series'] = [entry for entry in bad['performance_series']
                                 if entry.get('id') != 'bridge-candidate']
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION), previous_ledger=ledger)
    assert any('must add a performance series for the adopted arm' in problem
               for problem in problems)


def test_duplicate_performance_series_id_is_rejected(edition, ledger):
    bad = copy.deepcopy(ledger)
    first = bad['performance_series'][0]
    bad['performance_series'].insert(1, dict(first, path='docs/duplicate-series.md'))
    problems = checker.validate_ledger(bad, edition)
    assert any('performance_series ids must be unique' in problem for problem in problems)


def test_bridge_validator_rejects_a_failed_run():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    raw['status'] = 'FAIL'
    with pytest.raises(ValueError, match='status is not PASS'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'], record['arms']['a'])


def test_bridge_validator_rejects_a_wrong_capture_order():
    manifest = json.loads((ROOT / 'docs/performance-bridge-20261204/raw/manifest.json').read_text())
    ends = {entry['label']: entry['end_utc'] for entry in manifest['runs']}
    ends['A1'], ends['A2'] = ends['A2'], ends['A1']
    with pytest.raises(ValueError, match='AB/BA/AB'):
        bridge_evidence.validate_order(ends)


def test_bridge_validator_requires_the_run_installation_to_match():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    entry = dict(record['arms']['a'], wheel_digest_source='direct_url')
    raw['installation'] = {'status': 'PASS', 'wheel_sha256': '0' * 64,
                           'direct_url_sha256': entry['direct_url_sha256'],
                           'installed_record_sha256': entry['installed_record_sha256'],
                           'wheel_digest_source': 'direct_url', 'wheel_record_matches': True}
    with pytest.raises(ValueError, match='wheel_sha256 differs'):
        bridge_evidence.validate_run(raw, 'A', entry['venv'], entry)


def test_bridge_validator_requires_installation_for_new_runs():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    assert 'installation' not in raw
    with pytest.raises(ValueError, match='not a fixed legacy capture'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'],
                                     record['arms']['a'], '0' * 64)


def test_bridge_validator_rejects_a_self_declared_legacy_run():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    entry = dict(record['arms']['a'])
    entry['legacy_run_sha256'] = ['0' * 64]
    with pytest.raises(ValueError, match='not a fixed legacy capture'):
        bridge_evidence.validate_run(raw, 'A', entry['venv'], entry, '0' * 64)


def test_bridge_validator_rejects_a_cached_cold_case():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    case = next(item for item in raw['cases'] if item['label'] == '8192-cold')
    case['state'] = 'paired continuation'
    case['trace']['cached_tokens'] = 300000
    with pytest.raises(ValueError, match='state is not'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'],
                                     record['arms']['a'], record['arms']['a']['run_sha256'][0])


def test_bridge_validator_recomputes_the_rate_from_the_trace():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    case = next(item for item in raw['cases'] if item['label'] == '8192-cold')
    case['derived']['decode_tokens_per_s'] = 500.0
    with pytest.raises(ValueError, match='rate differs from the trace'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])


def test_bridge_validator_checks_the_prompt_length():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    case = next(item for item in raw['cases'] if item['label'] == '8192-cold')
    case['derived']['prompt_tokens'] = 128
    with pytest.raises(ValueError, match='prompt length is outside'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])


def test_bridge_validator_requires_the_installation_hashes():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    entry = dict(record['arms']['a'])
    entry.pop('direct_url_sha256')
    raw['installation'] = {'status': 'PASS', 'wheel_sha256': entry['wheel_sha256'],
                           'installed_record_sha256': entry['installed_record_sha256']}
    with pytest.raises(ValueError, match='installation record direct_url_sha256 is missing'):
        bridge_evidence.validate_run(raw, 'A', entry['venv'], entry, entry['run_sha256'][0])


def test_bridge_validator_requires_the_wheel_payload_match():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    entry = dict(record['arms']['a'], wheel_digest_source='direct_url')
    raw['installation'] = {'status': 'PASS', 'wheel_sha256': entry['wheel_sha256'],
                           'direct_url_sha256': entry['direct_url_sha256'],
                           'installed_record_sha256': entry['installed_record_sha256'],
                           'wheel_digest_source': 'direct_url', 'wheel_record_matches': False}
    with pytest.raises(ValueError, match='wheel payload does not match'):
        bridge_evidence.validate_run(raw, 'A', entry['venv'], entry, '0' * 64)


def test_bridge_validator_requires_the_response_usage():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    case = next(item for item in raw['cases'] if item['label'] == '8192-cold')
    case['response']['usage']['prompt_tokens'] = 128
    with pytest.raises(ValueError, match='prompt tokens differ from the response usage'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])


def test_bridge_validator_requires_a_warmup_for_new_runs():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    entry = dict(record['arms']['a'], wheel_digest_source='install-record')
    raw['installation'] = {'status': 'PASS', 'wheel_sha256': entry['wheel_sha256'],
                           'direct_url_sha256': entry['direct_url_sha256'],
                           'installed_record_sha256': entry['installed_record_sha256'],
                           'wheel_digest_source': 'install-record',
                           'wheel_record_matches': True}
    with pytest.raises(ValueError, match='no successful warm-up'):
        bridge_evidence.validate_run(raw, 'A', entry['venv'], entry)


def test_bridge_validator_requires_both_offset_arrays():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    case = next(item for item in raw['cases'] if item['label'] == '8192-cold')
    del case['trace']['dspark_offsets']
    with pytest.raises(ValueError, match='D-Spark offsets are missing'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])
    case['trace']['dspark_offsets'] = []
    with pytest.raises(ValueError, match='D-Spark offsets are missing'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])


def test_bridge_validator_requires_published_stochastic_runs():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    case = next(item for item in raw['cases'] if item['label'] == '8192-cold')
    case['trace']['cache_published'] = False
    with pytest.raises(ValueError, match='cache was not published'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])
    case['trace']['cache_published'] = True
    case['trace']['cancelled'] = True
    with pytest.raises(ValueError, match='run was cancelled'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])
    case['trace']['cancelled'] = False
    case['trace']['execution_sampling'] = 'greedy'
    with pytest.raises(ValueError, match='stochastically sampled'):
        bridge_evidence.validate_run(raw, 'A', record['arms']['a']['venv'])


def test_bridge_validator_accepts_an_install_record_digest():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    entry = dict(record['arms']['a'], wheel_digest_source='install-record')
    raw['installation'] = {'status': 'PASS', 'wheel_sha256': entry['wheel_sha256'],
                           'direct_url_sha256': entry['direct_url_sha256'],
                           'installed_record_sha256': entry['installed_record_sha256'],
                           'wheel_digest_source': 'install-record',
                           'wheel_record_matches': True}
    raw['warmup'] = {'status': 'PASS', 'prompt_tokens': 8, 'wall_s': 1.0}
    bridge_evidence.validate_run(raw, 'A', entry['venv'], entry)


def test_bridge_validator_requires_the_install_time_wheel_digest():
    raw = json.loads(gzip.decompress((ROOT / 'docs/performance-bridge-20261204/raw/'
                                      'arm-a-pair1b.json.gz').read_bytes()))
    record = json.loads((ROOT / 'docs/performance-bridge-20261204/'
                         'installation-wheels.json').read_text())
    entry = record['arms']['a']
    raw['installation'] = {'status': 'PASS', 'wheel_sha256': entry['wheel_sha256'],
                           'direct_url_sha256': entry['direct_url_sha256'],
                           'installed_record_sha256': entry['installed_record_sha256'],
                           'wheel_digest_source': 'direct_url', 'wheel_record_matches': True}
    with pytest.raises(ValueError, match='install-time digest'):
        bridge_evidence.validate_run(raw, 'A', entry['venv'], entry, '0' * 64)


def test_bridge_set_validation_requires_metadata():
    names = {'A1': 'arm-a-pair1b', 'A2': 'arm-a-pair2', 'A3': 'arm-a-pair3',
             'C1': 'arm-c-pair1b', 'C2': 'arm-c-pair2', 'C3': 'arm-c-pair3'}
    documents = {}
    for label, name in names.items():
        documents[label] = json.loads(gzip.decompress(
            (ROOT / f'docs/performance-bridge-20261204/raw/{name}.json.gz').read_bytes()))
    missing_harness = copy.deepcopy(documents)
    for document in missing_harness.values():
        document.pop('workload_script_sha256', None)
    with pytest.raises(ValueError, match='harness SHA-256 is missing'):
        bridge_evidence.validate_set(missing_harness)
    missing_dependencies = copy.deepcopy(documents)
    for document in missing_dependencies.values():
        document.pop('dependencies', None)
    with pytest.raises(ValueError, match='dependencies are missing'):
        bridge_evidence.validate_set(missing_dependencies)


def test_bridge_validator_requires_strictly_increasing_end_times():
    labels = list(bridge_evidence.RUN_LABELS)
    with pytest.raises(ValueError, match='UTC timestamp'):
        bridge_evidence.validate_order({label: 'not-a-timestamp' for label in labels})
    with pytest.raises(ValueError, match='strictly increase'):
        bridge_evidence.validate_order({label: '2026-12-04T00:00:00Z' for label in labels})


def test_bridge_set_validation_rejects_a_different_harness_or_request():
    names = {'A1': 'arm-a-pair1b', 'A2': 'arm-a-pair2', 'A3': 'arm-a-pair3',
             'C1': 'arm-c-pair1b', 'C2': 'arm-c-pair2', 'C3': 'arm-c-pair3'}
    documents = {}
    for label, name in names.items():
        documents[label] = json.loads(gzip.decompress(
            (ROOT / f'docs/performance-bridge-20261204/raw/{name}.json.gz').read_bytes()))
    bridge_evidence.validate_set(documents)
    bad_harness = copy.deepcopy(documents)
    bad_harness['A1']['workload_script_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='benchmark harness'):
        bridge_evidence.validate_set(bad_harness)
    bad_request = copy.deepcopy(documents)
    for case in bad_request['A1']['cases']:
        if case['label'] == '8192-cold':
            case['request_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='request bytes differ'):
        bridge_evidence.validate_set(bad_request)


def test_ledger_bridge_rejects_a_wrong_capture_order(tmp_path, edition, ledger):
    raw_copy = tmp_path / 'raw'
    raw_copy.mkdir()
    for archive in (ROOT / 'docs/performance-bridge-20261204/raw').glob('*.json.gz'):
        (raw_copy / archive.name).write_bytes(archive.read_bytes())
    manifest = json.loads((ROOT / 'docs/performance-bridge-20261204/raw/manifest.json').read_text())
    entries = {entry['label']: entry for entry in manifest['runs']}
    entries['A1']['end_utc'], entries['A2']['end_utc'] = entries['A2']['end_utc'], entries['A1']['end_utc']
    (raw_copy / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    def mutate(receipt):
        receipt['raw_bundle'] = {'path': str(raw_copy / 'manifest.json'),
                                 'sha256': checker.sha256_file(raw_copy / 'manifest.json')}
    bad = _bridge_with_receipt_mutation(tmp_path, ledger, mutate)
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION))
    assert any('AB/BA/AB' in problem for problem in problems)


def test_new_arm_without_a_measured_bridge_is_rejected(edition, ledger):
    bad = _current_arm_ledger(ledger)
    bad['bridge']['status'] = 'not_measured'
    bad['bridge']['measured'] = None
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION),
        previous_ledger=ledger)
    assert any('a new adoption must record a measured bridge' in problem for problem in problems)


def test_adopted_historical_bridge_is_rejected(tmp_path, edition, ledger):
    current_sha = checker.sha256_file(EDITION)
    editions = tmp_path / 'docs/semantic-edition/editions'
    editions.mkdir(parents=True)
    (editions / f'flash-1017-sem-v1-{current_sha}.json').write_bytes(EDITION.read_bytes())
    bad = _adopted_ledger(ledger)
    next_edition = copy.deepcopy(edition)
    next_edition['recorded'] = '2026-12-05'
    problems = checker.validate_ledger(
        bad, next_edition, root=tmp_path, edition_sha256='f' * 64,
        previous_ledger=ledger)
    assert any('a new adoption must use a bridge bound to the current edition' in problem
               for problem in problems)


def test_historical_adopted_bridge_survives_an_edition_revision(tmp_path, edition, ledger):
    current_sha = checker.sha256_file(EDITION)
    editions = tmp_path / 'docs/semantic-edition/editions'
    editions.mkdir(parents=True)
    (editions / f'flash-1017-sem-v1-{current_sha}.json').write_bytes(EDITION.read_bytes())
    _copy_bridge_evidence(tmp_path)
    adopted = _adopted_ledger(ledger)
    next_edition = copy.deepcopy(edition)
    next_edition['recorded'] = '2026-12-05'
    assert checker.validate_ledger(
        adopted, next_edition, root=tmp_path, edition_sha256='f' * 64,
        previous_ledger=copy.deepcopy(adopted)) == []


def test_bridge_evidence_is_read_from_the_validation_root(tmp_path, edition, ledger):
    target = tmp_path / 'docs/performance-bridge-20261204'
    target.mkdir(parents=True)
    shutil.copy2(ROOT / 'docs/performance-bridge-20261204/bridge.json', target / 'bridge.json')
    shutil.copy2(ROOT / 'docs/performance-bridge-20261204/installation-wheels.json',
                 target / 'installation-wheels.json')
    bad = copy.deepcopy(ledger)
    bad['bridge']['measured']['report'] = str(ROOT / bad['bridge']['measured']['report'])
    bad['bridge']['measured']['conformance_receipt'] = str(
        ROOT / bad['bridge']['measured']['conformance_receipt'])
    problems = checker.validate_ledger(
        bad, edition, root=tmp_path, edition_sha256=checker.sha256_file(EDITION))
    assert any('raw manifest is missing' in problem for problem in problems)


def test_existing_arm_payload_is_immutable(edition, ledger):
    bad = copy.deepcopy(ledger)
    arm = next(item for item in bad['arms'] if item.get('status') == 'current')
    arm['wheel_sha256'] = 'c' * 64
    arm['identity_sha256'] = 'd' * 64
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION),
        previous_ledger=ledger)
    assert any('changed wheel_sha256; register a new arm instead' in problem
               for problem in problems)
    assert any('changed identity_sha256; register a new arm instead' in problem
               for problem in problems)


def test_removed_arm_is_rejected(edition, ledger):
    bad = copy.deepcopy(ledger)
    removed = bad['arms'].pop(1)['id']
    problems = checker.validate_ledger(
        bad, edition, edition_sha256=checker.sha256_file(EDITION),
        previous_ledger=ledger)
    assert any(f'arm {removed} was removed; the ledger is append-only' in problem
               for problem in problems)


def test_adoption_diff_requires_a_readable_previous_ledger(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/check_semantic_edition.py'),
         '--previous-ledger', str(tmp_path / 'missing.json')],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 1
    assert 'previous ledger is missing' in completed.stdout


def test_adoption_diff_accepts_the_tracked_ledger_as_its_own_base(tmp_path):
    out = tmp_path / 'diff-check.json'
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/check_semantic_edition.py'),
         '--edition', str(H5_EDITION),
         '--previous-ledger', str(ROOT / 'docs/semantic-edition/execution-ledger.json'),
         '--out', str(out)],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert 'PASS semantic edition' in completed.stdout
    assert json.loads(out.read_text())['mode'] == 'adoption-diff'


def test_adoption_diff_json_null_is_rejected(tmp_path):
    previous = tmp_path / 'null.json'
    previous.write_text('null\n')
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'tools/check_semantic_edition.py'),
         '--previous-ledger', str(previous)],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 1
    assert 'previous ledger is not an object' in completed.stdout


class Workspace:
    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = IDENTITY
        self.wheel = WHEEL
        self.edition_sha = checker.sha256_file(EDITION)
        self.admission_source = self._file('admission-source.json', json.dumps({
            'after': {'status': 'PASS', 'identity_sha256': self.identity,
                      'ds41f_wheel_sha256': self.wheel},
            'installed': {'source_commit': 'a' * 40, 'manifest_sha256': 'b' * 64},
            'ds41f_wheel_sha256': self.wheel,
        }))
        self.candidate_inspect = self._file('candidate-inspect.json', json.dumps({
            'status': 'PASS', 'identity_sha256': self.identity,
        }))
        self.admission = self._file('admission.json', json.dumps({
            'schema': 'ds41f.admission-record.v1',
            'status': 'PASS',
            'identity_sha256': self.identity,
            'wheel_sha256': self.wheel,
            'checkpoint_variant': 'flash-1017',
            'numerical_profile': 'flash-1017-pre-woa-fp8-v1',
            'source': str(self.admission_source),
            'source_sha256': _sha(self.admission_source),
            'tool': 'test',
        }))
        self.receipts: list[str] = []
        self.by_seam: dict[str, str] = {}

    def _file(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text)
        return path

    def gate_result(self, seam: str, edition: dict, *, ok: bool = True,
                    gate: str | None = None, identity: str | None = None,
                    wheel: str | None = None, edition_sha: str | None = None) -> dict:
        seam_info = checker.expand_seams(edition)[seam]
        schema = seam_info.get('gate_result_schema')
        raw_document = {'schema': schema, 'ok': ok}
        if schema == 'ds41f.common-gate.v1':
            raw_document['seam'] = seam
            raw_document['status'] = 'pass' if ok else 'fail'
            raw_document['execution_source'] = seam_info.get('execution_source')
            if seam_info.get('fixture'):
                consumer_result = self._file(f'consumer-{seam.replace(":", "_")}.json',
                                             json.dumps({'ok': ok}))
                raw_document['kind'] = 'fixture'
                fixture_path = (ROOT / seam_info['fixture']).resolve() if seam_info.get('fixture') else None
                raw_document['detail'] = {
                    'consumer': str((ROOT / seam_info['consumer']).resolve()) if seam_info.get('consumer') else '',
                    'consumer_sha256': _sha((ROOT / seam_info['consumer']).resolve()) if seam_info.get('consumer') else None,
                    'consumer_result': str(consumer_result),
                    'consumer_result_sha256': _sha(consumer_result),
                    'consumer_origin': '/tmp/fake/site-packages/ds41f_mlx/__init__.py',
                    'consumer_site': '/tmp/fake/site-packages',
                    'fixture': str(fixture_path) if fixture_path else None,
                    'fixture_sha256': _sha(fixture_path) if fixture_path and fixture_path.exists() else None,
                    'fixture_checkpoint': seam_info.get('checkpoint'),
                    'consumer_exit_code': 0 if ok else 1,
                    'consumer_ok': ok,
                }
            else:
                node = seam_info.get('gate_node') or ''
                file_part, _, test_name = node.partition('::')
                module = file_part.replace('/', '.').removesuffix('.py')
                expected = seam_info.get('expected_testcases') or [test_name or 'test_file']
                cases = []
                for index, name in enumerate(expected):
                    if not ok and index == 0:
                        cases.append(f'<testcase classname="{module}" name="{name}"><failure message="failed"/></testcase>')
                    else:
                        cases.append(f'<testcase classname="{module}" name="{name}"/>')
                junit = self._file(
                    f'junit-{seam.replace(":", "_")}.xml',
                    '<testsuites><testsuite tests="%d" skipped="0" failures="%d" errors="0">%s</testsuite></testsuites>'
                    % (len(expected), 0 if ok else 1, ''.join(cases)),
                )
                raw_document['kind'] = 'pytest'
                raw_document['detail'] = {
                    'node': seam_info.get('gate_node'),
                    'junit': str(junit),
                    'junit_sha256': _sha(junit),
                    'counts': {'tests': len(expected), 'skipped': 0, 'failures': 0 if ok else 1, 'errors': 0},
                    'exit_code': 0 if ok else 1,
                    'source_head': 'a' * 40,
                    'source_dirty': False,
                }
        if seam == 'hc-ffn-moe-subblock-runtime':
            raw_document['checkpoint'] = seam_info.get('checkpoint')
            member = next(row for row in edition['fixture_family']['members']
                          if row['id'] == 'fixture:hc-ffn-moe-subblock')
            fixture_path = (ROOT / member['fixture']).resolve()
            fixture_document = json.loads(fixture_path.read_text())
            invocations = len(fixture_document['expected']['per_expert_invocations'])
            raw_document['fixture_sha256'] = member['fixture_sha256']
            raw_document['stages'] = [
                {'stage': 'routing', 'ok': ok, 'indices_exact': ok, 'weights_max_abs_diff': 0.0},
                {'stage': 'weighted_intermediate', 'ok': ok, 'invocations': invocations, 'max_bf16_ulp': 0},
                {'stage': 'w2_contribution', 'ok': ok, 'invocations': invocations, 'max_bf16_ulp': 0},
                {'stage': 'routed_sum', 'ok': ok, 'shape_matches': True, 'max_abs_diff': 0.0},
                {'stage': 'shared_expert', 'ok': ok, 'shape_matches': True, 'max_bf16_ulp': 0},
                {'stage': 'shared_merge', 'ok': ok, 'shape_matches': True, 'max_abs_diff': 0.0},
                {'stage': 'full_moe_output', 'ok': ok, 'shape_matches': True, 'max_bf16_ulp': 0},
            ]
            raw_document['first_difference'] = None if ok else 'weighted_intermediate'
        if schema == 'ds41f.native-attention-output-projection-1017-official-reference-validation.v1':
            raw_document['import_origin'] = '/tmp/fake/site-packages/ds41f_mlx/__init__.py'
            raw_document['import_site'] = '/tmp/fake/site-packages'
            fixture_path = (ROOT / seam_info['fixture']).resolve() if seam_info.get('fixture') else None
            raw_document['fixture'] = str(fixture_path) if fixture_path else None
            raw_document['fixture_sha256'] = _sha(fixture_path) if fixture_path and fixture_path.exists() else None
        raw = self._file(f'raw-{seam.replace(":", "_")}.json', json.dumps(raw_document))
        return {
            'schema': 'ds41f.gate-result.v1',
            'seam': seam,
            'gate': gate or seam_info['gate'],
            'semantic_edition': edition['edition'],
            'semantic_edition_sha256': edition_sha or self.edition_sha,
            'execution_identity_sha256': identity or self.identity,
            'execution_wheel_sha256': wheel or self.wheel,
            'tool': 'pytest seam fixture',
            'ok': ok,
            'detail': {
                'result': str(raw),
                'result_sha256': _sha(raw),
                'exit_code': 0 if ok else 1,
                'candidate_inspect': str(self.candidate_inspect),
                'candidate_inspect_sha256': _sha(self.candidate_inspect),
                'candidate_origin': '/tmp/fake/site-packages/ds41f_mlx/__init__.py',
                'candidate_site': '/tmp/fake/site-packages',
                'candidate_source_commit': 'a' * 40,
                'candidate_identity_sha256': self.identity,
                'candidate_manifest_sha256': 'b' * 64,
                'gate_consumer': str((ROOT / seam_info['consumer']).resolve()) if seam_info.get('consumer') else None,
                'gate_consumer_sha256': _sha((ROOT / seam_info['consumer']).resolve()) if seam_info.get('consumer') else None,
            },
        }

    def evidence(self, seam: str, edition: dict, *, ok: bool = True,
                 text: str | None = None) -> dict:
        document = text if text is not None else json.dumps(self.gate_result(seam, edition, ok=ok))
        path = self._file(f'evidence-{seam}.json', document)
        return {'path': str(path), 'sha256': _sha(path)}

    def receipt(self, seam: str, edition: dict, *, status: str = 'pass',
                identity: str | None = None, wheel: str | None = None,
                edition_sha: str | None = None, evidence: list | None = None,
                extra: dict | None = None) -> str:
        ok = status == 'pass'
        document = {
            'schema': 'ds41f.seam-receipt.v2',
            'seam': seam,
            'semantic_edition': edition['edition'],
            'semantic_edition_sha256': edition_sha or self.edition_sha,
            'execution_identity_sha256': identity or self.identity,
            'execution_wheel_sha256': wheel or self.wheel,
            'status': status,
            'result': {'ok': ok},
            'tool': 'pytest seam fixture',
            'evidence': [] if status == 'not_run' else ([self.evidence(seam, edition, ok=ok)] if evidence is None else evidence),
            'non_claims': ['test fixture only'],
        }
        document.update(extra or {})
        path = self._file(f'seam-{seam}-{len(self.receipts)}.json', json.dumps(document))
        if seam in self.by_seam:
            self.receipts.remove(self.by_seam[seam])
        self.by_seam[seam] = str(path)
        self.receipts.append(str(path))
        return str(path)

    def input(self, edition: dict, *, receipts: list[str] | None = None) -> dict:
        return {
            'schema': conformance.INPUT_SCHEMA,
            'semantic_edition': edition['edition'],
            'execution': {
                'name': 'candidate-test',
                'identity_sha256': self.identity,
                'wheel_sha256': self.wheel,
                'checkpoint_variant': edition['authorities']['model_data']['checkpoint_variant'],
                'numerical_profile': edition['numerical_contract']['profile'],
                'mlx': '0.32.5',
                'mlx_metal': '0.32.5',
                'mlx_lm': '0.31.4.dev132+g94cdcae13',
                'omlx': '0.7.0',
                'overlays': ['compressed-growth'],
                'admission_evidence': [{
                    'path': str(self.admission),
                    'sha256': _sha(self.admission),
                }],
            },
            'seam_receipts': self.receipts if receipts is None else receipts,
        }


def _required(edition):
    seams = checker.expand_seams(edition)
    return [sid for sid, seam in seams.items() if seam.get('required_for_conformance')]


def _all_pass(edition, workspace):
    for seam in _required(edition):
        workspace.receipt(seam, edition)
    return workspace.input(edition)



def test_all_pass_receipt_is_adoption_eligible(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path, recorded='2026-12-03')
    assert problems == []
    assert receipt['verdict'] == 'conforms'
    assert receipt['evidence_verified'] is True
    assert receipt['coverage_complete'] is True
    assert receipt['adoption_eligible'] is True
    assert receipt['semantic_edition_sha256'] == checker.sha256_file(EDITION)
    assert receipt['coverage_gaps_open'] == []


def test_open_gap_blocks_adoption_even_when_conforming(tmp_path, edition):
    edition_copy = copy.deepcopy(edition)
    edition_copy['coverage_gaps'][0]['status'] = 'open'
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition_copy, workspace)
    receipt, problems = conformance.evaluate(
        edition_copy, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'conforms'
    assert receipt['coverage_complete'] is False
    assert receipt['adoption_eligible'] is False
    assert receipt['coverage_gaps_open']


def test_exact_failure_is_a_semantic_violation(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, status='fail', extra={'failure': 'inventory mismatch'})
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'does_not_conform'
    assert receipt['semantic_violation'] is True
    assert receipt['violations']['semantic'] == ['checkpoint-inventory']
    assert receipt['adoption_eligible'] is False


def test_bounded_failure_is_numerical_not_semantic(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('fixture:rmsnorm', edition, status='fail')
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'does_not_conform'
    assert receipt['semantic_violation'] is False
    assert receipt['numerical_violation'] is True


def test_missing_required_receipt_is_incomplete(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    payload['seam_receipts'] = [
        r for r in payload['seam_receipts']
        if json.loads(Path(r).read_text())['seam'] != 'fixture:rmsnorm'
    ]
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'incomplete'
    assert 'fixture:rmsnorm' in [row['seam'] for row in receipt['results'] if row['status'] == 'not_run']


def test_not_run_required_receipt_is_incomplete(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('pre-woa-act-quant', edition, status='not_run')
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'incomplete'


def test_nonexistent_evidence_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, evidence=[
        {'path': str(tmp_path / 'nonexistent.json'), 'sha256': '0' * 64},
    ])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('evidence file is missing' in problem for problem in problems)


def test_evidence_hash_drift_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, evidence=[
        {'path': str(tmp_path / 'evidence.json'), 'sha256': '0' * 64},
    ])
    (tmp_path / 'evidence.json').write_text('drifted')
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('evidence hash differs' in problem for problem in problems)


def test_receipt_from_another_execution_identity_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, identity='d' * 64)
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('execution identity differs' in problem for problem in problems)


def test_evidence_fail_verdict_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, status='pass',
                      evidence=[workspace.evidence('checkpoint-inventory', edition, ok=False)])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('evidence verdict disagrees' in problem for problem in problems)


def _file_evidence(tmp_path: Path, document: dict, name: str) -> dict:
    path = tmp_path / name
    path.write_text(json.dumps(document))
    return {'path': str(path), 'sha256': _sha(path)}


def test_raw_ok_json_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    entry = _file_evidence(tmp_path, {'ok': True}, 'raw-gate-result.json')
    workspace.receipt('checkpoint-inventory', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('gate result schema is not' in problem for problem in problems)


def test_gate_result_for_another_seam_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    entry = _file_evidence(tmp_path, workspace.gate_result('checkpoint-inventory', edition),
                           'wrong-seam.json')
    workspace.receipt('pre-woa-act-quant', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('gate result is for seam' in problem for problem in problems)


def test_gate_result_for_another_gate_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    entry = _file_evidence(tmp_path, workspace.gate_result('checkpoint-inventory', edition,
                                                           gate='another-gate'),
                           'wrong-gate.json')
    workspace.receipt('checkpoint-inventory', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('gate result is for gate' in problem for problem in problems)


def test_gate_result_for_another_candidate_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    entry = _file_evidence(tmp_path, workspace.gate_result('checkpoint-inventory', edition,
                                                           identity='e' * 64),
                           'wrong-identity.json')
    workspace.receipt('checkpoint-inventory', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('gate result execution identity differs' in problem for problem in problems)


def test_common_gate_result_for_another_seam_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    source = workspace.gate_result('fixture:rmsnorm', edition)
    target = workspace.gate_result('fixture:moe-gate-expert', edition)
    target['detail']['result'] = source['detail']['result']
    target['detail']['result_sha256'] = source['detail']['result_sha256']
    entry = _file_evidence(tmp_path, target, 'cross-seam-envelope.json')
    workspace.receipt('fixture:moe-gate-expert', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('common gate result is for seam' in problem for problem in problems)


def test_raw_gate_result_schema_mismatch_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    document = workspace.gate_result('checkpoint-inventory', edition)
    raw = Path(document['detail']['result'])
    raw.write_text(json.dumps({'schema': 'not-the-seam-schema', 'ok': True}))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'wrong-schema-envelope.json')
    workspace.receipt('checkpoint-inventory', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('raw gate result schema' in problem for problem in problems)


def test_junit_testcase_failures_cannot_be_hidden_by_suite_counts(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-sinkhorn-order'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    node = checker.expand_seams(edition)[seam]['gate_node']
    file_part, _, test_name = node.partition('::')
    module = file_part.replace('/', '.').removesuffix('.py')
    expected = checker.expand_seams(edition)[seam]['expected_testcases']
    cases = ''.join(
        f'<testcase classname="{module}" name="{name}"><failure message="failed"/></testcase>'
        for name in expected)
    bad = tmp_path / 'all-failed.xml'
    bad.write_text(
        f'<testsuites><testsuite tests="{len(expected)}" skipped="0" failures="0" errors="0">'
        f'{cases}</testsuite></testsuites>')
    raw_document['detail']['junit'] = str(bad)
    raw_document['detail']['junit_sha256'] = _sha(bad)
    raw_document['detail']['counts'] = {'tests': len(expected), 'skipped': 0, 'failures': 0, 'errors': 0}
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'all-failed-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('suite aggregates contradict testcase results' in problem for problem in problems)


def test_projection_fixture_must_match_the_edition(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'fixture:attention-output-projection-1017'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['fixture_sha256'] = 'd' * 64
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'projection-fixture-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('projection fixture hash differs from the edition' in problem for problem in problems)


def test_consumer_bytes_must_match_the_edition(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'fixture:rmsnorm'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['detail']['consumer_sha256'] = 'd' * 64
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'consumer-hash-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('common gate consumer hash differs from the edition' in problem for problem in problems)


def test_consumer_failure_becomes_a_fail_receipt(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'fixture:rmsnorm'
    document = workspace.gate_result(seam, edition)
    document['ok'] = False
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['ok'] = False
    raw_document['status'] = 'fail'
    raw_document['detail']['consumer_ok'] = True
    raw_document['detail']['consumer_exit_code'] = 1
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'consumer-fail-envelope.json')
    workspace.receipt(seam, edition, status='fail', evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt is not None
    assert receipt['verdict'] == 'does_not_conform'


def test_fixture_consumer_exit_code_must_agree(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'fixture:rmsnorm'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['detail']['consumer_exit_code'] = 1
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'exit-mismatch-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('common gate status disagrees with the consumer verdict/exit' in problem for problem in problems)


def test_fixture_must_match_the_registered_file(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'fixture:rmsnorm'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['detail']['fixture_sha256'] = 'd' * 64
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'fixture-mismatch-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('fixture hash differs from the edition' in problem for problem in problems)


def test_parametrized_gate_requires_the_full_testcase_set(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'hc-sinkhorn-order'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    node = checker.expand_seams(edition)[seam]['gate_node']
    file_part, _, test_name = node.partition('::')
    module = file_part.replace('/', '.').removesuffix('.py')
    one = tmp_path / 'one-case.xml'
    one.write_text(
        '<testsuites><testsuite tests="1" skipped="0" failures="0" errors="0">'
        f'<testcase classname="{module}" name="{test_name}[1-1]"/></testsuite></testsuites>')
    raw_document['detail']['junit'] = str(one)
    raw_document['detail']['junit_sha256'] = _sha(one)
    raw_document['detail']['counts'] = {'tests': 1, 'skipped': 0, 'failures': 0, 'errors': 0}
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'one-case-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('JUnit misses required testcases' in problem for problem in problems)


def test_source_test_must_match_the_candidate_build_source(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'checkpoint-inventory'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['detail']['source_head'] = 'c' * 40
    raw_document['detail']['source_dirty'] = True
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'source-mismatch-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('source test worktree head is not the candidate build source' in problem for problem in problems)
    assert any('source test worktree is dirty' in problem for problem in problems)


def test_common_gate_with_unrelated_junit_or_bad_exit_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    seam = 'fp8-finite-code-decoding'
    document = workspace.gate_result(seam, edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    unrelated = tmp_path / 'unrelated-junit.xml'
    unrelated.write_text(
        '<testsuites><testsuite tests="1" skipped="0" failures="0" errors="0">'
        '<testcase classname="tests.test_semantic_baseline" name="test_edition_is_valid"/>'
        '</testsuite></testsuites>')
    raw_document['detail']['junit'] = str(unrelated)
    raw_document['detail']['junit_sha256'] = _sha(unrelated)
    raw_document['detail']['counts'] = {'tests': 1, 'skipped': 0, 'failures': 0, 'errors': 0}
    raw_document['detail']['exit_code'] = 1
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'unrelated-junit-envelope.json')
    workspace.receipt(seam, edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('JUnit has no testcase for the registered test' in problem for problem in problems)
    assert any('pytest exit code disagrees with PASS' in problem for problem in problems)


def test_common_gate_without_junit_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    document = workspace.gate_result('checkpoint-inventory', edition)
    raw = Path(document['detail']['result'])
    raw_document = json.loads(raw.read_text())
    raw_document['detail'].pop('junit', None)
    raw_document['detail'].pop('junit_sha256', None)
    raw.write_text(json.dumps(raw_document))
    document['detail']['result_sha256'] = _sha(raw)
    entry = _file_evidence(tmp_path, document, 'no-junit-envelope.json')
    workspace.receipt('checkpoint-inventory', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('common gate JUnit provenance is missing' in problem for problem in problems)


def test_candidate_inspect_identity_mismatch_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    document = workspace.gate_result('checkpoint-inventory', edition)
    inspect = tmp_path / 'wrong-inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': 'e' * 64}))
    document['detail']['candidate_inspect'] = str(inspect)
    document['detail']['candidate_inspect_sha256'] = _sha(inspect)
    entry = _file_evidence(tmp_path, document, 'wrong-inspect-envelope.json')
    workspace.receipt('checkpoint-inventory', edition, evidence=[entry])
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('candidate inspect identity differs' in problem for problem in problems)


def test_wheel_mismatch_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, wheel='d' * 64)
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('execution wheel differs' in problem for problem in problems)


def test_edition_sha_mismatch_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, edition_sha='d' * 64)
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('semantic_edition_sha256 differs' in problem for problem in problems)


def test_emitter_derives_the_verdict_and_binds_edition_and_wheel(tmp_path, edition):
    seam = 'pre-woa-act-quant'
    gate = checker.expand_seams(edition)[seam]['gate']
    raw = tmp_path / 'gate-raw.json'
    seam_info = checker.expand_seams(edition)[seam]
    node = seam_info.get('gate_node') or ''
    file_part, _, test_name = node.partition('::')
    module = file_part.replace('/', '.').removesuffix('.py')
    expected = seam_info.get('expected_testcases') or [test_name or 'test_file']
    cases = ''.join(f'<testcase classname="{module}" name="{name}"/>' for name in expected)
    junit = tmp_path / 'junit.xml'
    junit.write_text(
        f'<testsuites><testsuite tests="{len(expected)}" skipped="0" failures="0" errors="0">'
        f'{cases}</testsuite></testsuites>')
    raw.write_text(json.dumps({
        'schema': seam_info['gate_result_schema'],
        'seam': seam,
        'status': 'pass',
        'execution_source': seam_info.get('execution_source'),
        'kind': 'pytest',
        'detail': {'node': seam_info.get('gate_node'), 'junit': str(junit),
                   'junit_sha256': _sha(junit),
                   'counts': {'tests': len(expected), 'skipped': 0, 'failures': 0, 'errors': 0},
                   'exit_code': 0, 'source_head': 'a' * 40, 'source_dirty': False},
        'ok': True,
    }))
    inspect = tmp_path / 'candidate-inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': IDENTITY}))
    result = tmp_path / 'gate-result.json'
    result.write_text(json.dumps({
        'schema': 'ds41f.gate-result.v1',
        'seam': seam,
        'gate': gate,
        'semantic_edition': edition['edition'],
        'semantic_edition_sha256': checker.sha256_file(EDITION),
        'execution_identity_sha256': IDENTITY,
        'execution_wheel_sha256': WHEEL,
        'tool': 'test gate',
        'ok': True,
        'detail': {'result': str(raw), 'result_sha256': _sha(raw), 'exit_code': 0,
                   'candidate_inspect': str(tmp_path / 'candidate-inspect.json'),
                   'candidate_inspect_sha256': _sha(tmp_path / 'candidate-inspect.json'),
                   'candidate_origin': '/tmp/fake/site-packages/ds41f_mlx/__init__.py',
                   'candidate_site': '/tmp/fake/site-packages',
                   'candidate_source_commit': 'a' * 40,
                   'candidate_identity_sha256': IDENTITY,
                   'candidate_manifest_sha256': 'b' * 64},
    }))
    out = tmp_path / 'seam-receipt.json'
    document = emit_seam_receipt.emit(
        EDITION, seam, IDENTITY, WHEEL, [str(result)], out, 'test gate')
    assert document['schema'] == 'ds41f.seam-receipt.v2'
    assert document['status'] == 'pass'
    assert document['result'] == {'ok': True, 'status': 'pass'}
    assert document['semantic_edition_sha256'] == checker.sha256_file(EDITION)
    assert document['execution_wheel_sha256'] == WHEEL
    assert document['evidence'][0]['sha256'] == _sha(result)

    workspace = Workspace(tmp_path / 'ws')
    payload = _all_pass(edition, workspace)
    payload['seam_receipts'] = [
        path for path in payload['seam_receipts']
        if json.loads(Path(path).read_text())['seam'] != seam
    ]
    payload['seam_receipts'].append(str(out))
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'conforms'


def test_emitter_rejects_a_non_envelope_result(tmp_path, edition):
    result = tmp_path / 'gate-result.json'
    result.write_text(json.dumps({'ok': True}))
    with pytest.raises(ValueError, match='gate result rejected'):
        emit_seam_receipt.emit(EDITION, 'pre-woa-act-quant', IDENTITY, WHEEL,
                               [str(result)], tmp_path / 'out.json', 'test gate')


def test_admission_evidence_hash_drift_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    payload['execution']['admission_evidence'][0]['sha256'] = '0' * 64
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('evidence hash differs' in problem for problem in problems)


def _admission_record(tmp_path: Path, *, source_document=None, inspect_document=None, **overrides):
    source = tmp_path / 'admission-source.json'
    source_document = source_document or {
        'after': {'status': 'PASS', 'identity_sha256': IDENTITY,
                  'ds41f_wheel_sha256': WHEEL},
        'installed': {'source_commit': 'a' * 40, 'manifest_sha256': 'b' * 64},
        'ds41f_wheel_sha256': WHEEL,
    }
    source.write_text(json.dumps(source_document))
    record = {
        'schema': 'ds41f.admission-record.v1',
        'status': 'PASS',
        'identity_sha256': IDENTITY,
        'wheel_sha256': WHEEL,
        'checkpoint_variant': 'flash-1017',
        'numerical_profile': 'flash-1017-pre-woa-fp8-v1',
        'source': str(source),
        'source_sha256': _sha(source),
        'tool': 'test',
    }
    if inspect_document is not None:
        inspect = tmp_path / 'admission-inspect.json'
        inspect.write_text(json.dumps(inspect_document))
        record['inspect'] = str(inspect)
        record['inspect_sha256'] = _sha(inspect)
    record.update(overrides)
    return record


def test_admission_with_another_identity_or_wheel_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    other = tmp_path / 'other-admission.json'
    other.write_text(json.dumps(_admission_record(tmp_path, identity_sha256='e' * 64, wheel_sha256='f' * 64)))
    payload['execution']['admission_evidence'] = [{'path': str(other), 'sha256': _sha(other)}]
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('admission record identity differs' in problem for problem in problems)


def test_admission_fail_status_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    failed = tmp_path / 'failed-admission.json'
    failed.write_text(json.dumps(_admission_record(tmp_path, status='FAIL')))
    payload['execution']['admission_evidence'] = [{'path': str(failed), 'sha256': _sha(failed)}]
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('admission record is not PASS' in problem for problem in problems)


def test_admission_without_wheel_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    partial = tmp_path / 'partial-admission.json'
    record = _admission_record(tmp_path)
    del record['wheel_sha256']
    partial.write_text(json.dumps(record))
    payload['execution']['admission_evidence'] = [{'path': str(partial), 'sha256': _sha(partial)}]
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('admission record wheel differs' in problem for problem in problems)


def test_admission_source_hash_drift_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.admission_source.write_text('{"after": {"status": "PASS"}}')
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('admission source hash differs' in problem for problem in problems)


def test_admission_source_missing_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.admission_source.unlink()
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                             receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('admission source is missing' in problem for problem in problems)


def test_admission_recorder_uses_the_install_record(tmp_path, edition):
    state = tmp_path / 'deployment-state.json'
    state.write_text(json.dumps({
        'after': {'status': 'PASS', 'identity_sha256': IDENTITY},
        'ds41f_wheel_sha256': WHEEL,
    }))
    record = record_admission_record.build(EDITION, deployment_state=state)
    assert record['schema'] == 'ds41f.admission-record.v1'
    assert record['identity_sha256'] == IDENTITY
    assert record['wheel_sha256'] == WHEEL
    assert record['source_sha256'] == _sha(state)
    inspect = tmp_path / 'inspect.json'
    inspect.write_text(json.dumps({'status': 'PASS', 'identity_sha256': 'e' * 64}))
    with pytest.raises(ValueError, match='inspect identity differs'):
        record_admission_record.build(EDITION, deployment_state=state, inspect=inspect)


def _evaluate_with_record(tmp_path, edition, workspace, record):
    payload = _all_pass(edition, workspace)
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(record))
    payload['execution']['admission_evidence'] = [{'path': str(path), 'sha256': _sha(path)}]
    return conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                receipt_root=tmp_path, evidence_root=tmp_path)


def test_admission_source_fail_status_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    record = _admission_record(tmp_path, source_document={
        'after': {'status': 'FAIL', 'identity_sha256': IDENTITY,
                  'ds41f_wheel_sha256': WHEEL},
    })
    receipt, problems = _evaluate_with_record(tmp_path, edition, workspace, record)
    assert receipt is None
    assert any('after.status is not PASS' in problem for problem in problems)


def test_admission_source_wheel_mismatch_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    record = _admission_record(tmp_path, source_document={
        'after': {'status': 'PASS', 'identity_sha256': IDENTITY,
                  'ds41f_wheel_sha256': 'f' * 64},
    })
    receipt, problems = _evaluate_with_record(tmp_path, edition, workspace, record)
    assert receipt is None
    assert any('admission source wheel differs' in problem for problem in problems)


def test_admission_inspect_fail_status_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    record = _admission_record(tmp_path, inspect_document={
        'status': 'FAIL', 'identity_sha256': IDENTITY,
    })
    receipt, problems = _evaluate_with_record(tmp_path, edition, workspace, record)
    assert receipt is None
    assert any('admission inspect status is not PASS' in problem for problem in problems)


def test_admission_source_must_be_a_deployment_state(tmp_path, edition):
    workspace = Workspace(tmp_path)
    record = _admission_record(tmp_path, source_document={
        'status': 'PASS', 'identity_sha256': IDENTITY,
    })
    receipt, problems = _evaluate_with_record(tmp_path, edition, workspace, record)
    assert receipt is None
    assert any('not a deployment-state record' in problem for problem in problems)


def test_admission_mixed_records_are_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    mixed = tmp_path / 'mixed-admission.json'
    mixed.write_text(json.dumps({
        'candidate_a': {'status': 'PASS', 'identity_sha256': 'e' * 64, 'wheel_sha256': 'f' * 64},
        'candidate_b': {'status': 'NOT_RUN', 'identity_sha256': IDENTITY, 'wheel_sha256': WHEEL},
    }))
    payload['execution']['admission_evidence'] = [{'path': str(mixed), 'sha256': _sha(mixed)}]
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('is not ds41f.admission-record.v1' in problem for problem in problems)


def test_tolerance_on_exact_receipt_is_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('checkpoint-inventory', edition, extra={'tolerance': {'value': 1}})
    receipt, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert receipt is None
    assert any('tolerance is not admissible' in problem for problem in problems)


def test_compatibility_failure_does_not_change_the_verdict(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    workspace.receipt('fp8-reserved-code-mapping', edition, status='fail')
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['verdict'] == 'conforms'
    assert receipt['adoption_eligible'] is True
    assert receipt['optional_failures'] == ['fp8-reserved-code-mapping']


def test_unknown_seam_and_duplicate_receipt_are_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    unknown = tmp_path / 'unknown.json'
    unknown.write_text(json.dumps({
        'schema': 'ds41f.seam-receipt.v2', 'seam': 'not-a-seam',
        'semantic_edition': edition['edition'],
        'semantic_edition_sha256': checker.sha256_file(EDITION),
        'execution_identity_sha256': IDENTITY,
        'execution_wheel_sha256': WHEEL,
        'status': 'pass', 'result': {'ok': True}, 'tool': 'x', 'evidence': []}))
    payload['seam_receipts'].append(str(unknown))
    _, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert any('unknown seam' in problem for problem in problems)

    workspace = Workspace(tmp_path / 'dup')
    payload = _all_pass(edition, workspace)
    payload['seam_receipts'].append(payload['seam_receipts'][0])
    _, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                       receipt_root=tmp_path / 'dup', evidence_root=tmp_path / 'dup')
    assert any('duplicate seam' in problem for problem in problems)


def test_wrong_profile_and_missing_wheel_are_rejected(tmp_path, edition):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    payload['execution']['numerical_profile'] = 'flash-original-woa-v1'
    _, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload, receipt_root=tmp_path, evidence_root=tmp_path)
    assert any('numerical_profile differs' in problem for problem in problems)

    workspace = Workspace(tmp_path / 'nowheel')
    payload = _all_pass(edition, workspace)
    payload['execution']['wheel_sha256'] = ''
    _, problems = conformance.evaluate(edition, checker.sha256_file(EDITION), payload,
                                       receipt_root=tmp_path / 'nowheel', evidence_root=tmp_path / 'nowheel')
    assert any('wheel_sha256' in problem for problem in problems)


def test_template_lists_every_required_seam(edition):
    payload = conformance.template(edition)
    assert payload['seam_receipts'] == []
    required = _required(edition)
    assert len(payload['required_seams']) == len(required)
    assert set(payload['required_seams']) == set(required)


def test_receipt_records_the_reference_arm(tmp_path, edition, ledger):
    workspace = Workspace(tmp_path)
    payload = _all_pass(edition, workspace)
    receipt, problems = conformance.evaluate(
        edition, checker.sha256_file(EDITION), payload, ledger=ledger, ledger_sha256='d' * 64,
        receipt_root=tmp_path, evidence_root=tmp_path)
    assert problems == []
    assert receipt['reference_arm']['id'] == ledger['current_arm']
    assert receipt['execution_ledger_sha256'] == 'd' * 64


def test_owner_document_names_the_edition_and_ledger():
    text = (ROOT / 'docs/semantic-baseline.md').read_text()
    assert 'flash-1017-sem-v1' in text
    assert 'execution-ledger.json' in text
    assert 'seam-receipt' in text
    assert 'adoption_eligible' in text
    assert 'check_semantic_edition.py' in text
    assert 'check_semantic_conformance.py' in text


FLASH_1214_EDITION = ROOT / 'docs/semantic-edition/flash-1214-sem-v2.json'


def test_flash_1214_edition_and_ledger_are_valid():
    edition = checker.load(FLASH_1214_EDITION)
    assert checker.validate_edition(edition) == []
    assert checker.runtime_cross_checks(edition) == []
    ledger = checker.load(checker.ledger_path(edition, FLASH_1214_EDITION))
    assert checker.validate_ledger(ledger, edition,
                                  edition_sha256=checker.sha256_file(FLASH_1214_EDITION)) == []
    assert ledger['current_arm'] == 'candidate-2026-12-26-1214-compat'
    assert ledger['arms'][0]['checkpoint_variant'] == 'flash-1214'
    assert edition['supersedes'][0]['edition'] == 'flash-1214-sem-v1'
    member = next(m for m in edition['fixture_family']['members']
                  if m['id'] == 'fixture:hc-ffn-moe-subblock')
    assert member['predeclared_tolerance']['bf16_max_ulp_lte'] == 256
