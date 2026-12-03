"""Model-free regressions for the semantic edition and the conformance receipt."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools import check_semantic_conformance as conformance
from tools import check_semantic_edition as checker

ROOT = Path(__file__).resolve().parents[1]
EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'


@pytest.fixture(scope='module')
def edition():
    return checker.load(EDITION)


def _mutated(edition, mutate):
    bad = copy.deepcopy(edition)
    mutate(bad)
    return bad


def test_edition_is_valid(edition):
    assert checker.validate_edition(edition) == []


def test_runtime_registration_matches_the_edition(edition):
    assert checker.runtime_cross_checks(edition) == []


def test_dependency_lock_still_pins_the_reference_execution(edition):
    assert checker.lock_cross_check(edition) == []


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


def _mutate_benchmarked_identity(bad):
    bad['execution_edition']['reference']['benchmarked_arm']['identity_sha256'] = 'f' * 64


def _mutate_reference_reuse(bad):
    lineage = bad['authorities']['model_semantics']['lineage']['original_flash']
    bad['authorities']['model_semantics']['files']['inference/model.py'] = lineage['inference/model.py']


@pytest.mark.parametrize('mutate,match', [
    (_mutate_oracle, 'oracle provider'),
    (_mutate_comparison, 'comparison'),
    (_mutate_trigger, 'not an official authority event'),
    (_mutate_non_triggers, 'non_triggers is missing'),
    (_mutate_affected_required, 'operation-affected'),
    (_mutate_reference_reuse, 'must not reuse'),
    (_mutate_benchmarked_identity, 'benchmarked_arm identity'),
])
def test_edition_fails_closed(edition, mutate, match):
    problems = checker.validate_edition(_mutated(edition, mutate))
    assert any(match in problem for problem in problems), problems


def _payload(edition, statuses=None):
    payload = conformance.template(edition)
    payload['execution'].update({
        'name': 'candidate-2026-12-03-test',
        'identity_sha256': 'a' * 64,
        'mlx': '0.99.0',
        'mlx_metal': '0.99.0',
        'mlx_lm': '0.31.4.dev132+g94cdcae13',
        'omlx': '0.7.0',
        'overlays': ['compressed-growth'],
    })
    for row in payload['results']:
        if row['required_for_conformance']:
            row['status'] = 'pass'
            row['evidence'] = [f'evidence for {row["seam"]}']
    for seam, (status, evidence) in (statuses or {}).items():
        row = next(row for row in payload['results'] if row['seam'] == seam)
        row['status'] = status
        row['evidence'] = evidence
    return payload


def test_all_pass_receipt_conforms(edition):
    receipt, problems = conformance.evaluate(edition, 'b' * 64, _payload(edition), recorded='2026-12-03')
    assert problems == []
    assert receipt['verdict'] == 'conforms'
    assert receipt['semantic_violation'] is False
    assert receipt['semantic_edition_sha256'] == 'b' * 64
    assert receipt['counts']['failed'] == 0
    assert receipt['coverage_gaps'] == edition['coverage_gaps']


def test_exact_failure_is_a_semantic_violation(edition):
    payload = _payload(edition, {'checkpoint-inventory': ('fail', ['inventory mismatch'])})
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert problems == []
    assert receipt['verdict'] == 'does_not_conform'
    assert receipt['semantic_violation'] is True
    assert receipt['violations']['semantic'] == ['checkpoint-inventory']


def test_bounded_failure_is_numerical_not_semantic(edition):
    payload = _payload(edition, {'fixture:rmsnorm': ('fail', ['outside predeclared tolerance'])})
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert problems == []
    assert receipt['verdict'] == 'does_not_conform'
    assert receipt['semantic_violation'] is False
    assert receipt['numerical_violation'] is True


def test_distributional_failure_is_a_semantic_violation(edition):
    payload = _payload(edition, {'exp1-sampling': ('fail', ['distribution test failed'])})
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert problems == []
    assert receipt['verdict'] == 'does_not_conform'
    assert receipt['semantic_violation'] is True


def test_missing_required_seam_is_incomplete(edition):
    payload = _payload(edition)
    payload['results'] = [row for row in payload['results'] if row['seam'] != 'fixture:rmsnorm']
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert problems == []
    assert receipt['verdict'] == 'incomplete'
    assert 'fixture:rmsnorm' in [row['seam'] for row in receipt['results']]


def test_not_run_required_seam_is_incomplete(edition):
    payload = _payload(edition, {'pre-woa-act-quant': ('not_run', [])})
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert problems == []
    assert receipt['verdict'] == 'incomplete'


def test_compatibility_failure_does_not_change_the_verdict(edition):
    payload = _payload(edition, {'fp8-reserved-code-mapping': ('fail', ['upstream NaN mapping'])})
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert problems == []
    assert receipt['verdict'] == 'conforms'
    assert receipt['optional_failures'] == ['fp8-reserved-code-mapping']


def test_tolerance_on_an_exact_seam_is_rejected(edition):
    payload = _payload(edition)
    row = next(row for row in payload['results'] if row['seam'] == 'checkpoint-inventory')
    row['tolerance'] = {'value': 1}
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert receipt is None
    assert any('tolerance is not admissible' in problem for problem in problems)


def test_wrong_profile_is_rejected(edition):
    payload = _payload(edition)
    payload['execution']['numerical_profile'] = 'flash-original-woa-v1'
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert receipt is None
    assert any('numerical_profile differs' in problem for problem in problems)


def test_unknown_seam_is_rejected(edition):
    payload = _payload(edition)
    payload['results'].append({'seam': 'not-a-seam', 'status': 'pass', 'evidence': ['x']})
    receipt, problems = conformance.evaluate(edition, 'b' * 64, payload)
    assert receipt is None
    assert any('unknown seam' in problem for problem in problems)


def test_owner_document_names_the_edition():
    text = (ROOT / 'docs/semantic-baseline.md').read_text()
    assert 'flash-1017-sem-v1' in text
    assert 'check_semantic_edition.py' in text
    assert 'check_semantic_conformance.py' in text
