#!/usr/bin/env python3
"""Issue a semantic-conformance receipt for one candidate execution edition.

The tool does not execute gates and does not accept an operator's pass/fail
declaration.  It consumes gate-produced ``ds41f.seam-receipt.v1`` documents,
verifies the hash of every evidence file they name, and binds those receipts to
one execution identity and one wheel.  ``adoption_eligible`` is the only field an
adoption decision may use; it also requires that no coverage gap is open.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_semantic_edition as edition_checker  # noqa: E402
from tools import run_common_gate as common_gate  # noqa: E402

DEFAULT_EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'
INPUT_SCHEMA = 'ds41f.semantic-conformance-input.v1'
SEAM_RECEIPT_SCHEMA = 'ds41f.seam-receipt.v2'
RECEIPT_SCHEMA = 'ds41f.semantic-conformance.v1'
COMMON_GATE_SCHEMA = 'ds41f.common-gate.v1'
STATUSES = {'pass', 'fail', 'not_run'}
REQUIRED_EXECUTION = (
    'name',
    'identity_sha256',
    'wheel_sha256',
    'checkpoint_variant',
    'numerical_profile',
    'mlx',
    'mlx_metal',
    'mlx_lm',
    'omlx',
)
SEMANTIC_KINDS = {'exact', 'specified', 'invariant', 'distributional'}


_EVIDENCE_MAP: dict[str, str] = {}


def _load_path_map(manifest_path: Path) -> dict[str, str]:
    """Build captured-path -> bundle-copy from a candidate evidence manifest."""
    manifest_path = manifest_path.resolve()
    document = json.loads(manifest_path.read_text())
    captured_root = Path(document.get('captured_repo_root') or ROOT)
    mapping: dict[str, str] = {}
    for entry in document.get('files') or []:
        if not isinstance(entry, dict):
            continue
        source, bundle = entry.get('source'), entry.get('bundle')
        if isinstance(source, str) and isinstance(bundle, str):
            target = str((manifest_path.parent / bundle).resolve())
            mapping[source] = target
            for root in (ROOT, captured_root):
                try:
                    mapping[Path(source).relative_to(root).as_posix()] = target
                except ValueError:
                    pass
    return mapping


def _resolve(path: str | Path, root: Path) -> Path:
    if isinstance(path, str) and path in _EVIDENCE_MAP:
        return Path(_EVIDENCE_MAP[path])
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _verify_evidence(entries: Any, root: Path, label: str, problems: list[str]) -> int:
    if not isinstance(entries, list) or not entries:
        problems.append(f'{label}: evidence must be a non-empty list')
        return 0
    checked = 0
    for entry in entries:
        if not isinstance(entry, dict):
            problems.append(f'{label}: evidence entry must be an object')
            continue
        path = entry.get('path')
        digest = entry.get('sha256')
        if not isinstance(path, str) or not path:
            problems.append(f'{label}: evidence entry needs a path')
            continue
        if not isinstance(digest, str) or not edition_checker.SHA.fullmatch(digest):
            problems.append(f'{label}: evidence entry needs a 64-hex sha256')
            continue
        resolved = _resolve(path, root)
        if not resolved.exists():
            problems.append(f'{label}: evidence file is missing: {path}')
            continue
        if edition_checker.sha256_file(resolved) != digest:
            problems.append(f'{label}: evidence hash differs: {path}')
            continue
        checked += 1
    return checked


def _admission_errors(entries: Any, root: Path, execution: dict[str, Any],
                     problems: list[str]) -> None:
    """Require one normalized admission record with PASS and the exact candidate fields."""
    qualified = False
    identity = execution.get('identity_sha256')
    wheel = execution.get('wheel_sha256')
    variant = execution.get('checkpoint_variant')
    profile = execution.get('numerical_profile')
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            continue
        path = _resolve(entry['path'], root)
        try:
            document = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            problems.append(f'admission evidence must be JSON: {entry["path"]}')
            continue
        if not isinstance(document, dict) or document.get('schema') != edition_checker.ADMISSION_SCHEMA:
            problems.append(f'admission evidence is not ds41f.admission-record.v1: {entry["path"]}')
            continue
        if document.get('status') != 'PASS':
            problems.append(f'admission record is not PASS: {entry["path"]}')
            continue
        if document.get('identity_sha256') != identity:
            problems.append(f'admission record identity differs: {entry["path"]}')
            continue
        if document.get('wheel_sha256') != wheel:
            problems.append(f'admission record wheel differs: {entry["path"]}')
            continue
        if document.get('checkpoint_variant') != variant:
            problems.append(f'admission record checkpoint variant differs: {entry["path"]}')
            continue
        if document.get('numerical_profile') != profile:
            problems.append(f'admission record numerical profile differs: {entry["path"]}')
            continue
        source = document.get('source')
        source_sha256 = document.get('source_sha256')
        if not isinstance(source, str) or not isinstance(source_sha256, str):
            problems.append(f'admission record source provenance is missing: {entry["path"]}')
            continue
        source_path = _resolve(source, ROOT)
        if not source_path.exists():
            problems.append(f'admission source is missing: {source}')
            continue
        if edition_checker.sha256_file(source_path) != source_sha256:
            problems.append(f'admission source hash differs: {source}')
            continue
        try:
            source_document = json.loads(source_path.read_text())
        except json.JSONDecodeError:
            problems.append(f'admission source is not JSON: {source}')
            continue
        source_problems = _admission_source_errors(source_document, identity, wheel)
        if source_problems:
            problems.extend(f'{source}: {problem}' for problem in source_problems)
            continue
        inspect = document.get('inspect')
        if inspect is not None:
            inspect_sha256 = document.get('inspect_sha256')
            if not isinstance(inspect, str) or not isinstance(inspect_sha256, str):
                problems.append(f'admission inspect provenance is missing: {entry["path"]}')
                continue
            inspect_path = _resolve(inspect, ROOT)
            if not inspect_path.exists():
                problems.append(f'admission inspect is missing: {inspect}')
                continue
            if edition_checker.sha256_file(inspect_path) != inspect_sha256:
                problems.append(f'admission inspect hash differs: {inspect}')
                continue
            try:
                inspect_document = json.loads(inspect_path.read_text())
            except json.JSONDecodeError:
                problems.append(f'admission inspect is not JSON: {inspect}')
                continue
            inspect_problems = _admission_inspect_errors(inspect_document, identity)
            if inspect_problems:
                problems.extend(f'{inspect}: {problem}' for problem in inspect_problems)
                continue
        qualified = True
    if not qualified:
        problems.append('no admission record binds PASS to the candidate identity and wheel')


def _admission_source_errors(document: Any, identity: str | None, wheel: str | None) -> list[str]:
    """Re-read the deployment-state source and match it to the normalized record."""
    if not isinstance(document, dict):
        return ['admission source is not an object']
    after = document.get('after')
    if not isinstance(after, dict):
        return ['admission source is not a deployment-state record']
    if after.get('status') != 'PASS':
        return ['admission source after.status is not PASS']
    if after.get('identity_sha256') != identity:
        return ['admission source identity differs']
    source_wheel = (document.get('ds41f_wheel_sha256') or after.get('ds41f_wheel_sha256')
                    or after.get('wheel_sha256'))
    if source_wheel != wheel:
        return ['admission source wheel differs']
    return []


def _admission_inspect_errors(document: Any, identity: str | None) -> list[str]:
    if not isinstance(document, dict):
        return ['admission inspect is not an object']
    if document.get('status') != 'PASS':
        return ['admission inspect status is not PASS']
    if document.get('identity_sha256') != identity:
        return ['admission inspect identity differs']
    return []


def _pytest_junit_errors(path: Path, node: str, status: Any, exit_code: Any,
                         counts: dict[str, int] | None,
                         expected: list[str] | None = None) -> list[str]:
    problems: list[str] = []
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return ['common gate JUnit cannot be parsed']
    testcases = list(root.iter('testcase'))
    file_part, _, test = node.partition('::')
    module = file_part.replace('/', '.').removesuffix('.py')
    def in_module(case: ET.Element) -> bool:
        classname = case.get('classname', '')
        return classname == module or classname.startswith(module + '.')
    if not testcases or not any(in_module(case) for case in testcases):
        problems.append('JUnit has no testcase for the registered node')
    elif not all(in_module(case) for case in testcases):
        problems.append('JUnit contains testcases outside the registered node file')
    if test:
        def named(case: ET.Element) -> bool:
            name = case.get('name', '')
            return name == test or name.startswith(test + '[') or name.startswith(test + ' ')
        if not any(in_module(case) and named(case) for case in testcases):
            problems.append('JUnit has no testcase for the registered test')
    testcase_counts = common_gate._pytest_testcase_counts(path)
    suite_counts = common_gate._pytest_suite_counts(path)
    if testcase_counts is None or suite_counts is None:
        problems.append('common gate JUnit counts cannot be computed')
    else:
        if suite_counts != testcase_counts:
            problems.append('JUnit suite aggregates contradict testcase results')
        if counts != testcase_counts:
            problems.append('declared JUnit counts differ from testcase results')
    if expected is not None:
        names = [case.get('name', '') for case in testcases if in_module(case)]
        if len(names) != len(set(names)):
            problems.append('JUnit contains duplicate testcases')
        missing = set(expected) - set(names)
        extra = set(names) - set(expected)
        if missing:
            problems.append(f'JUnit misses required testcases: {sorted(missing)[:3]}')
        if extra:
            problems.append(f'JUnit contains unexpected testcases: {sorted(extra)[:3]}')
    if status == 'pass' and exit_code != 0:
        problems.append('pytest exit code disagrees with PASS')
    if status == 'fail' and exit_code == 0:
        problems.append('pytest exit code disagrees with FAIL')
    if status == 'not_run' and exit_code != 0:
        problems.append('pytest exit code disagrees with not_run')
    return problems


def _ends_with_repo_path(stored: Any, registered: str) -> bool:
    """Match a captured absolute path to a repo-relative identifier.

    A relocated checkout stores the old absolute consumer/fixture path; the path
    suffix is the repo-relative identifier, and the relocated bytes are bound by
    the pinned hash separately.
    """
    if not isinstance(stored, str) or not registered:
        return False
    stored_parts = Path(stored).parts
    registered_parts = Path(registered).parts
    return (len(stored_parts) >= len(registered_parts)
            and stored_parts[-len(registered_parts):] == registered_parts)


def _common_gate_errors(document: dict[str, Any], sid: str, seam: dict[str, Any],
                        admission_source: dict[str, Any] | None = None) -> list[str]:
    """Validate a common-gate result against its seam, kind and registered consumer."""
    problems: list[str] = []
    if document.get('seam') != sid:
        problems.append(f'common gate result is for seam {document.get("seam")!r}, not {sid!r}')
    if document.get('execution_source') != seam.get('execution_source'):
        problems.append(
            f'common gate execution source {document.get("execution_source")!r} '
            f'is not {seam.get("execution_source")!r}')
    if seam.get('fixture'):
        expected_kind = 'fixture'
    elif seam.get('gate_node'):
        expected_kind = 'pytest'
    else:
        expected_kind = 'tool'
    kind = document.get('kind')
    if kind != expected_kind:
        problems.append(f'common gate result kind {kind!r} is not {expected_kind!r}')
        return problems
    detail = document.get('detail') if isinstance(document.get('detail'), dict) else {}
    if kind == 'fixture':
        consumer = seam.get('consumer')
        if not consumer:
            problems.append('fixture seam has no registered consumer')
            return problems
        expected_consumer = (ROOT / consumer).resolve()
        stored = detail.get('consumer')
        if not _ends_with_repo_path(stored, consumer):
            problems.append(f'common gate consumer {stored!r} is not the registered {consumer!r}')
        consumer_origin = detail.get('consumer_origin')
        consumer_site = detail.get('consumer_site')
        if not isinstance(consumer_origin, str) or not isinstance(consumer_site, str) or not consumer_origin.startswith(consumer_site):
            problems.append('common gate consumer origin is missing or outside site-packages')
        fixture = seam.get('fixture')
        fixture_sha256 = seam.get('fixture_sha256')
        if fixture:
            expected_fixture = (ROOT / fixture).resolve()
            if not _ends_with_repo_path(detail.get('fixture'), fixture):
                problems.append(f'common gate fixture {detail.get("fixture")!r} is not the registered {fixture!r}')
            if detail.get('fixture_sha256') != fixture_sha256:
                problems.append('common gate fixture hash differs from the edition')
            if not expected_fixture.exists() or edition_checker.sha256_file(expected_fixture) != fixture_sha256:
                problems.append('registered fixture bytes differ from the edition hash')
            consumer = (ROOT / consumer).resolve()
            if not consumer.exists() or edition_checker.sha256_file(consumer) != seam.get('consumer_sha256'):
                problems.append('common gate consumer bytes differ from the edition')
            expected_checkpoint = seam.get('checkpoint')
            if expected_checkpoint:
                if detail.get('fixture_checkpoint') != expected_checkpoint:
                    problems.append('common gate fixture checkpoint differs from the edition')
                if not Path(expected_checkpoint).exists():
                    problems.append('registered fixture checkpoint is missing')
            if detail.get('consumer_sha256') != seam.get('consumer_sha256'):
                problems.append('common gate consumer hash differs from the edition')
            exit_code = detail.get('consumer_exit_code')
            consumer_ok = detail.get('consumer_ok')
            if not isinstance(exit_code, int):
                problems.append('common gate consumer exit code is missing')
            if not isinstance(consumer_ok, bool):
                problems.append('common gate consumer verdict is missing')
            if isinstance(exit_code, int) and isinstance(consumer_ok, bool):
                expected_status = 'pass' if (consumer_ok and exit_code == 0) else 'fail'
                if document.get('status') != expected_status:
                    problems.append('common gate status disagrees with the consumer verdict/exit')
        consumer_result = detail.get('consumer_result')
        consumer_sha256 = detail.get('consumer_result_sha256')
        if not isinstance(consumer_result, str) or not isinstance(consumer_sha256, str):
            problems.append('common gate consumer result provenance is missing')
            return problems
        consumer_path = _resolve(consumer_result, ROOT)
        if not consumer_path.exists():
            problems.append(f'common gate consumer result is missing: {consumer_result}')
        elif edition_checker.sha256_file(consumer_path) != consumer_sha256:
            problems.append(f'common gate consumer result hash differs: {consumer_result}')
        else:
            try:
                consumer_document = json.loads(consumer_path.read_text())
            except json.JSONDecodeError:
                problems.append(f'common gate consumer result is not JSON: {consumer_result}')
            else:
                derived = edition_checker.derive_gate_verdict(consumer_document)
                if derived is None:
                    problems.append('common gate consumer result has no derivable verdict')
                elif detail.get('consumer_ok') is not derived:
                    problems.append('common gate consumer verdict differs from the consumer result')
    elif kind == 'pytest':
        expected_node = seam.get('gate_node')
        if detail.get('node') != expected_node:
            problems.append(f'common gate node {detail.get("node")!r} is not {expected_node!r}')
        junit = detail.get('junit')
        junit_sha256 = detail.get('junit_sha256')
        if not isinstance(junit, str) or not isinstance(junit_sha256, str):
            problems.append('common gate JUnit provenance is missing')
            return problems
        junit_path = _resolve(junit, ROOT)
        if not junit_path.exists():
            problems.append(f'common gate JUnit is missing: {junit}')
        elif edition_checker.sha256_file(junit_path) != junit_sha256:
            problems.append(f'common gate JUnit hash differs: {junit}')
        else:
            try:
                junit_status = common_gate._pytest_status(junit_path)
            except Exception:
                problems.append(f'common gate JUnit cannot be re-read: {junit}')
            else:
                if junit_status != document.get('status'):
                    problems.append(
                        f'common gate JUnit status {junit_status!r} is not {document.get("status")!r}')
                try:
                    counts = common_gate._pytest_testcase_counts(junit_path)
                except Exception:
                    counts = None
                if counts != detail.get('counts'):
                    problems.append('common gate JUnit counts differ from the declared counts')
                problems.extend(_pytest_junit_errors(junit_path, expected_node,
                                                    document.get('status'), detail.get('exit_code'),
                                                    counts, seam.get('expected_testcases')))
                if seam.get('execution_source') == 'source_test':
                    installed = (admission_source or {}).get('installed') or {}
                    if detail.get('source_head') != installed.get('source_commit'):
                        problems.append('source test worktree head is not the candidate build source')
                    if detail.get('source_dirty') is not False:
                        problems.append('source test worktree is dirty')
    return problems


def _admission_source_document(entries: Any, root: Path) -> dict[str, Any] | None:
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            continue
        path = _resolve(entry['path'], root)
        try:
            document = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(document, dict) or document.get('schema') != edition_checker.ADMISSION_SCHEMA:
            continue
        if document.get('status') != 'PASS' or not isinstance(document.get('source'), str):
            continue
        source_path = _resolve(document['source'], ROOT)
        try:
            source_document = json.loads(source_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(source_document, dict):
            return source_document
    return None


def _load_seam_receipts(
    payload: dict[str, Any],
    seams: dict[str, dict[str, Any]],
    execution: dict[str, Any],
    edition: dict[str, Any],
    edition_sha256: str,
    receipt_root: Path,
    evidence_root: Path,
    admission_source: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    problems: list[str] = []
    receipts = payload.get('seam_receipts')
    if not isinstance(receipts, list):
        return [], ['seam_receipts must be a list']
    loaded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in receipts:
        if not isinstance(entry, str) or not entry:
            problems.append('seam receipt entry must be a path string')
            continue
        path = _resolve(entry, receipt_root)
        if not path.exists():
            problems.append(f'seam receipt is missing: {entry}')
            continue
        try:
            document = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            problems.append(f'seam receipt is not JSON: {entry} ({exc})')
            continue
        label = f'receipt {entry}'
        if document.get('schema') != SEAM_RECEIPT_SCHEMA:
            problems.append(f'{label}: unexpected schema')
            continue
        sid = document.get('seam')
        if sid not in seams:
            problems.append(f'{label}: unknown seam {sid!r}')
            continue
        if sid in seen:
            problems.append(f'{label}: duplicate seam {sid}')
            continue
        seen.add(sid)
        if document.get('semantic_edition') != edition.get('edition'):
            problems.append(f'{label}: semantic_edition differs from the edition')
        if document.get('semantic_edition_sha256') != edition_sha256:
            problems.append(f'{label}: semantic_edition_sha256 differs from the edition file')
        if document.get('execution_identity_sha256') != execution.get('identity_sha256'):
            problems.append(f'{label}: execution identity differs from the candidate')
        if document.get('execution_wheel_sha256') != execution.get('wheel_sha256'):
            problems.append(f'{label}: execution wheel differs from the candidate')
        result = document.get('result')
        if not isinstance(result, dict) or not isinstance(result.get('ok'), bool):
            problems.append(f'{label}: result.ok is required')
            result = None
        status = document.get('status')
        if status not in STATUSES:
            problems.append(f'{label}: status must be pass, fail or not_run')
            continue
        if status in {'pass', 'fail'} and result is not None:
            if (status == 'pass') != result['ok']:
                problems.append(f'{label}: status and result.ok disagree')
        if not str(document.get('tool', '')).strip():
            problems.append(f'{label}: tool is missing')
        evidence = document.get('evidence')
        if status != 'not_run':
            if not isinstance(evidence, list) or not evidence:
                problems.append(f'{label}: evidence must be a non-empty list')
            else:
                _verify_evidence(evidence, evidence_root, label, problems)
                for item in evidence:
                    if not isinstance(item, dict) or not isinstance(item.get('path'), str):
                        continue
                    resolved = _resolve(item['path'], evidence_root)
                    if not resolved.exists():
                        continue
                    try:
                        evidence_document = json.loads(resolved.read_text())
                    except json.JSONDecodeError:
                        problems.append(f'{label}: evidence is not JSON: {item["path"]}')
                        continue
                    gate_id = seams[sid].get('gate')
                    if not gate_id:
                        problems.append(f'{label}: seam has no gate id')
                        continue
                    envelope_problems = edition_checker.gate_result_errors(
                        evidence_document,
                        seam=sid,
                        gate=gate_id,
                        semantic_edition=edition.get('edition'),
                        edition_sha256=edition_sha256,
                        identity_sha256=execution.get('identity_sha256'),
                        wheel_sha256=execution.get('wheel_sha256'),
                    )
                    if envelope_problems:
                        problems.extend(f'{label}: {problem}' for problem in envelope_problems)
                    else:
                        detail = evidence_document.get('detail')
                        raw = detail.get('result') if isinstance(detail, dict) else None
                        raw_sha256 = detail.get('result_sha256') if isinstance(detail, dict) else None
                        if not isinstance(raw, str) or not isinstance(raw_sha256, str):
                            problems.append(f'{label}: gate result detail lacks result/result_sha256')
                        else:
                            raw_path = _resolve(raw, ROOT)
                            if not raw_path.exists():
                                problems.append(f'{label}: raw gate result is missing: {raw}')
                            elif edition_checker.sha256_file(raw_path) != raw_sha256:
                                problems.append(f'{label}: raw gate result hash differs: {raw}')
                            else:
                                try:
                                    raw_document = json.loads(raw_path.read_text())
                                except json.JSONDecodeError:
                                    problems.append(f'{label}: raw gate result is not JSON: {raw}')
                                else:
                                    expected_schema = seams[sid].get('gate_result_schema')
                                    if raw_document.get('schema') != expected_schema:
                                        problems.append(
                                            f'{label}: raw gate result schema {raw_document.get("schema")!r} '
                                            f'is not {expected_schema!r}')
                                    elif expected_schema == COMMON_GATE_SCHEMA:
                                        problems.extend(
                                            f'{label}: {problem}'
                                            for problem in _common_gate_errors(raw_document, sid, seams[sid], admission_source))
                                    elif sid == 'hc-ffn-moe-subblock-runtime':
                                        expected_checkpoint = seams[sid].get('checkpoint')
                                        if raw_document.get('checkpoint') != expected_checkpoint:
                                            problems.append(f'{label}: runtime Expert checkpoint differs from the edition')
                                        if expected_checkpoint and not Path(expected_checkpoint).exists():
                                            problems.append(f'{label}: runtime Expert checkpoint is missing')
                                        member = next((row for row in edition['fixture_family']['members']
                                                       if row.get('id') == 'fixture:hc-ffn-moe-subblock'), None)
                                        invocations = None
                                        tolerance = None
                                        if member is None:
                                            problems.append(f'{label}: runtime Expert oracle fixture member is missing')
                                        else:
                                            expected_fixture_sha = member.get('fixture_sha256')
                                            if raw_document.get('fixture_sha256') != expected_fixture_sha:
                                                problems.append(f'{label}: runtime Expert fixture hash differs from the edition')
                                            fixture_path = ROOT / str(member.get('fixture', ''))
                                            if not fixture_path.exists() or edition_checker.sha256_file(fixture_path) != expected_fixture_sha:
                                                problems.append(f'{label}: runtime Expert fixture bytes differ from the edition')
                                            else:
                                                fixture_document = json.loads(fixture_path.read_text())
                                                invocations = len(fixture_document['expected']['per_expert_invocations'])
                                                tolerance = fixture_document['operation_contract']['predeclared_tolerance']
                                        gating_stages = ['routing', 'full_moe_output']
                                        stages = raw_document.get('stages')
                                        rows = {}
                                        if not isinstance(stages, list):
                                            problems.append(f'{label}: runtime Expert stages are missing')
                                        else:
                                            names = [row.get('stage') for row in stages if isinstance(row, dict)]
                                            if len(names) != len(set(names)):
                                                problems.append(f'{label}: runtime Expert stages contain duplicates')
                                            rows = {str(row.get('stage')): row for row in stages if isinstance(row, dict)}
                                            missing = [name for name in gating_stages if name not in rows]
                                            if missing:
                                                problems.append(f'{label}: runtime Expert misses gating stages {missing}')
                                            if tolerance is not None:
                                                def finite_nonnegative(value: Any) -> bool:
                                                    return (isinstance(value, (int, float))
                                                            and not isinstance(value, bool)
                                                            and math.isfinite(float(value))
                                                            and float(value) >= 0.0)

                                                def measured(row: dict[str, Any]) -> bool:
                                                    stage = row.get('stage')
                                                    if stage == 'routing':
                                                        wdiff = row.get('weights_max_abs_diff')
                                                        return (row.get('indices_exact') is True
                                                                and finite_nonnegative(wdiff)
                                                                and wdiff <= tolerance['f32_max_abs_lte'])
                                                    if stage in ('weighted_intermediate', 'w2_contribution',
                                                                 'shared_expert', 'full_moe_output'):
                                                        ulp = row.get('max_bf16_ulp')
                                                        if not isinstance(ulp, int) or isinstance(ulp, bool) or ulp < 0:
                                                            return False
                                                        if stage in ('shared_expert', 'full_moe_output') and row.get('shape_matches') is not True:
                                                            return False
                                                        return ulp <= tolerance['bf16_max_ulp_lte']
                                                    if stage in ('routed_sum', 'shared_merge'):
                                                        diff = row.get('max_abs_diff')
                                                        return (finite_nonnegative(diff)
                                                                and row.get('shape_matches') is True
                                                                and diff <= tolerance['f32_max_abs_lte'])
                                                    return False
                                                for name in gating_stages:
                                                    row = rows.get(name)
                                                    if row is None:
                                                        continue
                                                    if row.get('available') is False:
                                                        problems.append(f'{label}: runtime Expert gating stage {name} is unavailable')
                                                    if row.get('ok') is None:
                                                        problems.append(f'{label}: runtime Expert gating stage {name} has no verdict')
                                                available = {name: (rows[name].get('available', True) is not False
                                                                    and rows[name].get('ok') is not None)
                                                             for name in rows}
                                                contradict = [name for name in rows
                                                              if (name in gating_stages or available.get(name))
                                                              and rows[name].get('ok') is not None
                                                              and rows[name].get('ok') is not measured(rows[name])]
                                                if contradict:
                                                    problems.append(f'{label}: runtime Expert recorded stage verdict contradicts the measurement {contradict}')
                                                gating_ok = {name: measured(rows[name]) for name in gating_stages if name in rows}
                                                first_fail = next((name for name in gating_stages
                                                                   if not gating_ok.get(name, False)), None)
                                                first = raw_document.get('first_difference')
                                                if first != first_fail:
                                                    problems.append(f'{label}: runtime Expert first_difference {first!r} is not {first_fail!r}')
                                                derived = first_fail is None
                                                if raw_document.get('ok') is not derived:
                                                    problems.append(f'{label}: runtime Expert verdict disagrees with its gating stages')
                                    elif sid == 'fixture:attention-output-projection-1017':
                                        origin = raw_document.get('import_origin')
                                        site = raw_document.get('import_site')
                                        if not isinstance(origin, str) or not isinstance(site, str) or not origin.startswith(site):
                                            problems.append(f'{label}: projection gate import origin is not the installed wheel')
                                        consumer = seams[sid].get('consumer')
                                        if consumer:
                                            consumer_path = (ROOT / consumer).resolve()
                                            if (not consumer_path.exists()
                                                    or edition_checker.sha256_file(consumer_path) != seams[sid].get('consumer_sha256')):
                                                problems.append(f'{label}: projection consumer bytes differ from the edition')
                                            if detail.get('gate_consumer_sha256') != seams[sid].get('consumer_sha256'):
                                                problems.append(f'{label}: projection consumer hash differs from the edition')
                                        fixture = seams[sid].get('fixture')
                                        fixture_sha256 = seams[sid].get('fixture_sha256')
                                        if fixture:
                                            expected_fixture = (ROOT / fixture).resolve()
                                            if not _ends_with_repo_path(raw_document.get('fixture'), fixture):
                                                problems.append(f'{label}: projection fixture differs from the edition')
                                            if raw_document.get('fixture_sha256') != fixture_sha256:
                                                problems.append(f'{label}: projection fixture hash differs from the edition')
                                            if not expected_fixture.exists() or edition_checker.sha256_file(expected_fixture) != fixture_sha256:
                                                problems.append(f'{label}: registered projection fixture bytes differ from the edition')
                                    derived = edition_checker.derive_gate_verdict(raw_document)
                                    if derived is None:
                                        problems.append(f'{label}: raw gate result has no derivable verdict: {raw}')
                                    elif derived != evidence_document.get('ok'):
                                        problems.append(f'{label}: raw gate result verdict disagrees with the envelope: {raw}')
                        origin = detail.get('candidate_origin') if isinstance(detail, dict) else None
                        site = detail.get('candidate_site') if isinstance(detail, dict) else None
                        if not isinstance(origin, str) or not isinstance(site, str) or not origin.startswith(site):
                            problems.append(f'{label}: candidate environment origin is missing')
                        probe_identity = detail.get('candidate_identity_sha256') if isinstance(detail, dict) else None
                        if probe_identity != evidence_document.get('execution_identity_sha256'):
                            problems.append(f'{label}: candidate probe identity differs from the envelope')
                        candidate_commit = detail.get('candidate_source_commit') if isinstance(detail, dict) else None
                        if not isinstance(candidate_commit, str):
                            problems.append(f'{label}: candidate source commit is missing')
                        if admission_source is not None:
                            installed = admission_source.get('installed') or {}
                            if detail.get('candidate_manifest_sha256') != installed.get('manifest_sha256'):
                                problems.append(f'{label}: candidate manifest differs from the installation record')
                            if candidate_commit != installed.get('source_commit'):
                                problems.append(f'{label}: candidate source commit differs from the installation record')
                            if evidence_document.get('execution_wheel_sha256') != admission_source.get('ds41f_wheel_sha256'):
                                problems.append(f'{label}: candidate wheel differs from the installation record')
                        inspect = detail.get('candidate_inspect') if isinstance(detail, dict) else None
                        inspect_sha256 = detail.get('candidate_inspect_sha256') if isinstance(detail, dict) else None
                        if not isinstance(inspect, str) or not isinstance(inspect_sha256, str):
                            problems.append(f'{label}: candidate inspect provenance is missing')
                        else:
                            inspect_path = _resolve(inspect, ROOT)
                            if not inspect_path.exists():
                                problems.append(f'{label}: candidate inspect is missing: {inspect}')
                            elif edition_checker.sha256_file(inspect_path) != inspect_sha256:
                                problems.append(f'{label}: candidate inspect hash differs: {inspect}')
                            else:
                                try:
                                    inspect_document = json.loads(inspect_path.read_text())
                                except json.JSONDecodeError:
                                    problems.append(f'{label}: candidate inspect is not JSON: {inspect}')
                                else:
                                    if inspect_document.get('status') != 'PASS':
                                        problems.append(f'{label}: candidate inspect status is not PASS')
                                    elif inspect_document.get('identity_sha256') != evidence_document.get('execution_identity_sha256'):
                                        problems.append(f'{label}: candidate inspect identity differs from the envelope')
                        if result is not None and evidence_document.get('ok') != result['ok']:
                            problems.append(f'{label}: evidence verdict disagrees with the seam receipt: {item["path"]}')
        elif evidence:
            _verify_evidence(evidence, evidence_root, label, problems)
        if seams[sid].get('kind') in SEMANTIC_KINDS and 'tolerance' in document:
            problems.append(f'{label}: a tolerance is not admissible for a {seams[sid].get("kind")} seam')
        loaded.append({
            'seam': sid,
            'status': status,
            'receipt': entry,
            'receipt_sha256': edition_checker.sha256_file(path),
            'evidence_count': len(document.get('evidence') or []),
        })
    return loaded, problems


def _load_ledger(edition: dict[str, Any], edition_file: str | Path) -> dict[str, Any] | None:
    try:
        path = edition_checker.ledger_path(edition, edition_file)
    except ValueError:
        return None
    return edition_checker.load(path) if path.exists() else None


def _reference_arm(ledger: dict[str, Any] | None) -> dict[str, Any] | None:
    if not ledger:
        return None
    current = next((arm for arm in ledger.get('arms', [])
                    if isinstance(arm, dict) and arm.get('status') == 'current'), None)
    if not current:
        return None
    return {
        'id': current.get('id'),
        'identity_sha256': current.get('identity_sha256'),
        'wheel_sha256': current.get('wheel_sha256'),
        'mlx': current.get('mlx'),
        'omlx': current.get('omlx'),
    }


def evaluate(
    edition: dict[str, Any],
    edition_sha256: str,
    payload: dict[str, Any],
    *,
    ledger: dict[str, Any] | None = None,
    ledger_sha256: str | None = None,
    receipt_root: Path = ROOT,
    evidence_root: Path = ROOT,
    recorded: str | None = None,
    path_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate the candidate input and derive the receipt.  Errors mean invalid input.

    `path_map` maps captured absolute evidence paths to relocated copies (for
    example a Git-tracked evidence bundle), so the saved receipt bytes are never
    rewritten.
    """
    _EVIDENCE_MAP.clear()
    _EVIDENCE_MAP.update(path_map or {})
    problems: list[str] = []
    seams = edition_checker.expand_seams(edition)
    if payload.get('schema') != INPUT_SCHEMA:
        problems.append(f'input schema must be {INPUT_SCHEMA}')
    if payload.get('semantic_edition') != edition.get('edition'):
        problems.append('input semantic_edition differs from the edition')
    execution = payload.get('execution') or {}
    if not isinstance(execution, dict):
        return None, ['execution must be an object']
    for key in REQUIRED_EXECUTION:
        if not str(execution.get(key, '')).strip():
            problems.append(f'execution.{key} is required')
    for key in ('identity_sha256', 'wheel_sha256'):
        _value = execution.get(key)
        if not isinstance(_value, str) or not edition_checker.SHA.fullmatch(_value):
            problems.append(f'execution.{key} must be 64-hex')
    if execution.get('checkpoint_variant') != edition['authorities']['model_data'].get('checkpoint_variant'):
        problems.append('execution.checkpoint_variant differs from the edition')
    if execution.get('numerical_profile') != edition['numerical_contract'].get('profile'):
        problems.append('execution.numerical_profile differs from the edition')
    if not isinstance(execution.get('overlays'), list) or not execution.get('overlays'):
        problems.append('execution.overlays must be a non-empty list')
    admission = execution.get('admission_evidence')
    if _verify_evidence(admission, evidence_root, 'execution.admission_evidence', problems) == 0:
        problems.append('execution.admission_evidence has no verified file')
    else:
        _admission_errors(admission, evidence_root, execution, problems)

    loaded, receipt_problems = _load_seam_receipts(
        payload, seams, execution, edition, edition_sha256, receipt_root, evidence_root,
        _admission_source_document(admission, evidence_root))
    problems.extend(receipt_problems)
    by_seam = {row['seam']: row for row in loaded}

    failures: list[str] = []
    missing: list[str] = []
    passed: list[str] = []
    optional_failures: list[str] = []
    rows: list[dict[str, Any]] = []
    for sid, seam in seams.items():
        required = bool(seam.get('required_for_conformance'))
        row = by_seam.get(sid)
        status = row['status'] if row else 'not_run'
        result = {
            'seam': sid,
            'kind': seam.get('kind'),
            'required_for_conformance': required,
            'status': status,
        }
        if row:
            result['receipt'] = row['receipt']
            result['receipt_sha256'] = row['receipt_sha256']
            result['evidence_count'] = row['evidence_count']
        rows.append(result)
        if required:
            if status == 'pass':
                passed.append(sid)
            elif status == 'fail':
                failures.append(sid)
            else:
                missing.append(sid)
        elif status == 'fail':
            optional_failures.append(sid)

    if failures:
        verdict = 'does_not_conform'
    elif missing:
        verdict = 'incomplete'
    else:
        verdict = 'conforms'
    semantic_failures = [sid for sid in failures if seams[sid].get('kind') in SEMANTIC_KINDS]
    numerical_failures = [sid for sid in failures if seams[sid].get('kind') not in SEMANTIC_KINDS]
    open_gaps = [gap for gap in edition.get('coverage_gaps', [])
                 if isinstance(gap, dict) and gap.get('status') == 'open']
    coverage_complete = not open_gaps
    evidence_verified = True  # a valid input has every named evidence file hash-verified
    receipt = {
        'schema': RECEIPT_SCHEMA,
        'recorded_utc': recorded or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'semantic_edition': edition.get('edition'),
        'semantic_edition_sha256': edition_sha256,
        'execution_ledger_sha256': ledger_sha256,
        'reference_arm': _reference_arm(ledger),
        'execution': execution,
        'verdict': verdict,
        'evidence_verified': evidence_verified,
        'coverage_complete': coverage_complete,
        'adoption_eligible': bool(evidence_verified and verdict == 'conforms' and coverage_complete),
        'semantic_violation': bool(semantic_failures),
        'numerical_violation': bool(numerical_failures),
        'counts': {
            'required': sum(1 for seam in seams.values() if seam.get('required_for_conformance')),
            'passed': len(passed),
            'failed': len(failures),
            'not_run': len(missing),
            'optional_failures': len(optional_failures),
        },
        'violations': {'semantic': semantic_failures, 'numerical': numerical_failures},
        'optional_failures': optional_failures,
        'coverage_gaps_open': [gap.get('id') for gap in open_gaps],
        'results': rows,
        'coverage_gaps': edition.get('coverage_gaps', []),
    }
    if problems:
        return None, problems
    return receipt, []


def template(edition: dict[str, Any]) -> dict[str, Any]:
    seams = edition_checker.expand_seams(edition)
    return {
        'schema': INPUT_SCHEMA,
        'semantic_edition': edition.get('edition'),
        'execution': {
            'name': '<checkpoint-variant>-<date>-<feature-tag>',
            'identity_sha256': '<mtp_identity.inspect identity_sha256>',
            'wheel_sha256': '<candidate wheel sha256>',
            'checkpoint_variant': edition['authorities']['model_data'].get('checkpoint_variant'),
            'numerical_profile': edition['numerical_contract'].get('profile'),
            'mlx': '',
            'mlx_metal': '',
            'mlx_lm': '',
            'omlx': '',
            'overlays': [],
            'admission_evidence': [],
        },
        'seam_receipts': [],
        'required_seams': [sid for sid, seam in seams.items() if seam.get('required_for_conformance')],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(DEFAULT_EDITION))
    parser.add_argument('--input', help='candidate conformance input JSON')
    parser.add_argument('--out', help='write the conformance receipt JSON')
    parser.add_argument('--template', action='store_true', help='print a candidate input template and exit')
    parser.add_argument('--receipt-root', default=str(ROOT), help='root for seam receipt paths')
    parser.add_argument('--evidence-root', default=str(ROOT), help='root for evidence paths')
    parser.add_argument('--path-map', help='evidence manifest whose files[].source -> files[].bundle map relocates captured paths')
    args = parser.parse_args()

    edition = edition_checker.load(args.edition)
    edition_problems = edition_checker.validate_edition(edition)
    if edition_problems:
        print(f"FAIL semantic edition {edition.get('edition')} is invalid")
        for problem in edition_problems:
            print(f'  {problem}')
        return 1
    edition_sha = edition_checker.sha256_file(Path(args.edition))

    if args.template:
        if args.input:
            parser.error('--template does not take --input')
        print(json.dumps(template(edition), indent=2, sort_keys=False))
        return 0
    if not args.input:
        parser.error('--input is required unless --template is used')

    ledger = _load_ledger(edition, args.edition)
    ledger_sha = None
    ledger_problems: list[str] = []
    if ledger is not None:
        ledger_sha = edition_checker.sha256_file(edition_checker.ledger_path(edition, args.edition))
        previous_ledger = edition_checker.head_ledger(
            edition_checker.ledger_path(edition, args.edition))
        ledger_problems = edition_checker.validate_ledger(
            ledger, edition, edition_sha256=edition_sha,
            previous_ledger=previous_ledger)
    else:
        ledger_problems = ['execution ledger is missing']
    if ledger_problems:
        print('FAIL execution ledger is invalid')
        for problem in ledger_problems:
            print(f'  {problem}')
        return 1

    payload = edition_checker.load(args.input)
    receipt, problems = evaluate(
        edition,
        edition_sha,
        payload,
        ledger=ledger,
        ledger_sha256=ledger_sha,
        receipt_root=Path(args.receipt_root),
        evidence_root=Path(args.evidence_root),
        path_map=(_load_path_map(Path(args.path_map)) if args.path_map else None),
    )
    if problems:
        print('FAIL conformance input is invalid')
        for problem in problems:
            print(f'  {problem}')
        return 1
    assert receipt is not None
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    counts = receipt['counts']
    print(
        f"PASS conformance receipt: verdict={receipt['verdict']} "
        f"evidence_verified={receipt['evidence_verified']} "
        f"coverage_complete={receipt['coverage_complete']} "
        f"adoption_eligible={receipt['adoption_eligible']} "
        f"required={counts['required']} passed={counts['passed']} "
        f"failed={counts['failed']} not_run={counts['not_run']}"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
