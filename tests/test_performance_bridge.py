"""Tests for the 2026-12-04 performance-bridge aggregator and its tracked bundle."""
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / 'docs/performance-bridge-20261204'
AGGREGATE = BRIDGE / 'aggregate.py'
MANIFEST = BRIDGE / 'raw' / 'manifest.json'
ARM_A_VENV = '/Volumes/SDXC-512/ds41f-1017'
ARM_C_VENV = '/Volumes/SDXC-512/ds41f-candidate-a9bc961'
INSTALLATION = 'docs/performance-bridge-20261204/installation-wheels.json'
RAW_MANIFEST = 'docs/performance-bridge-20261204/raw/manifest.json'


def _extract(tmp_path):
    paths = {}
    for archive in sorted((BRIDGE / 'raw').glob('*.json.gz')):
        target = tmp_path / archive.name[:-3]
        target.write_bytes(gzip.decompress(archive.read_bytes()))
        paths[archive.name[:-3]] = target
    return paths


def _run(out, arm_a, arm_c, *extra):
    return subprocess.run(
        [sys.executable, str(AGGREGATE),
         '--arm-a', *map(str, arm_a), '--arm-c', *map(str, arm_c),
         '--arm-a-venv', ARM_A_VENV, '--arm-c-venv', ARM_C_VENV,
         '--installation-record', INSTALLATION,
         '--out', str(out), *map(str, extra)],
        cwd=ROOT, capture_output=True, text=True, timeout=120)


def _triplet(paths):
    a = [paths['arm-a-pair1b.json'], paths['arm-a-pair2.json'], paths['arm-a-pair3.json']]
    c = [paths['arm-c-pair1b.json'], paths['arm-c-pair2.json'], paths['arm-c-pair3.json']]
    return a, c


def test_install_recorder_captures_the_wheel_digest(tmp_path):
    record = json.loads((BRIDGE / 'installation-wheels.json').read_text())
    wheel = record['arms']['a']['wheel']
    captured = tmp_path / 'installation-wheels.json'
    completed = subprocess.run(
        [sys.executable, 'tools/record_install_wheel.py', '--venv', ARM_A_VENV,
         '--wheel', wheel, '--arm', 'a', '--record', str(captured)],
        cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    entry = json.loads(captured.read_text())['arms']['a']
    assert entry['wheel_digest_source'] == 'install-record'
    assert entry['wheel_sha256'] == hashlib.sha256(Path(wheel).read_bytes()).hexdigest()
    assert entry['installed_record_sha256'] == record['arms']['a']['installed_record_sha256']
    assert 'identity_sha256' not in entry and 'run_sha256' not in entry


def test_aggregator_accepts_an_install_only_record(tmp_path):
    record = json.loads((BRIDGE / 'installation-wheels.json').read_text())
    captured = tmp_path / 'installation-wheels.json'
    for arm, venv in (('a', ARM_A_VENV), ('c', ARM_C_VENV)):
        completed = subprocess.run(
            [sys.executable, 'tools/record_install_wheel.py', '--venv', venv,
             '--wheel', record['arms'][arm]['wheel'], '--arm', arm,
             '--record', str(captured)],
            cwd=ROOT, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
    paths = _extract(tmp_path)
    a, c = _triplet(paths)
    out = tmp_path / 'bridge-install.json'
    completed = _run(out, a, c, '--raw-manifest', RAW_MANIFEST,
                     '--installation-record', captured)
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(out.read_text())
    assert receipt['installation_wheels']['path'] == str(captured)


def test_tracked_bundle_replays_to_the_committed_receipt(tmp_path):
    paths = _extract(tmp_path)
    a, c = _triplet(paths)
    out = tmp_path / 'bridge.json'
    completed = _run(out, a, c, '--raw-manifest', RAW_MANIFEST)
    assert completed.returncode == 0, completed.stderr
    assert out.read_bytes() == (BRIDGE / 'bridge.json').read_bytes()


def test_duplicate_run_bytes_are_rejected(tmp_path):
    paths = _extract(tmp_path)
    a, c = _triplet(paths)
    out = tmp_path / 'duplicate.json'
    completed = _run(out, [a[0], a[0], a[0]], c, '--skip-order-check')
    assert completed.returncode != 0
    assert 'duplicate run bytes' in completed.stderr


def test_tracked_manifest_mismatch_is_rejected(tmp_path):
    paths = _extract(tmp_path)
    a, c = _triplet(paths)
    raw_copy = tmp_path / 'raw'
    raw_copy.mkdir()
    for archive in (BRIDGE / 'raw').glob('*.json.gz'):
        (raw_copy / archive.name).write_bytes(archive.read_bytes())
    manifest = json.loads((BRIDGE / 'raw' / 'manifest.json').read_text())
    for entry in manifest['runs']:
        if entry['label'] == 'A2':
            entry['json_sha256'] = '0' * 64
    (raw_copy / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    out = tmp_path / 'mismatch.json'
    completed = _run(out, a, c, '--raw-manifest', raw_copy / 'manifest.json')
    assert completed.returncode != 0
    assert 'differ from the tracked manifest' in completed.stderr


def test_manifest_capture_order_is_checked(tmp_path):
    paths = _extract(tmp_path)
    a, c = _triplet(paths)
    raw_copy = tmp_path / 'raw'
    raw_copy.mkdir()
    for archive in (BRIDGE / 'raw').glob('*.json.gz'):
        (raw_copy / archive.name).write_bytes(archive.read_bytes())
    manifest = json.loads(MANIFEST.read_text())
    entries = {entry['label']: entry for entry in manifest['runs']}
    entries['A1']['end_utc'], entries['A2']['end_utc'] = entries['A2']['end_utc'], entries['A1']['end_utc']
    (raw_copy / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    out = tmp_path / 'order.json'
    completed = _run(out, a, c, '--raw-manifest', raw_copy / 'manifest.json')
    assert completed.returncode != 0
    assert 'AB/BA/AB capture order' in completed.stderr
