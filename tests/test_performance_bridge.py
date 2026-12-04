"""Tests for the 2026-12-04 performance-bridge aggregator and its tracked bundle."""
import gzip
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
ARM_A_WHEEL = '2f31bcd95087765ebee8e757c82fcd894c2941de37b9e583f957e4adbdbb28b6'
ARM_C_WHEEL = 'd6185167097de6362ce59012d4791804bb084bca4f40a0bed69583134c039bad'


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
         '--arm-a-wheel', ARM_A_WHEEL, '--arm-c-wheel', ARM_C_WHEEL,
         '--out', str(out), *map(str, extra)],
        cwd=ROOT, capture_output=True, text=True, timeout=120)


def _triplet(paths):
    a = [paths['arm-a-pair1b.json'], paths['arm-a-pair2.json'], paths['arm-a-pair3.json']]
    c = [paths['arm-c-pair1b.json'], paths['arm-c-pair2.json'], paths['arm-c-pair3.json']]
    return a, c


def test_tracked_bundle_replays_to_the_committed_receipt(tmp_path):
    paths = _extract(tmp_path)
    a, c = _triplet(paths)
    out = tmp_path / 'bridge.json'
    completed = _run(out, a, c, '--raw-manifest', MANIFEST)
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
    a[1].write_bytes(a[1].read_bytes() + b' ')
    out = tmp_path / 'mismatch.json'
    completed = _run(out, a, c, '--raw-manifest', MANIFEST)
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
