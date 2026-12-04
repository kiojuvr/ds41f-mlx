"""Record a bridge wheel's install-time SHA-256 and installed payload identity.

Standard ``uv pip install`` of a local wheel leaves ``direct_url.json`` with an
empty ``archive_info``, so the wheel SHA is not recorded by the installer.  Run
this immediately after installing a bridge wheel into the measured venv: it
captures the wheel file's SHA-256 while the venv still matches the published
wheel, verifies the wheel payload against the installed RECORD, and writes the
tracked installation record that the benchmark and adoption checker verify.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def parse_record(blob: bytes) -> dict[str, str]:
    entries = {}
    for line in blob.decode().splitlines():
        parts = line.split(',')
        if len(parts) >= 2 and parts[1]:
            entries[parts[0]] = parts[1]
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--venv', required=True, type=Path)
    parser.add_argument('--wheel', required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=('a', 'c'))
    parser.add_argument('--record', required=True, type=Path)
    parser.add_argument('--installed-at', default=None,
                        help='override the UTC capture time (defaults to now)')
    args = parser.parse_args()

    venv = args.venv.resolve()
    wheel = args.wheel.resolve()
    if not wheel.is_file():
        raise SystemExit(f'wheel is missing: {wheel}')
    dist_infos = sorted((venv / 'lib').glob('python*/site-packages/ds41f_mlx-*.dist-info'))
    if len(dist_infos) != 1:
        raise SystemExit(f'expected one ds41f_mlx dist-info under {venv}, found {len(dist_infos)}')
    dist_info = dist_infos[0]
    site_packages = dist_info.parent
    direct_path = dist_info / 'direct_url.json'
    installed_record_path = dist_info / 'RECORD'
    if not direct_path.is_file() or not installed_record_path.is_file():
        raise SystemExit(f'incomplete ds41f_mlx installation under {dist_info}')
    document = json.loads(direct_path.read_text())
    url = str(document.get('url', ''))
    installed_wheel = Path(url[7:]).resolve() if url.startswith('file://') else None
    if installed_wheel != wheel:
        raise SystemExit(f'direct_url points at {installed_wheel}, not {wheel}')
    installed_record = installed_record_path.read_bytes()
    with zipfile.ZipFile(wheel) as archive:
        record_name = next((name for name in archive.namelist()
                            if name.endswith('/RECORD') and 'ds41f_mlx-' in name), None)
        if record_name is None:
            raise SystemExit(f'wheel has no ds41f_mlx RECORD: {wheel}')
        wheel_record = archive.read(record_name)
    installed_payload = parse_record(installed_record)
    wheel_payload = parse_record(wheel_record)
    if not all(installed_payload.get(name) == digest
               for name, digest in wheel_payload.items() if digest):
        raise SystemExit('wheel payload does not match the installed RECORD')

    module = site_packages / 'ds41f_mlx' / '__init__.py'
    entry = {
        'venv': str(venv),
        'installed_module': str(module.resolve()),
        'dist_info': str(dist_info.resolve()),
        'direct_url': str(direct_path.resolve()),
        'direct_url_sha256': sha256_file(direct_path),
        'wheel': str(wheel),
        'wheel_sha256': sha256_file(wheel),
        'installed_record_sha256': sha256_bytes(installed_record),
        'wheel_record_matches': True,
        'wheel_digest_source': 'install-record',
        'installed_at': args.installed_at or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    record = json.loads(args.record.read_text()) if args.record.exists() else {
        'schema': 'ds41f.bridge-installation-wheels.v1',
        'note': 'Installation records captured at install time; the bench verifies them '
                'against the measured venv.',
        'arms': {},
    }
    if record.get('schema') != 'ds41f.bridge-installation-wheels.v1':
        raise SystemExit('unexpected installation-record schema')
    record.setdefault('arms', {})[args.arm] = entry
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'arm': args.arm, 'wheel_sha256': entry['wheel_sha256'],
                      'installed_record_sha256': entry['installed_record_sha256'],
                      'record': str(args.record)}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
