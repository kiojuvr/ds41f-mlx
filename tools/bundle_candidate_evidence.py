#!/usr/bin/env python3
"""Copy a candidate conformance evidence set into Git and record its hashes.

The conformance receipt records absolute `.deploy/` paths. This bundle keeps the
input, admission, deployment state, individual seam receipts, envelopes and raw
results together with a manifest that maps every bundle file to its captured path
and SHA-256, so a later checkout can trace and verify the evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(deploy_dir: Path, bundle_dir: Path, final_dir: Path, edition: Path) -> dict:
    deploy_dir = deploy_dir.resolve()
    bundle_dir = bundle_dir.resolve()
    final_dir = final_dir.resolve()
    receipt = ROOT / 'docs/semantic-edition/receipts/candidate-7a0ecbc-conforms.json'
    input_path = deploy_dir / 'input.json'
    payload = json.loads(input_path.read_text())
    try:
        bundle_rel = final_dir.relative_to(ROOT).as_posix()
    except ValueError:
        bundle_rel = str(final_dir)
    files: list[dict] = []

    def copy(source: Path, target: Path, role: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append({'role': role, 'bundle': target.relative_to(bundle_dir).as_posix(),
                      'source': str(source), 'sha256': sha256_file(target)})

    copy(input_path, bundle_dir / 'input.captured.json', 'conformance-input-captured')
    copy(deploy_dir / 'admission.json', bundle_dir / 'admission.json', 'admission')
    copy(deploy_dir / 'deployment-state.json', bundle_dir / 'deployment-state.json', 'deployment-state')
    copy(deploy_dir / 'candidate-inspect.json', bundle_dir / 'candidate-inspect.json', 'candidate-inspect')
    for source in sorted((deploy_dir / 'seams').iterdir()):
        if source.is_file():
            copy(source, bundle_dir / 'seams' / source.name, 'seam-evidence')

    rebased = json.loads(json.dumps(payload))
    rebased['seam_receipts'] = [f'{bundle_rel}/seams/{Path(path).name}'
                                for path in payload.get('seam_receipts', [])]
    for entry in rebased.get('execution', {}).get('admission_evidence', []) or []:
        entry['path'] = f'{bundle_rel}/admission.json'
    rebased_path = bundle_dir / 'input.json'
    rebased_path.write_text(json.dumps(rebased, indent=2, sort_keys=False) + '\n')
    files.append({'role': 'conformance-input-rebased', 'bundle': 'input.json',
                  'source': str(input_path), 'sha256': sha256_file(rebased_path)})

    admission = json.loads((deploy_dir / 'admission.json').read_text())
    manifest = {
        'schema': 'ds41f.candidate-evidence-bundle.v1',
        'candidate': {'name': 'candidate-7a0ecbc',
                      'identity_sha256': admission['identity_sha256'],
                      'wheel_sha256': admission['wheel_sha256']},
        'edition_sha256': sha256_file(edition),
        'conformance_receipt': {
            'path': receipt.relative_to(ROOT).as_posix(),
            'sha256': sha256_file(receipt),
        },
        'captured_deploy_dir': str(deploy_dir),
        'captured_repo_root': str(ROOT),
        'rebased_input': {
            'bundle': 'input.json',
            'captured': 'input.captured.json',
            'rewrites': ['seam_receipts -> bundle seams/', 'admission_evidence[].path -> bundle admission.json'],
        },
        'files': files,
        'path_map': {
            'manifest': 'manifest.json',
            'rule': 'the conformance resolves every captured files[].source path, absolute or repo-relative, to files[].bundle; the saved receipt bytes are not rewritten',
        },
        'verification': {
            'command': (f'python tools/check_semantic_conformance.py --edition '
                        f'{edition.relative_to(ROOT).as_posix()} --input {bundle_rel}/input.json '
                        f'--path-map {bundle_rel}/manifest.json '
                        f'--receipt-root . --evidence-root . --out /tmp/conformance.json'),
            'expected': {'verdict': 'conforms', 'adoption_eligible': True},
            'manifest_check': 'every files[].bundle SHA-256 equals files[].sha256',
        },
        'limitations': ('The individual seam receipts keep the captured absolute evidence paths; '
                        'the bundle copies and this manifest preserve them for tracing. Re-running '
                        'the conformance from a different checkout additionally needs those captured '
                        'evidence paths (or a rebased copy of the individual evidence files).'),
    }
    (bundle_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


def verify(bundle_dir: Path, manifest: dict) -> None:
    for entry in manifest['files']:
        target = bundle_dir / entry['bundle']
        if not target.exists() or sha256_file(target) != entry['sha256']:
            raise ValueError(f"bundle copy {entry['bundle']} does not match its recorded SHA-256")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deploy-dir', default=str(ROOT / '.deploy/candidate-7a0ecbc'))
    parser.add_argument('--bundle-dir', default=str(ROOT / 'docs/semantic-edition/receipts/candidate-7a0ecbc'))
    parser.add_argument('--edition', default=str(ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'))
    parser.add_argument('--force', action='store_true',
                        help='replace an existing bundle directory; refused by default')
    args = parser.parse_args()
    deploy_dir = Path(args.deploy_dir)
    target = Path(args.bundle_dir).resolve()
    if target.exists():
        if not args.force:
            raise SystemExit(f'refusing to replace existing bundle {target}; pass --force explicitly')
        try:
            existing = json.loads((target / 'manifest.json').read_text())
        except (OSError, json.JSONDecodeError):
            raise SystemExit(f'refusing --force on {target}: no readable candidate evidence manifest')
        if existing.get('schema') != 'ds41f.candidate-evidence-bundle.v1':
            raise SystemExit(f'refusing --force on {target}: not a candidate evidence bundle')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='candidate-evidence-', dir=target.parent) as tmp:
        staging = Path(tmp) / 'bundle'
        staging.mkdir()
        manifest = build(deploy_dir, staging, target, Path(args.edition))
        verify(staging, manifest)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(staging), str(target))
    print(f"bundle {len(manifest['files'])} files receipt={manifest['conformance_receipt']['sha256'][:16]}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
