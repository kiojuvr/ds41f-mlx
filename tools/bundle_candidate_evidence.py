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


def build(deploy_dir: Path, bundle_dir: Path, final_dir: Path, edition: Path,
          capture_manifest: Path | None = None) -> dict:
    deploy_dir = deploy_dir.resolve()
    bundle_dir = bundle_dir.resolve()
    final_dir = final_dir.resolve()
    receipt = ROOT / 'docs/semantic-edition/receipts/candidate-7a0ecbc-conforms.json'
    input_path = deploy_dir / 'input.json'
    payload = json.loads(input_path.read_text())
    capture_sources: dict[str, str] = {}
    capture_repo_root = str(ROOT)
    if capture_manifest is not None:
        captured = json.loads(Path(capture_manifest).read_text())
        capture_repo_root = captured.get('captured_repo_root') or capture_repo_root
        for entry in captured.get('files') or []:
            if (isinstance(entry, dict) and isinstance(entry.get('bundle'), str)
                    and isinstance(entry.get('source'), str)):
                capture_sources[entry['bundle']] = entry['source']
    try:
        bundle_rel = final_dir.relative_to(ROOT).as_posix()
    except ValueError:
        bundle_rel = str(final_dir)
    files: list[dict] = []

    def copy(source: Path, target: Path, role: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        relative = target.relative_to(bundle_dir).as_posix()
        files.append({'role': role, 'bundle': relative,
                      'source': capture_sources.get(relative, str(source)),
                      'sha256': sha256_file(target)})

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
                  'source': capture_sources.get('input.json', str(input_path)),
                  'sha256': sha256_file(rebased_path)})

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
        'captured_repo_root': capture_repo_root,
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


BUNDLE_SCHEMA = 'ds41f.candidate-evidence-bundle.v1'


def verify_existing_bundle(target: Path) -> None:
    """Allow --force only over a complete, hash-verified candidate evidence bundle."""
    manifest_path = target / 'manifest.json'
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError('existing bundle manifest must be a regular file, not a symlink')
    document = json.loads(manifest_path.read_text())
    if document.get('schema') != BUNDLE_SCHEMA:
        raise ValueError('existing manifest is not a candidate evidence bundle')
    files = document.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError('existing bundle has no verified file list')
    target = target.resolve()
    listed: set[Path] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError('existing bundle has a malformed file entry')
        bundle, digest = entry.get('bundle'), entry.get('sha256')
        if not isinstance(bundle, str) or not isinstance(digest, str):
            raise ValueError('existing bundle has a malformed file entry')
        path = (target / bundle).resolve()
        if not path.is_relative_to(target):
            raise ValueError(f'existing bundle file escapes the target: {bundle}')
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f'existing bundle file does not match its hash: {bundle}')
        listed.add(path)
    for path in target.rglob('*'):
        relative = path.relative_to(target)
        if relative == Path('manifest.json'):
            continue
        if path.is_symlink():
            raise ValueError(f'existing bundle contains a symlink: {relative}')
        if path.is_file() and path.resolve() not in listed:
            raise ValueError(f'existing bundle contains an unlisted file: {relative}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deploy-dir', default=str(ROOT / '.deploy/candidate-7a0ecbc'))
    parser.add_argument('--bundle-dir', default=str(ROOT / 'docs/semantic-edition/receipts/candidate-7a0ecbc'))
    parser.add_argument('--edition', default=str(ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'))
    parser.add_argument('--force', action='store_true',
                        help='replace an existing bundle directory; refused by default')
    parser.add_argument('--capture-manifest',
                        help='original bundle manifest whose files[].source are the captured evidence paths')
    args = parser.parse_args()
    deploy_dir = Path(args.deploy_dir)
    raw_target = Path(args.bundle_dir)
    if raw_target.is_symlink():
        raise SystemExit(f'refusing symlinked bundle output {raw_target}')
    target = raw_target.resolve()
    if target.exists():
        if not args.force:
            raise SystemExit(f'refusing to replace existing bundle {target}; pass --force explicitly')
        try:
            verify_existing_bundle(target)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f'refusing --force on {target}: {exc}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='candidate-evidence-', dir=target.parent) as tmp:
        staging = Path(tmp) / 'bundle'
        staging.mkdir()
        manifest = build(deploy_dir, staging, target, Path(args.edition),
                         Path(args.capture_manifest) if args.capture_manifest else None)
        verify(staging, manifest)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(staging), str(target))
    print(f"bundle {len(manifest['files'])} files receipt={manifest['conformance_receipt']['sha256'][:16]}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
