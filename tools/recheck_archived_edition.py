#!/usr/bin/env python3
"""Re-run the archived semantic-edition checker at its recorded Git revision.

The archived edition file alone is not self-contained: its relative ledger path and
its fixture hashes refer to the tree of the revision that produced it.  This tool
checks out that revision into a detached worktree, verifies the archived edition
and receipt hashes against it, runs the worktree's own edition checker with the
recorded checkpoint, and removes the worktree.

This is an edition-level recheck: the worktree checker verifies the edition
structure, ledger, fixture hashes and checkpoint. It does not re-verify the
individual seam receipts or their evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EDITION = ROOT / 'docs/semantic-edition/flash-1017-sem-v1.json'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prior_edition(edition_file: Path) -> dict:
    edition = json.loads(edition_file.read_text())
    revision = edition.get('oracle_revision') or {}
    prior = revision.get('prior_edition') or {}
    return {'edition': edition, 'revision': prior}


def run(edition_file: Path, revision: str, receipt: Path | None, checkpoint: str | None,
        keep: bool) -> dict:
    edition = json.loads(edition_file.read_text())
    (ROOT / '.deploy').mkdir(parents=True, exist_ok=True)
    worktree = Path(tempfile.mkdtemp(prefix='ds41f-archive-', dir=ROOT / '.deploy'))
    record: dict = {
        'schema': 'ds41f.archived-edition-recheck.v1',
        'archived_edition': str(edition_file),
        'archived_edition_sha256': _sha(edition_file),
        'revision': revision,
        'worktree': str(worktree),
    }
    try:
        subprocess.run(['git', '-C', str(ROOT), 'worktree', 'add', '--detach',
                        str(worktree), revision], check=True, capture_output=True, text=True)
        old_edition = worktree / 'docs/semantic-edition/flash-1017-sem-v1.json'
        record['worktree_edition_sha256'] = _sha(old_edition)
        record['edition_matches_worktree'] = record['worktree_edition_sha256'] == record['archived_edition_sha256']
        receipt_ok = True
        if receipt is not None:
            if not receipt.exists():
                record['receipt_missing'] = str(receipt)
                receipt_ok = False
            else:
                receipt_document = json.loads(receipt.read_text())
                record['receipt_edition_sha256'] = receipt_document.get('semantic_edition_sha256')
                record['receipt_matches_archived'] = (
                    record['receipt_edition_sha256'] == record['archived_edition_sha256'])
                receipt_ok = record['receipt_matches_archived']
        record['receipt_checked'] = receipt is not None
        command = [sys.executable, str(worktree / 'tools/check_semantic_edition.py'),
                   '--require-evidence']
        if checkpoint:
            command += ['--checkpoint', checkpoint]
        completed = subprocess.run(command, cwd=worktree, capture_output=True, text=True)
        record['checker_returncode'] = completed.returncode
        record['checker_stdout'] = completed.stdout[-4000:]
        record['checker_stderr'] = completed.stderr[-2000:]
        record['ok'] = (record['edition_matches_worktree']
                        and receipt_ok
                        and completed.returncode == 0)
    finally:
        if keep:
            record['worktree_retained'] = True
        else:
            subprocess.run(['git', '-C', str(ROOT), 'worktree', 'remove', '--force', str(worktree)],
                           check=False, capture_output=True, text=True)
            shutil.rmtree(worktree, ignore_errors=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', default=str(DEFAULT_EDITION),
                        help='current edition; its oracle_revision supplies the revision')
    parser.add_argument('--archived-edition', help='archived edition to verify (default: prior_edition)')
    parser.add_argument('--revision')
    parser.add_argument('--receipt')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--keep', action='store_true')
    args = parser.parse_args()
    current = Path(args.edition)
    if args.archived_edition:
        archived = Path(args.archived_edition)
        revision = args.revision
    else:
        prior = _prior_edition(current)['revision']
        archived = ROOT / prior['path']
        revision = args.revision or prior.get('revision')
        if args.receipt is None and prior.get('receipts'):
            args.receipt = str(ROOT / prior['receipts'][0])
    if not revision:
        parser.error('--revision or oracle_revision.prior_edition.revision is required')
    receipt = Path(args.receipt) if args.receipt else None
    record = run(archived, revision, receipt, args.checkpoint, args.keep)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
