#!/usr/bin/env python3
"""Probe the candidate interpreter's installed Runtime and report its origin.

Run with ``<candidate-python> -I tools/probe_candidate_env.py``.  The isolated
interpreter must import ``ds41f_mlx`` from its own site-packages, pass installed
payload admission, and expose the installed manifest's source commit.  A working
checkout venv that cannot import the installed package therefore fails this probe.
"""
from __future__ import annotations

import hashlib
import json
import sys
import sysconfig
from pathlib import Path


def main() -> int:
    try:
        import ds41f_mlx
        from ds41f_mlx.mtp_identity import config, inspect

        origin = Path(ds41f_mlx.__file__).resolve()
        site = Path(sysconfig.get_paths()['purelib']).resolve()
        if not origin.is_relative_to(site):
            raise ValueError('ds41f_mlx is not loaded from the candidate site-packages')
        report = inspect(config(profile='mtp-serving-v1'))
        manifest_path = site / 'ds41f_mlx' / 'execution_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        provenance = manifest.get('provenance') or {}
        record = {
            'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'ok': True,
            'origin': str(origin),
            'site': str(site),
            'identity_sha256': report.get('identity_sha256'),
            'source_commit': provenance.get('source_commit'),
        }
        print(json.dumps(record, sort_keys=True))
        return 0
    except Exception as exc:  # noqa: BLE001 - probe failure is the answer
        print(json.dumps({'ok': False, 'error': str(exc)}, sort_keys=True))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
