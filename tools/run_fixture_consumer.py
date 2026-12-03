#!/usr/bin/env python3
"""Run a registered fixture consumer with the installed Runtime pinned first.

Usage: ``<candidate-python> tools/run_fixture_consumer.py <consumer> <out>``.
The wrapper imports ``ds41f_mlx`` before the consumer so the installed package is
already loaded; under ``DS41F_CANDIDATE_GATE=1`` it requires that package to come
from the candidate site-packages and writes an origin sidecar next to the result.
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import sysconfig
from pathlib import Path


def main() -> int:
    if len(sys.argv) not in (3, 4, 5):
        print('usage: run_fixture_consumer.py <consumer> <out> [reference] [checkpoint]')
        return 2
    consumer, out = sys.argv[1], sys.argv[2]
    reference = sys.argv[3] if len(sys.argv) >= 4 else None
    checkpoint = sys.argv[4] if len(sys.argv) == 5 else None
    import ds41f_mlx

    origin = Path(ds41f_mlx.__file__).resolve()
    site = Path(sysconfig.get_paths()['purelib']).resolve()
    if os.environ.get('DS41F_CANDIDATE_GATE') == '1' and not origin.is_relative_to(site):
        print(json.dumps({'ok': False, 'error': f'fixture gate loaded ds41f_mlx from {origin}, not {site}'}))
        return 1
    sidecar = Path(out + '.origin.json')
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps({'import_origin': str(origin), 'import_site': str(site)}))
    sys.argv = [consumer, '--out', out]
    if reference:
        sys.argv += ['--reference', reference]
    if checkpoint:
        sys.argv += ['--checkpoint', checkpoint]
    runpy.run_path(consumer, run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
