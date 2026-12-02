#!/usr/bin/env python3
"""Launch `ds41f_mlx.serve` and record the loaded vocabulary-head identity.

The copied candidate venv's console scripts still carry the admitted venv's
shebang, so a live arm must be started by the chosen interpreter explicitly:

    <venv>/bin/python -I serve_arm.py --identity-out FILE --profile mtp-serving-v1 ...

This wrapper imports the same `omlx.patches.deepseek_v41.head` module the server
will use, records its resolved path and SHA-256 **in the serving process**, then
hands the remaining argv to `ds41f_mlx.serve.main`. The written identity file is
the arm's own evidence that the expected payload was loaded.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--identity-out', required=True, type=Path)
    known, rest = parser.parse_known_args()
    import omlx.patches.deepseek_v41.head as head
    identity = dict(
        schema='ds41f.wpv1.live-arm-identity.v1',
        python=sys.executable,
        prefix=sys.prefix,
        omlx_head_path=str(Path(head.__file__).resolve()),
        omlx_head_sha256=sha256(head.__file__),
        argv=rest,
    )
    known.identity_out.parent.mkdir(parents=True, exist_ok=True)
    known.identity_out.write_text(json.dumps(identity, indent=2) + '\n')
    print(json.dumps({'arm_identity': identity}), file=sys.stderr, flush=True)
    from ds41f_mlx.serve import main as serve_main
    return serve_main(rest)


if __name__ == '__main__':
    raise SystemExit(main())
