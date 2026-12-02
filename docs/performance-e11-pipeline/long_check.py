"""E11 longer-generation check — 256 greedy tokens, off vs on.

The acceptance matrix and the live session both generate 64 tokens per turn; this
runs one measured request per arm at 8K with `--generation 256`, in a fresh
process, and compares:

  - the canonical 256-token sequence,
  - the measured request's published checkpoint slot hashes (slot_check schema),
  - the on arm's async_eval attempts/failures.

  python3 long_check.py
  python3 long_check.py --summarise-only --raw-dir ... --out long-generation.json
"""
import argparse
import datetime
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location(
    'run_g3', HERE.parent / 'performance-wp2-depth-cap' / 'g3' / 'run_g3.py')
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)
_spec = importlib.util.spec_from_file_location('slot_check', HERE / 'slot_check.py')
slot_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(slot_check)

RUNS_ROOT = REPO / 'artifacts' / 'wp-e11-long'
TARGET = 8192
GENERATION = 256
INTERVAL = 8
SCHEMA = 'ds41f.e11.long-generation.v1'
RUN_SCHEMA = 'ds41f.e11.long-generation.run.v1'


def measure_arm(arm: str, raw_dir: Path, timeout_s: float) -> dict:
    out = raw_dir / f'{arm}.json'
    dump = raw_dir / f'{arm}-slots.json'
    log = raw_dir / f'{arm}.log'
    cmd = [g3.PYTHON, '-I', str(g3.DRIVER),
           '--output', str(out), '--target-tokens', str(TARGET),
           '--generation', str(GENERATION), '--repeats', '1', '--arms', 'adaptive',
           '--dump-checkpoint', str(dump)]
    if arm == 'on':
        cmd += ['--layer-async-every', str(INTERVAL)]
    env = dict(os.environ)
    env.setdefault('DS41F_CHECKPOINT', g3.DEFAULT_CHECKPOINT)
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    peak = 0.0
    timed_out = False
    with log.open('w') as fh:
        fh.write('$ ' + ' '.join(cmd) + '\n\n')
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(REPO), env=env,
                                stdout=fh, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if time.perf_counter() > deadline:
                timed_out = True
                proc.kill()
                break
            value = g3.rss_mb(proc.pid)
            if value:
                peak = max(peak, value)
            time.sleep(1.5)
        proc.wait()
    wall = round(time.perf_counter() - t0, 1)
    meta = dict(label=arm, target_tokens=TARGET, arm=arm, output=g3.display_path(out),
                dump=g3.display_path(dump), log=g3.display_path(log),
                status='finished', exit_code=proc.returncode, timed_out=timed_out,
                timeout_s=timeout_s, wall_s=wall,
                peak_rss_mb=round(peak, 1) if peak else None, python=g3.PYTHON,
                command=[c.replace(str(REPO), '.') for c in cmd])
    print(f'{arm}: exit={proc.returncode} timed_out={timed_out} wall={wall}s',
          file=sys.stderr, flush=True)
    return meta


def write_meta(raw_dir: Path, metas: dict) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = raw_dir / 'run-meta.json.tmp'
    tmp.write_text(json.dumps(dict(schema=RUN_SCHEMA,
                                   contexts=[metas[k] for k in sorted(metas)]), indent=2) + '\n')
    os.replace(tmp, raw_dir / 'run-meta.json')


def load_meta(raw_dir: Path) -> dict:
    path = raw_dir / 'run-meta.json'
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {m['label']: m for m in payload.get('contexts', [])
            if isinstance(m, dict) and isinstance(m.get('label'), str)}


def _tokens(value):
    if not isinstance(value, list) or not value:
        return None
    if any(isinstance(t, bool) or not isinstance(t, int) for t in value):
        return None
    return tuple(value)


def summarise(metas: dict, raw_dir: Path) -> dict:
    off_meta = metas.get('off') or {}
    on_meta = metas.get('on') or {}
    receipts = {}
    for arm in ('off', 'on'):
        try:
            receipts[arm] = json.loads((raw_dir / f'{arm}.json').read_text())
        except (OSError, ValueError):
            receipts[arm] = None
    dumps = {}
    for arm in ('off', 'on'):
        try:
            dumps[arm] = json.loads((raw_dir / f'{arm}-slots.json').read_text())
        except (OSError, ValueError):
            dumps[arm] = None
    result = dict(schema=SCHEMA, target_tokens=TARGET, generation=GENERATION,
                  runs={'off': off_meta, 'on': on_meta}, arms={}, checks={},
                  eligible=False, reason=None, raw={})
    for arm in ('off', 'on'):
        for suffix, path in (('receipt', raw_dir / f'{arm}.json'),
                             ('dump', raw_dir / f'{arm}-slots.json')):
            result['raw'][f'{arm}_{suffix}'] = dict(
                file=g3.display_path(path),
                sha256=g3.sha256(path) if path.exists() else None)
    checks = dict(
        run_succeeded=all(
            bool(m) and m.get('status') == 'finished' and m.get('exit_code') == 0
            and not m.get('timed_out') for m in (off_meta, on_meta)))
    rows = {}
    for arm in ('off', 'on'):
        receipt = receipts[arm]
        row = None
        if isinstance(receipt, dict):
            measured = [r for r in receipt.get('rows', [])
                        if isinstance(r, dict) and r.get('label') != 'warmup']
            if len(measured) == 1:
                row = measured[0]
        rows[arm] = row
        result['arms'][arm] = None if row is None else dict(
            generated=row.get('generated'),
            canonical=_tokens(row.get('canonical_generated')),
            decode_ms_per_token=row.get('decode_ms_per_token'),
            verify_chains=row.get('verify_chains'))
    checks['one_measured_row'] = all(rows[arm] is not None for arm in ('off', 'on'))
    if checks['one_measured_row']:
        checks['generated_256'] = all(
            rows[arm].get('generated') == GENERATION
            and _tokens(rows[arm].get('canonical_generated')) is not None
            and len(_tokens(rows[arm]['canonical_generated'])) == GENERATION
            for arm in ('off', 'on'))
        checks['canonical_identical'] = (
            _tokens(rows['off'].get('canonical_generated'))
            == _tokens(rows['on'].get('canonical_generated')))
        on_receipt = receipts['on'] or {}
        layer_async = on_receipt.get('layer_async') or {}
        checks['intervention_clean'] = (
            isinstance(layer_async.get('attempts'), int) and layer_async['attempts'] > 0
            and isinstance(layer_async.get('failures'), int)
            and layer_async['failures'] == 0)
        if dumps['off'] and dumps['on']:
            comparison = slot_check.compare_dumps(dumps['off'], dumps['on'])
            result['slot_comparison'] = comparison
            checks['slots_identical'] = comparison['identical']
            prompt = None
            if isinstance(receipts['off'], dict):
                prompt = receipts['off'].get('prompt_tokens')
            checks['frontier_length'] = (
                isinstance(prompt, int)
                and all(isinstance(dumps[arm], dict)
                        and dumps[arm].get('tokens') == prompt + GENERATION
                        for arm in ('off', 'on')))
        else:
            result['slot_comparison'] = None
            checks['slots_identical'] = False
            checks['frontier_length'] = False
    result['checks'] = checks
    result['eligible'] = all(checks.values())
    if not result['eligible']:
        result['reason'] = 'failed: ' + ', '.join(k for k, v in checks.items() if not v)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-dir', default=None)
    ap.add_argument('--summarise-only', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--timeout', type=float, default=1800.0)
    args = ap.parse_args()
    if args.summarise_only:
        if not args.raw_dir:
            ap.error('--summarise-only needs --raw-dir')
        raw_dir = Path(args.raw_dir).resolve()
        metas = load_meta(raw_dir)
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else RUNS_ROOT / stamp
        metas = {}
        for arm in ('off', 'on'):
            metas[arm] = g3.pending_meta(arm, TARGET, raw_dir)
            write_meta(raw_dir, metas)
            metas[arm] = measure_arm(arm, raw_dir, args.timeout)
            write_meta(raw_dir, metas)
    result = summarise(metas, raw_dir)
    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
        print('wrote', args.out, file=sys.stderr, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
