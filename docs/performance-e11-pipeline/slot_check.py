"""E11 slot/ring identity gate — off vs on checkpoint dumps at four contexts.

Each context runs two fresh processes from the same prepared prompt:
one measured request with no intervention and one with `async_eval` every 8
layers, each decoding the same 64 greedy tokens from the same paired frontier.
Each process publishes its own checkpoint (no cross-arm block reuse), and the
driver dumps the newest published checkpoint's per-slot hashes to a file.

  python3 slot_check.py
  python3 slot_check.py --summarise-only --raw-dir ../../artifacts/wp-e11-slots \
      --out slots.json

A context is identical only when both dumps parse, both carry the expected
frontier length (prompt + 64), and every target layer/slot array and ring key has
the same None flag, shape, dtype and sha256.  This is the remaining acceptance
gate for E11.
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

RUNS_ROOT = REPO / 'artifacts' / 'wp-e11-slots'


def write_meta(raw_dir: Path, metas: dict[str, dict]) -> None:
    """Atomic metadata for every arm; g3.write_meta keeps only G3 context keys."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    ordered = [metas[label] for label in sorted(metas)]
    target = raw_dir / 'run-meta.json'
    tmp = raw_dir / 'run-meta.json.tmp'
    tmp.write_text(json.dumps(dict(schema=RUN_SCHEMA, contexts=ordered), indent=2) + '\n')
    os.replace(tmp, target)


def load_meta(raw_dir: Path) -> dict[str, dict]:
    path = raw_dir / 'run-meta.json'
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        print(f'warning: {path} is unreadable; no run metadata', file=sys.stderr)
        return {}
    entries = payload.get('contexts') if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return {}
    return {m['label']: m for m in entries
            if isinstance(m, dict) and isinstance(m.get('label'), str)}
CONTEXTS = [('2k', 2048), ('8k', 8192), ('32k', 32768), ('128k', 131072)]
INTERVAL = 8
GENERATION = 64
SCHEMA = 'ds41f.e11.slots.v1'
RUN_SCHEMA = 'ds41f.e11.slots.run.v1'


def measure_one(label: str, target: int, raw_dir: Path, arm: str, timeout_s: float) -> dict:
    out = raw_dir / f'{label}-{arm}.json'
    dump = raw_dir / f'{label}-{arm}-slots.json'
    log = raw_dir / f'{label}-{arm}.log'
    cmd = [g3.PYTHON, '-I', str(g3.DRIVER),
           '--output', str(out), '--target-tokens', str(target),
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
    meta = dict(label=f'{label}-{arm}', target_tokens=target, arm=arm,
                output=g3.display_path(out), dump=g3.display_path(dump),
                log=g3.display_path(log), status='finished',
                exit_code=proc.returncode, timed_out=timed_out, timeout_s=timeout_s,
                wall_s=wall, peak_rss_mb=round(peak, 1) if peak else None,
                python=g3.PYTHON,
                command=[c.replace(str(REPO), '.') for c in cmd])
    print(f'{label}-{arm}: exit={proc.returncode} timed_out={timed_out} wall={wall}s '
          f'peak_rss={meta["peak_rss_mb"]}MB', file=sys.stderr, flush=True)
    return meta


def _hex64(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value.lower()))


def compare_dumps(off, on) -> dict:
    """Bit-for-bit comparison after validating the dump structure itself."""
    problems = []
    for name, dump in (('off', off), ('on', on)):
        if not isinstance(dump, dict):
            problems.append(f'{name} dump is not an object')
            continue
        for field in ('tokens', 'target_layers', 'slots_per_layer', 'rings'):
            if not isinstance(dump.get(field), int) or dump[field] <= 0:
                problems.append(f'{name} dump {field} missing or non-positive')
        if not isinstance(dump.get('request'), str) or not dump.get('request'):
            problems.append(f'{name} dump has no request label')
        slots = dump.get('slots')
        if not isinstance(slots, list) or not slots:
            problems.append(f'{name} dump has no slots')
            continue
        if not all(isinstance(slot, dict) for slot in slots):
            problems.append(f'{name} dump holds non-object slots')
            continue
        expected = (dump['target_layers'] * dump['slots_per_layer'] + dump['rings']
                    if all(isinstance(dump.get(f), int) and dump[f] > 0
                           for f in ('target_layers', 'slots_per_layer', 'rings')) else None)
        if expected is not None and len(slots) != expected:
            problems.append(f'{name} dump has {len(slots)} slots, expected {expected}')
        keys = []
        for slot in slots:
            if slot.get('kind') == 'ring':
                keys.append(('ring', slot.get('ring')))
            else:
                keys.append(('target', slot.get('layer'), slot.get('slot')))
            if slot.get('none'):
                continue
            if not isinstance(slot.get('shape'), list):
                problems.append(f'{name} slot {keys[-1]} has no shape')
            if not isinstance(slot.get('dtype'), str) or not slot.get('dtype'):
                problems.append(f'{name} slot {keys[-1]} has no dtype')
            if not _hex64(slot.get('sha256')):
                problems.append(f'{name} slot {keys[-1]} has no sha256')
        if len(keys) != len(set(keys)):
            problems.append(f'{name} dump has duplicate slot keys')
    if problems:
        return dict(identical=False, reason='; '.join(problems[:6]),
                    compared=0, differing=[])
    tokens_off, tokens_on = off.get('tokens'), on.get('tokens')
    if tokens_off != tokens_on:
        problems.append(f'frontier length {tokens_off} != {tokens_on}')

    def key(slot):
        if slot.get('kind') == 'ring':
            return ('ring', slot.get('ring'))
        return ('target', slot.get('layer'), slot.get('slot'))

    o = {key(s): s for s in off['slots']}
    n = {key(s): s for s in on['slots']}
    if set(o) != set(n):
        problems.append(f'slot sets differ ({len(set(o) ^ set(n))} keys)')
    differing = []
    for k in sorted(set(o) & set(n)):
        a, b = o[k], n[k]
        if bool(a.get('none')) != bool(b.get('none')):
            differing.append(dict(slot=list(k), reason='none mismatch'))
        elif a.get('none'):
            continue
        elif (a.get('shape'), a.get('dtype'), a.get('sha256')) != (
                b.get('shape'), b.get('dtype'), b.get('sha256')):
            differing.append(dict(slot=list(k), reason='array mismatch',
                                  off_sha=a.get('sha256'), on_sha=b.get('sha256')))
    compared = len(set(o) & set(n))
    identical = not problems and not differing
    reason = '; '.join(problems) if problems else (
        None if identical else f'{len(differing)} differing slots')
    return dict(identical=identical, reason=reason, compared=compared,
                differing=differing[:20], frontier_tokens=tokens_off)


def summarise(metas: dict[str, dict], raw_dir: Path) -> dict:
    contexts = []
    for label, target in CONTEXTS:
        off_meta = metas.get(f'{label}-off') or {}
        on_meta = metas.get(f'{label}-on') or {}
        run_ok = all(
            bool(m) and m.get('status') == 'finished' and m.get('exit_code') == 0
            and not m.get('timed_out') for m in (off_meta, on_meta))
        off_path = raw_dir / f'{label}-off-slots.json'
        on_path = raw_dir / f'{label}-on-slots.json'
        off_receipt = raw_dir / f'{label}-off.json'
        on_receipt = raw_dir / f'{label}-on.json'
        context = dict(label=label, target_tokens=target, prompt_tokens=None,
                       generation=None, identical=False, reason=None,
                       comparison=None, eligible=False,
                       runs=dict(
                           off=dict(status=off_meta.get('status'),
                                    exit_code=off_meta.get('exit_code'),
                                    timed_out=bool(off_meta.get('timed_out')),
                                    wall_s=off_meta.get('wall_s'),
                                    peak_rss_mb=off_meta.get('peak_rss_mb'),
                                    log=off_meta.get('log')),
                           on=dict(status=on_meta.get('status'),
                                   exit_code=on_meta.get('exit_code'),
                                   timed_out=bool(on_meta.get('timed_out')),
                                   wall_s=on_meta.get('wall_s'),
                                   peak_rss_mb=on_meta.get('peak_rss_mb'),
                                   log=on_meta.get('log'))),
                       raw=dict(
                           off_receipt=g3.display_path(off_receipt),
                           off_receipt_sha256=(g3.sha256(off_receipt)
                                               if off_receipt.exists() else None),
                           on_receipt=g3.display_path(on_receipt),
                           on_receipt_sha256=(g3.sha256(on_receipt)
                                              if on_receipt.exists() else None),
                           off_dump=g3.display_path(off_path),
                           off_dump_sha256=(g3.sha256(off_path)
                                            if off_path.exists() else None),
                           on_dump=g3.display_path(on_path),
                           on_dump_sha256=(g3.sha256(on_path)
                                           if on_path.exists() else None)))
        try:
            receipt = json.loads(off_receipt.read_text())
            if isinstance(receipt, dict):
                context['prompt_tokens'] = receipt.get('prompt_tokens')
                context['generation'] = receipt.get('generation')
        except (OSError, ValueError):
            pass
        on_payload = None
        try:
            on_payload = json.loads(on_receipt.read_text())
        except (OSError, ValueError):
            pass
        layer_async = (on_payload or {}).get('layer_async') or {}
        context['intervention'] = dict(attempts=layer_async.get('attempts'),
                                       failures=layer_async.get('failures'))
        dumps = []
        for path in (off_path, on_path):
            if not path.exists():
                dumps.append(None)
                continue
            try:
                dumps.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                dumps.append(None)
        if dumps[0] is None or dumps[1] is None:
            context['reason'] = 'missing or unreadable slot dump'
            contexts.append(context)
            continue
        measured = [d for d in dumps
                    if isinstance(d, dict) and d.get('request') != 'warmup']
        if len(measured) != 2:
            context['reason'] = 'dump is not from the measured request'
            contexts.append(context)
            continue
        context['requests'] = [d.get('request') for d in dumps]
        context['dump_prompt_tokens'] = [d.get('prompt_tokens') for d in dumps]
        comparison = compare_dumps(dumps[0], dumps[1])
        context['comparison'] = comparison
        context['identical'] = comparison['identical']
        expected = (context['prompt_tokens'] + GENERATION
                    if isinstance(context['prompt_tokens'], int) else None)
        attempts, failures = layer_async.get('attempts'), layer_async.get('failures')
        same_prompt = all(d.get('prompt_tokens') == context['prompt_tokens']
                          for d in dumps if isinstance(d, dict))
        checks = dict(
            run_succeeded=run_ok,
            frontier_length=(expected is not None
                             and context.get('generation') == GENERATION
                             and comparison.get('frontier_tokens') == expected),
            measured_request=(all(d.get('request') != 'warmup' for d in dumps)
                              and same_prompt),
            intervention_clean=(isinstance(attempts, int) and attempts > 0
                                and isinstance(failures, int) and failures == 0),
            comparison_clean=comparison['identical'])
        context['checks'] = checks
        context['eligible'] = all(checks.values())
        if not context['eligible']:
            failed = [k for k, v in checks.items() if not v]
            context['reason'] = 'failed: ' + ', '.join(failed)
        contexts.append(context)
    return dict(
        schema=SCHEMA,
        contexts=contexts,
        method=('two fresh processes per context from the same prepared prompt: one measured '
                'request with no intervention and one with async_eval every 8 layers, each '
                'from the same paired frontier and decoding the same 64 greedy tokens. Each '
                'process publishes its own checkpoint and the driver hashes every target '
                'layer/slot array and ring key of the newest published payload.'),
        aggregation=('a context is identical only when both dumps parse, both frontier '
                     'lengths equal prompt + 64, the slot sets match, and every slot has the '
                     'same None flag, shape, dtype and sha256'),
        scope=('slot and ring state of the published checkpoint at 64 decoded tokens. The '
               'arms run in separate processes (the checkpoint authority reuses a block for '
               'the same frontier, so a second publish in one process would be skipped). It '
               'does not compare continuation turns, other prompts, or KV layout beyond what '
               'the checkpoint exposes.'),
    )


def print_table(result: dict) -> None:
    print(json.dumps({c['label']: dict(prompt=c['prompt_tokens'], identical=c['identical'],
                                       eligible=c['eligible'], reason=c['reason'],
                                       compared=(c['comparison'] or {}).get('compared'),
                                       differing=(c['comparison'] or {}).get('differing'),
                                       intervention=c.get('intervention'))
                      for c in result['contexts']}, indent=2), flush=True)


def default_run_dir() -> Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return RUNS_ROOT / stamp


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-dir', default=None)
    ap.add_argument('--summarise-only', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--context-timeout', type=float, default=1800.0)
    args = ap.parse_args()

    if args.summarise_only:
        if not args.raw_dir:
            ap.error('--summarise-only needs --raw-dir')
        raw_dir = Path(args.raw_dir).resolve()
        metas = load_meta(raw_dir)
    else:
        raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else default_run_dir()
        existing = [p for p in raw_dir.glob('*.json') if p.name != 'run-meta.json']
        if existing and not args.force:
            raise SystemExit(f'{raw_dir} already holds receipts; choose a new --raw-dir')
        print(f'run directory: {g3.display_path(raw_dir)}', file=sys.stderr, flush=True)
        metas: dict[str, dict] = {}
        for label, target in CONTEXTS:
            for arm in ('off', 'on'):
                metas[f'{label}-{arm}'] = g3.pending_meta(f'{label}-{arm}', target, raw_dir)
                write_meta(raw_dir, metas)
                metas[f'{label}-{arm}'] = measure_one(
                    label, target, raw_dir, arm, args.context_timeout)
                write_meta(raw_dir, metas)

    result = summarise(metas, raw_dir)
    print_table(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
        print('wrote', args.out, file=sys.stderr, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
