"""E11 acceptance matrix — paired async_eval scheduling at 2K / 8K / 32K / 128K.

Runs the WP-1 driver's paired mode (`--paired-async-every 3 --paired-async-k 8
--generation 64 --repeats 0`) once per context in its own process, then derives
every number from the raw receipts only.  Each pair is one request with no
intervention followed by the same request with `async_eval` every 8 layers, in
one process and from the same paired frontier.

  python3 run_e11.py
      measure the four contexts into a fresh artifacts/wp-e11-runs/<UTC>/ dir
  python3 run_e11.py --summarise-only --raw-dir ../../../artifacts/wp-e11 \
      --out results.json

Eligibility: both arms present, the intervention actually attempted and never
failed, equal `cached_tokens` in the pair, and an identical canonical sequence
(and verify-cycle count) across the pair.  Slot/ring state at the common frontier
is NOT compared -- the change is scheduling-only, but that identity is unverified.
The measured effect is `decode_ms_per_token`; cycles and widths are explanation.
"""
import argparse
import datetime
import importlib.util
import json
import math
import os
import statistics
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

RAW_ROOT = REPO / 'artifacts' / 'wp-e11'
RUNS_ROOT = REPO / 'artifacts' / 'wp-e11-runs'
CONTEXTS = [('2k', 2048), ('8k', 8192), ('32k', 32768), ('128k', 131072)]
PAIRS = 3
INTERVAL = 8
GENERATION = 64
SCHEMA = 'ds41f.e11.paired-async.v1'
RUN_SCHEMA = 'ds41f.e11.paired-async.run.v1'


def measure(label: str, target: int, raw_dir: Path, timeout_s: float) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f'{label}.json'
    log = raw_dir / f'{label}.log'
    cmd = [g3.PYTHON, '-I', str(g3.DRIVER),
           '--output', str(out), '--target-tokens', str(target),
           '--generation', str(GENERATION), '--repeats', '0', '--arms', 'adaptive',
           '--paired-async-every', str(PAIRS), '--paired-async-k', str(INTERVAL)]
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
    meta = dict(label=label, target_tokens=target, output=g3.display_path(out),
                log=g3.display_path(log), status='finished',
                exit_code=proc.returncode, timed_out=timed_out, timeout_s=timeout_s,
                wall_s=wall, peak_rss_mb=round(peak, 1) if peak else None,
                python=g3.PYTHON,
                command=[c.replace(str(REPO), '.') for c in cmd])
    print(f'{label}: exit={proc.returncode} timed_out={timed_out} wall={wall}s '
          f'peak_rss={meta["peak_rss_mb"]}MB', file=sys.stderr, flush=True)
    return meta


def run_meta() -> dict[str, dict]:
    path = RAW_ROOT / 'run-meta.json'
    if not path.exists():
        return {}
    return {m['label']: m for m in json.loads(path.read_text()).get('contexts', [])}


def summarise(metas: dict[str, dict], raw_dir: Path) -> dict:
    contexts = []
    for label, target in CONTEXTS:
        raw_path = raw_dir / f'{label}.json'
        meta = metas.get(label) or {}
        status = meta.get('status', 'finished')
        run_ok = (bool(meta) and status == 'finished' and meta.get('exit_code') == 0
                  and not meta.get('timed_out'))
        run = dict(status=status, exit_code=meta.get('exit_code'),
                   timed_out=bool(meta.get('timed_out')), wall_s=meta.get('wall_s'),
                   peak_rss_mb=meta.get('peak_rss_mb'), log=meta.get('log'))
        context = dict(label=label, target_tokens=target, prompt_tokens=None,
                       pairs=[], pairs_measured=0, pairs_eligible=0,
                       delta_median_pct=None, canonical_identical=None,
                       checks={}, eligible=False, reason=None, run=run,
                       raw=dict(file=g3.display_path(raw_path),
                                sha256=g3.sha256(raw_path) if raw_path.exists() else None))
        if not raw_path.exists():
            context['reason'] = 'no raw receipt (run failed or was not executed)'
            contexts.append(context)
            continue
        try:
            raw = json.loads(raw_path.read_text())
        except (OSError, ValueError) as exc:
            context['reason'] = f'receipt unreadable ({type(exc).__name__})'
            contexts.append(context)
            continue
        if not isinstance(raw, dict) or not isinstance(raw.get('rows'), list) or not all(
                isinstance(r, dict) for r in raw['rows']):
            context['reason'] = 'receipt fields missing or invalid (rows)'
            contexts.append(context)
            continue
        prompt_tokens = raw.get('prompt_tokens')
        context['prompt_tokens'] = prompt_tokens
        context['generation'] = raw.get('generation')
        paired = raw.get('paired_async')
        paired = paired if isinstance(paired, dict) else {}
        pairs_meta = paired.get('pairs')
        pairs_meta = pairs_meta if isinstance(pairs_meta, list) else []
        context['intervention'] = dict(interval_layers=paired.get('interval_layers'))
        rows = [r for r in raw['rows']
                if isinstance(r, dict) and isinstance(r.get('label'), str)
                and r['label'] != 'warmup']
        by_label = {r['label']: r for r in rows}

        def token_list(row):
            value = row.get('canonical_generated')
            if not isinstance(value, list) or not value:
                return None
            if any(isinstance(t, bool) or not isinstance(t, int) for t in value):
                return None
            return tuple(value)

        def number(value):
            return (not isinstance(value, bool) and isinstance(value, (int, float))
                    and math.isfinite(value))

        pair_records = []
        for index in range(PAIRS):
            off = by_label.get(f'pair{index}-off')
            on = by_label.get(f'pair{index}-on')
            info = pairs_meta[index] if index < len(pairs_meta) else {}
            info = info if isinstance(info, dict) else {}
            record = dict(pair=index, off_ms=None, on_ms=None, delta_pct=None,
                          async_attempts=info.get('async_attempts'),
                          async_failures=info.get('async_failures'),
                          off_cached=None if off is None else off.get('cached_tokens'),
                          on_cached=None if on is None else on.get('cached_tokens'),
                          off_cycles=None if off is None else off.get('verify_chains'),
                          on_cycles=None if on is None else on.get('verify_chains'),
                          canonical_identical=None, eligible=False, reason=None)
            if off is None or on is None:
                record['reason'] = 'missing arm'
                pair_records.append(record)
                continue
            # The intervention metadata must be explicit: a missing failure
            # count is not "zero failures".
            if not isinstance(info.get('async_attempts'), int) or info['async_attempts'] <= 0:
                record['reason'] = 'intervention not attempted'
            elif not isinstance(info.get('async_failures'), int) or info['async_failures'] != 0:
                record['reason'] = 'intervention failed or unrecorded'
            elif not (isinstance(prompt_tokens, int)
                      and off.get('cached_tokens') == prompt_tokens - 2
                      and on.get('cached_tokens') == prompt_tokens - 2):
                record['reason'] = 'cache boundary mismatch'
            elif not all(number(r.get('decode_ms_per_token'))
                         and r['decode_ms_per_token'] > 0 for r in (off, on)):
                record['reason'] = 'non-positive time'
            elif not all(isinstance(r.get('verify_chains'), int) and r['verify_chains'] > 0
                         and r.get('verify_captures') == r['verify_chains']
                         for r in (off, on)):
                record['reason'] = 'no verify cycles'
            else:
                off_seq = token_list(off)
                on_seq = token_list(on)
                record['off_generated'] = off.get('generated')
                record['on_generated'] = on.get('generated')
                if (off_seq is None or on_seq is None
                        or len(off_seq) != off.get('generated')
                        or len(on_seq) != on.get('generated')):
                    record['reason'] = 'invalid token list'
                elif off.get('generated') != GENERATION or on.get('generated') != GENERATION:
                    record['reason'] = 'short generation'
                else:
                    record['canonical_identical'] = off_seq == on_seq
                    record['off_ms'] = off['decode_ms_per_token']
                    record['on_ms'] = on['decode_ms_per_token']
                    record['delta_pct'] = round(
                        100.0 * (record['on_ms'] - record['off_ms']) / record['off_ms'], 3)
                    if not record['canonical_identical']:
                        record['reason'] = 'canonical mismatch'
                    elif off['verify_chains'] != on['verify_chains']:
                        record['reason'] = 'cycle mismatch'
                    else:
                        record['eligible'] = True
            pair_records.append(record)
        context['pairs'] = pair_records
        context['pairs_measured'] = sum(1 for p in pair_records if p['delta_pct'] is not None)
        eligible = [p for p in pair_records if p['eligible']]
        context['pairs_eligible'] = len(eligible)
        if eligible:
            context['delta_median_pct'] = round(statistics.median(
                p['delta_pct'] for p in eligible), 3)
        context['canonical_identical'] = (
            bool(eligible) and all(p['canonical_identical'] for p in eligible))
        all_rows = [r for p in pair_records for r in (by_label.get(f"pair{p['pair']}-off"),
                                                     by_label.get(f"pair{p['pair']}-on"))
                    if r is not None]
        tolerance = max(64, round(target * 0.02))
        checks = dict(
            run_succeeded=run_ok,
            target_prompt=raw.get('target_prompt_tokens') == target,
            prompt_within_tolerance=(isinstance(prompt_tokens, int)
                                     and abs(prompt_tokens - target) <= tolerance),
            generation_64=raw.get('generation') == GENERATION,
            actual_generation=bool(all_rows) and all(
                r.get('generated') == GENERATION for r in all_rows),
            token_lists=bool(all_rows) and all(
                token_list(r) is not None and len(token_list(r)) == r.get('generated')
                for r in all_rows),
            interval_8=paired.get('interval_layers') == INTERVAL,
            three_pairs=(len(pair_records) == PAIRS
                         and all(p['reason'] != 'missing arm' for p in pair_records)),
            all_pairs_eligible=len(eligible) == PAIRS,
            intervention_attempted=all(
                isinstance(p['async_attempts'], int) and p['async_attempts'] > 0
                for p in pair_records),
            intervention_clean=all(
                isinstance(p['async_failures'], int) and p['async_failures'] == 0
                for p in pair_records),
            cache_boundary=bool(all_rows) and all(
                isinstance(prompt_tokens, int)
                and r.get('cached_tokens') == prompt_tokens - 2 for r in all_rows),
            verify_cycles=bool(all_rows) and all(
                isinstance(r.get('verify_chains'), int) and r['verify_chains'] > 0
                and r.get('verify_captures') == r['verify_chains'] for r in all_rows),
            canonical_identical=context['canonical_identical'],
            cycles_match=all(p['off_cycles'] == p['on_cycles'] for p in eligible),
        )
        context['checks'] = checks
        context['eligible'] = all(checks.values())
        if not context['eligible']:
            failed = [k for k, v in checks.items() if not v]
            context['reason'] = 'failed: ' + ', '.join(failed)
        contexts.append(context)

    eligible = [c for c in contexts if c['eligible']]
    scored = [c for c in eligible if c['delta_median_pct'] is not None]
    return dict(
        schema=SCHEMA,
        identity=None,
        contexts=contexts,
        method=('WP-1 driver paired mode: one process per context, one warm-up '
                'request, then 3 pairs of (no intervention, async_eval every 8 '
                'layers), 64 greedy tokens, temperature 0; within a pair both arms '
                'restore the same paired frontier'),
        aggregation=('delta per pair = (on_off - off) / off on decode_ms_per_token; '
                     'context value = median of the eligible pairs; cycles and widths '
                     'are explanation metrics'),
        validity=dict(
            eligible_contexts=[c['label'] for c in eligible],
            ineligible_contexts=[c['label'] for c in contexts if not c['eligible']],
            rule=('a context is eligible only when its run metadata records exit 0 '
                  'and no timeout, all 3 pairs are present, every on arm attempted '
                  'async_eval and had 0 failures, both arms of each pair report the '
                  'same cached_tokens, and the canonical sequence and verify-cycle '
                  'count match across the pair'),
        ),
        scope=('decode_ms_per_token and canonical token identity only. Slot/ring '
               'state at the common frontier is NOT compared; continuation turns and '
               'other prompts are not tested. The change is scheduling-only, which '
               'lowers the expected numerical risk but does not prove identity.'),
    )


def attach_identity(result: dict, raw_dir: Path) -> None:
    identities = set()
    for context in result['contexts']:
        path = raw_dir / f"{context['label']}.json"
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get('identity'), str):
            identities.add(payload['identity'])
    if len(identities) == 1:
        result['identity'] = identities.pop()
    elif identities:
        result['identity'] = sorted(identities)


def default_run_dir() -> Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return RUNS_ROOT / stamp


def print_table(result: dict) -> None:
    print(json.dumps({c['label']: dict(
        prompt=c['prompt_tokens'], pairs=c['pairs_eligible'],
        delta_pct=c['delta_median_pct'],
        pairs_detail=[dict(pair=p['pair'], delta=p['delta_pct'],
                           eligible=p['eligible'], reason=p['reason'])
                      for p in c['pairs']],
        eligible=c['eligible'], reason=c['reason'])
        for c in result['contexts']}, indent=2), flush=True)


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
        if not any((raw_dir / f'{label}.json').exists() for label, _ in CONTEXTS):
            raise SystemExit(f'no receipts under {raw_dir}')
        metas = g3.load_meta(raw_dir)
    else:
        if not Path(g3.PYTHON).exists():
            raise SystemExit(f'measurement interpreter not found: {g3.PYTHON}')
        raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else default_run_dir()
        existing = [p for p in
                    (raw_dir / f'{label}.json' for label, _ in CONTEXTS) if p.exists()]
        if existing and not args.force:
            raise SystemExit(f'{raw_dir} already holds receipts; choose a new --raw-dir')
        print(f'run directory: {g3.display_path(raw_dir)}', file=sys.stderr, flush=True)
        metas: dict[str, dict] = {}
        for label, target in CONTEXTS:
            metas[label] = g3.pending_meta(label, target, raw_dir)
            g3.write_meta(raw_dir, metas, schema=RUN_SCHEMA)
            metas[label] = measure(label, target, raw_dir, args.context_timeout)
            g3.write_meta(raw_dir, metas, schema=RUN_SCHEMA)

    result = summarise(metas, raw_dir)
    attach_identity(result, raw_dir)
    print_table(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
        print('wrote', args.out, file=sys.stderr, flush=True)
    else:
        print('summary not written (pass --out <path> to save it)', file=sys.stderr, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
