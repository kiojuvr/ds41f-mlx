"""WP-2 G3 — adaptive cap 3 versus adaptive cap 4 across 2K/8K/32K/128K.

Runs the WP-1 driver (`../../performance-wp1-decode-step/wp1_depth_sweep.py`)
once per context in its own process, then derives every number in the G3 table
from the raw receipts only.  No model code is modified, and nothing here is
imported by the Runtime.

  python3 run_g3.py
      measure into a fresh `artifacts/wp2-g3-runs/<UTC stamp>/` directory and
      print the summary; no file outside that directory is written.

  python3 run_g3.py --summarise-only --raw-dir ../../../artifacts/wp2-g3 \
      --out results.json
      rebuild the tracked summary from existing receipts.  Writing a summary
      requires `--out`; without it the runner only prints.

A measurement run refuses a directory that already holds receipts (`--force`
is the explicit override), and a context whose run metadata records a non-zero
exit or a timeout is ineligible no matter how complete its receipt looks, so a
failed re-run can never pass on an older receipt.  The summary also checks the
experiment itself — requested caps 3 and 4, three repeats, three runs per arm,
`cached_tokens = prompt_tokens - 2` — not only the receipt's self-consistency.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DRIVER = REPO / 'docs' / 'performance-wp1-decode-step' / 'wp1_depth_sweep.py'
RUNS_ROOT = REPO / 'artifacts' / 'wp2-g3-runs'
DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
# The documented measurement interpreter (WP-1 README): it has the installed
# `ds41f_mlx` payload the Runtime runs, so the sweep measures that payload
# rather than the working tree.  `-I` keeps the environment out of the import
# path; DS41F_CHECKPOINT is an ordinary variable and still reaches the driver.
PYTHON = '/Volumes/SDXC-512/ds41f-1017/bin/python'

CONTEXTS = [('2k', 2048), ('8k', 8192), ('32k', 32768), ('128k', 131072)]
ARMS = ['adaptive', 'cap4']
CAP_OF_ARM = {'adaptive': 3, 'cap4': 4}
G3_REPEATS = 3
G3_GENERATION = 128


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def rss_mb(pid: int) -> float | None:
    try:
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)],
                             capture_output=True, text=True, check=False)
    except OSError:
        return None
    text = out.stdout.strip()
    if not text:
        return None
    try:
        return round(int(text) / 1024.0, 1)
    except ValueError:
        return None


def default_run_dir() -> Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return RUNS_ROOT / stamp


def pending_meta(label: str, target: int, raw_dir: Path) -> dict:
    """Persisted *before* the child process starts.  An interrupted rerun must
    not leave the previous success record in place, so the summary treats a
    `running` entry as ineligible."""
    out = raw_dir / f'{label}.json'
    log = raw_dir / f'{label}.log'
    return dict(label=label, target_tokens=target, output=display_path(out),
                log=display_path(log), status='running', exit_code=None,
                timed_out=False, wall_s=None, peak_rss_mb=None, python=PYTHON,
                started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())


def measure(label: str, target: int, raw_dir: Path, timeout_s: float,
            arms: list[str] | None = None) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f'{label}.json'
    log = raw_dir / f'{label}.log'
    cmd = [PYTHON, '-I', str(DRIVER),
           '--output', str(out), '--target-tokens', str(target),
           '--arms', ','.join(arms or ARMS), '--repeats', str(G3_REPEATS)]
    env = dict(os.environ)
    env.setdefault('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT)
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
                # A hung context must not silently run for hours; record it as
                # a failed context and let the remaining ones proceed.
                timed_out = True
                proc.kill()
                break
            value = rss_mb(proc.pid)
            if value:
                peak = max(peak, value)
            time.sleep(1.5)
        proc.wait()
    wall = round(time.perf_counter() - t0, 1)
    meta = dict(label=label, target_tokens=target, output=display_path(out),
                log=display_path(log), status='finished', exit_code=proc.returncode,
                timed_out=timed_out, timeout_s=timeout_s, wall_s=wall,
                peak_rss_mb=round(peak, 1) if peak else None, python=PYTHON,
                finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                command=[c.replace(str(REPO), '.') for c in cmd])
    print(f'{label}: exit={proc.returncode} timed_out={timed_out} wall={wall}s '
          f'peak_rss={meta["peak_rss_mb"]}MB', file=sys.stderr, flush=True)
    return meta


def write_meta(raw_dir: Path, metas: dict[str, dict],
               schema: str = 'ds41f.wp2.g3.run.v1') -> None:
    """Rewrite the run metadata after every context, so a crash keeps the
    contexts that did finish and the failed one is still recorded as failed.

    The write goes to a same-directory temp file and is renamed with
    `os.replace`, so a reader interrupted mid-update sees the previous or the
    new complete record, never a truncated one."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    ordered = [metas[label] for label, _ in CONTEXTS if label in metas]
    target = raw_dir / 'run-meta.json'
    tmp = raw_dir / 'run-meta.json.tmp'
    tmp.write_text(json.dumps(
        dict(schema=schema, contexts=ordered), indent=2) + '\n')
    os.replace(tmp, target)


def load_meta(raw_dir: Path) -> dict[str, dict]:
    path = raw_dir / 'run-meta.json'
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        # Unreadable metadata proves nothing about any run; treat every context
        # as ineligible instead of aborting the whole summary.
        print(f'warning: {display_path(path)} is unreadable '
              f'({type(exc).__name__}); all contexts will be ineligible',
              file=sys.stderr)
        return {}
    entries = payload.get('contexts') if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        print(f'warning: {display_path(path)} has no contexts list; '
              'all contexts will be ineligible', file=sys.stderr)
        return {}
    return {m['label']: m for m in entries
            if isinstance(m, dict) and isinstance(m.get('label'), str)}


def receipt_problem(measured: list[dict], arms: list[str] | None = None) -> str | None:
    """Return a human-readable reason when a row cannot feed the aggregates.

    The WP-1 driver writes `None` for derived fields when a request produced no
    verify rows (for example `mean_rows`), so a failed context must be excluded
    before `statistics.fmean` ever sees a null -- not after the crash."""
    if not measured:
        return 'no measured rows'
    arms = list(arms) if arms else list(ARMS)
    numeric = ('decode_ms_per_token', 'decode_tokens_per_s', 'mean_rows',
               'settled_per_chain', 'verify_chains', 'backbone_per_chain_ms',
               'submit_share_of_pass', 'generated', 'cached_tokens',
               'verify_captures')
    for row in measured:
        label = row.get('label', '<unlabelled>')
        if row.get('arm') not in arms:
            return f'{label}: arm={row.get("arm")!r}'
        for field in numeric:
            value = row.get(field)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                return f'{label}: {field}={value!r}'
        # The delta divides by this median, so zero/negative would abort the
        # whole summary before eligibility is decided.
        if row['decode_ms_per_token'] <= 0:
            return f'{label}: decode_ms_per_token={row["decode_ms_per_token"]!r} (must be > 0)'
        canonical = row.get('canonical_generated')
        if not isinstance(canonical, list) or any(
                isinstance(token, bool) or not isinstance(token, int)
                for token in canonical):
            return f'{label}: canonical_generated missing or not token ids'
        stats = row.get('stats')
        if not isinstance(stats, dict) or any(
                isinstance(stats.get(k), bool)
                or not isinstance(stats.get(k), (int, float))
                for k in ('accepts', 'rejects')):
            return f'{label}: stats.accepts/rejects missing'
    return None


def summarise(metas: dict[str, dict], raw_dir: Path) -> dict:
    contexts = []
    for label, target in CONTEXTS:
        raw_path = raw_dir / f'{label}.json'
        meta = metas.get(label) or {}
        # Metadata written before `status` existed belongs to a runner that only
        # wrote it after the child returned, so a missing status means finished.
        status = meta.get('status', 'finished')
        run_ok = (bool(meta) and status == 'finished'
                  and meta.get('exit_code') == 0 and not meta.get('timed_out'))
        run = dict(status=status, exit_code=meta.get('exit_code'),
                   timed_out=bool(meta.get('timed_out')),
                   wall_s=meta.get('wall_s'), peak_rss_mb=meta.get('peak_rss_mb'),
                   python=meta.get('python'), log=meta.get('log'),
                   started_at=meta.get('started_at'))
        context = dict(label=label, target_tokens=target, gen_tokens=None,
                       repeats=None, prompt_tokens=None, cached_tokens=None,
                       arms={}, delta_ms_per_token_pct=None,
                       delta_ms_per_token_abs=None,
                       canonical_identical_across_arms=None,
                       canonical_identical_within_arm={},
                       checks={}, eligible=False, reason=None, run=run,
                       identity=None,
                       raw=dict(file=display_path(raw_path),
                                sha256=sha256(raw_path) if raw_path.exists() else None))
        if not raw_path.exists():
            context['reason'] = 'no raw receipt (run failed or was not executed)'
            contexts.append(context)
            continue
        try:
            raw = json.loads(raw_path.read_text())
        except (OSError, ValueError) as exc:
            # A receipt truncated by a timeout must sink only its own context.
            context['reason'] = f'receipt unreadable ({type(exc).__name__})'
            context['checks'] = dict(run_succeeded=run_ok, receipt_readable=False)
            contexts.append(context)
            continue
        if not isinstance(raw, dict):
            context['reason'] = 'receipt fields missing or invalid (top level is not an object)'
            context['checks'] = dict(run_succeeded=run_ok, receipt_fields_complete=False)
            contexts.append(context)
            continue
        context['identity'] = raw.get('identity') if isinstance(raw.get('identity'), str) else None
        rows_raw = raw.get('rows')
        if not isinstance(rows_raw, list) or not all(
                isinstance(r, dict) for r in rows_raw):
            context['reason'] = 'receipt fields missing or invalid (rows)'
            context['checks'] = dict(run_succeeded=run_ok, receipt_fields_complete=False)
            contexts.append(context)
            continue
        rows = [r for r in rows_raw if r.get('label') != 'warmup']
        measured = [r for r in rows if not str(r.get('label', '')).startswith('warmup')]
        problem = receipt_problem(measured)
        if problem is not None:
            context['reason'] = f'receipt fields missing or invalid ({problem})'
            context['checks'] = dict(run_succeeded=run_ok, receipt_fields_complete=False)
            contexts.append(context)
            continue
        prompt_tokens = raw.get('prompt_tokens')
        context.update(gen_tokens=raw.get('generation'), repeats=raw.get('repeats'),
                       prompt_tokens=prompt_tokens,
                       cached_tokens=sorted({r.get('cached_tokens') for r in measured}))

        by_arm: dict[str, list[dict]] = {}
        for row in measured:
            by_arm.setdefault(row['arm'], []).append(row)

        medians: dict[str, float] = {}
        for arm in ARMS:
            runs = by_arm.get(arm, [])
            if not runs:
                continue
            medians[arm] = statistics.median(r['decode_ms_per_token'] for r in runs)
            context['arms'][arm] = dict(
                runs=len(runs),
                ms_per_token_median=round(medians[arm], 3),
                tokens_per_s_median=round(statistics.median(
                    r['decode_tokens_per_s'] for r in runs), 3),
                mean_rows=round(statistics.fmean(r['mean_rows'] for r in runs), 3),
                settled_per_chain=round(statistics.fmean(
                    r['settled_per_chain'] for r in runs), 3),
                cycles=round(statistics.fmean(r['verify_chains'] for r in runs), 2),
                pass_ms_mean=round(statistics.fmean(
                    r['backbone_per_chain_ms'] for r in runs), 3),
                submit_share_mean=round(statistics.fmean(
                    r['submit_share_of_pass'] for r in runs), 4),
                accepts_mean=round(statistics.fmean(
                    r['stats']['accepts'] for r in runs), 2),
                rejects_mean=round(statistics.fmean(
                    r['stats']['rejects'] for r in runs), 2),
            )

        if all(arm in medians for arm in ARMS):
            # Use the unrounded medians: a 0.0001 ms median rounds to 0.000 in
            # the table, and dividing by that rounded value would abort.
            a, c = medians['adaptive'], medians['cap4']
            context['delta_ms_per_token_pct'] = round(100.0 * (c - a) / a, 3)
            context['delta_ms_per_token_abs'] = round(c - a, 3)

        applied = raw.get('arms_applied')
        applied = applied if isinstance(applied, dict) else {}
        context['arms_applied'] = applied
        within = {}
        for arm, runs in by_arm.items():
            within[arm] = len({tuple(r['canonical_generated']) for r in runs}) == 1
        context['canonical_identical_within_arm'] = within
        sequences = {arm: {tuple(r['canonical_generated']) for r in runs}
                     for arm, runs in by_arm.items()}
        context['canonical_identical_across_arms'] = (
            len(sequences) == len(ARMS) and len(set().union(*sequences.values())) == 1)
        context['canonical_lengths'] = sorted({
            len(r['canonical_generated']) for r in measured})

        checks = dict(
            # A failed or timed-out run is ineligible even when a complete
            # receipt from an earlier attempt is still on disk.
            run_succeeded=run_ok,
            both_arms_present=set(by_arm) == set(ARMS),
            procedure_repeats=raw.get('repeats') == G3_REPEATS,
            expected_runs=all(len(by_arm.get(a, [])) == G3_REPEATS for a in ARMS),
            # The experiment is "adaptive cap 3 versus adaptive cap 4", not
            # "two adaptive arms" — read the requested caps, not just `fixed`.
            arms_requested=all(
                (applied.get(a) if isinstance(applied.get(a), dict) else {})
                .get('requested') == CAP_OF_ARM[a] for a in ARMS),
            both_arms_adaptive=all(
                (applied.get(a) if isinstance(applied.get(a), dict) else {})
                .get('fixed') is False for a in ARMS),
            captures_match_cycles=all(
                r['verify_captures'] == r['verify_chains'] > 0 for r in measured),
            cache_condition_uniform=len({r.get('cached_tokens') for r in measured}) == 1,
            cache_edge=isinstance(prompt_tokens, int) and all(
                r.get('cached_tokens') == prompt_tokens - 2 for r in measured),
            procedure_generation=raw.get('generation') == G3_GENERATION,
            generated_length=all(
                r.get('generated') == G3_GENERATION
                and len(r.get('canonical_generated') or []) == G3_GENERATION
                for r in measured),
            target_prompt=raw.get('target_prompt_tokens') == target,
            canonical_identical_across_arms=context['canonical_identical_across_arms'],
            within_arm_stable=all(within.values()) and len(within) == len(ARMS),
        )
        context['checks'] = checks
        context['eligible'] = all(checks.values())
        if not context['eligible']:
            failed = [k for k, v in checks.items() if not v]
            context['reason'] = 'failed: ' + ', '.join(failed)
        contexts.append(context)

    eligible = [c for c in contexts if c['eligible']]
    scored = [c for c in eligible if c['delta_ms_per_token_pct'] is not None]
    helps = [c['label'] for c in scored if c['delta_ms_per_token_pct'] < 0]
    hurts = [c['label'] for c in scored if c['delta_ms_per_token_pct'] > 0]
    return dict(
        schema='ds41f.wp2.g3.v1',
        identity=None,
        contexts=contexts,
        method=('one process per context, WP-1 driver, arms adaptive,cap4, '
                '3 repeats, 128 greedy tokens, temperature 0; the driver builds '
                'the prompt from the same corpus and its warm-up publishes the '
                'paired frontier every measured row restores'),
        aggregation=('ms/token, tok/s: median over the 3 repeats; rows, settled/pass, '
                     'pass ms, submit share, accepts/rejects: mean over the 3 repeats; '
                     'delta: median cap4 versus median cap3'),
        outcome=dict(
            cap4_faster_on=helps,
            cap4_slower_on=hurts,
            rule='cap4_faster_on lists contexts where the cap-4 arm had a lower '
                 'median decode_s per token than cap 3 on the same prompt while '
                 'both arms produced the same canonical sequence',
        ),
        validity=dict(
            eligible_contexts=[c['label'] for c in eligible],
            ineligible_contexts=[c['label'] for c in contexts if not c['eligible']],
            rule=('a context is eligible only when its run metadata records a '
                  'finished run with exit 0 and no timeout, the receipt and both arms '
                  'carry the requested caps (3 and 4), the procedure ran 3 repeats '
                  'with 3 runs per arm, the receipt targeted the label\'s prompt '
                  'length and generated 128 tokens in every row and canonical list, '
                  'every measured row has verify_captures == verify_cycles > 0 and '
                  'cached_tokens == prompt_tokens - 2, and the canonical sequence is '
                  'identical across arms and repeats'),
        ),
        scope=('canonical output identity and decode_s per settled token only. '
               'Slot/ring state at the common frontier is NOT compared here, and '
               'continuation turns are not tested. Peak RSS is per context process, '
               'not a cap-4 versus cap-3 memory delta.'),
    )


def attach_identity(result: dict) -> None:
    """Collect identities from the already-parsed receipts only.

    Re-reading the files here could see a receipt that `summarise` rejected (or
    a `null` identity) and turn a per-context exclusion into a summary-wide
    failure."""
    identities = {context['identity'] for context in result['contexts']
                  if isinstance(context.get('identity'), str)}
    if len(identities) == 1:
        result['identity'] = identities.pop()
    elif identities:
        result['identity'] = sorted(identities)


def print_table(result: dict) -> None:
    print(json.dumps({c['label']: dict(
        prompt=c['prompt_tokens'],
        adaptive=c['arms'].get('adaptive', {}).get('ms_per_token_median'),
        cap4=c['arms'].get('cap4', {}).get('ms_per_token_median'),
        delta_pct=c['delta_ms_per_token_pct'],
        identical=c['canonical_identical_across_arms'],
        eligible=c['eligible'],
        reason=c['reason']) for c in result['contexts']}, indent=2), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--contexts', default='all',
                    help='comma list of context labels (2k,8k,32k,128k) or all')
    ap.add_argument('--raw-dir', default=None,
                    help='receipt directory: read with --summarise-only, write for a '
                         'measurement run (default: a new artifacts/wp2-g3-runs/<UTC> dir)')
    ap.add_argument('--summarise-only', action='store_true',
                    help='read existing receipts and do not run the model')
    ap.add_argument('--out', default=None,
                    help='write the full summary JSON here; omit to leave files untouched')
    ap.add_argument('--force', action='store_true',
                    help='allow a measurement run to write into a directory that '
                         'already holds receipts (explicit override)')
    ap.add_argument('--context-timeout', type=float, default=1800.0,
                    help='kill a context process after this many seconds (default 1800)')
    args = ap.parse_args()

    selected = [c for c in CONTEXTS
                if args.contexts == 'all' or c[0] in args.contexts.split(',')]

    if args.summarise_only:
        if not args.raw_dir:
            ap.error('--summarise-only needs --raw-dir: name the directory to read')
        raw_dir = Path(args.raw_dir).resolve()
        if not any((raw_dir / f'{label}.json').exists() for label, _ in CONTEXTS):
            raise SystemExit(f'no receipts under {raw_dir}; nothing to summarise')
        metas = load_meta(raw_dir)
    else:
        if not Path(PYTHON).exists():
            raise SystemExit(f'measurement interpreter not found: {PYTHON} '
                             '(see the WP-1 README reproduction section)')
        raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else default_run_dir()
        existing = [p for p in
                    (raw_dir / f'{label}.json' for label, _ in CONTEXTS) if p.exists()]
        if existing and not args.force:
            raise SystemExit(
                f'{raw_dir} already holds {len(existing)} receipt(s); a measurement '
                'run writes a new directory by default — choose another --raw-dir or '
                'pass --force to replace this one')
        print(f'run directory: {display_path(raw_dir)}', file=sys.stderr, flush=True)
        metas: dict[str, dict] = {}
        for label, target in selected:
            # Persist "running" before the child exists: an interrupted --force
            # rerun must not leave the previous success record in place.
            metas[label] = pending_meta(label, target, raw_dir)
            write_meta(raw_dir, metas)
            metas[label] = measure(label, target, raw_dir, args.context_timeout)
            write_meta(raw_dir, metas)

    result = summarise(metas, raw_dir)
    attach_identity(result)
    print_table(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
        print('wrote', args.out, file=sys.stderr, flush=True)
    else:
        print('summary not written (pass --out <path> to save the full JSON)',
              file=sys.stderr, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
