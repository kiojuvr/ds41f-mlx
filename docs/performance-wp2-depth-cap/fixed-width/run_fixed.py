"""Fixed width 4 versus the adaptive cap-3 policy at 2K and 128K.

WP-1 measured a fixed width 4 at 8K (−6.97 % per token) and 32K (−3.48 %)
against the adaptive cap-3 policy, but not at the two extremes.  This runner
measures those two contexts with the same driver and the same safeguards as the
G3 matrix (helpers imported from `../g3/run_g3.py`): a fresh output directory,
`running` metadata persisted before each child, atomic metadata updates, and
eligibility that rejects a failed or timed-out run, a malformed receipt, or a
receipt that is not the fixed-width experiment (adaptive = 3 drafts, fixed arm
= 4 drafts with `fixed: true`).

  python3 run_fixed.py
      measure 2k and 128k into a fresh `artifacts/wp2-fixed4-runs/<UTC>/`
      directory and print the table; no file outside that directory is written.
  python3 run_fixed.py --summarise-only --raw-dir ../../../artifacts/wp2-fixed4 \
      --out results.json
      rebuild the summary from existing receipts.
"""
import argparse
import datetime
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
_spec = importlib.util.spec_from_file_location(
    'run_g3', HERE.parent / 'g3' / 'run_g3.py')
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)

RAW_ROOT = REPO / 'artifacts' / 'wp2-fixed4'
RUNS_ROOT = REPO / 'artifacts' / 'wp2-fixed4-runs'
CONTEXTS = [('2k', 2048), ('128k', 131072)]
ARMS = ['adaptive', '4']
EXPECT = {'adaptive': dict(requested=3, fixed=False),
          '4': dict(requested=4, fixed=True)}
SCHEMA = 'ds41f.wp2.fixed-width.v1'
RUN_SCHEMA = 'ds41f.wp2.fixed-width.run.v1'
GEN = g3.G3_GENERATION
REPEATS = g3.G3_REPEATS


def summarise(metas: dict[str, dict], raw_dir: Path) -> dict:
    contexts = []
    for label, target in CONTEXTS:
        raw_path = raw_dir / f'{label}.json'
        meta = metas.get(label) or {}
        status = meta.get('status', 'finished')
        run_ok = (bool(meta) and status == 'finished'
                  and meta.get('exit_code') == 0 and not meta.get('timed_out'))
        run = dict(status=status, exit_code=meta.get('exit_code'),
                   timed_out=bool(meta.get('timed_out')),
                   wall_s=meta.get('wall_s'), peak_rss_mb=meta.get('peak_rss_mb'),
                   log=meta.get('log'))
        context = dict(label=label, target_tokens=target, prompt_tokens=None,
                       arms={}, delta_ms_per_token_pct=None,
                       delta_ms_per_token_abs=None,
                       canonical_identical_across_arms=None,
                       canonical_identical_within_arm={},
                       checks={}, eligible=False, reason=None, run=run,
                       identity=None,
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
        problem = g3.receipt_problem(measured, arms=ARMS)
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
            # Unrounded medians: the table may round a tiny median to 0.000.
            a, b = medians['adaptive'], medians['4']
            context['delta_ms_per_token_pct'] = round(100.0 * (b - a) / a, 3)
            context['delta_ms_per_token_abs'] = round(b - a, 3)

        applied = raw.get('arms_applied')
        applied = applied if isinstance(applied, dict) else {}
        context['arms_applied'] = applied
        within = {arm: len({tuple(r['canonical_generated']) for r in runs}) == 1
                  for arm, runs in by_arm.items()}
        context['canonical_identical_within_arm'] = within
        sequences = {arm: {tuple(r['canonical_generated']) for r in runs}
                     for arm, runs in by_arm.items()}
        context['canonical_identical_across_arms'] = (
            len(sequences) == len(ARMS) and len(set().union(*sequences.values())) == 1)
        context['canonical_lengths'] = sorted({
            len(r['canonical_generated']) for r in measured})

        def applied_field(arm: str, key: str):
            entry = applied.get(arm)
            return entry.get(key) if isinstance(entry, dict) else None

        checks = dict(
            run_succeeded=run_ok,
            both_arms_present=set(by_arm) == set(ARMS),
            procedure_repeats=raw.get('repeats') == REPEATS,
            expected_runs=all(len(by_arm.get(a, [])) == REPEATS for a in ARMS),
            arms_requested=all(applied_field(a, 'requested') == EXPECT[a]['requested']
                               for a in ARMS),
            arms_fixed=all(applied_field(a, 'fixed') is EXPECT[a]['fixed']
                           for a in ARMS),
            captures_match_cycles=all(
                r['verify_captures'] == r['verify_chains'] > 0 for r in measured),
            cache_condition_uniform=len({r.get('cached_tokens') for r in measured}) == 1,
            cache_edge=isinstance(prompt_tokens, int) and all(
                r.get('cached_tokens') == prompt_tokens - 2 for r in measured),
            procedure_generation=raw.get('generation') == GEN,
            generated_length=all(
                r.get('generated') == GEN
                and len(r.get('canonical_generated') or []) == GEN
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
    faster = [c['label'] for c in scored if c['delta_ms_per_token_pct'] < 0]
    slower = [c['label'] for c in scored if c['delta_ms_per_token_pct'] > 0]
    return dict(
        schema=SCHEMA,
        identity=None,
        contexts=contexts,
        method=('one process per context, WP-1 driver, arms adaptive,4 (adaptive '
                '= cap 3 adaptive; 4 = fixed width 4), 3 repeats, 128 greedy '
                'tokens, temperature 0; the driver warm-up publishes the paired '
                'frontier every measured row restores'),
        aggregation=('ms/token, tok/s: median over the 3 repeats; rows, settled/pass, '
                     'pass ms, submit share, accepts/rejects: mean over the 3 repeats; '
                     'delta: median fixed-4 versus median adaptive'),
        outcome=dict(
            fixed4_faster_on=faster,
            fixed4_slower_on=slower,
            rule='fixed4_faster_on lists contexts where the fixed-4 arm had a lower '
                 'median decode_s per token than the adaptive cap-3 arm on the same '
                 'prompt while both arms produced the same canonical sequence',
        ),
        validity=dict(
            eligible_contexts=[c['label'] for c in eligible],
            ineligible_contexts=[c['label'] for c in contexts if not c['eligible']],
            rule=('a context is eligible only when its run metadata records a '
                  'finished run with exit 0 and no timeout, the two arms carry the '
                  'requested widths and flags (adaptive = 3 drafts, not fixed; fixed '
                  '= 4 drafts, fixed), the procedure ran 3 repeats with 3 runs per '
                  'arm, the receipt targeted the label\'s prompt length and generated '
                  '128 tokens in every row and canonical list, every measured row has '
                  'verify_captures == verify_cycles > 0 and cached_tokens == '
                  'prompt_tokens - 2, and the canonical sequence is identical across '
                  'arms and repeats'),
        ),
        scope=('canonical output identity and decode_s per settled token only. '
               'Slot/ring state at the common frontier is NOT compared here, and '
               'continuation turns are not tested. Peak RSS is per context process.'),
    )


def attach_identity(result: dict) -> None:
    """Collect identities from the already-parsed receipts only (no re-read)."""
    identities = {context['identity'] for context in result['contexts']
                  if isinstance(context.get('identity'), str)}
    if len(identities) == 1:
        result['identity'] = identities.pop()
    elif identities:
        result['identity'] = sorted(identities)


def default_run_dir() -> Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return RUNS_ROOT / stamp


def print_table(result: dict) -> None:
    print(json.dumps({c['label']: dict(
        prompt=c['prompt_tokens'],
        adaptive=c['arms'].get('adaptive', {}).get('ms_per_token_median'),
        fixed4=c['arms'].get('4', {}).get('ms_per_token_median'),
        delta_pct=c['delta_ms_per_token_pct'],
        identical=c['canonical_identical_across_arms'],
        eligible=c['eligible'], reason=c['reason'])
        for c in result['contexts']}, indent=2), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-dir', default=None,
                    help='receipt directory: read with --summarise-only, write for a '
                         'measurement run (default: a new artifacts/wp2-fixed4-runs/<UTC> dir)')
    ap.add_argument('--summarise-only', action='store_true')
    ap.add_argument('--out', default=None,
                    help='write the full summary JSON here; omit to leave files untouched')
    ap.add_argument('--force', action='store_true',
                    help='allow a measurement run into a directory that already holds receipts')
    ap.add_argument('--context-timeout', type=float, default=1800.0)
    args = ap.parse_args()

    if args.summarise_only:
        if not args.raw_dir:
            ap.error('--summarise-only needs --raw-dir: name the directory to read')
        raw_dir = Path(args.raw_dir).resolve()
        if not any((raw_dir / f'{label}.json').exists() for label, _ in CONTEXTS):
            raise SystemExit(f'no receipts under {raw_dir}; nothing to summarise')
        metas = g3.load_meta(raw_dir)
    else:
        if not Path(g3.PYTHON).exists():
            raise SystemExit(f'measurement interpreter not found: {g3.PYTHON}')
        raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else default_run_dir()
        existing = [p for p in
                    (raw_dir / f'{label}.json' for label, _ in CONTEXTS) if p.exists()]
        if existing and not args.force:
            raise SystemExit(
                f'{raw_dir} already holds {len(existing)} receipt(s); choose another '
                '--raw-dir or pass --force to replace this one')
        print(f'run directory: {g3.display_path(raw_dir)}', file=sys.stderr, flush=True)
        metas: dict[str, dict] = {}
        for label, target in CONTEXTS:
            metas[label] = g3.pending_meta(label, target, raw_dir)
            g3.write_meta(raw_dir, metas, schema=RUN_SCHEMA)
            metas[label] = g3.measure(label, target, raw_dir, args.context_timeout,
                                      arms=ARMS)
            g3.write_meta(raw_dir, metas, schema=RUN_SCHEMA)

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
