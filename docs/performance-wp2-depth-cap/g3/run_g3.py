"""WP-2 G3 — adaptive cap 3 versus adaptive cap 4 across 2K/8K/32K/128K.

Runs the WP-1 driver (`../../performance-wp1-decode-step/wp1_depth_sweep.py`)
once per context in its own process, then derives every number in the G3 table
from the raw receipts only.  No model code is modified, and nothing here is
imported by the Runtime.

  .venv/bin/python run_g3.py                    # measure all four contexts
  .venv/bin/python run_g3.py --contexts 2k,8k   # subset
  .venv/bin/python run_g3.py --summarise-only   # rebuild results.json

Each context is a fresh process because the driver builds its prompt from the
same corpus and one model load per context keeps the 128K run from sharing a
process with the others.  The driver's own warm-up publishes the paired
checkpoint, so every measured row restores the same frontier.

Memory is sampled from the context process (`ps -o rss=`) and reported as a
peak; a context whose run fails or whose checks do not pass is recorded with
the reason and is excluded from the recommendation, never averaged in.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DRIVER = REPO / 'docs' / 'performance-wp1-decode-step' / 'wp1_depth_sweep.py'
RAW = REPO / 'artifacts' / 'wp2-g3'
DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
# The documented measurement interpreter (WP-1 README): it has the installed
# `ds41f_mlx` payload the Runtime runs, so the sweep measures that payload
# rather than the working tree.  `-I` keeps the environment out of the import
# path; DS41F_CHECKPOINT is an ordinary variable and still reaches the driver.
PYTHON = '/Volumes/SDXC-512/ds41f-1017/bin/python'

CONTEXTS = [('2k', 2048), ('8k', 8192), ('32k', 32768), ('128k', 131072)]
ARMS = ['adaptive', 'cap4']


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def measure(label: str, target: int, timeout_s: float) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f'{label}.json'
    log = RAW / f'{label}.log'
    cmd = [PYTHON, '-I', str(DRIVER),
           '--output', str(out), '--target-tokens', str(target),
           '--arms', ','.join(ARMS), '--repeats', '3']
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
    meta = dict(label=label, target_tokens=target, output=str(out.relative_to(REPO)),
                log=str(log.relative_to(REPO)), exit_code=proc.returncode,
                timed_out=timed_out, timeout_s=timeout_s, wall_s=wall,
                peak_rss_mb=round(peak, 1) if peak else None, python=PYTHON,
                command=[c.replace(str(REPO), '.') for c in cmd])
    print(f'{label}: exit={proc.returncode} timed_out={timed_out} wall={wall}s '
          f'peak_rss={meta["peak_rss_mb"]}MB', flush=True)
    return meta


def summarise(metas: dict[str, dict]) -> dict:
    contexts = []
    for label, target in CONTEXTS:
        raw_path = RAW / f'{label}.json'
        meta = metas.get(label) or dict(label=label, target_tokens=target,
                                        output=str(raw_path.relative_to(REPO)))
        context = dict(label=label, target_tokens=target, gen_tokens=None,
                       repeats=None, prompt_tokens=None, cached_tokens=None,
                       arms={}, delta_ms_per_token_pct=None,
                       canonical_identical_across_arms=None,
                       canonical_identical_within_arm={},
                       checks={}, eligible=False, reason=None,
                       peak_rss_mb=meta.get('peak_rss_mb'),
                       wall_s=meta.get('wall_s'),
                       raw=dict(file=str(raw_path.relative_to(REPO)),
                                sha256=sha256(raw_path) if raw_path.exists() else None))
        if not raw_path.exists():
            context['reason'] = 'no raw receipt (run failed or was not executed)'
            context['raw_log'] = meta.get('log')
            contexts.append(context)
            continue
        raw = json.loads(raw_path.read_text())
        rows = [r for r in raw['rows'] if r['label'] != 'warmup']
        measured = [r for r in rows if not r['label'].startswith('warmup')]
        context.update(gen_tokens=raw.get('generation'), repeats=raw.get('repeats'),
                       prompt_tokens=raw.get('prompt_tokens'),
                       cached_tokens=sorted({r.get('cached_tokens') for r in measured}))

        by_arm: dict[str, list[dict]] = {}
        for row in measured:
            by_arm.setdefault(row['arm'], []).append(row)

        for arm in ARMS:
            runs = by_arm.get(arm, [])
            if not runs:
                continue
            context['arms'][arm] = dict(
                runs=len(runs),
                ms_per_token_median=round(statistics.median(
                    r['decode_ms_per_token'] for r in runs), 3),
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

        if 'adaptive' in context['arms'] and 'cap4' in context['arms']:
            a = context['arms']['adaptive']['ms_per_token_median']
            c = context['arms']['cap4']['ms_per_token_median']
            context['delta_ms_per_token_pct'] = round(100.0 * (c - a) / a, 3)
            context['delta_ms_per_token_abs'] = round(c - a, 3)

        applied = raw.get('arms_applied', {})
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
            both_arms_present=set(by_arm) == set(ARMS),
            expected_runs=all(len(by_arm.get(a, [])) == raw.get('repeats') for a in ARMS),
            both_arms_adaptive=all(applied.get(a, {}).get('fixed') is False for a in ARMS),
            captures_match_cycles=all(
                r['verify_captures'] == r['verify_chains'] > 0 for r in measured),
            cache_condition_uniform=len({r.get('cached_tokens') for r in measured}) == 1,
            same_generated_count=len({r['generated'] for r in measured}) == 1,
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
            rule='a context is eligible only if both arms are adaptive (fixed=false), '
                 'every measured row has verify_captures == verify_cycles > 0, one '
                 'cache condition, and the canonical sequence is identical across arms',
        ),
        scope=('canonical output identity and decode_s per settled token only. '
               'Slot/ring state at the common frontier is NOT compared here, and '
               'continuation turns are not tested. Peak RSS is per context process, '
               'not a cap-4 versus cap-3 memory delta.'),
    )


def attach_identity(result: dict) -> None:
    identities = set()
    for context in result['contexts']:
        path = REPO / context['raw']['file']
        if path.exists():
            identities.add(json.loads(path.read_text()).get('identity'))
    if len(identities) == 1:
        result['identity'] = identities.pop()
    elif identities:
        result['identity'] = sorted(identities)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--contexts', default='all',
                    help='comma list of context labels (2k,8k,32k,128k) or all')
    ap.add_argument('--summarise-only', action='store_true')
    ap.add_argument('--context-timeout', type=float, default=1800.0,
                    help='kill a context process after this many seconds (default 1800)')
    ap.add_argument('--output', default=str(HERE / 'results.json'))
    args = ap.parse_args()

    selected = [c for c in CONTEXTS
                if args.contexts == 'all' or c[0] in args.contexts.split(',')]
    if not args.summarise_only and not Path(PYTHON).exists():
        raise SystemExit(f'measurement interpreter not found: {PYTHON} '
                         '(see the WP-1 README reproduction section)')
    meta_path = RAW / 'run-meta.json'
    metas = {}
    if meta_path.exists():
        metas = {m['label']: m for m in json.loads(meta_path.read_text())['contexts']}

    if not args.summarise_only:
        for label, target in selected:
            metas[label] = measure(label, target, args.context_timeout)
        RAW.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(
            dict(schema='ds41f.wp2.g3.run.v1',
                 contexts=[metas[label] for label, _ in CONTEXTS if label in metas]),
            indent=2) + '\n')

    result = summarise(metas)
    attach_identity(result)
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({c['label']: dict(
        prompt=c['prompt_tokens'],
        adaptive=c['arms'].get('adaptive', {}).get('ms_per_token_median'),
        cap4=c['arms'].get('cap4', {}).get('ms_per_token_median'),
        delta_pct=c['delta_ms_per_token_pct'],
        identical=c['canonical_identical_across_arms'],
        eligible=c['eligible']) for c in result['contexts']}, indent=2), flush=True)
    print('wrote', args.output, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
