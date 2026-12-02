#!/usr/bin/env python3
"""Summarise the paired head experiment and the per-cycle verify traces.

Input: the head_paired.py receipts (head-paired-2k/8k/32k.json). Reads only
recorded integers/ms values; no model, no MLX import.

Inputs are explicit receipt paths (or --dir to scan head-paired-*.json); an
empty input set is an error, never a silent empty summary.

For the cost-aware-scheduling question the trace gives, per verify cycle, the
verification width actually run (k drafts -> k+1 rows), the accepted draft count
(m), and the measured cycle time. Conditional acceptance p_j and a linear cycle
cost fit are derived from those observations only. Anything that would require
running a width larger than the observed one is NOT extrapolated: widening the
verify window changes the unobserved rows, so those counterfactuals are marked
unavailable rather than estimated.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

D = Path(__file__).resolve().parent


def lsfit(pairs):
    n = len(pairs)
    if n < 2:
        return None, None
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    den = sum((x - mx) ** 2 for x, _ in pairs)
    if not den:
        return None, None
    b = sum((x - mx) * (y - my) for x, y in pairs) / den
    return my - b * mx, b


def analyse(path):
    d = json.loads(path.read_text())
    rows = [r for r in d['rows'] if r['label'] != 'warmup']
    off = [r for r in rows if r['label'].endswith('-off')]
    on = [r for r in rows if r['label'].endswith('-on')]
    out = dict(context=path.stem, prompt_tokens=d['prompt_tokens'],
               identity=d.get('identity'),
               canonical_distinct=d.get('canonical_distinct_sequences_across_arms'),
               canonical_identical_repeats=d.get('canonical_tokens_identical_across_repeats'),
               paired_head=d.get('paired_head'))
    cycles = []
    for r in off:
        cycles.extend(r['cycles_detail'])
    if not cycles:
        return out
    ks = [k for k, _, _ in cycles]
    ms = [m for _, m, _ in cycles]
    out['cycles'] = len(cycles)
    out['width_rows_histogram'] = {str(k + 1): ks.count(k) for k in sorted(set(ks))}
    out['mean_rows'] = round(statistics.fmean(k + 1 for k in ks), 3)
    out['mean_accepted'] = round(statistics.fmean(ms), 3)
    out['settled_per_cycle'] = round(statistics.fmean(m + 1 for m in ms), 3)
    out['mean_cycle_ms'] = round(statistics.fmean(c for _, _, c in cycles), 3)
    out['tokens_per_ms'] = round(out['settled_per_cycle'] / out['mean_cycle_ms'], 5)
    # Acceptance probabilities, with the estimator named.  P(m >= j | k >= w) is
    # the probability that at least j of the first w drafts matched, estimated on
    # the *same* observation set for every j at that width.  It is already a
    # cumulative probability (m >= j requires the first j matches), so the
    # expected settled tokens for width w is 1 + sum_j P(m >= j | k >= w).
    # Multiplying a per-position P(m >= j | k >= j) again (a cumprod) would
    # double-count the prefix and is not done here.
    def p_at_least(j, w):
        seen = [m for k, m, _ in cycles if k >= w]
        return (sum(1 for m in seen if m >= j) / len(seen)) if seen else None

    out['acceptance_by_width'] = {
        str(w): dict(n=sum(1 for k, _, _ in cycles if k >= w),
                     p=[None if p_at_least(j, w) is None else round(p_at_least(j, w), 4)
                        for j in range(1, w + 1)])
        for w in (1, 2, 3)}
    out['acceptance_note'] = (
        'P(m >= j | k >= w) is cumulative over positions and is estimated on the '
        'width-w observation set; the model is descriptive because k was chosen by '
        'the acceptance controller, so wide-width probabilities are conditioned on '
        'post-full-accept cycles.')
    a, b = lsfit([(k + 1, c) for k, _, c in cycles])
    out['cycle_cost_fit'] = dict(fixed_ms=round(a, 3) if a else None,
                                 per_row_ms=round(b, 3) if b else None)
    if a is not None:
        score = {}
        for w in (1, 2, 3):
            exp_tok = 1.0
            for j in range(1, w + 1):
                exp_tok += p_at_least(j, w) or 0.0
            score[str(w)] = dict(expected_settled=round(exp_tok, 3),
                                 modelled_cost_ms=round(a + b * (w + 1), 3),
                                 settled_per_ms=round(exp_tok / (a + b * (w + 1)), 5))
        out['model_scores'] = score
    # head effect, per pair
    if off and on:
        out['off_ms_per_token_mean'] = round(statistics.fmean(r['decode_ms_per_token'] for r in off), 3)
        out['on_ms_per_token_mean'] = round(statistics.fmean(r['decode_ms_per_token'] for r in on), 3)
        out['off_pass_ms_mean'] = round(statistics.fmean(r['backbone_per_chain_ms'] for r in off), 3)
        out['on_pass_ms_mean'] = round(statistics.fmean(r['backbone_per_chain_ms'] for r in on), 3)
        out['pass_delta_pct'] = round(100 * (out['on_pass_ms_mean'] - out['off_pass_ms_mean'])
                                      / out['off_pass_ms_mean'], 3)
        out['settled_identical'] = (sorted({r['settled_per_chain'] for r in off})
                                    == sorted({r['settled_per_chain'] for r in on}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('files', nargs='*',
                    help='head_paired.py receipts to analyse (explicit input; '
                         'any name is accepted)')
    ap.add_argument('--dir', default=None,
                    help='directory to scan for head-paired-*.json when no file is '
                         'given (default: this script)')
    args = ap.parse_args()
    if args.files:
        paths = [Path(f) for f in args.files]
        out_dir = paths[0].parent
    else:
        receipts = Path(args.dir or D)
        paths = sorted(receipts.glob('head-paired-*.json'))
        out_dir = receipts
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f'error: receipt(s) not found: {", ".join(missing)}', file=sys.stderr)
        return 2
    if not paths:
        print(f'error: no head-paired-*.json receipts under {Path(args.dir or D)}',
              file=sys.stderr)
        return 2
    result = dict(schema='ds41f.verify-audit.cycle-analysis.v1',
                  source=[p.name for p in paths],
                  identity=None, inputs=[],
                  contexts=[])
    for path in paths:
        context = analyse(path)
        result['contexts'].append(context)
        result['inputs'].append(dict(receipt=path.name, identity=context.get('identity')))
    if not result['contexts']:
        print('error: no receipt produced a cycle context', file=sys.stderr)
        return 2
    identities = sorted({c['identity'] for c in result['contexts'] if c.get('identity')})
    if len(identities) > 1:
        print('error: receipts come from different execution identities: '
              + ', '.join(identities), file=sys.stderr)
        return 2
    result['identity'] = identities[0] if identities else None
    (out_dir / 'cycle-analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
