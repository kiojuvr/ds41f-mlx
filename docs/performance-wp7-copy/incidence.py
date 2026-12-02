"""Copy incidence on the real session traces (2026-11-30 evidence bundle).

Reads `artifacts/performance-roadmap-20261130/runtime-evidence/server-traces.jsonl`,
which holds 16 production requests with `mtp_stats` counters.  The bundle ran each
of five prompts twice (cold and a cache-warm rerun) and then five continuation
tails; rows that share the same `(cycles, copy_*, native_proposed, generated)`
tuple are the same workload, so they are counted once.

  python3 incidence.py --out incidence.json
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'artifacts' / 'performance-roadmap-20261130' / 'runtime-evidence' / 'server-traces.jsonl'
SCHEMA = 'ds41f.wp7.copy-incidence.v1'
COUNTER_FIELDS = ('cycles', 'copy_proposed', 'copy_verified', 'copy_accepted',
                  'native_proposed', 'generated')


def build(source: Path) -> dict:
    rows = []
    for line in source.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        trace = record['trace']
        stats = trace['mtp_stats']
        row = dict(
            generated=trace.get('generated'),
            cached_tokens=trace.get('cached_tokens'),
            cycles=stats.get('cycles'),
            copy_proposed=stats.get('copy_proposed'),
            copy_verified=stats.get('copy_verified'),
            copy_accepted=stats.get('copy_accepted'),
            native_proposed=stats.get('native_proposed'),
            native_accepted=stats.get('native_accepted'),
            decode_ms_per_token=round(
                1000.0 * trace['decode_s'] / trace['generated'], 3)
            if trace.get('generated') else None,
        )
        rows.append(row)

    seen = set()
    unique = []
    for row in rows:
        key = tuple(row[field] for field in COUNTER_FIELDS)
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)

    def total(field):
        return sum(row[field] or 0 for row in unique)

    native = total('native_proposed')
    cycles = total('cycles')
    copy_share = round(100.0 * total('copy_proposed') / native, 3) if native else None
    copy_cycle_share = (round(100.0 * total('copy_proposed') / cycles, 3)
                        if cycles else None)
    accepted_share = round(100.0 * total('copy_accepted') / native, 3) if native else None
    bearing = [row for row in unique if (row['copy_proposed'] or 0) > 0]
    return dict(
        schema=SCHEMA,
        source=dict(file=str(source.relative_to(REPO)) if source.is_relative_to(REPO)
                    else str(source),
                    sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        requests=dict(
            traces=len(rows), unique_workloads=len(unique),
            duplicate_rows=len(rows) - len(unique),
            note=('the bundle runs each prompt cold and again with the cache warm; rows '
                  'with identical counters and generation are the same workload'),
        ),
        totals=dict(
            generated=total('generated'), cycles=total('cycles'),
            copy_proposed=total('copy_proposed'), copy_verified=total('copy_verified'),
            copy_accepted=total('copy_accepted'),
            native_proposed=total('native_proposed'),
        ),
        shares=dict(
            copy_share_of_native_proposals_pct=copy_share,
            copy_share_of_cycles_pct=copy_cycle_share,
            copy_accepted_share_of_native_pct=accepted_share,
            copy_bearing_workloads=len(bearing), workloads=len(unique),
        ),
        rows=rows,
        unique_rows=unique,
        method=('counters read from each production trace in the 2026-11-30 evidence '
                'bundle; duplicate cold/warm reruns are counted once; copy_proposed counts '
                'drafts proposed by the context-copy path, not milliseconds'),
        caveats=[
            'eight prompts on a code corpus at 2,285-184,986 cached tokens, temperature 0; '
            'not agentic tool turns',
            'copy_proposed is a draft count; the WP-7 A/B measured -8.318 % per token on a '
            'copy-bearing verbatim re-output, so the expected end-to-end effect here is '
            'approximately the copy share times that per-token saving',
            'the bundle predates the E11 measurements; it is the trace set the roadmap '
            'baseline used, not a new run',
        ],
    )
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', default=str(SOURCE))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = build(Path(args.source))
    text = json.dumps(out, indent=2) + '\n'
    if args.out:
        Path(args.out).write_text(text)
        print('wrote', args.out)
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
