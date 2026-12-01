"""Compare cone_ab.py condition dumps on matched inputs.

Rows from different conditions are comparable only when their prepared prompt
token ids are identical, so every comparison here is keyed on input_sha256. The
three files are also checked to be the three expected conditions, because passing
one condition three times would otherwise print a plausible "cone change +0.00 %".
"""
from __future__ import annotations

import argparse
import json
import statistics

EXPECTED = (('current', 'current'), ('reserved_ordinary', 'reserved-ordinary'),
            ('reserved_cone', 'reserved-cone'))


def load(path: str, expected_condition: str) -> dict:
    d = json.load(open(path))
    condition = d.get('condition')
    if condition != expected_condition:
        raise SystemExit(f'{path}: condition={condition!r}, expected {expected_condition!r}; '
                         'refusing to compare')
    return {r['input_sha256']: r for r in d['rows'] if r.get('status') == 200}


def diff_positions(a, b):
    """Full-sequence comparison: a truncated tail counts as a difference.

    zip() would stop at the shorter sequence, so an arm that hit EOS early would
    look identical.
    """
    return [i for i in range(max(len(a), len(b)))
            if i >= len(a) or i >= len(b) or a[i] != b[i]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('current')
    ap.add_argument('reserved_ordinary')
    ap.add_argument('reserved_cone')
    args = ap.parse_args()
    a = load(args.current, 'current')
    b = load(args.reserved_ordinary, 'reserved-ordinary')
    c = load(args.reserved_cone, 'reserved-cone')

    shared = sorted(set(a) & set(b) & set(c))
    print(f'matched inputs: {len(shared)} of {len(a)}/{len(b)}/{len(c)} rows per condition')
    if not shared:
        print('no input appears in all three conditions; nothing comparable')
        return 2
    for key in shared:
        print(f'  input {key[:12]}: prefill '
              + ', '.join(f'{name}={rows[key]["prefill_proxy_s"]}'
                          for name, rows in (('current', a), ('res-ord', b), ('res-cone', c))))
        for name, x, y in (('current vs res-ord', a[key], b[key]),
                           ('res-ord vs res-cone', b[key], c[key])):
            positions = diff_positions(x['canonical'], y['canonical'])
            detail = (f' first_diff={positions[0]} positions={positions}' if positions else '')
            lengths = (f' lengths={len(x["canonical"])}/{len(y["canonical"])}'
                       if len(x['canonical']) != len(y['canonical']) else '')
            print(f'    {name}: identical={not positions}{lengths}{detail}')

    def median(rows):
        return round(statistics.median(rows[k]['prefill_proxy_s'] for k in shared), 3)
    base, mid, top = median(a), median(b), median(c)
    print(f'matched-input medians: current {base} res-ord {mid} res-cone {top}')
    print(f'  tail reservation: {100.0 * (mid - base) / base:+.2f} %')
    print(f'  cone vs reserved-ordinary: {100.0 * (top - mid) / mid:+.2f} %')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
