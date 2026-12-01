"""Compare cone_ab.py condition dumps on matched inputs.

Rows from different conditions are comparable only when their prepared prompt
token ids are identical, so every comparison here is keyed on input_sha256.
"""
from __future__ import annotations

import argparse
import json
import statistics


def load(path: str) -> dict:
    d = json.load(open(path))
    return {r['input_sha256']: r for r in d['rows'] if r.get('status') == 200}


def diff_positions(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('current')
    ap.add_argument('reserved_ordinary')
    ap.add_argument('reserved_cone')
    args = ap.parse_args()
    a, b, c = load(args.current), load(args.reserved_ordinary), load(args.reserved_cone)

    shared = sorted(set(a) & set(b) & set(c))
    print(f'matched inputs: {len(shared)} of {len(a)}/{len(b)}/{len(c)} rows per condition')
    for key in shared:
        short = key[:12]
        print(f'  input {short}: prefill '
              + ', '.join(f'{name}={rows[key]["prefill_proxy_s"]}'
                          for name, rows in (('current', a), ('res-ord', b), ('res-cone', c))))
        for name, x, y in (('current vs res-ord', a[key], b[key]),
                           ('res-ord vs res-cone', b[key], c[key])):
            positions = diff_positions(x['canonical'], y['canonical'])
            print(f'    {name}: identical={not positions}'
                  + (f' first_diff={positions[0]} positions={positions}' if positions else ''))

    def median(rows, key='prefill_proxy_s'):
        return round(statistics.median(rows[k][key] for k in shared), 3) if shared else None
    print('matched-input medians: current', median(a), 'res-ord', median(b), 'res-cone', median(c))
    if shared:
        base, mid, top = median(a), median(b), median(c)
        print(f'  tail reservation: {100.0 * (mid - base) / base:+.2f} %')
        print(f'  cone vs reserved-ordinary: {100.0 * (top - mid) / mid:+.2f} %')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
