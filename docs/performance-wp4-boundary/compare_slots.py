"""Diff two per-slot dumps produced by cone_run.py --dump-slots.

Prints every differing layer/slot/ring with its shape and dtype, so the cone-vs-ordinary
state difference can be re-derived from the tracked driver.
"""
from __future__ import annotations

import argparse
import json


def load(path: str) -> dict:
    d = json.load(open(path))
    return {(s.get('kind'), s.get('layer', s.get('ring')), s.get('slot')): s
            for s in d['slots']}


def key_name(key) -> str:
    kind, index, slot = key
    if kind == 'ring':
        return f'ring {index}'
    return f'layer {index} slot {slot}'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ordinary')
    ap.add_argument('cone')
    args = ap.parse_args()
    a, b = load(args.ordinary), load(args.cone)

    missing = sorted(set(a) - set(b), key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2]))
    extra = sorted(set(b) - set(a), key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2]))
    symmetric_difference = bool(missing or extra)
    if missing:
        print(f'{len(missing)} slots only in the ordinary dump:')
        for key in missing:
            print(f'  {key_name(key)}')
    if extra:
        print(f'{len(extra)} slots only in the cone dump:')
        for key in extra:
            print(f'  {key_name(key)}')

    # Scan the union so a slot that exists on one side only is counted as a
    # difference instead of being silently ignored (or raising).
    keys = sorted(set(a) | set(b), key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2]))
    diffs = []
    for key in keys:
        x, y = a.get(key), b.get(key)
        if x is None or y is None:
            diffs.append((key, 'only-one-side'))
            continue
        same = (x.get('none') == y.get('none') and x.get('shape') == y.get('shape')
                and x.get('dtype') == y.get('dtype') and x.get('sha256') == y.get('sha256'))
        if not same:
            diffs.append((key, 'value'))
    print(f'{len(diffs)} of {len(keys)} union slots differ'
          + (' (slot sets differ: comparison incomplete)' if symmetric_difference else ''))
    for key, why in diffs:
        x, y = a.get(key), b.get(key)
        print(f"  {key_name(key)} [{why}]: shape={x.get('shape') if x else None}"
              f"/{y.get('shape') if y else None} dtype={x.get('dtype') if x else None}"
              f"/{y.get('dtype') if y else None} ordinary={str(x.get('sha256'))[:12] if x else '-'}"
              f" cone={str(y.get('sha256'))[:12] if y else '-'}")
    return 2 if symmetric_difference else 0


if __name__ == '__main__':
    raise SystemExit(main())
