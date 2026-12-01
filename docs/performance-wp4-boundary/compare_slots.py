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
    if set(a) != set(b):
        print('slot sets differ:', len(a), len(b))
    diffs = []
    for key in sorted(a, key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2])):
        x, y = a[key], b[key]
        same = (x.get('none') == y.get('none') and x.get('shape') == y.get('shape')
                and x.get('dtype') == y.get('dtype') and x.get('sha256') == y.get('sha256'))
        if not same:
            diffs.append(key)
    print(f'{len(diffs)} of {len(a)} slots differ')
    for key in diffs:
        x = a[key]
        print(f"  {key_name(key)}: shape={x.get('shape')} dtype={x.get('dtype')} "
              f"ordinary={str(x.get('sha256'))[:12]} cone={str(b[key].get('sha256'))[:12]}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
