#!/usr/bin/env python3
"""Leaf check for the WP-V1 few-row BF16 head overlay.

Compares the installed (pre-overlay) `omlx.patches.deepseek_v41.head` with the
overlaid candidate on the two properties WP-V1 claims:

  * the applicability predicate is unchanged: 1-5 rows, BF16, width%4, width>=256,
    rows>=4096, GPU, x.shape[-1]==width select the Metal kernel; everything else
    keeps the installed FP32 matmul fallback;
  * for 1-5 rows the kernel output is bit-identical to the installed per-query
    kernel, because each query keeps the same dot/reduction order and only the
    weight load is shared.

Run inside the candidate payload (the venv whose `omlx` carries the overlay):

    /tmp/wpv1/venv/bin/python -I head_leaf_check.py \
        --installed-head /Volumes/SDXC-512/ds41f-1017/lib/python3.13/\
site-packages/omlx/patches/deepseek_v41/head.py \
        --output head-leaf.json

`--installed-head` must be the admitted payload's file (it is read, never
written). The real checkpoint head weight is used for the bit-identity checks;
guarded cases use small synthetic weights.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

DEFAULT_HEAD_SHARD = ('/Volumes/KIOXIA-PRO-2/models/deepseek-ai/'
                      'DeepSeek-V4.1-Flash-1017/model-00043-of-00048.safetensors')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def instrument(module, hits):
    """Record whether project_logits entered the Metal kernel for one call."""

    original = module._kernel

    def factory(*args, **kwargs):
        hits.append(True)
        return original(*args, **kwargs)

    module._kernel = factory
    return lambda: setattr(module, '_kernel', original)


def exact(a, b):
    import mlx.core as mx
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(mx.array_equal(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--installed-head', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--head-shard', default=DEFAULT_HEAD_SHARD)
    parser.add_argument('--head-key', default='head.weight')
    args = parser.parse_args()

    import mlx.core as mx

    if not mx.metal.is_available():
        print('no Metal device; the overlay contract requires a GPU', file=sys.stderr)
        return 2

    # The candidate is the installed `omlx` package of this environment; the
    # control is the admitted payload's file. Run this script in the candidate
    # environment, never in the admitted one.
    from omlx.patches.deepseek_v41 import head as candidate_module
    control_module = load_module(args.installed_head, 'wpv1_installed_head')

    report = dict(
        schema='ds41f.wpv1.head-leaf.v1',
        candidate=dict(path=str(Path(candidate_module.__file__)),
                       sha256=sha256(candidate_module.__file__)),
        control=dict(path=str(args.installed_head),
                     sha256=sha256(args.installed_head)),
        cases=[], bit_identity=[], row_independence=[], guards=[],
        ok=True,
    )

    def record_case(kind, rows, width, expect_kernel, weight_rows=None,
                    dtype='bfloat16', cpu=False, x_width=None, label=''):
        if weight_rows is None:
            weight_rows = 4096
        dtype_obj = dict(bfloat16=mx.bfloat16, float16=mx.float16,
                         float32=mx.float32)[dtype]
        weight = mx.zeros((weight_rows, width), dtype=dtype_obj)
        x = mx.zeros((rows, x_width if x_width is not None else width),
                     dtype=mx.bfloat16)
        row = dict(kind=kind, label=label or kind, rows=rows, width=width,
                   weight_rows=weight_rows, weight_dtype=dtype, cpu=cpu,
                   x_last_dim=x.shape[-1], expect_kernel=expect_kernel)
        if cpu:
            previous = mx.default_device()
            mx.set_default_device(mx.cpu)
        try:
            outcomes = {}
            for name, module in (('control', control_module),
                                 ('candidate', candidate_module)):
                hits = []
                restore = instrument(module, hits)
                try:
                    out = module.project_logits(x, weight)
                    mx.eval(out)
                finally:
                    restore()
                outcomes[name] = bool(hits)
        finally:
            if cpu:
                mx.set_default_device(previous)
        row['control_kernel'] = outcomes['control']
        row['candidate_kernel'] = outcomes['candidate']
        row['parity'] = outcomes['control'] == outcomes['candidate']
        row['matches_expectation'] = (outcomes['control'] == expect_kernel
                                      and outcomes['candidate'] == expect_kernel)
        if not (row['parity'] and row['matches_expectation']):
            report['ok'] = False
        report['guards'].append(row)

    # --- predicate parity across the installed contract ---------------------
    for rows in (1, 2, 3, 4, 5):
        record_case('kernel-band', rows, 5120, True, weight_rows=4096,
                    label=f'{rows}-row BF16 5120-wide')
    for rows in (6, 8):
        record_case('fallback-rows', rows, 5120, False, weight_rows=4096,
                    label=f'{rows}-row must keep matmul fallback')
    record_case('fallback-rows', 0, 5120, False, weight_rows=4096,
                label='zero rows must keep matmul fallback')
    record_case('fallback-dtype', 2, 5120, False, weight_rows=4096,
                dtype='float16', label='non-BF16 weight')
    record_case('fallback-width-mod4', 2, 258, False, weight_rows=4096,
                label='width not divisible by 4')
    record_case('fallback-width-small', 2, 128, False, weight_rows=4096,
                label='width below 256')
    record_case('fallback-weight-rows', 2, 256, False, weight_rows=1024,
                label='weight rows below 4096')
    record_case('fallback-cpu', 2, 5120, False, weight_rows=4096, cpu=True,
                label='CPU default device')

    # --- bit identity on the real checkpoint head weight --------------------
    tensors = mx.load(args.head_shard)
    weight = tensors.pop(args.head_key)
    del tensors
    mx.eval(weight)
    if weight.shape != (129280, 5120) or weight.dtype != mx.bfloat16:
        print(f'unexpected head weight {weight.shape} {weight.dtype}', file=sys.stderr)
        return 2
    report['head_weight'] = dict(shard=args.head_shard, key=args.head_key,
                                 shape=list(weight.shape), dtype=str(weight.dtype))
    mx.random.seed(20261202)
    flat = mx.random.normal((5, 5120)).astype(mx.bfloat16)
    mx.eval(flat)
    for rows in (1, 2, 3, 4, 5):
        x = flat[:rows]
        out_control = control_module.project_logits(x, weight)
        out_candidate = candidate_module.project_logits(x, weight)
        mx.eval(out_control, out_candidate)
        same = exact(out_control, out_candidate)
        max_abs = float(mx.max(mx.abs(out_control - out_candidate)).item())
        report['bit_identity'].append(dict(rows=rows, rows_out=list(out_candidate.shape),
                                           dtype=str(out_candidate.dtype),
                                           bit_identical=same, max_abs_error=max_abs))
        if not same:
            report['ok'] = False

    # Rows must not depend on the query count: a row from a 5-row call equals
    # the same row projected alone, in both modules.
    five = candidate_module.project_logits(flat, weight)
    mx.eval(five)
    singles_c = [candidate_module.project_logits(flat[i:i + 1], weight)
                 for i in range(5)]
    singles_o = [control_module.project_logits(flat[i:i + 1], weight)
                 for i in range(5)]
    mx.eval(*singles_c, *singles_o)
    for i in range(5):
        row_c = exact(five[i:i + 1], singles_c[i])
        row_o = exact(five[i:i + 1], singles_o[i])
        report['row_independence'].append(dict(row=i, candidate_row_equal=row_c,
                                               control_row_equal=row_o))
        if not (row_c and row_o):
            report['ok'] = False

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('ok', 'candidate', 'control')}, indent=1))
    print(f"cases={len(report['guards'])} bit_identity={len(report['bit_identity'])} "
          f"row_independence={len(report['row_independence'])} ok={report['ok']}")
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
