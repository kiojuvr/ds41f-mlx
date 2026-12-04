#!/usr/bin/env python3
"""Compare the candidate runtime's hc_post stage with an official fixture.

The fixture supplies the fixed full-MoE output and residual, and the fixture's
ffn_post/ffn_comb. Run with the candidate interpreter; the candidate wheel's real
hc_post is called and compared bit-for-bit with the fixture's expected x_after_ffn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _bf16(values):
    import mlx.core as mx
    return mx.array(np.asarray(values, np.uint16)).view(mx.bfloat16)


def _ordered(uint16_array):
    """Monotonic total-order key for BF16 bit patterns.

    Non-negative values map above 0x8000; negative values map below it, so the
    key is strictly monotonic across the sign boundary. (A `0x8000 - magnitude`
    map collides different signs, e.g. -1.0 and +4.0.)
    """
    value = np.asarray(uint16_array, np.uint16).astype(np.int32)
    return np.where(value < 0x8000, value + 0x8000, 0x10000 - value)


def run(fixture_path: Path) -> dict:
    import mlx.core as mx
    from ds41f_mlx.model_execution.language import hc_post

    fixture = json.loads(fixture_path.read_text())
    expected = fixture['expected']
    x = _bf16(expected['full_moe_output_bf16_uint16'])
    residual = _bf16(expected['boundary6b_x_after_attn_bf16_uint16'])
    post = mx.array(np.asarray(expected['ffn_post_f32'], np.float32))
    comb = mx.array(np.asarray(expected['ffn_comb_f32'], np.float32))
    out = hc_post(x, residual, post, comb)
    mx.eval(out)
    got = np.asarray(out.view(mx.uint16)).astype(np.uint16)
    want = np.asarray(expected['x_after_ffn_bf16_uint16'], np.uint16)
    exact = bool(np.array_equal(got, want))
    max_ulp = int(np.abs(_ordered(got) - _ordered(want)).max()) if got.shape == want.shape else None
    return {
        'schema': 'ds41f.runtime-hc-post-check.v1',
        'fixture': str(fixture_path),
        'fixture_sha256': hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
        'runtime_module': str(Path(__import__('ds41f_mlx').__file__).resolve()),
        'stage': 'hc_post',
        'expected_x_after_ffn_sha256': hashlib.sha256(want.tobytes()).hexdigest(),
        'actual_x_after_ffn_sha256': hashlib.sha256(got.tobytes()).hexdigest(),
        'bit_exact': exact,
        'max_bf16_ulp': max_ulp,
        'ok': exact,
        'non_claims': [
            'hc_post stage only; earlier MoE Expert stages are not exercised',
            'uses the fixture full-MoE output and residual as fixed inputs',
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', required=True)
    parser.add_argument('--out')
    args = parser.parse_args()
    record = run(Path(args.fixture))
    if args.out:
        Path(args.out).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
