#!/usr/bin/env python3
"""Execute the Flash-1017 Exp(1) sampling-noise gate in the candidate runtime.

The semantic requirement is a positive independent Exp(rate=1) stream suitable for
the official sampling arithmetic, not a PyTorch bit stream. This gate draws from the
candidate MLX runtime, constructs Exp(1) with the source inverse-CDF expression and
checks positivity, moments and key independence.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = 'ds41f.exp1-rng-gate.v1'
SAMPLES = 262144
SEED = 1017


def run(out: str | Path) -> dict[str, Any]:
    import mlx.core as mx
    import numpy as np

    key = mx.random.key(SEED)
    draw_key, next_key = mx.random.split(key, 2)
    uniform = np.asarray(mx.random.uniform(low=2.0 ** -24, high=1.0, shape=(SAMPLES,), key=draw_key))
    noise = -np.log1p(-uniform.astype(np.float64))
    mean = float(noise.mean())
    variance = float(noise.var())
    tolerance = 5.0 / math.sqrt(SAMPLES)
    variance_tolerance = 5.0 * math.sqrt(2.0 / SAMPLES)
    second_uniform = np.asarray(mx.random.uniform(low=2.0 ** -24, high=1.0, shape=(SAMPLES,), key=next_key))
    correlation = float(np.corrcoef(uniform, second_uniform)[0, 1])
    correlation_tolerance = 5.0 / math.sqrt(SAMPLES)
    checks = {
        'samples_finite': bool(np.isfinite(noise).all()),
        'samples_positive': bool((noise > 0).all()),
        'mean_is_one': abs(mean - 1.0) <= tolerance,
        'variance_is_one': abs(variance - 1.0) <= variance_tolerance,
        'independent_streams_uncorrelated': abs(correlation) <= correlation_tolerance,
        'uniform_in_half_open_interval': bool((uniform >= 2.0 ** -24).all() and (uniform < 1.0).all()),
    }
    record = {
        'schema': SCHEMA,
        'ok': all(checks.values()),
        'gate': 'exp1-sampling',
        'checks': checks,
        'statistics': {
            'samples': SAMPLES,
            'mean': mean,
            'variance': variance,
            'mean_tolerance': tolerance,
            'variance_tolerance': variance_tolerance,
            'stream_correlation': correlation,
            'stream_correlation_tolerance': correlation_tolerance,
        },
        'mlx_version': getattr(mx, '__version__', None),
        'gate_scope': 'mlx_exp1_primitive',
        'non_claims': [
            'distributional check of the MLX Exp(1) primitive, not the sampler integration',
            'the candidate sampler path is covered by tests/test_generation_sampler_authority.py',
            'not bit-stream parity with PyTorch exponential_(1)',
            'bounded sample count; not a universal RNG qualification',
        ],
    }
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    try:
        record = run(args.out)
    except Exception as exc:  # noqa: BLE001 - gate failure is a verdict, not a crash
        print(f'FAIL exp1 gate: {exc}')
        return 1
    print(f"PASS exp1 gate: ok={record['ok']} mean={record['statistics']['mean']:.6f} "
          f"variance={record['statistics']['variance']:.6f}")
    return 0 if record['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
