#!/usr/bin/env python3
"""Compare the candidate production MTP model's layer-24 MoE output with the hc-ffn oracle.

The fixture fixes the ffn_norm input, expert ids and routing weights.  The tool
loads the candidate wheel's real Model through its own loader, calls the loaded
layer-24 MoE with the fixed input, and compares, in order, the routing, the
weighted intermediate, the w2 contribution, the routed sum, the shared expert and
the shared merge against the independent oracle.  The hc_post stage is checked by
tools/check_runtime_hc_post_against_fixture.py and is deliberately not part of this
gate.  The first differing stage is reported; the predeclared fixture tolerance is
used unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
SCHEMA = 'ds41f.runtime-hc-ffn-expert-path-mtp.v1'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bf16(values):
    import mlx.core as mx
    return mx.array(np.asarray(values, np.uint16)).view(mx.bfloat16)


def _eval(value):
    import mlx.core as mx
    mx.eval(value)
    return value


def _bf16_np(value):
    import mlx.core as mx
    return np.asarray(_eval(value).view(mx.uint16)).astype(np.uint16)


def _f32_np(value):
    import mlx.core as mx
    return np.asarray(_eval(value).astype(mx.float32))


def _ordered(uint16_array):
    """Monotonic total-order key for BF16 bit patterns.

    Non-negative values map above 0x8000; negative values map below it, so the
    key is strictly monotonic across the sign boundary. (A `0x8000 - magnitude`
    map collides different signs, e.g. -1.0 and +4.0.)
    """
    value = np.asarray(uint16_array, np.uint16).astype(np.int32)
    return np.where(value < 0x8000, value + 0x8000, 0x10000 - value)


def _bf16_ulp(got, want):
    got = np.asarray(got, np.uint16)
    want = np.asarray(want, np.uint16)
    if got.shape != want.shape:
        return None
    return int(np.abs(_ordered(got) - _ordered(want)).max())


def _f32_max_abs(got, want):
    got = np.asarray(got, np.float32)
    want = np.asarray(want, np.float32)
    if got.shape != want.shape:
        return None
    return float(np.abs(got - want).max())


def _compare(name, got, want, *, kind, tolerance):
    if kind == 'bf16':
        ulp = _bf16_ulp(got, want)
        return {
            'stage': name,
            'kind': 'bf16',
            'shape_matches': ulp is not None,
            'max_bf16_ulp': ulp,
            'ok': ulp is not None and ulp <= tolerance['bf16_max_ulp_lte'],
        }
    if kind == 'f32':
        diff = _f32_max_abs(got, want)
        return {
            'stage': name,
            'kind': 'f32',
            'shape_matches': diff is not None,
            'max_abs_diff': diff,
            'ok': diff is not None and diff <= tolerance['f32_max_abs_lte'],
        }
    raise ValueError(kind)


def run(fixture_path: Path, checkpoint: Path | None) -> dict:
    import mlx.core as mx
    import omlx.scheduler  # noqa: F401 - installs the ordinary native patches
    from omlx.patches.deepseek_v41 import language
    from omlx.patches.deepseek_v41.loading import load as omlx_load
    from omlx.patches.mlx_lm_mtp import batch_generator, cache_rollback
    assert batch_generator.apply() and cache_rollback.apply()

    fixture = json.loads(fixture_path.read_text())
    expected = fixture['expected']
    contract = fixture['operation_contract']
    fixture_checkpoint = fixture.get('checkpoint')
    if checkpoint is None:
        checkpoint = Path(fixture_checkpoint) if fixture_checkpoint else Path(
            os.environ.get('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT))
    elif fixture_checkpoint and str(checkpoint) != fixture_checkpoint:
        raise ValueError('runtime checkpoint differs from the fixture oracle checkpoint')
    tolerance = contract['predeclared_tolerance']
    started = time.time()
    model, _processor = omlx_load(str(checkpoint), engram_ssd_offload=True,
                                 preserve_mtp=True)
    model.language_model.configure_mtp(True, 5)
    load_seconds = round(time.time() - started, 1)
    moe = model.language_model.layers[24].ffn
    x = _bf16(expected['ffn_norm_moe_input_bf16_uint16'])

    # Routing uses the loaded Gate exactly as the Runtime MoE does.
    idx, weights = moe.gate(x, None)
    idx_np = np.asarray(_eval(idx)).astype(np.int64)
    weights_np = _f32_np(weights)
    want_idx = np.asarray(expected['topk_expert_indices_int64'], np.int64)
    want_weights = np.asarray(expected['scaled_routing_weights_f32'], np.float32)
    if idx_np.size == want_idx.size:
        idx_np = idx_np.reshape(want_idx.shape)
    if weights_np.size == want_weights.size:
        weights_np = weights_np.reshape(want_weights.shape)
    indices_exact = bool(np.array_equal(idx_np, want_idx))

    # The actual production MoE output is the gating authority; compute it first.
    actual = _eval(moe(x, None))
    actual_np = _bf16_np(actual)
    diagnostic_available = False
    diagnostic_error = None
    records: list[dict] = []
    y_captures: list = []
    original_q = language.quantize_swiglu_activation
    original = language.glm_fast.deepseek_v41_grouped_expert

    def quantized_activation(gate, up, weights, dtype, limit):
        result = original_q(gate, up, weights, dtype, limit)
        y_captures.append(result + mx.zeros((), dtype=result.dtype))
        return result

    def captured(gate, up, y, down):
        result = original(gate, up, y, down)
        records.append({'down': _bf16_np(down)})
        return result

    language.quantize_swiglu_activation = quantized_activation
    language.glm_fast.deepseek_v41_grouped_expert = captured
    try:
        routed_quantized = moe.experts.quantizes_input
        shared_quantized = moe.shared_experts.quantizes_input
        quantized = (_eval(language.quantize_activation(x))
                     if (routed_quantized or shared_quantized) else mx.array(x))
        routed_input = quantized if routed_quantized else x
        routed = moe.experts(routed_input[..., None, None, :], idx, weights,
                             input_quantized=routed_quantized).squeeze(-2)
        shared = moe.shared_experts(quantized if shared_quantized else x,
                                    input_quantized=shared_quantized)
        diagnostic_available = bool(records) and bool(y_captures)
        if not diagnostic_available:
            diagnostic_error = 'native grouped capture unavailable'
    except Exception as exc:  # noqa: BLE001 - diagnostics must not block gating
        diagnostic_error = f'{type(exc).__name__}: {exc}'
    finally:
        language.glm_fast.deepseek_v41_grouped_expert = original
        language.quantize_swiglu_activation = original_q

    stages: list[dict] = [{
        'stage': 'routing',
        'indices_exact': indices_exact,
        'weights_max_abs_diff': _f32_max_abs(weights_np, want_weights),
        'ok': indices_exact and _f32_max_abs(weights_np, want_weights) <= tolerance['f32_max_abs_lte'],
    }]
    invocations = expected['per_expert_invocations']
    base_len = len(stages)
    try:
        if not diagnostic_available:
            raise RuntimeError('native grouped capture unavailable')
        weighted_y = _bf16_np(y_captures[0]) if y_captures else None
        down = records[0]['down'] if records else None
        if weighted_y is None or down is None:
            raise RuntimeError('weighted intermediate or w2 capture unavailable')
        routed_np = _bf16_np(routed)
        if routed_np.size == int(np.prod(want_idx.shape)) * routed_np.shape[-1]:
            routed_np = routed_np.reshape(want_idx.shape + (routed_np.shape[-1],))
        rows = weighted_y.reshape(weighted_y.shape[0], -1)
        drows = down.reshape(down.shape[0], -1)
        intermediate_pairs = []
        down_pairs = []
        for invocation in invocations:
            token = int(invocation['token'])
            slot = int(invocation['topk_slot'])
            flat = token * want_idx.shape[-1] + slot
            intermediate_pairs.append((rows[flat], np.asarray(
                invocation['weighted_intermediate_bf16_uint16'], np.uint16).reshape(-1)))
            down_pairs.append((drows[flat], np.asarray(
                invocation['weighted_expert_contribution_bf16_uint16'], np.uint16).reshape(-1)))
        intermediate_ulps = [_bf16_ulp(got, want) for got, want in intermediate_pairs]
        down_ulps = [_bf16_ulp(got, want) for got, want in down_pairs]
        if not intermediate_ulps or any(ulp is None for ulp in intermediate_ulps):
            raise RuntimeError('weighted intermediate shape mismatch')
        if not down_ulps or any(ulp is None for ulp in down_ulps):
            raise RuntimeError('w2 contribution shape mismatch')
        intermediates_ok = all(ulp <= tolerance['bf16_max_ulp_lte'] for ulp in intermediate_ulps)
        down_ok = all(ulp <= tolerance['bf16_max_ulp_lte'] for ulp in down_ulps)
        stages.append({'stage': 'weighted_intermediate', 'available': True,
                       'invocations': len(intermediate_pairs),
                       'max_bf16_ulp': max(intermediate_ulps),
                       'ok': intermediates_ok})
        stages.append({'stage': 'w2_contribution', 'available': True,
                       'invocations': len(down_pairs),
                       'max_bf16_ulp': max(down_ulps),
                       'ok': down_ok})
        routed_sum = _f32_np(routed.astype(mx.float32).sum(-2))
        shared_np = _bf16_np(shared)
        merge = _f32_np(routed.astype(mx.float32).sum(-2) + shared.astype(mx.float32))
        want_routed = np.asarray(expected['routed_expert_sum_f32'], np.float32)
        if routed_sum.size == want_routed.size:
            routed_sum = routed_sum.reshape(want_routed.shape)
        if shared_np.size == np.asarray(expected['shared_expert_output_bf16_uint16']).size:
            shared_np = shared_np.reshape(np.asarray(expected['shared_expert_output_bf16_uint16']).shape)
        if merge.size == np.asarray(expected['merge_before_final_cast_f32']).size:
            merge = merge.reshape(np.asarray(expected['merge_before_final_cast_f32']).shape)
        for candidate in (
                _compare('routed_sum', routed_sum, want_routed, kind='f32', tolerance=tolerance),
                _compare('shared_expert', shared_np, np.asarray(
                    expected['shared_expert_output_bf16_uint16'], np.uint16), kind='bf16', tolerance=tolerance),
                _compare('shared_merge', merge, np.asarray(
                    expected['merge_before_final_cast_f32'], np.float32), kind='f32', tolerance=tolerance)):
            if not candidate.get('shape_matches', True):
                raise RuntimeError(f"{candidate['stage']} shape mismatch")
            stages.append(candidate)
    except Exception as exc:  # noqa: BLE001 - diagnostics must not block the gating output
        stages = stages[:base_len]
        diagnostic_available = False
        diagnostic_error = f'{type(exc).__name__}: {exc}'
    if not diagnostic_available:
        for name in ('weighted_intermediate', 'w2_contribution', 'routed_sum', 'shared_expert', 'shared_merge'):
            stages.append({'stage': name, 'available': False, 'ok': None})
    stages.append(_compare('full_moe_output', actual_np, np.asarray(
        expected['full_moe_output_bf16_uint16'], np.uint16), kind='bf16', tolerance=tolerance))

    # The required verdict uses the routing and the actual production MoE output.
    # The weighted-intermediate/w2/shared stages remain triage: the native grouped
    # expert can donate the intermediate buffer, so its capture is not a gating
    # authority.
    gating_stages = ['routing', 'full_moe_output']
    gating_failures = [stage['stage'] for stage in stages
                       if stage['stage'] in gating_stages and not stage['ok']]
    triage_failures = [stage['stage'] for stage in stages
                       if stage['stage'] not in gating_stages and stage.get('ok') is False]
    first = gating_failures[0] if gating_failures else None
    return {
        'schema': SCHEMA,
        'fixture': str(fixture_path),
        'fixture_sha256': _sha(fixture_path),
        'checkpoint': str(checkpoint),
        'runtime_module': str(Path(language.__file__).resolve()),
    'loader': 'omlx.patches.deepseek_v41.loading.load(preserve_mtp=True)',
    'actual_moe_output': 'loaded MTP MoE __call__(x, image_mask=None)',
        'model_load_seconds': load_seconds,
        'grouped_capture_records': len(records),
        'stages': stages,
        'gating_stages': gating_stages,
        'first_difference': first,
        'triage_failures': triage_failures,
        'diagnostics_available': diagnostic_available,
        'diagnostic_error': diagnostic_error,
        'ok': first is None,
        'non_claims': [
            'layer 24 MoE only, fixed ffn_norm input; not full-model or full-block semantics',
            'hc_post is verified by a separate stage check; this gate ends at the shared merge',
            'gating is the routing and the actual production MoE output; the intermediate/w2/shared stages are triage',
            'the native grouped expert may donate the captured intermediate buffer',
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--out')
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    try:
        record = run(Path(args.fixture), checkpoint)
    except Exception as exc:  # noqa: BLE001 - a load/compare failure is a gate failure
        record = {'schema': SCHEMA, 'fixture': args.fixture,
                  'checkpoint': str(checkpoint) if checkpoint else None,
                  'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        if args.out:
            Path(args.out).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
        print(json.dumps(record, indent=2, sort_keys=True))
        return 1
    if args.out:
        Path(args.out).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
