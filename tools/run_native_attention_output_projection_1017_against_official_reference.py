#!/usr/bin/env python3
"""Validate the Flash-1017 attention output projection against its 1017 fixture.

The production pre_woa primitive (MLX) is inserted between the inverse RoPE and the
already validated native grouped wo_a / FP8 wo_b path.  The 1017 fixture's pre_woa
stage is bit-exact; the projection stages keep the original predeclared tolerances.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    if os.environ.get('DS41F_CANDIDATE_GATE') == '1':
        sys.path.append(str(ROOT))
    else:
        sys.path.insert(0, str(ROOT))

import ds41f_mlx  # noqa: E402
import sysconfig  # noqa: E402

_origin = Path(ds41f_mlx.__file__).resolve()
_site = Path(sysconfig.get_paths()['purelib']).resolve()
if os.environ.get('DS41F_CANDIDATE_GATE') == '1' and not _origin.is_relative_to(_site):
    raise SystemExit(f'projection gate loaded ds41f_mlx from {_origin}, not {_site}')

from ds41f_mlx.native_prefill import (  # noqa: E402
    DS4_AUTHORITY_REMOTE,
    DS4_AUTHORITY_SHA,
    compile_native_prefill_library,
    load_native_prefill_library,
)
from tools.run_official_attention_output_projection_fixture import (  # noqa: E402
    BLOCK,
    DIM,
    GROUPS,
    O_RANK,
    WOAIN,
    WOAOUT,
    bf16_to_f32,
    deq_weight_bf16,
    digest,
    f32_to_bf16_rne,
    inv_rot,
    mmap,
)

DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
REF = 'docs/semantic-edition/fixtures/attention-output-projection-1017-official-reference-fixture.json'


def cmp(a, e, tol):
    a = np.ascontiguousarray(a, dtype=np.uint16)
    e = np.ascontiguousarray(e, dtype=np.uint16)
    d = np.abs(a.astype(np.int32) - e.astype(np.int32))
    m = int(d.max()) if d.size else 0
    return {
        'shape_matches': list(a.shape) == list(e.shape),
        'bit_exact': digest(a) == digest(e),
        'mismatch_count': int(np.count_nonzero(d)),
        'max_bf16_ulp_error': m,
        'max_bf16_ulp_lte': int(tol),
        'within_tolerance': m <= int(tol),
        'native_sha256': digest(a),
        'reference_sha256': digest(e),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=os.environ.get('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT))
    parser.add_argument('--reference', default=REF)
    parser.add_argument('--native-out-dir', default='artifacts/attention-output-projection-1017-native')
    parser.add_argument('--out', default='artifacts/native-attention-output-projection-1017-official-reference-validation.json')
    args = parser.parse_args()

    fixture_path = Path(args.reference)
    fixture_bytes = fixture_path.read_bytes()
    ref = json.loads(fixture_bytes)
    expected = ref['expected']
    checkpoint = Path(args.checkpoint)
    shard = checkpoint / 'model-00003-of-00048.safetensors'
    o = np.asarray(expected['sparse_attn_input_bf16_uint16'], np.uint16)
    grouped_in = np.asarray(expected['grouped_reshape_bf16_uint16'], np.uint16)
    expected_pre = np.asarray(expected['pre_woa_output_bf16_uint16'], np.uint16)
    inverse_expected = np.asarray(expected['inverse_rotary_output_bf16_uint16'], np.uint16)
    fixture_input_consistent = bool(np.array_equal(
        grouped_in, inverse_expected.reshape(1, inverse_expected.shape[1], GROUPS, WOAIN)))

    # Production primitive, then the native projection path.
    import mlx.core as mx
    from ds41f_mlx.model_execution.activation import quantize_pre_woa

    native = load_native_prefill_library(compile_native_prefill_library(Path(args.native_out_dir)))
    woa = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_a.weight', np.uint8, (WOAOUT, WOAIN)))
    woas = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_a.scale', np.uint8, (WOAOUT // BLOCK, WOAIN // BLOCK)))
    woa_bf16 = deq_weight_bf16(woa, woas)
    wob = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_b.weight', np.uint8, (DIM, WOAOUT)))
    wobs = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_b.scale', np.uint8, (DIM // BLOCK, WOAOUT // BLOCK)))

    token = mx.array(bf16_to_f32(grouped_in)).astype(mx.bfloat16)
    actual_pre = f32_to_bf16_rne(np.asarray(quantize_pre_woa(token).astype(mx.float32))).reshape(grouped_in.shape)

    woa_parts = []
    linear = []
    sequence = grouped_in.shape[1]
    for g in range(GROUPS):
        xg = np.ascontiguousarray(actual_pre[:, :, g, :].reshape(sequence, WOAIN))
        wg = np.ascontiguousarray(woa_bf16[g * O_RANK:(g + 1) * O_RANK, :])
        outg, record = native.official_bf16_linear_f32(xg, wg)
        linear.append(record)
        woa_parts.append(outg.astype(np.float32))
    woa_f32 = np.stack(woa_parts, axis=1).reshape(sequence, GROUPS, O_RANK)[None, :, :, :]
    woa_out = f32_to_bf16_rne(woa_f32)
    flat = woa_out.reshape(1, sequence, WOAOUT)
    final_flat, wob_record = native.official_fp8_linear_bf16(
        flat.reshape(sequence, WOAOUT), wob, wobs, BLOCK)
    final = final_flat.reshape(1, sequence, DIM)

    tolerance = ref['operation_contract']['predeclared_tolerance']
    comparisons = {
        'fixture_input_boundary': {
            'input_boundary': 'inverse_rotary_output',
            'grouped_reshape_consistent': fixture_input_consistent,
            'note': 'the candidate inverse RoPE is outside this gate; the fixture input is the official inverse-RoPE output',
        },
        'pre_woa_output': cmp(actual_pre, expected_pre, tolerance['pre_woa_max_bf16_ulp_lte']),
        'grouped_wo_a_output': cmp(woa_out, np.asarray(expected['grouped_wo_a_output_bf16_uint16'], np.uint16),
                                  tolerance['intermediate_max_bf16_ulp_lte']),
        'flattened_wo_a_output': cmp(flat, np.asarray(expected['flattened_wo_a_output_bf16_uint16'], np.uint16),
                                    tolerance['intermediate_max_bf16_ulp_lte']),
        'final_wo_b_output': cmp(final, np.asarray(expected['final_wo_b_output_bf16_uint16'], np.uint16),
                                tolerance['final_max_bf16_ulp_lte']),
    }
    gates = {
        'fixture_input_boundary_consistent': fixture_input_consistent,
        'pre_woa_bit_exact': comparisons['pre_woa_output']['bit_exact'],
        'grouped_wo_a_validated': comparisons['grouped_wo_a_output']['within_tolerance'],
        'wo_b_validated': comparisons['final_wo_b_output']['within_tolerance'],
        'native_metal_executed_where_applicable': all(r.get('metal_enabled') is True for r in linear + [wob_record]),
        'explicit_stop_before_block_hc': True,
    }
    record = {
        'schema': 'ds41f.native-attention-output-projection-1017-official-reference-validation.v1',
        'classification': 'official_reference_derived_native_validation',
        'not_omlx_derived': True,
        'purpose': 'validate the Flash-1017 attention output projection from the official inverse-RoPE output with the production pre_woa primitive and the native grouped wo_a / FP8 wo_b path',
        'checkpoint': str(checkpoint),
        'reference_fixture': args.reference,
        'import_origin': str(_origin),
        'import_site': str(_site),
        'fixture': str(fixture_path.resolve()),
        'fixture_sha256': hashlib.sha256(fixture_bytes).hexdigest(),
        'official_reference': ref['official_reference'],
        'operation_contract': ref['operation_contract'],
        'native_version': native.version(),
        'ds4_authority': {'remote': DS4_AUTHORITY_REMOTE, 'commit': DS4_AUTHORITY_SHA},
        'comparison': comparisons,
        'gates': gates,
        'non_claims': ref['non_claims'] + ['does not execute oMLX', 'does not validate Block or HC integration', 'does not execute or validate the candidate inverse RoPE'],
        'ok': all(gates.values()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(out)
    return 0 if record['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
