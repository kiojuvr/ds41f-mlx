#!/usr/bin/env python3
"""Generate the Flash-1017 attention-output-projection fixture.

The original-Flash fixture covers inverse RoPE, grouped wo_a and wo_b, but the
1017 reference inserts `act_quant(o, 32, "ue8m0", float32, inplace=True)` between
the inverse RoPE and the grouped wo_a einsum.  This fixture composes the unchanged
original stages with the source-derived pre_woa CPU oracle, so the projection path
has a 1017 reference rather than a delta caveat.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.probe_flash_1017_pre_woa import reference as pre_woa_reference  # noqa: E402
from tools.run_official_attention_output_projection_fixture import (  # noqa: E402
    BLOCK,
    DIM,
    GROUPS,
    O_RANK,
    SP,
    WOAIN,
    WOAOUT,
    bf16_to_f32,
    deq_weight_bf16,
    digest,
    f32_to_bf16_rne,
    fp8_linear,
    grouped_woa,
    inv_rot,
    mmap,
)

DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
MODEL_SHA = 'e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d'
ORIGINAL_MODEL_SHA = '4e9ae23620edc8028ccc5d5fef552ab7fdc7dcd6f79608754fe9f67644056f65'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=os.environ.get('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT))
    parser.add_argument('--sparse', default=SP)
    parser.add_argument('--out', default='docs/semantic-edition/fixtures/attention-output-projection-1017-official-reference-fixture.json')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    sparse = json.loads(Path(args.sparse).read_text())
    o = np.asarray(sparse['expected']['attention_output_bf16_uint16'], np.uint16)
    if o.ndim != 4 or o.dtype != np.uint16:
        raise SystemExit('unexpected sparse-attention attention_output shape/dtype')

    shard = checkpoint / 'model-00003-of-00048.safetensors'
    woa = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_a.weight', np.uint8, (WOAOUT, WOAIN)))
    woas = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_a.scale', np.uint8, (WOAOUT // BLOCK, WOAIN // BLOCK)))
    wob = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_b.weight', np.uint8, (DIM, WOAOUT)))
    wobs = np.ascontiguousarray(mmap(shard, 'layers.0.attn.wo_b.scale', np.uint8, (DIM // BLOCK, WOAOUT // BLOCK)))

    inv = inv_rot(o)
    grouped_in = inv.reshape(1, o.shape[1], GROUPS, WOAIN)
    pre_f32, pre_scale = pre_woa_reference(bf16_to_f32(grouped_in.reshape(-1, WOAIN)))
    pre_woa = f32_to_bf16_rne(pre_f32).reshape(grouped_in.shape)

    woa_bf16 = deq_weight_bf16(woa, woas)
    woa_out, _ = grouped_woa(pre_woa, woa_bf16)
    flat = woa_out.reshape(1, o.shape[1], WOAOUT)
    final = fp8_linear(flat.reshape(o.shape[1], WOAOUT), wob, wobs).reshape(1, o.shape[1], DIM)

    expected = {
        'sparse_attn_input_bf16_uint16': o.tolist(),
        'inverse_rotary_output_bf16_uint16': inv.tolist(),
        'grouped_reshape_bf16_uint16': grouped_in.tolist(),
        'pre_woa_output_bf16_uint16': pre_woa.tolist(),
        'pre_woa_scale_fp32': pre_scale.tolist(),
        'grouped_wo_a_output_bf16_uint16': woa_out.tolist(),
        'flattened_wo_a_output_bf16_uint16': flat.tolist(),
        'final_wo_b_output_bf16_uint16': final.tolist(),
    }
    digests = {f'{key}_sha256': digest(np.asarray(value, dtype=np.uint16 if 'uint16' in key else np.float32))
               for key, value in expected.items()}

    record = {
        'schema': 'ds41f.attention-output-projection-1017-official-reference-fixture.v1',
        'classification': 'official_reference_derived_independent_arithmetic_contract',
        'not_omlx_derived': True,
        'purpose': 'Boundary 4 attention output projection from the official inverse-RoPE output with the Flash-1017 pre_woa act_quant; stop before Block/HC',
        'checkpoint': str(checkpoint),
        'authority': {
            'official_checkpoint_raw_bits': str(checkpoint),
            'official_reference_source': 'inference/model.py',
            'inputs_from_validated_artifacts': [args.sparse],
            'expected_value_provider': 'independent arithmetic over official checkpoint tensors plus the source-derived 1017 pre_woa contract',
        },
        'official_reference': {
            'model_py': {
                'file': 'inference/model.py',
                'file_sha256': MODEL_SHA,
                'functions': [
                    {
                        'name': 'Attention.forward',
                        'source_lines': [766, 791],
                        'reviewed_lines': 'inverse RoPE, pre_woa act_quant, grouped wo_a einsum, wo_b projection',
                    },
                    {
                        'name': 'pre_woa hunk',
                        'source_lines': [784, 790],
                        'reviewed_lines': 'o.view(B,S,8,-1); act_quant(o, 32, ue8m0, float32, True); grouped wo_a einsum',
                    },
                ],
            },
            'lineage': {
                'original_flash_model_py_sha256': ORIGINAL_MODEL_SHA,
                'delta': 'act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True) inserted after the inverse RoPE and before the grouped wo_a einsum',
            },
        },
        'source_tensors': {
            'wo_a.weight': {'name': 'layers.0.attn.wo_a.weight', 'shard': str(shard), 'dtype': 'F8_E4M3', 'shape': [WOAOUT, WOAIN]},
            'wo_a.scale': {'name': 'layers.0.attn.wo_a.scale', 'shard': str(shard), 'dtype': 'F8_E8M0', 'shape': [WOAOUT // BLOCK, WOAIN // BLOCK]},
            'wo_b.weight': {'name': 'layers.0.attn.wo_b.weight', 'shard': str(shard), 'dtype': 'F8_E4M3', 'shape': [DIM, WOAOUT]},
            'wo_b.scale': {'name': 'layers.0.attn.wo_b.scale', 'shard': str(shard), 'dtype': 'F8_E8M0', 'shape': [DIM // BLOCK, WOAOUT // BLOCK]},
        },
        'inputs': {
            'sparse_attn_source': args.sparse,
            'batch': 1,
            'sequence': int(o.shape[1]),
            'n_local_groups': GROUPS,
            'o_lora_rank': O_RANK,
            'world_size': 1,
        },
        'operation_contract': {
            'scope': 'starts at the official inverse-RoPE output (grouped reshape); the candidate inverse RoPE is not executed or validated by this fixture or its native gate',
            'input_boundary': 'inverse_rotary_output',
            'order': 'input = official inverse-RoPE output (grouped reshape); act_quant(o, 32, ue8m0, float32, inplace=True); grouped wo_a einsum; flatten; wo_b projection; STOP before Block/HC',
            'pre_woa_contract': 'BF16 input/output; independent 32-feature E4M3 quantization; FP32 amax floor 1e-4; FP32 multiply by 1/448; bitwise ceil-log2; ties-to-even; signed zero preserved',
            'wo_a_contract': 'actual checkpoint is FP8; dequantize with F8_E8M0 32x32 scales to BF16, then grouped F32-accum einsum and BF16 output',
            'wo_b_contract': 'validated FP8 linear/GEMM contract over the flattened wo_a output',
            'tp_all_reduce': 'world_size=1 executed; TP all-reduce not validated',
            'predeclared_tolerance': {
                'pre_woa_max_bf16_ulp_lte': 0,
                'intermediate_max_bf16_ulp_lte': 1,
                'final_max_bf16_ulp_lte': 1,
            },
        },
        'expected': expected,
        'digests': digests,
        'comparison': {'self_consistent': True, 'explicit_stop_before_block_hc': True},
        'non_claims': [
            'does not execute oMLX',
            'does not validate Block, HC residual integration, MoE, Compressor/Indexer, logits, full layer, or full model correctness',
            'does not validate tensor-parallel all-reduce',
            'the pre_woa stage is the source-derived CPU oracle, not an executed official kernel',
            'does not execute or validate the candidate inverse RoPE; the gate starts at the official inverse-RoPE output',
        ],
        'ok': True,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
