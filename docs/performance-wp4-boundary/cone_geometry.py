"""WP-4 step 1: is the 8,192-row cone gate architecture or policy?

Planner-only. Constructs FINAL_ENCODER_DECODER segment commands for counts below
P6_FINAL_TAIL_THRESHOLD and reports the geometry the mode depends on, the
row-layer work it would buy, and whether any structural check rejects it.
No model, no file change.
"""
from __future__ import annotations

import json
import sys

from ds41f_mlx.prefill_fp8_mlx.p6_append import (
    P6_CARRY_CAPACITY, P6_ENCODER_TILE, P6_FINAL_TAIL_THRESHOLD,
    P6_LAYER20_INPUT_CONE_ROWS, P6_LAYER20_QUERY_ROWS, P6_LOCAL_PREPARE_ROWS,
    P6AppendPlanner, P6SegmentPlan, SegmentMode, _segment_commands)


def sweep_plan_for(count: int, mode: SegmentMode) -> dict:
    commands = _segment_commands(seq=0, count=count, mode=mode)
    kinds = [c.kind.name for c in commands]
    phases = {}
    for c in commands:
        phases[c.phase.name] = phases.get(c.phase.name, 0) + c.rows
    detach = [c for c in commands if c.kind.name == 'P6_SOURCE_COMPLETE_AND_DETACH_CONE']
    decoder = [c for c in commands if c.phase.name == 'DECODER_SUFFIX']
    negative = [c.index for c in commands if c.offset < 0 or c.rows < 0]
    out_of_range = [c.index for c in commands if c.offset + c.rows > count]
    return dict(
        count=count, mode=mode.value, commands=len(commands),
        detach_offset=detach[0].offset if detach else None,
        detach_rows=detach[0].rows if detach else None,
        decoder_layers=len({c.layer for c in decoder if c.layer is not None}),
        decoder_rows=sum(c.rows for c in decoder),
        negative_offsets=negative, spans_over_count=out_of_range,
        row_layer_work=sum(c.rows for c in commands
                           if c.kind.name in ('ENCODE_ROWS', 'BEGIN_LAYER')),
        kinds_sample=kinds[:12])


def main() -> int:
    result = dict(
        schema='ds41f.wp4.cone-geometry.v1',
        constants=dict(capacity=P6_CARRY_CAPACITY, final_tail_threshold=P6_FINAL_TAIL_THRESHOLD,
                       encoder_tile=P6_ENCODER_TILE, local_prepare_rows=P6_LOCAL_PREPARE_ROWS,
                       layer20_query_rows=P6_LAYER20_QUERY_ROWS,
                       layer20_input_cone_rows=P6_LAYER20_INPUT_CONE_ROWS),
        gate='mode = FINAL_ENCODER_DECODER if count >= P6_FINAL_TAIL_THRESHOLD else ORDINARY_COMPLETE_RANGE',
        rows=[])
    planner = P6AppendPlanner()
    # What production plans today for these lengths (C=0, single append).
    for target in (2287, 4000, 8191, 8192, 8320, 8322, 24576):
        plan = planner.plan(C=0, T=target)
        result['rows'].append(dict(
            target=target, planner_modes=[s.mode.value for s in plan.segments],
            planner_counts=[s.count for s in plan.segments],
            ordinary=sweep_plan_for(target, SegmentMode.ORDINARY_COMPLETE_RANGE),
            cone=sweep_plan_for(target, SegmentMode.FINAL_ENCODER_DECODER)))
    # Minimum count at which each mode's own geometry stays in range.
    for count in (2541, 2542, 3000, 4000, 6000):
        result['rows'].append(dict(
            target=count, planner_modes=[s.mode.value for s in planner.plan(C=0, T=count).segments],
            planner_counts=[s.count for s in planner.plan(C=0, T=count).segments],
            cone=sweep_plan_for(count, SegmentMode.FINAL_ENCODER_DECODER)))
    json.dump(result, sys.stdout, indent=1)
    print()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
