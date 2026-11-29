#!/usr/bin/env python3
"""Generate the A1 planner fixture from the installed Runtime's `plan_image_grid`.

Run with an interpreter that can import the deployed Runtime, for example:

    /Volumes/SDXC-512/ds41f-1017/bin/python -I \
      tools/generate_dsh_ds41f_mlx_grid_fixture.py \
      --output <dsh-ds41f-mlx checkout>/test/fixtures/plan-image-grid.json

The plugin lives in its own repository,
https://github.com/kiojuvr/dsh-ds41f-mlx, and its JavaScript port
(`src/grid.js`) is tested against this fixture, so a Runtime planner change
becomes a visible fixture diff. The fixture uses only the pure planner; it does
not load a model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from ds41f_mlx.model_execution.processing import plan_image_grid

ARGS = SimpleNamespace(
    vision_patch_size=14,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
    vision_min_pixels=544 * 544,
    vision_max_wh_ratio=None,
)

# (source width, source height, sent width, sent height, label)
CASES = [
    (1280, 720, 1280, 720, "overview-1280x720"),
    (1000, 1000, 1000, 1000, "unaligned-1000x1000"),
    (300, 300, 300, 300, "small-floor-300x300"),
    (4000, 3000, 4000, 3000, "over-cap-source-4000x3000"),
    (1280, 720, 682, 384, "image-pixel-budget-512x512-sent-682x384"),
    (10, 10, 10, 10, "tiny-10x10"),
    (4096, 4096, 4096, 4096, "square-4096x4096"),
    (100, 5000, 100, 5000, "extreme-tall-100x5000"),
    (5000, 100, 5000, 100, "extreme-wide-5000x100"),
    (1280, 720, 1280, 720, "overview-1280x720-repeat"),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for source_width, source_height, sent_width, sent_height, label in CASES:
        n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(
            sent_width, sent_height, ARGS
        )
        cases.append({
            "label": label,
            "source": {"width": source_width, "height": source_height},
            "sent": {"width": sent_width, "height": sent_height},
            "planned": {"width": best_width, "height": best_height},
            "tokens": {"height": n_llm_h, "width": n_llm_w},
            "patches": (best_height // ARGS.vision_patch_size)
            * (best_width // ARGS.vision_patch_size),
        })
    document = {
        "generatedBy": "tools/generate_dsh_ds41f_mlx_grid_fixture.py",
        "planner": "ds41f_mlx.model_execution.processing.plan_image_grid",
        "args": {
            "patchSize": ARGS.vision_patch_size,
            "downsampleRatio": ARGS.vision_downsample_ratio,
            "maxImageTokens": ARGS.vision_max_n_token,
            "minPixels": ARGS.vision_min_pixels,
            "maxWhRatio": ARGS.vision_max_wh_ratio,
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {len(cases)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
