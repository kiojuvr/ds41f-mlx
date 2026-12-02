# DSpark Target Verify audit — evidence (2026-12-02)

Supporting evidence for
[the DSpark Target Verify upstream audit](../dspark-target-verify-upstream-audit.md).
Investigation only: nothing here is imported by the Runtime, installed, or
referenced from `ds41f_mlx/`.

## What was measured

The one controlled experiment is the **few-row BF16 vocabulary-head A/B**: the
installed oMLX head (`PAY omlx/patches/deepseek_v41/head.py:38-66`) re-reads the
129,280 × 5,120 BF16 weight matrix once per query row; the upstream #4658 head
(`jundot/omlx 3bb91628`, same file) loads each weight vector once for all rows
with the same per-row accumulation order. The driver swaps only
`language.project_logits` and `dspark.project_logits` and runs paired requests in
one process, alternating order.

- Model: official DeepSeek-V4.1-Flash-1017, installed payload `0af0910`,
  identity `1c2c5c38…`, MLX 0.32.2, M3 Ultra.
- Production path: `ProductionMTPBackend` + `create_app` + `TestClient`,
  `mtp-serving-v1`, temperature 0, 64 greedy tokens, one active request,
  `reasoning_effort=none`.
- Arms: 3 pairs per context (off, on, off, on, …), same prompt and checkpoint;
  the `8k-e11` context installs the shipped `DecodePipeline(8)` in both arms.
- Eligibility checked for every pair: same generated length, same verify cycle
  count, same rows per pass, same settled tokens, one canonical sequence across
  every row.
- Isolated KV root; Production was observed stopped before the runs and was not
  restarted.

## Files

| File | Contents |
| --- | --- |
| `head_paired.py` | Paired A/B driver (copy of the tracked WP-1 driver plus the head installer, the per-cycle controller recorder and `--decode-pipeline`). Raw receipts are written separately and are not committed. |
| `analyse_cycles.py` | Derives per-pair deltas, width histogram, conditional acceptance `p1..p3`, the linear cycle-cost fit and the preliminary settled/ms model. Reads only recorded integers. |
| `head-experiment.json` | Tracked summary: four contexts, per-pair deltas, pass times, canonical identity, cycle statistics, cost model, and SHA-256 of every raw receipt. |
| `deepinfer-facts.json` | DeepInfer `68f0edbe` audit: revision facts, scheduling model, classification of 44 mechanisms. |
| `omlx-facts.json` | oMLX gap matrix: identity, resolved leads, `decode_fused` status, 15 optimization rows. |
| `independent-facts.json` | TensorFold / ds4-v41-m3ultra / MLX / moe-small-l-bench / dflash-mlx table with revisions, licenses and transferability. |
| `sha256sums.txt` | Hashes of the files in this directory. |

## Result

| Context | off ms/token | on ms/token | Δ per token | pass off → on |
| --- | ---: | ---: | ---: | ---: |
| 2K (2,033) | 36.597 | 33.622 | −8.128 % | 77.48 → 72.78 |
| 8K (8,182) | 36.324 | 33.329 | −8.245 % | 79.65 → 74.80 |
| 32K (33,009) | 37.412 | 34.341 | −8.208 % | 80.56 → 75.56 |
| 8K + E11 | 34.486 | 31.574 | −8.443 % | 75.21 → 70.53 |

All 12 pairs valid; canonical 64-token sequence identical in every row of every
context; E11-on arm 1,020 `async_eval` attempts, 0 failures.

## Raw receipts (untracked, retained on this host)

`artifacts/dspark-verify-audit-20261202/head-paired-{2k,8k,32k,8k-e11}.json`,
`smoke-head.json`, `cycle-analysis.json`; full upstream reports
`deepinfer-report.md`, `omlx-gap-matrix.md`, `independent-kernels.md`. Their
SHA-256 values are in `head-experiment.json` (`raw_evidence_sha256`).

## Reproduction

```sh
cd artifacts/dspark-verify-audit-20261202
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
DS41F_KV_ROOT=<isolated empty dir> \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I head_paired.py \
  --output head-paired-8k-e11.json --target-tokens 8192 --generation 64 \
  --repeats 0 --arms adaptive --paired-head 3 --decode-pipeline
python3 analyse_cycles.py
```

One model instance at a time. `head_paired.py` is the audit copy; the tracked
driver it derives from is
[`../performance-wp1-decode-step/wp1_depth_sweep.py`](../performance-wp1-decode-step/wp1_depth_sweep.py).
