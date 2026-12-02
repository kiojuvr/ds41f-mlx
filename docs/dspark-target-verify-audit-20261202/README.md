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
- Arms: 3 pairs per context (2 in the rerun), same prompt and checkpoint; the
  `8k-e11` contexts install the shipped `DecodePipeline(8)` in both arms.
- Eligibility per pair: equal generated length, canonical sequence, verify cycle
  count, rows per pass and settled tokens (the original four receipts were
  produced before the per-pair flag existed; the run-level canonical check and
  the identical cycles/rows/settled columns were verified from those receipts,
  and the rerun enforces all five per pair).
- The rerun also wrote one checkpoint dump per arm (`slots-rerun/`); all four
  arms have bit-identical 283-slot checkpoints at frontier 8,246.
- Isolated KV root; Production was observed stopped before the runs and was not
  restarted.
- The in-process patch allowed the NQ kernel for 1-8 rows, but every measured
  production cycle used 2-4 rows (3-row draft head included), so all reported
  numbers are in the 1-5-row band that the proposed overlay keeps. The overlay
  itself must not widen the installed applicability predicate (F.1).

## Files

| File | Contents |
| --- | --- |
| `head_paired.py` | Paired A/B driver: copy of the tracked WP-1 driver plus the head installer, the per-cycle controller recorder, `--decode-pipeline`, per-pair validity, per-arm checkpoint dumps and the restore-path fix (the WP-1 copy restores `.capture` instead of `.publish`). Corpus is selected from `VERIFY_AUDIT_CORPUS_DIR` (default `/tmp/omlx-client/omlx/admin/bench_corpora`, upstream `jundot/omlx@17fce1d9`). |
| `analyse_cycles.py` | Derives per-pair deltas, width histogram, `P(m ≥ j \| k ≥ w)` on one observation set per width (no cumprod), the linear cycle-cost fit and the descriptive settled/ms model. Takes explicit receipt paths (or `--dir` to scan `head-paired-*.json`); an empty or missing input set is an error (exit 2), never an empty summary. It records the execution identity carried by each receipt and refuses a set whose identities differ (exit 2). Reads only recorded integers. |
| `head-experiment.json` | Tracked summary: four contexts, the 8K+E11 rerun, per-pair deltas, pass times, canonical identity, cycle statistics, the descriptive cost model, the per-arm slot comparison, and SHA-256 of every raw receipt. |
| `deepinfer-facts.json` | DeepInfer `68f0edbe` audit: revision facts, scheduling model, classification of 44 mechanisms. |
| `omlx-facts.json` | oMLX gap matrix: identity, resolved leads, `decode_fused` status, 15 optimisation rows. |
| `independent-facts.json` | TensorFold / ds4-v41-m3ultra / MLX / moe-small-l-bench / dflash-mlx table with revisions, licenses and transferability. |
| `sha256sums.txt` | Hashes of the files in this directory. |

## Result

| Context | off ms/token | on ms/token | Δ per token | pass off → on |
| --- | ---: | ---: | ---: | ---: |
| 2K (2,033) | 36.597 | 33.622 | −8.128 % | 77.48 → 72.78 |
| 8K (8,182) | 36.324 | 33.329 | −8.245 % | 79.65 → 74.80 |
| 32K (33,009) | 37.412 | 34.341 | −8.208 % | 80.56 → 75.56 |
| 8K + E11 | 34.486 | 31.574 | −8.443 % | 75.21 → 70.53 |
| 8K + E11 rerun | 34.157 | 31.356 | −8.202 % | 74.53 → 70.11 |

All 14 pairs valid; canonical 64-token sequence identical in every row of every
context; E11-on arms recorded 1,020 (first) and 730 (rerun) `async_eval`
attempts with 0 failures; the rerun's four arms have bit-identical 283-slot
checkpoints at frontier 8,246.

Scope: warm-cache, greedy, 64-token decode on one prompt per context — not
whole-request latency, not a Harness session, and not a built-payload
measurement (the kernel was injected at runtime). Those are the F.1 acceptance
steps.

## Raw receipts (untracked, retained on this host)

`artifacts/dspark-verify-audit-20261202/head-paired-{2k,8k,32k,8k-e11}.json`,
`head-paired-8k-e11-rerun.json`, `slots-rerun/*.json`, `smoke-head.json`,
`cycle-analysis.json`; full upstream reports `deepinfer-report.md`,
`omlx-gap-matrix.md`, `independent-kernels.md`. Their SHA-256 values are in
`head-experiment.json` (`raw_evidence_sha256`).

## Reproduction

```sh
cd docs/dspark-target-verify-audit-20261202
mkdir -p /tmp/verify-audit-kv
DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
DS41F_KV_ROOT=/tmp/verify-audit-kv \
VERIFY_AUDIT_CORPUS_DIR=/tmp/omlx-client/omlx/admin/bench_corpora \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I head_paired.py \
  --output /tmp/head-paired-8k-e11-rerun.json --target-tokens 8192 \
  --generation 64 --repeats 0 --arms adaptive --paired-head 2 \
  --decode-pipeline --dump-checkpoint-dir /tmp/verify-audit-slots
python3 analyse_cycles.py /tmp/head-paired-8k-e11-rerun.json
```

The corpus is `code_mixed.txt` from the upstream oMLX client tree
(`jundot/omlx@17fce1d9`, `admin/bench_corpora`), SHA-256
`ac3fbc6b16bf18cbc76fd022c1d9ff1b1c4484587815ea6a882b9c7731b2277a`. One model
instance at a time. `head_paired.py` is the audit copy; the tracked driver it
derives from is
[`../performance-wp1-decode-step/wp1_depth_sweep.py`](../performance-wp1-decode-step/wp1_depth_sweep.py).
