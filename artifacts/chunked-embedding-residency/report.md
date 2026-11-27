# Item 3 — chunked Vision embeddings: candidate and residency measurement

**Scope: source candidate plus a finite real-model measurement. No deployment, no
admission-limit change, no Production replacement.** The existing 36,864-patch guard
is retained; this record supplies the two things item 3's acceptance asked for: proof
that chunked consumption never splits an image at an encoder or consumption
boundary, and peak-residency measurements where restoration, P6 prefill and prompt
checkpoint capture overlap.

Candidate source snapshot: checkout at commit `6df8f48` plus the item-3 working-tree
change; candidate wheel SHA256
`017ea4fcfa9f17dd5ff552ac5ca7baf110541687d639c98704d6599ce18f5c32`, installed in a
disposable copy of the admitted `ds41f-1017` environment. The tool verifies every
installed Runtime Python file against the checkout before executing
([`sources.json`](run-02/sources.json), 114 files). Production was not touched.

## What the candidate is

- `MultimodalInput.encode_stream` / `StreamingImageEmbeddings`
  ([`ds41f_mlx/runtime/multimodal.py`](../../ds41f_mlx/runtime/multimodal.py)): the
  request-owned sources move to a producer that encodes one complete image only when
  a suffix segment first needs it, merges only that segment's positional slice, and
  releases the row after the segment that ends the span. Images are never split at
  the encoder or re-encoded.
- `DeferredPrefillAppend._release_consumed_images`
  ([`p6_append.py`](../../ds41f_mlx/prefill_fp8_mlx/p6_append.py)) calls the
  producer's release after each sealed segment.
- `ProductionMTPBackend.vision_embedding_mode` remains **`eager`** in production. The
  chunked path is an explicit measurement/qualification candidate; selecting it is a
  separate decision that these measurements inform but do not make.
- Trace evidence: `vision_embedding_mode`, `vision_encoded_count`,
  `vision_peak_live_rows`, `vision_peak_live_bytes`, `p6_segments`. These fields
  are diagnostics only and never admit or reject a request.

## Model-free evidence (image atomicity)

[`tests/test_chunked_vision_embeddings.py`](../../tests/test_chunked_vision_embeddings.py),
5 tests, all passing:

- A span crossing a segment boundary is encoded once as a whole image and both
  segments receive only their positional slice; rows are released after the segment
  that ends the span (peak live rows 2 across three segments).
- Chunked merging over arbitrary segments is element-wise equal to the eager
  `ImageEmbeddings.merge` result, including crossing spans.
- The real prepared request, planned with `P6AppendPlanner`, reproduces the eager
  rows exactly; every span is encoded exactly once with its full length.
- A changed source fails closed before any encode; `close()` drops rows and sources
  (cancellation/failure ownership).
- Production defaults to `vision_embedding_mode == 'eager'`.

Focused regression set around Vision/admission/cache: **210 passed**, with only the
two pre-existing `pixel`-profile failures already recorded on clean HEAD.

## Real-model measurement

Tool: [`harness/qualify_chunked_vision_residency.py`](harness/qualify_chunked_vision_residency.py)
(run with `-I` in the candidate env). It loads Flash-1017, then runs both modes in one
process, mode order reversed between two runs to expose ordering effects. Safety stops:
380 GiB process/allocator, 60 GiB reserve proxy, 25% pressure free, nonzero swap. No
stop fired.

Request shapes (Messages, ordinary MTP, model-free preparation otherwise unchanged):

| Case | Prompt | Images | Patches | Segments |
|---|---|---|---|---|
| cold-small | 193 tokens | 1 × 512² | 1,521 | 2 |
| cold-long-images | 61,860 tokens | 7 × 1280×720 spread across turns | 33,488 | 7 |
| partial-hit | 62,395 tokens, 61,862 restored | 2 fresh (cold part covered) | 37,592 | 2 |
| full-reuse | 62,407 tokens, 62,399 restored | 0 fresh | 37,592 | 2 |

An eighth large image pushes the planned patch count to 38,272 and is rejected before
model load by the retained guard
([`guard-rejection.json`](run-02/guard-rejection.json)).

### Results (two runs, order reversed)

Cold long-context case:

| Mode | MLX peak | Process footprint peak | Host reserve min | Pressure free min | Embedding peak rows / bytes |
|---|---|---|---|---|---|
| eager | 305.25 GiB | 370.53 / 372.26 GiB | 100.2 / 98.5 GiB | 25 / 25 % | all 7 rows (~41.4 MiB) |
| chunked | 305.23 GiB | **360.95 / 357.82 GiB** | **111.0 / 112.9 GiB** | **27 / 28 %** | **2 rows, 11.8 MiB** |

Where restoration and capture overlap (partial-hit: 61,862 restored tokens + 2 fresh
images + append + prompt checkpoint capture):

| Mode | MLX peak | Footprint peak | Encoded |
|---|---|---|---|
| eager | 289.34 GiB | 346.94 / 350.34 GiB | 2 |
| chunked | 289.35 GiB | 346.90 / 348.82 GiB | 2 |

Full reuse (restoration only, zero fresh Vision work): 288.44 / 288.46 GiB MLX,
293.18 / 293.09 GiB footprint in both modes. Cold small case: 289.1 GiB MLX in both.

Whole-run host minima: reserve proxy **107.6 / 105.7 GiB**, pressure free **25%**,
**zero swap**; the per-case minima above are the binding observations. Raw evidence:
[`run-02`](run-02/), [`run-03`](run-03/), machine summary [`summary.json`](summary.json).

### What the numbers mean

- Chunked consumption bounds the embedding producer exactly as designed: peak live
  rows fall from 7 to 2 and bytes from ~41.4 MiB to 11.8 MiB in the spread-history
  case; the model-free tests prove this bound is image-atomic.
- MLX peak is unchanged (305.25 → 305.23 GiB; 289.34 → 289.35 GiB), so **embedding
  residency is not what sets the peak** under this guard. The ~41 MiB row total is
  three orders of magnitude below the ~305 GiB MLX peak.
- Chunked execution nevertheless lowers measured **process footprint** by ~10–14 GiB
  and raises the host reserve proxy by ~10–14 GiB in the cold long-context case,
  consistently in both mode orders (370.5/372.3 → 361.0/357.8 GiB; reserve
  100.2/98.5 → 111.0/112.9 GiB). The effect is far larger than the row bytes, so it
  is not simply fewer embedding rows: lazy encoding interleaves CPU→GPU Vision work
  with segment prefill instead of holding all rows while the whole append runs. The
  run does not isolate the exact attribution, and process footprint includes model
  weights, allocator retention and sampling phase boundaries.
- The long-context cold case is the binding one: it drives pressure free to 25% with
  no swap, regardless of mode. The 36,864-patch guard did not bound that pressure,
  because the long text prefill and restored/captured state dominate it; a request
  well inside the guard can still be host-tight.
- The retained guard rejects the 38,272-patch case before model load. Nothing here
  shows the guard is a physical memory threshold; it is a conservative patch-work
  guard whose replacement needs a measured envelope that includes long-context
  prefill, restoration and capture, not just embedding rows.

## Decisions recorded by this item

1. **Keep the 36,864-patch guard.** No limit changed. Chunking does not move MLX
   peak and does not provide the envelope a replacement needs; its measured benefit
   is a ~10–14 GiB footprint/reserve improvement in long cold/partial cases.
2. **Keep chunking as a candidate, not a production default.** Production remains
   `vision_embedding_mode == 'eager'`; the chunked path exists for qualification and
   future capacity work, with the image-atomic tests above.
3. **Keep the coverage refusal instead of re-encoding uncovered historical images.**
   Re-encoding would add Vision work exactly when host reserve is lowest (the
   partial-hit case is 347–350 GiB footprint while restoring 61,862 tokens), would
   double work outside the fresh budget, and would not restore the canonical
   identity/lease the paired authority requires. An independent Messages request
   with no usable restoration therefore keeps the item-2 `historical_image_coverage`
   refusal and the new-conversation remediation.
4. **The wired-limit lease remains a set/restore, not an admission reservation.**
   Acquiring it before Vision would not create a capacity check; no reordering is
   proposed.

## Limits of this record

- Two runs, one checkpoint, one host; no 600-image, maximum-context, arbitrary
  pressure or swap condition. Host pressure reached the tool's 25% safety boundary
  but did not cross it; results near the boundary are not a safety margin.
- Mode order was reversed to test ordering effects, and the footprint difference
  persisted in both orders, but exact attribution to interleaving is not proven.
- Numerical output equivalence between eager and chunked was not compared token by
  token; both runs required canonical settlement, aligned Target/DSpark offsets,
  zero replay/repack and publication, and the model-free tests compare merged rows
  exactly.
- Production was not deployed and no admission limit changed; the candidate wheel
  was installed only in the disposable copy used for measurement.

## Reproduce

```sh
# 1. Copy the admitted environment into a disposable candidate copy.
cp -a /Volumes/SDXC-512/ds41f-1017 .venv/candidate
# 2. Build the candidate wheel from the checkout and install it there.
uv build --wheel --out-dir .venv/wheels <staged-checkout>
uv pip install --python .venv/candidate/bin/python --no-deps --reinstall .venv/wheels/*.whl
# 3. Model-free image-atomicity tests.
python -I -m pytest tests/test_chunked_vision_embeddings.py -q
# 4. Real-model measurement; both modes, then the reversed order.
DS41F_CHECKPOINT=<official-checkpoint> .venv/candidate/bin/python -I \
  tools/qualify_chunked_vision_residency.py --source <checkout> \
  --output <absent-dir> --modes eager,chunked
DS41F_CHECKPOINT=<official-checkpoint> .venv/candidate/bin/python -I \
  tools/qualify_chunked_vision_residency.py --source <checkout> \
  --output <absent-dir> --modes chunked,eager
```
