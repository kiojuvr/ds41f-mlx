# WP-4 step 1 — is the 8,192-row cone gate architecture or policy?

**Planner-only study, 2026-11-30.** No model, no production change. Constructs
`FINAL_ENCODER_DECODER` commands for counts below `P6_FINAL_TAIL_THRESHOLD` and
reports the geometry the mode depends on. Evidence: `cone-geometry.json` and
`cone_geometry.py` in this directory.

## What the gate is

`P6AppendPlanner.plan` selects the mode with one comparison on the **segment**
count:

```python
mode = SegmentMode.FINAL_ENCODER_DECODER if count >= P6_FINAL_TAIL_THRESHOLD else SegmentMode.ORDINARY_COMPLETE_RANGE
```

`P6_FINAL_TAIL_THRESHOLD = 8192`. That constant is also the "wide" bucket
boundary and the tap-reservation threshold, so one constant serves three
purposes. Production reaches a segment count of 8,192 at **8,322 prompt tokens**
only because it reserves a 128-row DSpark tap tail first
(`ids − 2 − 128 ≥ 8,192`).

## What the cone actually needs

The cone is **end-anchored**: the layer-20 detach offset is
`count − P6_LAYER20_INPUT_CONE_ROWS` (2,541 = 2,414 query rows + 127 prepare
rows), and each decoder layer 20–39 reads its own trailing
`1 + (39 − layer) × 127` rows. Nothing in the segment geometry references 8,192.

| Segment count | Planner mode today | Cone detach offset | Negative offsets | Work ratio (ordinary / cone) |
| ---: | --- | ---: | ---: | ---: |
| 2,287 | ordinary | **−254** | **9 commands** | 1.31× |
| 4,000 | ordinary | 1,459 | 0 | **1.54×** |
| 8,191 | ordinary | 5,650 | 0 | 1.74× |
| 8,192 | cone | 5,651 | 0 | 1.74× |
| 8,322 (production) | cone + 130-row tail | 5,781 | 0 | 1.75× |

So: **below ~2,541 rows the cone is geometrically impossible** (the detach start
goes negative), and **between 2,541 and 8,192 it is constructible** — every offset
is in range and no command span exceeds the count.

## The honest conclusion

1. **The gate is policy, not geometry, for counts ≥ ~2,541.** The planner's own
   constant is the only thing stopping a 4,000-row prompt from taking the cone.
2. **But planning is not execution.** The cone runs through the tile-native path
   (`tile_native_enabled()` and `FINAL_ENCODER_DECODER` in
   `p6_append._execute_segment`), with the encoder chunk pinned to
   `P6_ENCODER_TILE = 8,192`. A 4,000-row cone is a **partial tile**, which the
   pinned geometry was not qualified against: the fixtures are `tiny_16385`,
   `A_24577`, `B_fresh_49155`, `B_continued_C24578_T49155` — nothing below 16,385.
3. **The arithmetic shrinks with length.** Work ratio 1.54× at 4K against 1.74× at
   8.3K, because the 2,541-row detach and the 20 decoder windows are a fixed cost.
   The measured time ratio at the boundary was 1.36× for a 1.74× work ratio, so a
   4K cone is worth roughly **1.2–1.3× cold prefill**, not 1.36×.
4. **Therefore WP-4 is a real but bounded opportunity, and its gate is a
   qualification question, not a design question.** The next step is a bounded
   experiment: force the planner to emit the cone at ~4,000 rows, run one cold
   append, and compare cache-slot bytes against the ordinary path. If the bytes
   match, implement; if they do not, close WP-4 with that evidence rather than
   attempting a partial-tile kernel.

## What this does not establish

- Whether the tile kernel **runs** a partial-tile cone (only that the plan is
  structurally valid).
- The exact 4K time ratio (the 1.2–1.3× figure scales the measured
  time-per-work ratio; it is not measured).
- Anything about 2K prompts: at 2,287 rows the cone's detach is negative, so
  lowering the gate cannot serve them at all.
