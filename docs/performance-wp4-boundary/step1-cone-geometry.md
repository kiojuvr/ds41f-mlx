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

---

## Step 2 — the runtime rejects a tap-observed sub-gate cone (2026-11-30)

The bounded experiment proposed above was run: one 4,000-token cold request on the
ordinary path, then the same length with `P6AppendPlanner.plan` monkeypatched in
process to emit a single `FINAL_ENCODER_DECODER` segment (diagnostic only, no file
changed). Evidence: `cone-run.json`, `cone_run.py`.

| Run | Result |
| --- | --- |
| ordinary 4,000 tokens | 200, 9.705 s, checkpoint fingerprint over 283 arrays (`73d6d23b…`), frontier 4,002 |
| forced cone 4,000 tokens | **503 `internal_error`** — `unsupported suffix layer semantics: ds41f_mlx.serving.internal_mtp` |

The 503 comes from `prefill_fp8_mlx/omlx_suffix_math.py:42`, which refuses any layer
whose class module is neither `ds41f_mlx.model_execution.language` nor
`omlx.patches.deepseek_v41.language`. The production layer classes are
`ds41f_mlx.serving.internal_mtp` wrappers, and the ordinary path never reaches that
check because it does not use the suffix math. Above the 8,192-row tile the same
`FINAL_ENCODER_DECODER` mode executes (that is the measured 8,322 cliff), so the
constraint is the **sub-tile execution path**, not the plan.

### What the rejection actually isolates

A 4,000-token prompt never reserves a tap tail (`ids − 2 < 8,192`), so its single append
is **tap-observed**: `internal_mtp.py:266-270` wraps the target layers in `Tap` whenever
`end > tap_start`, and the wrapped classes belong to
`ds41f_mlx.serving.internal_mtp`, which `OmlxV41SuffixMath._ops` refuses. At 8,322 the
bulk append ends exactly at `tap_start`, so it is **not** wrapped. The 503 therefore
isolates "cone on a tap-observed append", not "sub-tile cones cannot execute".

**Control (step 2b, 2026-12-01).** Take an 8,320-token prompt: production already
reserves the 128-row tap tail, so the bulk append is 8,190 rows — below the gate, and
tap-separated. Force *only that bulk append* to the cone, leave the tail appends ordinary,
and run it cold in a fresh process with a fixed nonce:

| Arm (same input, cold, generation 2) | Request wall | Checkpoint |
| --- | ---: | --- |
| ordinary bulk (8,190 rows), 8,320 prompt | 18.752 s | 283 arrays, `1b9e4599…`, frontier 8,318 |
| **cone bulk (8,190 rows), 8,320 prompt** | **13.992 s (−25.4 %)** | 283 arrays, `26dd4384…`, frontier 8,318 |

So a **sub-tile cone does execute** when the append is not tap-observed and is ~1.34×
faster. Both arms here measure `client.post()` start to response, i.e. **request wall
time** including the 2-token decode and settlement; `suffix_append_s` is not recorded, so
the prefill-only difference is not isolated. The rejection at 4K is a property of the
tap-observed append path, not of the tile geometry.

### Conclusion for WP-4 (replaces the earlier closure)

- **The gate is policy, and sub-tile cones run** — the earlier "WP-4 closed" claim was
  wrong: it generalised from a tap-observed rejection. WP-4 reopens.
- **The 4K band is blocked by the Tap wrapper**, not by the tile: serving 4K prompts
  needs either `OmlxV41SuffixMath` to admit the wrapper classes (and its math proven for
  them) or a 4K append restructured to separate a tap tail — plus exactness.
- **Exactness: measured, and it fails.** The ordinary arm was repeated in two fresh
  processes with the same fixed nonce: `1b9e4599…` both times, 18.750 s and 18.756 s,
  same tokens — the fingerprint is **stable across processes**. That fingerprint widened
  every array to fp32 before hashing, which is lossy above 2^24 for the 40 int32 and 40
  int64 checkpoint arrays, so it detects a difference but cannot certify byte identity;
  `cone_run.py` now hashes each array as raw bytes in its own dtype, keeping positions and
  `None` entries for the per-slot comparison. The cone arm's
  `26dd4384…` is therefore a real state difference, not noise: the forced 8,190-row cone
  is 1.34× faster and decodes the same two tokens, but its cache state does not match the
  ordinary path. **The cone is not exact.**

## Step 3 — per-slot localisation of the state difference (2026-12-01)

Both arms were run again with the same fixed nonce, dumping a bit-exact hash of every
layer/slot/ring of the published checkpoint (`slot-diff.json`, `seg-slots-*.json`).

**21 of 283 slots differ**, and they are not scattered:

| Location | Count | What it is |
| --- | ---: | --- |
| target layers **22–39, slot 1** | 18 | `[1, 128, 528]` uint8 — the target attention **local KV window** written by `deepseek_v41/language.py:299` (`cache[1]`), not the DSpark tap |
| draft **rings 0, 1, 2** | 3 | `[1, 1, 128, 512]` bfloat16 — built from the hidden-state taps in `serving/internal_mtp.py:240,281` |

Every encoder slot (layers 0–19, all seven slots), all of layers 20–21, and every other
decoder slot are **bit-identical**.

Two separate state paths differ, and the measurements do **not** say one produced the
other: the target's 128-row KV window and the three DSpark rings each differ on their own.
The rings are assembled from taps (`mx.mean(h, axis=-2)` captured per target layer), not
from `cache[1]`, so "the ring follows from the KV window" would be an unsupported claim.
Both are state the next cycle reads, which is why identical decoded tokens are not enough,
but the causal link between them is unestablished — and a magnitude dump must keep the two
paths apart.

Whether either difference is ULP-level (different accumulation in the cone's local-window
kernels) or structural is still open; it needs a magnitude dump, not just hashes.

To re-derive this: `cone_run.py --dump-slots` writes per-position hashes, and
`compare_slots.py ordinary.json cone.json` prints the differing positions (exit 2 when the
slot sets differ). Write every run record and dump into a fresh temporary directory —
`slot-diff.json` has the exact commands — so the tracked evidence is not overwritten.

## Step 4 — does the state difference change behaviour? (2026-12-01)

The per-slot difference says the cone's state is not byte-identical. That is not the same
as a behavioural difference, so the same fixed-nonce probe was run with **64 greedy
tokens** on both paths (`gen64.json`):

| Arm (8,320 prompt, cold, same input) | Request wall | Canonical tokens | Checkpoint |
| --- | ---: | ---: | --- |
| ordinary | 21.03 s | 64 | `a286dc1f…` |
| forced cone on the 8,190-row bulk | **16.43 s (−21.9 %)** | **64, identical** | `eb025e74…` |

So the 21-slot difference did **not** change any of the first 64 settled tokens on this
prompt. That is the whole claim: `gen64.json` holds the settled output sequence, not an
acceptance history, and the target's own local KV window differs too, so Target
verification cannot be assumed to keep producing the same token.

It is **not** byte identity, and it is not evidence for:
- longer generation from this checkpoint (the draft-ring state differs, so the proposals
  the next step sees differ);
- a continuation turn restored from this checkpoint, where either the output or the
  acceptance efficiency could differ;
- other prompt shapes.

## Step 5 — can the Tap blocker be avoided? (2026-12-01)

The 4K rejection came from the tap-observed append, and the tap tail is exactly the DSpark
ring capacity (128 rows): `_prefill_tap_start` returns `prompt_capture − capacity` only when
`prompt_capture − frontier ≥ 8,192`. So the structure that makes the 8,322 bulk cone
tap-free can be requested for a short prompt too — reserve the tail, and the bulk append
runs without the `Tap` wrapper.

**Correction first.** The initial run compared the shipped path against "reserved tail +
forced cone", so its −1.5 % mixed two changes. The three-condition run below fixes that
(`cone_ab.py`, `tail4k.json`; 2 cold repeats each, distinct nonces, `prefill_proxy = wall −
decode_s`, every emitted plan recorded).

| Condition | Plans emitted | Prefill median (s) | vs current |
| --- | --- | ---: | ---: |
| current (shipped) | 3,998 ordinary + 1 ordinary | 9.203 | — |
| reserved-ordinary | 3,870 ordinary + 128 ordinary + 1 ordinary | 9.447 | **+2.65 %** |
| reserved-cone | **3,870 cone** + 128 ordinary + 1 ordinary | 8.939 | **−2.87 %** |

Every row carries the sha256 of its prepared token ids, and **both inputs matched across all
three conditions**, so these are like-for-like comparisons (`compare_conditions.py`). That
tool also refuses a file whose recorded condition is not the one its argument claims, and
compares the whole output sequence rather than `zip`-truncating it, so an arm that stopped
early counts as a difference (`test_compare_conditions.py`).

So:
- the cone really does run at 3,870 rows on a tap-free bulk, and it beats the same
  structure without it by **−5.38 % median**;
- but reserving the tail costs **+2.65 %** on its own, so the net versus the shipped path is
  about **−2.87 %**, not the −25 % the 8,190-row run showed.

**Output is not preserved.** With generation 8 and the two matched inputs:

| Matched input | current vs reserved-ordinary | reserved-ordinary vs reserved-cone |
| --- | --- | --- |
| `3dcc3728…` | **differs** at positions 3, 4, 5, 6, 7 | same |
| `ed96baba…` | same | **differs** at positions 3, 5, 6, 7 |

Neither change is a single-token difference: each alters 4–5 positions of an 8-token
generation, and both diverge only from the **fourth** generated token. So the tail split
changes the stream on one prompt and the cone changes it on the other — the opposite of the
8,320 case, where 64 tokens matched.

What this means for WP-4: the Tap wrapper is avoidable by structure, and the 3,870-row
cone is measurably (if modestly) faster on an equal structure; but the tail reservation
eats most of that, the 4K speed effect is far smaller than the 8,190-row effect, and the
numerics do not survive at this length. With two repeats and a wall-clock proxy this fixes
the *direction* only; a magnitude needs prefill-only timers and more repeats.

**WP-4 status: open, blocked on numerics.** Sub-tile cones execute and are 1.34× faster,
but the resulting state differs from the ordinary path, which the project's constraint
("no optimization may weaken checkpoint numerics / Target-Draft state consistency") rules
out for adoption. The next test localises the difference: per-array hashes over the 40
layers × 7 slots + 3 rings, to see whether it is confined to the cone-detached rows, and
whether it is a numeric difference or an offset/bookkeeping one. If it is confinable and
explainable, WP-4 becomes a numerics project; if not, it closes for real.
