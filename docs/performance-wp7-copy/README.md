# WP-7 step 0 — does context-copy ever fire?

**Measured 2026-11-30, diagnostic only.** Step 0 of
[WP-7](../performance-optimization-roadmap.md): read the context-copy counters on
repeat-heavy turns before touching the fill width. No production change; three
cold requests through the ordinary in-process app.

Evidence: `copy.json`, `wp7_copy.py`, raw under `artifacts/wp7-copy/`.

## Result

| Turn | Generated | Copy proposed | Copy accepted | Copy share of accepted | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| verbatim "repeat this function" | 53 | 30 | **29** | 76 % | **45.55** |
| rename-style edit of a module | 108 | 6 | 1 | 1 % | 38.60 |
| new code | 184 | 0 | 0 | 0 % | 36.38 |

**Copy fires, and only on repetition.** Half of the verbatim turn's tokens were
served from context (29 copies, 1 rejected). A rename-style edit barely copies
(1 accepted of 6 proposed), and new code never does.

**The 1.25× in the earlier version of this report is withdrawn.** It compared two
*different* requests (a 53-token verbatim turn at 45.55 tok/s against a 184-token
new-code turn at 36.38), which attributes a request difference to copying. The
controlled measurement is below.

## What this corrects

The roadmap previously priced this candidate at zero because all 16 baseline
requests reported `copy_proposed = 0`. That was a **workload artifact**: the
baseline corpus had no verbatim repetition, so the counter could only be zero.
Whether copy pays depends on whether the turn repeats text, which agent loops do
routinely (echoing a file, re-emitting an unchanged block, printing a tool
result) and one-shot generation does not.

## Controlled effect of copying (step 1a)

Same prompt, same 53 decoded tokens; `context_copy.ENABLED` toggled between
consecutive requests in one process, now after an unrelated warm-up request that
absorbs the 95.5 s first-request compilation, 3 pairs (`copy_ab.py`,
`copy-ab.json`). Every arm records its cache state and the verify widths.

| Pair | Off ms/token | On ms/token | Δ | Off cached | On cached |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24.080 | 21.733 | −9.75 % | 0 | 79 |
| 1 | 23.777 | 21.740 | **−8.57 %** | 79 | 79 |
| 2 | 23.758 | 21.841 | **−8.07 %** | 79 | 79 |

Pair 0 is **ineligible**: the off arm is the first cold prompt request after the
warm-up (`cached_tokens = 0`) and the on arm restores 79 tokens, so the two arms
start from different cache states. Eligibility is now computed in the driver
(both arms must report the same `cached_tokens`): **2 of 3 pairs are eligible**,
and their median is **−8.318 %** (the all-pairs median −8.567 % is kept in the
data for completeness). The earlier −9.16 % is withdrawn.

Pairing is a pure function (`summarise`) with regression tests
(`test_copy_ab_summary.py`): a pair is measured only when both arms returned HTTP
200 *and* the off arm really had copying disabled; a one-sided failure is counted
in `pairs_failed` and never matched with another pair's arm, and the successful
pairs are still summarised when one request fails. Output equality follows the
same rule — it is computed only over pairs where **both** arms succeeded and
carry a canonical column, and is `None` when no such pair exists, so "unverified"
is distinguishable from "equal" (`canonical_pairs_compared` says how many pairs
were compared).

All six arms have 13 verify cycles, **mean verify width 4.0**, 2.923 accepted
drafts per cycle and 4.077 canonical tokens per cycle, with the same canonical
output — so the gain is **not** from fewer or narrower verify passes. That is the
whole extent of the attribution: `decode_s` also contains draft generation, the
copy lookup, rollback and host work, so this does **not** show that the saving is
inside the verify pass itself. Localising it needs per-region timers, which were
not collected. (The earlier "settled/cycle 2.923" was accepted drafts, not settled
tokens; both are now reported separately.)

## Where the saving is (step 1b)

Same comparison with region timers (`copy_regions.py`, `copy-regions.json`;
means over the two off and two on arms):

| Region | Copy off | Copy on | Δ |
| --- | ---: | ---: | ---: |
| ms/token (decode) | 23.80 | **21.66** | −2.14 |
| verify capture (graph build) | 410.6 ms | 404.2 ms | −6.3 (≈ no change) |
| whole verify chain | 1087.0 ms | 1055.1 ms | −31.9 |
| native drafting | 43.4 ms | 17.5 ms | **−25.9** |
| copy lookup | 0.1 ms | 0.7 ms | +0.6 |
| inside `decode_s`, outside the chain | 174.2 ms | 92.8 ms | **−81.4** |

So the earlier statement that the gain is "inside the pass" was **wrong in the other
direction**: the verify capture is unchanged (410.6 → 404.2 ms, within noise of the
2-arm means). The 106 ms saved per 53 tokens comes from two places — **26 ms less
native drafting** (copying replaces the drafter) and **81 ms less per-token work
outside the verify chain**. "Outside the chain" is `decode_s·1000 − chain_ms`, i.e.
`next_token`'s per-token work, settlement, rollback and host reads; it is not
further decomposed, so it is a location, not yet a cause.

## What it does not establish

- **What "current width" means for a fill change.** The installed
  `_context_copy_drafts` passes `state.controller.cur` to `propose(...)`, **not**
  `dspark_block_size`, and refuses to copy when `depth != state.depth`. So the
  comparison basis is *the width the current policy actually proposed on that
  pass*, and a wider-fill experiment must say which knob it turns: the copy
  proposal width only, or the native controller too. The earlier text's
  "current 5-token fill" was wrong about the production comparison condition.
- **How much a wider fill would add** — unmeasured, and it is a numerical change
  until proven (a different verify width can change target logits; depth 5 is the
  counterexample).
- **The end-to-end gain on a real agent session**, where copied tokens are a
  fraction of a turn that also contains new text.
- **The prompt/turn mix of the primary workload.** Three synthetic turns are a
  positive control, not a distribution.

## Next (step 1, gated on this)

Widen the copy fill to the upstream 15-token width and measure the same
verbatim turn. Acceptance: on **copy-bearing turns only**, the canonical token
sequence **and** the target/ring slot state must equal the current 5-token fill at
temperature 0 — the depth-5 result shows acceptance alone does not imply that. A
difference stops the change; a match turns this into the first measured
pass-elimination win.
