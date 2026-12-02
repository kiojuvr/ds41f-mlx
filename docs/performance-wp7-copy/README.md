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

Same comparison with region timers (`copy_regions.py`, `copy-regions.json`). The run now
uses an unrelated warm-up **and** one unpaired prime request on the same prompt, so every
measured pair starts with the same cache state; both pairs come out eligible
(`cached_tokens = 79` in all four arms). The capture timer is enabled only inside
`_run_verify_cycle_chain`, and `verify_captures == verify_cycles` (13 = 13) in every arm.

Means over the two eligible pairs:

| Region | Δ copy-on vs off |
| --- | ---: |
| ms/token | **−2.03** (×53 tokens ≈ −108 ms) |
| verify capture (graph build only) | **−0.7 ms** (within noise) |
| whole verify chain | −27.4 ms |
| native drafting | **−25.6 ms** |
| copy lookup | +0.5 ms |
| inside `decode_s`, outside the chain | **−80.2 ms** |

So the earlier "inside the pass" claim was wrong in the other direction: **the verify
capture does not change**. The 108 ms saved per 53 tokens comes from **~26 ms less native
drafting** (copying replaces the drafter) and **~80 ms less per-token work outside the
verify chain**. `verify_submit_ms_total` is the graph build only — evaluation and
synchronisation follow it and land in `chain_ms_total` / `residency_ms`. What the 80 ms
resides in (per-token `next()`, settlement, rollback, host reads) is still not decomposed,
so that half is a location, not yet a cause.

## Copy incidence on the real session traces (2026-11-30 bundle)

The roadmap's baseline evidence bundle holds 16 production traces that carry the
copy counters. Five prompts were run cold and cache-warm with identical counters,
so the counters cover **11 unique workloads** (2,285–184,986 cached tokens, code
corpus, temperature 0):

| Measure | Value |
| --- | ---: |
| Traces / unique workloads | 16 / 11 |
| Generated tokens | 2,778 |
| Verify cycles | 1,092 |
| Native drafts proposed | 2,529 |
| **Copy drafts proposed** | **15 (0.593 % of native)** |
| Copy drafts accepted | 10 (0.395 %) |
| Workloads with any copy | **2 of 11** |

Only two of the eleven workloads proposed any copy draft (12 and 3). The
controlled A/B measured −8.318 % per token on a copy-bearing verbatim re-output
where 30 of 53 drafts were copied; applying that per-token saving to this
incidence gives roughly **0.05–0.1 %** end-to-end — far below the ~5 % scheduling
lever. The earlier "`copy_proposed = 0` in all 16 baseline requests" was too
strong; the measured answer is "rare, not zero".

The 15-token fill would need upstream `#5779`'s 16-row verify port, which changes
verify geometry and rounding. This workload does not justify that port: the copy
path stays enabled (it costs little and helps verbatim re-outputs) but is not a
session-level lever. Evidence: `incidence.json`, derived from the traces by
`incidence.py`.

## The fill width is the verify width, not an independent knob

The copy proposal is the verify block, at the width the chain was built with:

- `_context_copy_drafts` (`batch_generator.py:4006-4028`, installed payload)
  takes `depth = state.controller.cur` (or `state.depth` without a controller),
  returns `[]` when `depth != state.depth`, and calls
  `context_copy.propose(anchor, depth)` — and `propose` emits at most `depth`
  tokens (`if end + 1 + depth > len(self.ids): continue`).
- `state.depth` is stamped by `_resolve_mtp_chain_depth`, which clamps
  `_omlx_mtp_depth` to `[1, 8]`; the native drafter separately caps its own
  drafts at `dspark_block_size = 5`, and production stamps depth 3
  (`n_mtp_layers`).

So the fill cannot be widened without widening the verify block. The **installed
0.7.0 payload has no wider path**: the chain depth clamps at 8 and the native
drafter caps at the measured DSpark block of 5. Upstream `#5779` (same
`batch_generator.py`, 0.7.3-dev per the roadmap's §6 assessment) declares a
**16-row verify cap** precisely so a verbatim copy can fill 15 tokens, together
with row-wise Engram projection and verify-block rounding — so the 15-token fill
is an **upstream port**, not a local knob, and it changes verify geometry and
numerics. The **−8.318 %** above is already the production-width copy path
(`context_copy.ENABLED = True`), so the lever that remains today is
**incidence**.

## What it does not establish

- **Whether a wider copy block would pay** — unmeasured, and it is a numerical
  change until proven (a different verify width can change target logits; depth
  5 is the counterexample). In the installed payload its ceiling is 8; 15 needs
  the upstream 16-row verify port.
- **The end-to-end gain on a real agent session**, where copied tokens are a
  fraction of a turn that also contains new text.
- **The prompt/turn mix of the primary workload.** Three synthetic turns are a
  positive control, not a distribution.

## Next (step 1, revised by the width bound)

Measure **incidence at the production width** on representative agentic turns
(re-emitting a file, applying a rename, echoing a tool result): the counter path
is already enabled, so a higher incidence is the only way this lever grows. The
width change is no longer step 1: in the installed payload it would be a
chain-depth change (≤ 8) on copy-bearing turns, and the 15-token version is an
upstream port. Either is gated by canonical tokens **and** target/ring slot
state on the turns where copies occur (depth 5 is the counterexample to
acceptance alone implying identity). If incidence is high, that gate is the next
decision; if it is low, the candidate is priced out.
