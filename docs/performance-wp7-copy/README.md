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

Same prompt, same 53 decoded tokens, same 13 cycles; `context_copy.ENABLED`
toggled between consecutive requests in one process, 2 pairs
(`copy_ab.py`, `copy-ab.json`):

| Arm | ms/token | Generated | Cycles | Settled/cycle | Copies | Canonical output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| copy off | 23.87 | 53 | 13 | 2.923 | 0 | identical |
| copy on | **21.69** | 53 | 13 | 2.923 | 29/30 | identical |

**−9.16 % per token on the same request**, with byte-identical output and the same
number of cycles and settled tokens per cycle. The gain is therefore *inside* the
pass, not fewer passes: with copying on, the drafter's work is replaced by the
lookup, while the verify row count is unchanged. That also means the pass-count
benefit the roadmap hoped for has not been demonstrated — only a per-token one.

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
