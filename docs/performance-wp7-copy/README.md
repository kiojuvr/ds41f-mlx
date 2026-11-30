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
served from context (29 copies, 1 rejected), and it ran at 45.55 tok/s against
36.38 for new code — **1.25× on a copy-heavy turn**. A rename-style edit barely
copies (1 accepted of 6 proposed) at 38.60, and new code never does.

## What this corrects

The roadmap previously priced this candidate at zero because all 16 baseline
requests reported `copy_proposed = 0`. That was a **workload artifact**: the
baseline corpus had no verbatim repetition, so the counter could only be zero.
Whether copy pays depends on whether the turn repeats text, which agent loops do
routinely (echoing a file, re-emitting an unchanged block, printing a tool
result) and one-shot generation does not.

## What it does not establish

- **How much a wider fill would add.** The pinned fill is
  `dspark_block_size = 5` tokens; upstream `#5779` widened it to 15 for this
  model family. A wider fill should settle more copied tokens per pass, but that
  is unmeasured here, and a wider verify width changes target logits (depth 5 is
  the counterexample), so it is a numerical change until proven otherwise.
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
