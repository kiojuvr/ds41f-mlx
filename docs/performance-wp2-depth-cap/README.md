# WP-2 step 0 — adaptive cap 3 versus adaptive cap 4

**Measured 2026-12-01.** This is the step WP-2 was waiting for: the earlier depth
numbers came from *fixed* arms, and a fixed arm is not the policy the roadmap
proposes. Here the controller stays adaptive (`_omlx_mtp_depth_fixed = False`)
and only its ceiling changes.

Evidence: `results.json`, the driver `wp1_depth_sweep.py` (in the WP-1
directory; arms `adaptive` and `cap4`), raw run `artifacts/wp2-depth-cap.json`.

## Method

- Production path in-process (`ProductionMTPBackend` + `create_app` + `TestClient`),
  8,182 prepared prompt tokens, 128 greedy tokens, 3 repeats per arm,
  alternating arms so each restore starts from the same paired frontier.
- `adaptive` = cap 3, which is the production `n_mtp_layers`.
- `cap4` = the same controller with `_omlx_mtp_depth = 4`; it still returns
  `accepted + 1` and only the ceiling moves.

## Result

| Arm | ms/token | tok/s | Rows/pass | Settled/pass | Accepts/cycle | Pass (ms) | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cap 3 (production) | 35.61 | 28.08 | 3.36 | 2.560 | 1.52 | 79.1 | — |
| **cap 4** | **34.04** | **29.38** | 3.78 | 2.844 | 1.80 | 83.6 | **−4.42 %** |

**The two arms produce the identical 128-token canonical sequence**, each arm is
stable across its three repeats, and the run has a single distinct sequence
across arms. So the policy change is output-preserving on this workload.

## What it means for the roadmap

- The real policy change is worth **−4.4 % per token at 8K**, not the −6.97 % a
  fixed depth-4 arm suggested. Adaptive cap 4 takes only 0.42 more rows per pass
  than cap 3 (3.78 vs 3.36) but settles 0.28 more tokens, and its pass grows by
  4.4 ms — so it is a genuine tokens-per-pass gain, not a free one.
- It is a **smaller** observation than submission scheduling (−5.25 %) and the fixed
  depth-4 arm (−6.97 %), and far below copy elimination (−8.3 % on eligible turns) and
  the prefill boundary (26.7 % cold). Those are separate experiments under different
  conditions — different arms, prompts and repeats — so they are *not* a head-to-head
  ranking; each is just its own measured value. Under the elimination-first ordering this
  stays a cheap, safe, second-order item — but it is now **measured rather than assumed**.

## What this does not establish

- **Other contexts.** Only 8K was run. The gain should hold while the pass stays
  ~context-flat, but that is an extrapolation.
- **Other prompts and temperatures.** Identity was checked on one prompt at
  temperature 0; a third repeat pair on a different prompt would be needed before
  the acceptance criterion ("byte-identical on the G3 matrix") is satisfied.
- **Continuation turns** from the changed checkpoint.
