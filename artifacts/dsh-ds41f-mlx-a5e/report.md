# A5(e) — mid-session tool addition and mid-history system update

**Status: feature E2E PASS on the real Flash-1017 Runtime (7 checks).** A second
turn completed after a tool and a system-prompt section were added **together**
mid-session. One tool result was observed; no retry or offload occurred. This
closes the two P3/P4 real-device residuals at the feature level. The wire block
types/order and the executed tool name were not asserted; see §2. R3 is assessed
below and recommended for deferral.

Under the [documentation policy](../../docs/documentation-policy.md) this file is
unlisted, source-scoped **EVIDENCE**, not a CURRENT contract.

## 1. Scenario

One agent session, text-only, real `ds41f-mlx` route:

1. turn 1: user asks for `OK`; the model completes normally;
2. after turn 1, the harness registers:
   - a new tool `a5e_probe` (echo a short value), and
   - a scoped system-prompt section (added after the first turn);
3. turn 2: user asks the model to call `a5e_probe` with `hello` and then reply
   `DONE`;
4. the tool executes, the agent takes its final step, and the turn completes.

The provider catalog pins `toolUpdate: addition-only` and
`systemPromptUpdate: in-history` ([provider.js](../../plugins/dsh-ds41f-mlx/src/provider.js)).
The harness does not store prompt or model output.

## 2. Result

| Check | Result |
| --- | --- |
| two turns | PASS |
| turn 2 completed | PASS |
| system prompt changed | PASS: 2,752 → 2,828 chars |
| tool result present | PASS: 1 (presence/count only; not the executed tool name) |
| tool-call request followed by final step | PASS: calls at turn 1 step 1, turn 2 step 1, turn 2 step 2 |
| no retry | PASS |
| no offload | PASS |

All **7 checks** pass. The second turn's tool-call and final requests were both
accepted; the Harness-side system prompt changed.

**PASS scope:** this is a **simultaneous-change continuation test**. The tool and
system section were added before the same second turn; the checks count a tool
result and compare Harness-side system character counts. They do **not** assert:

- that the executed tool was `a5e_probe` (no tool-result name is recorded);
- the type/position of `tool_addition` or the system-update block in the sent
  Messages request.

Those are wire-contract details, not feature-E2E results. If they must be
guaranteed, add a model-free fake-server regression that pins the sent block
types and order; this run alone does not claim them. The catalog pin
`toolUpdate: addition-only` / `systemPromptUpdate: in-history` is static provider
configuration, not proof of the wire layout. Arbitrary tool removal/replacement
also remains outside `addition-only`.

## 3. R3 decision: defer

R3 is **refusal-reason visibility**, not a request-id mechanism for streaming SSE
refusals. It would preserve the provider refusal code and capacity numbers on the
mapped client failure. It is **not required for the current record-only
delivery**:

- R1 now correlates every ordinary non-2xx response with the Runtime Projection
  failure by request id. The Runtime failure record already carries the provider
  stage; operators can inspect it with the id.
- The client makes no decision from the refusal code: it records the arithmetic,
  does not offload, does not retry, and surfaces the remedy. P5's streaming SSE
  refusal has no id by construction; R3 would expose the reason but would not add
  a request id. The Runtime status still exposes the failure.
- Adding R3 would require a Runtime field/format decision and, to be useful in
  the log, a plugin/adapter parse of the preserved code. That is additional
  protocol surface without a current consumer.

**Recommendation:** defer R3, R2 and R4. Revisit R3 only if a later phase needs
provider-specific refusal codes/capacity in the client log or automates a
different refusal action. R5 remains the precondition for automatic offload.

## 4. Evidence

- [Result](evidence/result.json) — 7 checks, 0 failures
- [Plugin log](evidence/logs/attempts-20261129.jsonl)
- [Harness events](evidence/events-1795928254583.jsonl)
- [Runtime log](evidence/runtime.log)
- [Host log (token redacted)](evidence/host.log)
- [Overlay](overlay.yml), [harness](harness-plugin/index.js)
- [Cleanup verification](evidence/cleanup-verification.json)

The Runtime was stopped after the check; ports 8000 and 18441 are free. The
`p2test` profile, its session/cache entry and the temporary shim were removed.
No desktop profile was touched.
