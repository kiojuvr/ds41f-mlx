# ds41f-mlx documentation

Supported Runtime: package-fixed original **Flash** or **Flash-1017**, **MTP-only**,
Recipe **0.2** Chat/Messages. The operator application is the Runtime-only TUI.
Standard-OFF, Browser Chat, Web Tool execution and PDF application workflows are
retired. Historical acceptance does not qualify either variant at later HEAD.

## Current owners

| Need | Documentation |
| --- | --- |
| Installation, provisioning, operation and TUI | [Operations](operations.md), [operator console](operator-chat.md), [observability](operator-live-observability.md), [private LAN](private-lan.md) |
| Checkpoints, immutable packages and admission | [Capabilities](capabilities.md), [Runtime admission](runtime-admission.md) |
| MTP execution and Recipe 0.2 APIs | [Architecture](architecture.md), [ordinary MTP](mtp-production-serving.md), [API boundary](ordinary-api-boundary.md), [bounded singleton](mtp-local-release-candidate.md), [physical ownership](mtp-architecture-reset.md) |
| Logical sessions and physical caches | [Logical sessions](production-sessions.md), [session state](session-state.md), [generation](generation.md), [generation controls](generation-policy-investigation.md) |
| Numerical fidelity | [Correctness](correctness.md), [semantic baseline](semantic-baseline.md), [attention](attention.md), [HC/MoE](moe-hc.md), [Engram](engram.md), [prefill/P5](production-mlx-prefill-substrate.md) |
| Attribution and reproducibility | [Provenance](provenance.md), [third-party sources](../third_party/mtp/README.md), [reference R1](reference-release-r1.md) |
| Verification and release | [Source test baseline](verification.md), [qualification](qualification.md), [release review](release-qualification.md), [reference/promotion strategy](reference-release-and-promotion-strategy.md) |
| Measurements | [2026-12-03 oMLX External Benchmark](../artifacts/omlx-external-benchmark-20261203/report.md), [2026-11-30 measured baseline](performance-baseline-20261130/README.md), [performance interpretation](performance.md) |
| Performance roadmap and measured baseline | [performance optimization roadmap](performance-optimization-roadmap.md) |
| Development boundaries | [Implementation decisions](implementation-plan.md), [Runtime strategy](runtime-strategy.md), [scaffold roles](scaffold-classification.md) |

The [Multimodal Runtime plan](multimodal-runtime-plan.md)
owns the operational completion contract and preserved broader C1–C9 limits.
**Operationally complete and promoted**: the
[completion record](../artifacts/multimodal-runtime/production-completion.md) binds
installed identity, acceptance and rollback. [Capabilities](capabilities.md#applications)
scopes finite Harness continuity evidence; Windows qualification is post-closure
operation. No further development phase or campaign is selected.

## Retained evidence

The [performance optimization roadmap](performance-optimization-roadmap.md)
records the 2026-11-30 measured baseline of the ordinary MTP Runtime, its
bottleneck map, the upstream opportunities assessed against the actual dispatch
path, and the prioritized work packages. It is investigation evidence with the
implementation records for the two adopted packages (E11 decode pipeline and
WP-V1 head overlay); the remaining packages are proposals.

The [upstream performance audit](upstream-performance-audit.md) compares the actual
patched runtime with DwarfStar, oMLX through 0.7.4.dev1 and DeepInfer at the
2026-11-04 cutoff. It is investigation evidence and decision options, not an
approved optimization plan or dependency upgrade.

The [DSpark Target Verify upstream audit](dspark-target-verify-upstream-audit.md)
(2026-12-02) resolves the official DeepInfer December updates, the oMLX #4658 /
#4722 fused verify gap, the independent Apple-Silicon implementations and the
few-row MoE bound, and selects the next implementation task: adopt the upstream
few-row BF16 head alone (measured −8.1 to −8.4 % per token with identical
canonical sequences and bit-identical 283-slot checkpoints at 8K). The fused
verify family is kept as a conditional next candidate — its local incremental
effect is unmeasured, and it needs a separate numerical-profile re-certification
because the profile string also gates image admission and capacity. Supporting
scripts and machine-readable summaries are in
[the audit evidence directory](dspark-target-verify-audit-20261202/README.md).
It is investigation evidence and a plan; no optimization was implemented.

The [official Harness 0.2.2-alpha.2 Native Messages audit](../artifacts/harness-alpha2-compatibility/report.md)
preserves source/installed identities, the compatibility matrix, dynamic-tool gaps
and prior rc.2 execution evidence. It is source-scoped evidence and recommendations,
not alpha.2 E2E acceptance, startup authority or an approved implementation plan.
The later [official alpha.2 Web acceptance](../artifacts/harness-alpha2-e2e/report.md)
supplies bounded model-backed evidence for tools, Skills, `/goal`, manual
`/compact`, Files/images and text cancellation. [Capabilities](capabilities.md)
consolidates current status without rewriting the audit's historical findings.

The [official Harness 0.2.2-rc.1 campaign](../artifacts/harness-rc1-compatibility/report.md)
is **CLOSED — PASS within the verified Native Web / Native Messages compatibility scope**:
41 real-model requests and 15 exact-ID Tool pairs. Broader Plugin lifecycle
coverage remains partial; `tool_removal` remains unsupported and Session-log upload
remains disabled. This is not complete upstream feature parity.
Windows Desktop-specific behavior is outside this compatibility campaign and is not included in its verdict.
There is no pending Windows qualification gate or follow-on campaign.

The [scoped release record](../release/scoped-local-20261015/release.json) binds
historical installed packages and acceptance, including retired OFF assets. Those
records, numerical specifications under `archive/validation/`, source attribution
under `archive/reference/`, and the hash-verified reconstruction source archive
remain for concrete proof/reproduction consumers—not as supported setup guidance.
Other unlisted reports and JSON receipts are source-scoped evidence, not current
contract owners. Obsolete milestone prose and editorial duplicates are available
in Git at `c1d1f716:<path>` rather than a new archive.

The [dsh-ds41f-mlx plugin specification](dsh-ds41f-mlx-plugin-specification.md)
is an **external-review draft** for a future DeepSeek Harness client bundle. It
records a design, the verified Runtime and Harness prerequisites it depends on, and
the questions a reviewer must settle. External review on 2026-11-28 approved the
provider-route spike (P0/P1) and rejected automatic image offload; the revised
document makes the vision estimator record-only. P1 established the Host module
anchor and attempt/retry observability. P2 now implements the bundle skeleton,
dedicated `ds41f-mlx` route, lazy capability/readiness probe and content-free
attempt log in the `dsh-ds41f-mlx` bundle, which since the split lives in its own
repository. A follow-up review fixed recorder
retention, unbounded retry configuration, last-catalog preservation after a
transient probe failure, and log rotation ordering/capacity; the isolated
re-run passes A2/A3/A6/A7/A9 (58 checks, 0 failures, 52 unit tests), recorded in
the [P2 report](../artifacts/dsh-ds41f-mlx-p2/report.md). A disposable harness defect
crashed the desktop Host during the first installed attempt; it was fixed and
unit-tested, and verification moved to a separate disposable profile. The user
disabled the plugin and the desktop install was removed; no Runtime or profile
behavior remains changed. P3 implements the record-only vision estimator
(`vision.mode: record`): A1 planner parity and A4 inertness pass model-free, a
record-mode isolated run still passes the P2 suite, and the real Flash-1017 A5
image E2E passes 19 checks (cross-session seven-plus-one, cold eight-image
refusal, changed-system acceptance) after the follow-up shape/budget/log fixes
([P3 report](../artifacts/dsh-ds41f-mlx-p3/report.md)). P4 adds localized
Plugin Manager metadata, a detail page, an icon and `/ds41f-mlx`; the command and
declared resources pass 19 isolated checks, while browser-rendered display is
unverified ([P4 report](../artifacts/dsh-ds41f-mlx-p4/report.md)). P5 implements
Runtime R1: non-2xx responses carry `X-Request-ID` matching the Runtime failure
record; an installed Flash-1017 E2E matched the plugin-log id end to end, while
streaming SSE refusals remain outside R1 ([P5 report](../artifacts/dsh-ds41f-mlx-p5/report.md)).
A5(e) mid-session tool addition and a mid-history system update also pass (7
checks), and R3 is deferred as having no current consumer ([A5(e) report](../artifacts/dsh-ds41f-mlx-a5e/report.md)).

For another machine, install the plugin from its own repository with
`dsh plugin --profile <profile> add github:kiojuvr/dsh-ds41f-mlx`; the
[install guide](https://github.com/kiojuvr/dsh-ds41f-mlx/blob/main/docs/INSTALL.md)
covers the Windows/LAN profile override. The reference Runtime for a remote DSH
is `http://192.168.68.55:8000` on a trusted LAN; it has no authentication and
must not be exposed to the internet.

[Policy](documentation-policy.md) and the [small current-owner map](doc-classification.json)
define this distinction. See [tools](../tools/README.md) for surviving verification
entry points. No documentation cleanup constitutes inference, release promotion
or renewed qualification.
