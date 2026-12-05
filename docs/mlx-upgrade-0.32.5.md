# MLX 0.32.5 / main HEAD upgrade plan — proposal (2026-12-05)

**Status: adopted (2026-12-05).** The execution ledger's current arm is
`prod-2026-12-05-mlx0325` on MLX/mlx-metal `0.33.0.dev20261205+f581aec`, built
from pinned upstream `f581aec` (the `v0.32.5` tag `cfc675e9` is an ancestor),
with oMLX 0.7.0 and the five ordered overlays, the unchanged mlx-lm pin, and a
same-source rebuilt GLM native extension. The previous arm
`prod-2026-12-03-capacity-freeze` is retired and retained. The semantic edition
stays `flash-1017-sem-v5` (`0be2c750…`); an MLX update is a non-trigger. The
candidate build, gates, smoke and H5 adoption evidence are recorded below; the
Production promotion is recorded in [operations](operations.md).

## 1. Pinned upstream

| Item | Value |
| --- | --- |
| Current baseline | `0.32.2` (mlx, mlx-metal, mlx-lm `94cdcae13`) |
| Release | `v0.32.5`, tag commit `cfc675e9e59cb6ee29a647cf8fe87ef844eff879`, published 2026-11-25 |
| Target base | `ml-explore/mlx` commit `f581aec46495d8a3a95d2c01f46e0b8b9faf842d` (2026-12-03, `[CPU] Fix precision of Hadamard intermediates for FP16 and BF16 (#5041)`, parent `5f38d04b…`) |

The target base is **post-release main**, not the `v0.32.5` tag: it includes the
release plus later main commits (for example #5041). Both are pinned; the built
wheel identifies the base by `f581aec…`, not only `0.32.5`. `mlx-metal` and
`mlx-lm` must be paired with the same base and recorded with the wheel digest.

## 2. PRs to evaluate (head SHAs pinned via `refs/pull/<n>/head`)

### Performance

| PR | Head SHA | Title | State at review |
| --- | --- | --- | --- |
| 4852 | `b558dfec2636d693ec66f560cfd0ae472eaf87e0` | Reuse in-flight Metal buffers on the same stream | open, label `await verification`, `mergeable_state: dirty` |
| 4957 | `a30174290198a06d26f51c985b0af60bb04d3745` | Count temp/output buffers instead of input for cmd buffer | open draft, `mergeable_state: dirty` |
| 4926 | `126fedefcf057a4df7b622070de8fb2e09c7e156` | Fix sometimes not being able to re-use buffers | open draft, `mergeable_state: dirty` |

The three all touch the Metal buffer/allocator path and currently conflict with
main. "Independent evaluation" therefore means: evaluate each **rebased only onto
the pinned base**, one PR per candidate, and do not combine them until each
individual result is known.

### Correctness and reliability

| PR | Head SHA |
| --- | --- |
| 4986 | `e5e7e45ea5c6ad8899b99ca26070a1c2f3e236d3` |
| 5009 | `e651e431ddfe14eb214a2c79133529306031bd56` |
| 5053 | `0d1c5716d6e14f36fb8b44b66c2556f124f7fe8a` |
| 5046 | `8b6f0710593731dca81c7ed4f532b2918b1797c6` |

Titles/merge statuses are to be confirmed in the same way; the head SHAs above
are the pinned inputs. PRs 5046 and 5053 are newer than the target's #5041 and
are therefore not in the base.

### Deferred

| PR | Head SHA | Reason |
| --- | --- | --- |
| 5017 | `bb6131ce2715c7be57b5d8cf85283f5fb292cc15` | Native block-scaled FP8 |
| 5033 | `fb27358e0527ec9b46d1bfae0c7317d09438a107` | Reduction fusion |
| 5026 | `c42c4d35df3d106aaca94acebc7cf5a54b48677f` | Kernel name optimization |

## 3. Policy

- `upstream_first: true` — the base is upstream `f581aec`; no local divergence
  without a pinned PR/patch.
- `minimal_local_patches: true` — every rebase/cherry-pick is recorded as a commit
  on a local candidate branch, with the upstream head SHA and the rebased SHA both
  recorded.
- `independent_pr_evaluation: true` — one PR per candidate against the base;
  combined candidates only after individual results.
- `preserve_official_semantics: true` — the semantic edition stays
  `95ab49f9…`; official reference/numerics and the 30 seams do not move.
- `pin_all_commit_shas: true` — base, PR heads, rebased commits, source export and
  wheel digests.
- `record_wheel_digest: true` — `tools/record_install_wheel.py` writes the
  install-time record; the bench verifies it with `--installation-record`.

## 4. Execution order

**Dependency: the warm-up A/A noise re-baseline is complete (2026-12-05).** The
measured 8K A spread was 8.375 % (minimum effect 16.750 %) with a same-code
paired median of −4.189 %; the warm-up did not lower the 8K run-to-run noise.
The 32K case's 2.24 % minimum effect is the lower-noise signal. The policy is
now **H5 — upstream tracking** (`flash-1017-sem-v5`, `0be2c750…`). Following the
latest upstream is the adoption reason; a performance proof is not a normal
condition and missing performance evidence is not a rejection. Per-change checks
are proportional to the impact; the final combined configuration runs the
comprehensive verification (1017 MTP, index, conformance, identity,
wheel/install record, 30 seams). One smoke run (8K/32K) looks only for obvious
anomalies; a few-percent difference is recorded. The full bridge is a diagnostic
for a specific question or anomaly, not an adoption requirement. Unmerged
performance PRs whose local measurement cost is not justified are left to an
upstream merge.

1. Clone `ml-explore/mlx` at `f581aec…`; verify the commit; record the source
   export and the PR head SHAs. Check the `bit-exact-kernels` overlay against the
   new dispatch/headers and the native kernel payloads.
2. Build the base: `mlx` and the matching `mlx-metal` (and confirm the `mlx-lm`
   revision) into a fresh candidate venv. Record the wheel with
   `record_install_wheel.py`.
3. Run the 1017 MTP gate, the index publication gate and conformance on the base.
   MLX is a non-trigger for the edition; the conformance receipt pins the edition
   and the new execution identity.
4. A/B the base against the current arm (platform-only): A = current 0.32.2 arm,
   B = 0.32.5@`f581aec` base. Six runs AB/BA/AB, raw bundle + installation record,
   warm-up included; adopt only on the measured rule or an independent forcing
   reason.
5. For each accepted PR: rebase onto the base, record the local commit, build,
   re-run the gates and A/B (one PR per candidate). The correctness PRs are
   evaluated the same way, with the MTP gate as the primary check.
6. Only after the individual results: build the combined candidate (base + the
   PRs that survived) and bridge it against the current arm. Adopt the combined
   candidate only through the normal ledger transition (new performance series,
   current-arm change, edition unchanged).

## 5. Open risks

- The performance PRs are drafts/conflicting and overlap; 4852 carries an
  `await verification` correctness label. Treat the allocator changes as
  high-risk until the 1017 MTP gate and the paired bridge pass.
- Upstream benchmarks (M5 Ultra, Qwen3 models) do not transfer to this host/model;
  the local 8K primary and the post-warm-up threshold decide.
- `mlx-metal` must match the source base; the Metal library digest is part of the
  execution identity.
- The oMLX 0.7.0 overlays and the `bit-exact-kernels` overlay are pinned to 0.32.2
  dispatch/headers; a 0.32.5+ base requires re-review before the gates.
- The `ds41f` manifest/dependency pins (`mlx==0.32.2`, `mlx-metal==0.32.2`,
  `mlx-lm @ 94cdcae13`) must move together with the built wheel.
- The post-release base is not a released tag; keep `v0.32.5` and `f581aec…`
  separately recorded so a later upstream release can be compared.


## Diagnostic specification after the A/A study

If a specific performance question arises during the upgrade, use 10 pairs at
32K with the fixed seed (`20261205`): the A/A same-code CI width was 2.13 %, so
the 3 % effect is resolvable. Five pairs (CI width 8.98 %) and the 8K case (CI
width 7.51 %) are not decision-grade. The fixed seed reproduced the exact token
sequence in all four seeded pairs. The one-run 8K/32K smoke is anomaly-only.


## Adoption evidence (H5 checker)

The current-arm change records: the pinned upstream commit, the combined
verification with a conforming H5 conformance receipt, and the 8K/32K smoke
receipt. The bridge is `not_measured`; no new measurement infrastructure or
additional measurement is required for adoption. The historical 2026-12-04
bridge remains historical evidence.

## Candidate build record (2026-12-05)

The base is the pinned upstream commit, not a locally modified tree:

| Item | Value |
| --- | --- |
| Repository | `https://github.com/ml-explore/mlx`, clone at `/Volumes/SDXC-512/mlx-upstream-0325` |
| Base commit | `f581aec46495d8a3a95d2c01f46e0b8b9faf842d` (2026-12-03, `[CPU] Fix precision of Hadamard intermediates for FP16 and BF16 (#5041)`, parent `5f38d04b…`) |
| Release lineage | `v0.32.5` = `cfc675e9e59cb6ee29a647cf8fe87ef844eff879` (2026-11-25); verified as an **ancestor** of the base, 55 commits back |
| Version header at base | `0.33.0` — upstream bumped the minor version in `#4969` ("Minor bump to 0.33.0") three commits before the base |
| Built version | `0.33.0.dev20261205+f581aec` (the wheel identifies the base; it is not a `0.32.5` release tag build) |

Both wheels were built from the clean clone with the repository's own
split-package build:

```sh
MLX_BUILD_BACKEND_PACKAGE=1 uv build --wheel --out-dir <wheels>
MLX_BUILD_FRONTEND_PACKAGE=1 uv build --wheel --out-dir <wheels>
```

The PEP 517 build environment is the one MLX declares (`cmake>=3.25`,
`setuptools>=80`); the compiler was AppleClang `21.0.0.21000101` (Xcode 26.6) on
macOS 26.5.2 arm64.

| Wheel | SHA-256 |
| --- | --- |
| `mlx-0.33.0.dev20261205+f581aec-cp313-cp313-macosx_26_0_arm64.whl` | `c798e7236ba7027c925ca0b349c5d238607ab530ef5cb431ecbe705a95cefe93` |
| `mlx_metal-0.33.0.dev20261205+f581aec-py3-none-macosx_26_0_arm64.whl` | `8dc44011e0682d04f08c34c1bbec1921452a8f29c9875f56b4dc0a8f8337c94b` |

The frontend wheel depends on `mlx-metal==0.33.0.dev20261205+f581aec`; the Metal
payload (`mlx/lib/mlx.metallib`, `libmlx.dylib`, `libjaccl.dylib`) is the backend
wheel's. A first import/matmul/quantized-matmul/`mx.fast.metal_kernel` probe passed
in the candidate venv before any model work.

### Candidate execution payload

| Item | Value |
| --- | --- |
| Candidate venv | `/Volumes/SDXC-512/ds41f-1017-mlx0325` (fresh, Python 3.13.15) |
| MLX / MLX-Metal | `0.33.0.dev20261205+f581aec` (both from the build above) |
| MLX-LM | `0.31.4.dev132+g94cdcae13` — **unchanged**; it is oMLX 0.7.0's own pin and requires `mlx>=0.32.2`, which the base satisfies. Moving MLX-LM is a separate 745-file upstream delta and not part of this platform arm. |
| oMLX | 0.7.0 from the retained source export plus the five ordered overlays (`compressed-growth`, `bit-exact-kernels`, `template-reuse`, `context-copy`, `head-weight-once`), unchanged; overlay `head.py` head hash `e53419fb…` |
| Recipe | 0.2.0 wheel `be5299f4…` (auditwheel-repaired, unchanged); tokenizer `81f64d12…` |
| GLM native bundle | frozen three-file archive, verified against `glm-native.json` |

The `bit-exact-kernels` overlay is a Python-embedded Metal kernel that repeats
the pinned 0.32.2 `fp_qmv_fast`/`fp_qmv_wide` arithmetic and `fp8.h` decoder
itself, so the version bump does not rewrite it by construction; whether the
new platform still satisfies the bounded/pre-WOA/FP8 gates is decided by the
conformance run, not by header inspection. Its dispatch predicate is unchanged
from the admitted arm.

### Native ABI rebuild — GLM MoE extension (same sources)

The admitted `omlx.custom_kernels.glm_moe_dsa` extension was built against MLX
0.32.2 and cannot load on the new base: `dlopen` reports
`Symbol not found: __ZN3mlx4core5arrayD1Ev` (`mlx::core::array::~array()`) from
`@rpath/libmlx.dylib`. The C++ ABI moved with the platform, so the extension is
rebuilt from the **same** SHA-admitted oMLX `csrc` export against the new
wheels. Its nanobind build dependency also has to match the wheel: the new MLX
wheel bundles nanobind 3.1.0 (the old extension used 2.15.0), and an extension
built with the wrong nanobind imports but cannot accept an `mx.array`.
`tools/build_glm_bundle.py` now accepts local platform wheels
(`--mlx-wheel`, repeatable) and `--nanobind-version`, and probes `abi_probe` on
the build before freezing the bundle.

| GLM native file | Admitted 0.32.2 build | Rebuilt against the base |
| --- | --- | --- |
| `_ext.cpython-313-darwin.so` | `cf0e32a4…` | `6826eb85…` |
| `libomlx_glm_kernel_ops.dylib` | `846d9c5c…` | `7bfd4831…` |
| `omlx_glm_kernels.metallib` | `3b3260a8…` | `d96f2e63…` |
| `glm-native.tar.gz` | `f8bad84b…` | `9c09503a…` |

The rebuilt extension loads, `abi_probe` accepts an MLX array, and admission
checks the new file hashes. This is a same-source native rebuild required by
the platform, not a semantic or source change; the numerical gates decide
whether the rebuilt kernels still meet the contract.

### Qualified payload receipt

`third_party/mtp/normal-local.json` is regenerated from the candidate venv with
the same derivation as the M53R receipt (all files of the recorded top-level
packages excluding `__pycache__`/`*.pyc`, plus the installed distribution
versions):

- **only** the MLX payload moved: 143 file hashes changed, one header removed,
  16 files added, every `mlx/…` path; **all 5,704 non-MLX payload entries are
  byte-identical**;
- the package map changes only `mlx` and `mlx-metal` (`0.32.2` →
  `0.33.0.dev20261205+f581aec`);
- `qualified_base` is `3f7e00f…`, the Runtime source revision the receipt was
  qualified from (no Runtime source changed).

`third_party/mtp/requirements-normal-local.lock` moves the same two pins; the
`mlx-lm` git pin is unchanged. The semantic edition remains `flash-1017-sem-v5`
(`0be2c750…`) — an MLX update is a non-trigger.

### Deferred

- The four correctness PRs and the three performance PRs in §2 are rebased only
  if an upstream merge makes them a platform question; under H5, unmerged PRs
  whose local measurement cost is not justified wait for upstream. The base is
  upstream-only, so no local patch or rebase commit exists on this arm.
- The 1017 MTP gate, index publication gate, execution identity, wheel/install
  record, 30-seam conformance and the 8K/32K smoke are pending.

## Result — gates, smoke and adoption (2026-12-05)

The candidate is the platform-only arm: same ds41f and oMLX Python sources,
rebuilt MLX/mlx-metal wheels, the same oMLX source export + overlays, and the
same-source GLM native extension rebuilt for the new ABI. Nothing in the model
math, the checkpoint, the Recipe, the numerical contract or the edition changed.

### Mandatory verification

| Check | Result |
| --- | --- |
| 30 required seams | 30/30 pass, `verdict: conforms`, `adoption_eligible: true`, `evidence_verified: true`, `coverage_complete: true` |
| 1017 MTP runtime gate | `hc-ffn-moe-subblock-runtime` passes on the actual 1017 MTP layer-24 MoE output with matching routing (0 BF16 ULP) |
| Index publication | `indexer-index-k-publication` passes (`check_index_publication_1017.py`) |
| Execution identity | `ds41f inspect` PASS, identity `25a5352e5cad4afaf5c1c6efd9c2c3043655307c7ed1762df5a402e4aff916fe` |
| Wheel / install | ds41f wheel `2c00bb1d…` from source `071ee4e…`; install-time record captured (`record_install_wheel.py`) |
| Conformance receipt | `docs/semantic-edition/receipts/prod-2026-12-05-mlx0325-conforms.json`, SHA-256 `0c25a6e7…` |

The oMLX Python payload is byte-identical to the admitted 0.7.0 payload (692
files); the only differing payload files are the three rebuilt GLM native files
and the MLX wheel payloads. The 5,704 non-MLX `normal-local` payload entries are
unchanged.

### 8K / 32K cold smoke

One discarded warm-up (99.2 s wall, model load absorbed) then the measured cold
cases, 256 generated tokens each, ordinary stochastic defaults, in-process
production `ProductionMTPBackend` + `create_app`:

| Case | Prompt tokens | Cached tokens | Decode tok/s | TTFT | MLX peak bytes | Native MTP verified | Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192-cold | 8,178 | 0 | 24.897 | 18.038 s | 319,435,707,864 | 248 | 0.532 |
| 32768-cold | 32,764 | 0 | 24.870 | 42.370 s | 327,607,737,888 | 245 | 0.539 |

H5 treats the smoke as anomaly-only: the run completed both cases, stayed
cache-cold, used native MTP, published its cache, and showed no crash, OOM or
MTP/cache malfunction. Percent-level rates are recorded, not judged; no
performance claim or new performance series is derived from this smoke. The 8K
peak is 1.0 MB above the pre-update arm (0.0003 %), well inside the guardrail.

### H5 adoption evidence

The execution ledger records `adoption`:

- `policy: baseline-adoption-v5`, `reason: upstream-tracking`;
- `upstream.commit: f581aec46495d8a3a95d2c01f46e0b8b9faf842d` (v0.32.5
  `cfc675e9…` is an ancestor 55 commits back);
- `verification.checks: 1017-mtp, index, conformance, identity, wheel-install,
  seams`, with the conforming H5 conformance receipt and its SHA-256;
- `smoke.receipt: docs/semantic-edition/receipts/prod-2026-12-05-mlx0325-smoke.json`,
  SHA-256 `b32e7b6f…`.

The ledger bridge stays `measured` as the 2026-12-04 H1 historical record,
validated against the preserved v1 edition. The new current arm is
`prod-2026-12-05-mlx0325`; the previous current arm is retired and retained.
`tools/check_semantic_edition.py --previous-ledger` passes the adoption diff.

### Production promotion

The gated venv was promoted to `/Volumes/SDXC-512/ds41f-1017` on 2026-12-05: the
previous production venv was moved to
`/Volumes/SDXC-512/ds41f-1017-mlx0322-rollback-20261205T034928Z/` (16,441 files)
and the candidate venv copied into place with its console-script shebangs
rewritten. Installed admission passes with identity `25a5352e…`, `/health`
reports ready with `glm_profile: native` and the installed 8-layer decode
pipeline, and one real Chat request returned 200 (`"MLX_OK"`, 11/3 tokens) with
pipeline counters 240 blocks / 30 attempts / 0 failures. The Runtime is left
running on `127.0.0.1:8000`; the [promotion
report](../artifacts/production-mlx0325-20261205T035222Z/report.md) records the
rollback procedure.

### Published benchmark — 2026-12-05

A fresh oMLX External Benchmark campaign on the promoted payload is now the
README's published source and the ledger's `published-20261205` series: same
upstream client revision, settings, corpus and 1K-200K single-cold-request
workload. Cold TTFT is +0.1 to +3.4 % (median +0.4 %), end-to-end −0.1 to +6.0 %
(median +1.4 %) and generation −25.3 to +3.3 % (median −8.0 %) against the
2026-12-03 campaign. These are single observations, not a paired A/B: the 8K
generation row is a low outlier (29.2 tok/s) and three diagnostic cold 8K repeats
on the same process measured 33.7–36.1 tok/s. The campaign therefore establishes
no decode change; prefill dominates long-context end-to-end and is unchanged.
[Report](../artifacts/omlx-external-benchmark-20261205/report.md).
