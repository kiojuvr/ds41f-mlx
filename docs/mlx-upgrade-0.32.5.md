# MLX 0.32.5 / main HEAD upgrade plan — proposal (2026-12-05)

**Status: proposed, no build or measurement yet.** The current production arm stays
`prod-2026-12-03-capacity-freeze` on MLX 0.32.2 / mlx-metal 0.32.2 / mlx-lm
`0.31.4.dev132+g94cdcae13`, oMLX 0.7.0 with the five ordered overlays, and edition
`flash-1017-sem-v1` (`95ab49f9…`). This plan records the proposed upstream target
and the selected PRs; it is not an adoption decision.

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
