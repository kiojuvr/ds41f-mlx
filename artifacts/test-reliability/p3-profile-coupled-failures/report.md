# P3 profile-coupled focused failures — resolved

**Scope: test and qualification-tool change; no product code, no Runtime
deployment, no admission-limit change.** The finding
`fnd_0mwyx7htwfsqjkj61` recorded five failures that reproduce on clean `HEAD`
(`9f655ac`) when the focused suites run against the installed production closure.
This record classifies all five, makes each one deterministic in the closure the
suite actually runs in, and retains the before/after logs.

Environment: macOS 26.5.2, Apple M3 Ultra 512 GiB. Checkout
`/Volumes/SDXC-512/ds41f-mlx` at **`ee71a11`** plus this change; installed Runtime
`/Volumes/SDXC-512/ds41f-1017` (source **`f2233ae`**, **not changed here**), whose
manifest admits **`flash-1017` / `flash-1017-pre-woa-fp8-v1`**. Python 3.13.15,
pytest 9.1.1.

## 1. Before

[Before log](before.log), a pre-fix worktree at `ee71a11`, same selection:

```
5 failed, 60 passed in 206.26s
FAILED tests/test_cold_messages_continuation.py::test_normal_admission_refuses_before_start[pixel]
FAILED tests/test_cold_messages_reconstruction.py::test_qualification_miss_admission[pixel]
FAILED tests/test_partial_messages_reconstruction.py::test_partial_hit_pre_native_refusal[pixel]
FAILED tests/test_m47_resource_admission.py::test_current_native_resource_identity_positive
FAILED tests/test_partial_diagnostic_admission.py::test_actual_installed_transformers_import_order[False]
```

A full-suite run after fixing those five ([first full log](full-first.log)) then
exposed **nine more of the same class** that the focused finding never reached:

```
9 failed, 1826 passed, 171 subtests passed in 489.97s
FAILED tests/test_context_copy.py::test_actual_dspark_target_rejects_copies_and_feeds_controller[0,1,2]
FAILED tests/test_m46_state_production.py::test_block_source_reuse_candidate_tail_lifecycle_matches_m45[0,1,2,4]
FAILED tests/test_m46_state_production.py::test_subordinate_mutation_failure_burns_all_original_objects[after]
FAILED tests/test_template_reuse.py::test_connected_current_baseline
```

## 2. Cause

The suite is defined for the installed production closure: the session fixture
leans on the installed package's manifest, and the cold/partial Messages
qualification tools refuse any profile other than admitted Flash-1017 numerics.
Of the five recorded, four were **profile-coupled expectations** that never pinned
the profile they name; one was **environment-independent** and had been broken
since `58d5395`. The full-suite run exposed nine more items of the same
profile-coupled class in four test functions.

| Failure | Mechanism | Environment-dependent? |
|---|---|---|
| three `[pixel]` cases | The autouse fixture binds the installed variant, so `prepare_multimodal` marks the request `sequential_pixel_validation=True` (`flash-1017`). The fault then injects a 17,777,216-pixel span after preparation and expects the aggregate guard that only the `flash` profile retains. | yes |
| m47 identity | `assert installed_test_variant.name == 'flash'` was a literal baseline tripwire; the provisioned manifest admits `flash-1017`. Only that line fails: `check_dispatch(PIN)` passes under both variants. | yes |
| import-order `[False]` | `58d5395` added a `numerical_profile()` call to `prepare_multimodal`. An unadmitted isolated probe is now refused during preparation, before its late-transformers-origin check. The same failure reproduces with the checkout imported first, so no closure difference is involved. | **no** |
| nine more items, four functions (full suite only) | Synthetic tiny models with float32 weights run the real packed attention forward. The installed `flash-1017` `pre_wo_a` profile quantizes bfloat16 attention output, so every one fails with `pre_wo_a requires BF16 and complete 32-feature blocks`; the identity `flash` profile returns the input unchanged. | yes |

[Profile probe](profile-probe.log) records the policy split that the three pixel
cases assumed:

```
flash-1017 | source_pixel_validation: sequential_per_image | max_request_pixels: None
flash      | source_pixel_validation: aggregate_fresh      | max_request_pixels: 16777216
flash-1017 | injected 17,777,216-pixel span -> accepted
flash      | injected 17,777,216-pixel span -> refused: fresh_vision_pixel_budget
```

## 3. Change

- The three `[pixel]` cases pin
  `ds41f_mlx.execution_identity.numerical_profile` to `flash-original-woa-v1` for
  the pixel parameterization only, before the fixture prepares. The fault now
  exercises the aggregate guard it names, and every other parameterization keeps
  running against the installed production profile. Precedent: the flash and
  flash-1017 branches are already pinned this way in
  `tests/test_fresh_vision_pixels.py` and `tests/test_fresh_vision_patch_admission.py`.
- `test_current_native_resource_identity_positive` asserts the fixture returned one
  of the package-fixed `VARIANTS` instead of a literal name; the manifest, not the
  test, authenticates the provisioned variant. `check_dispatch(PIN)` is unchanged.
- `tools/qualify_transformers_import_order.characterize(early=False)` records the
  admitted-only preparation refusal as `preparation_refusal` and continues to the
  late import-order characterization. The test asserts the refusal **and** keeps
  the original late `non-installed executable origin: transformers` expectation;
  the `early=True` branch asserts no refusal occurred.
- The four full-suite test functions with float32 synthetic targets
  (`test_context_copy.py`, two in `test_m46_state_production.py`,
  `test_template_reuse.py`) pin the same identity profile: their targets exercise
  cache/state lifecycle structure, and the production profile's bfloat16
  quantization is a different boundary than the one under test.

No product code, admission limit, manifest or Runtime installation changed.

## 4. After

[After log](after-focused.log), same selection on this checkout:

```
65 passed in 208.17s
```

[Import-order characterization](import-order-false.json) now records both
properties:

```
preparation_refusal: numerical execution requires installed MTP admission
late_error: non-installed executable origin: transformers
after locations type: PosixPath | before locations type: str
```

The profile-policy suite is unchanged and still green:
`tests/test_fresh_vision_pixels.py tests/test_fresh_vision_patch_admission.py`
(16 passed). Full suite on this checkout: **1835 passed, 171 subtests passed in
481.89s** ([full-after.log](full-after.log)), against 9 failed / 1826 passed
before the second batch ([full-first.log](full-first.log)).

## 5. What this establishes and does not

- Establishes: the five recorded failures are either explicitly profile-pinned or
  closure-independent; the focused selection is green on the installed production
  closure; the legacy `flash` aggregate-pixel policy remains exercised by explicit
  pins; the installed-closure identity test derives its variant from the manifest.
- Does **not** change product behavior, admission limits or the installed Runtime.
- Does **not** restore the removed disposable `flash` verification environment;
  the suite is defined for the default `flash-1017` closure, and
  [verification.md](../../docs/verification.md) now provisions that variant and
  states the pinning rule.
- Establishes the full-suite result on the installed production closure recorded
  in [full-after.log](full-after.log): 1835 passed and 171 subtests passed with no
  failures, so the recorded five plus the nine same-class full-suite items are
  resolved and a new failure on this closure is again distinguishable from the
  known baseline.

## Reproduce

```sh
cd /Volumes/SDXC-512/ds41f-mlx
PY=/Volumes/SDXC-512/ds41f-1017/bin/python
$PY -m pytest tests/test_cold_messages_continuation.py \
  tests/test_cold_messages_reconstruction.py tests/test_partial_messages_reconstruction.py \
  tests/test_m47_resource_admission.py::test_current_native_resource_identity_positive \
  tests/test_partial_diagnostic_admission.py -q
$PY -m pytest tests -q
```
