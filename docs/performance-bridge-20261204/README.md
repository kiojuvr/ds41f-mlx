# Performance bridge — candidate `7a0ecbc` (2026-12-04)

**Decision: not adopted.** The mandatory bridge for candidate wheel `d6185167`
(source `7a0ecbc`) was measured with the old arm still current. The 8K primary
paired median is inside the control arm's run-to-run noise band, and the
candidate is an identity-preserving rebuild: every executable file is
byte-identical to the current arm. There is therefore no performance effect to
adopt and no independent forcing reason (security, ABI, required capability).
`current_arm` remains `prod-2026-12-03-capacity-freeze`; the candidate is
retained as semantic evidence and the measured bridge is recorded in the ledger.

This is the first complete rehearsal of the update chain: semantic conformance
(`docs/semantic-edition/receipts/candidate-7a0ecbc-conforms.json`, 30/30
required seams) → mandatory performance bridge → decision. It also calibrates
the harness noise floor that the next (MLX) update will be judged against.

## 1. Design and fixed policy

The semantic edition (`flash-1017-sem-v1`) and its
`adoption_policy.performance` were fixed before the measurement:

- **Primary metric** — median end-to-end generation rate (completion tokens /
  generation seconds) on the standard 8K cold workload, repeated at 32K and 128K
  and reported separately.
- **Repetitions** — three alternating paired repetitions per arm; median and
  min/max; a single run is not a decision.
- **Minimum effect** — paired median improvement must exceed
  `max(1%, 2 × control-arm run-to-run spread)`.
- **Guardrails** — TTFT within the same noise rule, MLX peak memory not beyond
  1%, no invariant seam failure.
- **Design** — one changed variable is A/B. This candidate combines no platform
  update with the wheel change: MLX, MLX-LM, oMLX, the five overlays, the
  checkpoint and every dependency are identical between the arms, so the
  platform-only arm **B equals A**. The bridge is therefore A/B with
  counterbalanced pairs **A1→C1, C2→A2, A3→C3** (AB / BA / AB).

Both arms run the ordinary in-process production app (`ProductionMTPBackend`,
`mtp-serving-v1`, native GLM, paired MTP, `DecodePipeline(8)`), on the admitted
Flash-1017 checkpoint, one model instance at a time, same host, same corpus and
same harness. The harness is `tools/bench_public_mtp.py`, SHA-256
`e12470d7848194789b7ee7c2ec4761375bab7b624d0a3e6cdab8fb49bb4ca3b4` in every
run; each run generates 256 tokens for 8K/32K/128K/256K cold prompts and three
~256K retained-prefix continuations. `reasoning_effort` is `none`, sampling is
the ordinary stochastic default.

The 2026-12-04 receipt is the **pre-warm-up** protocol (harness `e12470d7…`).
The benchmark now prepends a discarded warm-up: a different short prompt
(8 tokens, the same ordinary defaults) is sent before the measured cases, so
lazy compilation and first-call setup are absorbed while the measured 8K remains
cache-cold. The warm-up is recorded in every new run receipt (`warmup.status`)
and is required for new-installation runs. A same-code A/A re-baseline measures
the post-warm-up run-to-run spread; the next bridge's minimum effect is
recomputed from its own control arm, so no edition change is implied.

The 2026-12-05 same-code warm-up A/A measured an 8K A spread of 8.375 %
(minimum effect 16.750 %), a C spread of 7.094 %, and a paired median of
−4.189 % on byte-identical code. The warm-up removes first-call setup but not the
8K run-to-run noise; the 32K case (2.24 % minimum effect in this bridge) is the
lower-noise performance signal. The performance decision metric is a policy
question, not a harness default.

This directory's receipt is the **H1 historical bridge** (8K primary, 3 pairs).
The current policy is **H5 — upstream tracking** (`flash-1017-sem-v5`):
following the latest upstream is the adoption reason; per-change verification is
proportional, the final combined configuration runs the comprehensive gates, and
one 8K/32K smoke run looks for obvious anomalies only. The full bridge is a
diagnostic tool for a specific question or anomaly, not an adoption condition.

## 2. Identities

| Item | Arm A (current) | Arm C (candidate) |
| --- | --- | --- |
| Wheel SHA-256 | `2f31bcd95087765ebee8e757c82fcd894c2941de37b9e583f957e4adbdbb28b6` | `d6185167097de6362ce59012d4791804bb084bca4f40a0bed69583134c039bad` |
| Source commit | `fa0eee44a4c4e946f38ccef854d230fdd677ba37` | `7a0ecbcfcadab5d89e4025e8a08ce177071b9ff1` |
| Installed manifest SHA-256 | `ccb395d096ae044dd2adf25696a99d5dad34a7cd0c2ba4b18672e0c09d822f00` | `30659e891c8f1a82b92079a09dc97f4f3db8cef0b7066484749b8b5fccd84019` |
| Installation | `/Volumes/SDXC-512/ds41f-1017` | `/Volumes/SDXC-512/ds41f-candidate-a9bc961` |
| Execution identity | `1c2c5c385e9a5812880a9f5007a9b704edfecc6bf77b27d7a72c68dcabde1545` | identical |
| Dependencies | MLX 0.32.2, MLX-LM `0.31.4.dev132+g94cdcae13`, oMLX 0.7.0 + five overlays, Flash-1017, `flash-1017-pre-woa-fp8-v1` | identical |

### Payload identity (the decisive check)

The two installed environments were compared file by file (excluding
`__pycache__`/`*.pyc`):

| Tree | Files | Difference |
| --- | --- | --- |
| `lib/python3.13/site-packages` (full) | 15,052 vs 15,052 | 4 files, all wheel provenance |
| `ds41f_mlx` | 126 vs 126 | only `execution_manifest.json` (`provenance.source_commit`) |
| `omlx` | 692 vs 692 | none |
| `share/ds41f-mtp` (Recipe) | 2 vs 2 | none |

The four differing site-packages files are `ds41f_mlx/execution_manifest.json`
(`ccb395d0…` → `30659e89…`), `ds41f_mlx-0.23.0.dist-info/{RECORD,
direct_url.json, uv_cache.json}`. The remaining 125 `ds41f_mlx` files hash to
the same tree digest `4885caed174d69f48ee7dfcdd6f05b3e7b4e3ac0ed270e3909a7fc006d6b849b`;
the `omlx` tree digest is
`eb034e59663b8eaea5c86df52cad1841fd02b9180fbf9be73456652bf893827c` and the
Recipe digest `4d7c5b5095b94b75f3e7d4a0ef3c3ffdd4bcbd980f5782502587fd3df312999b`
in both arms. MLX peak memory after the 8K case is bit-identical in all six
runs (`319,434,669,376` bytes). **The candidate executes the same payload as
the current arm; a performance difference is impossible by construction, so
every measured delta below is harness/thermal noise.**

## 3. Results

Rates are completion tokens / generation seconds. The control spread is
`(max(A) − min(A)) / median(A) × 100`; the minimum effect is
`max(1%, 2 × control spread)`.

| Case | A median | A min/max | C median | C min/max | Paired deltas | Paired median | Control spread | Minimum effect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **8192 cold (primary)** | 25.186 | 24.625 / 26.507 | 25.729 | 24.188 / 26.802 | −2.93, −3.96, +8.84 % | **−2.93 %** | 7.47 % | **14.94 %** |
| 32768 cold | 24.451 | 24.261 / 24.535 | 25.236 | 23.710 / 27.532 | +3.21, −2.27, +12.22 % | +3.21 % | 1.12 % | 2.24 % |
| 131072 cold | 22.355 | 21.914 / 22.989 | 23.678 | 23.009 / 24.417 | +5.00, +6.21, +5.92 % | +5.92 % | 4.81 % | 9.62 % |
| 262144 cold | 21.964 | 21.710 / 22.503 | 21.217 | 20.922 / 21.228 | −4.75, −2.22, −5.72 % | −4.75 % | 3.61 % | 7.23 % |
| 262144 cont. 1 | 21.564 | 21.305 / 21.663 | 21.336 | 21.063 / 22.763 | −2.33, −1.51, +6.84 % | −1.51 % | 1.66 % | 3.33 % |
| 262144 cont. 2 | 21.844 | 21.820 / 22.879 | 21.287 | 20.416 / 21.748 | −6.96, −6.54, −0.33 % | −6.54 % | 4.85 % | 9.70 % |
| 262144 cont. 3 | 22.505 | 21.273 / 22.743 | 21.407 | 20.326 / 22.221 | +4.46, −10.63, −4.88 % | −4.88 % | 6.53 % | 13.07 % |

The primary result is **inside the noise band and negative**; no adoption on
performance is possible. The 32K case crosses its case-local threshold, but the
payloads are byte-identical and the primary metric and the 128K check do not:
that is multiple-comparison noise, not an effect. The large spread (control
7.47 %, candidate replicas up to 10.2 % on the same code) is itself the useful result:
this harness, on this host, cannot resolve a 3 % 8K difference in three pairs.

TTFT guardrail (paired median over the three pairs):

| Case | A median (s) | C median (s) | Paired median | Threshold | Pass |
| --- | --- | --- | --- | --- | --- |
| 8192 cold | 19.158 | 19.122 | +0.001 % | 3.14 % | yes |
| 32768 cold | 40.702 | 40.633 | −0.169 % | 1.00 % | yes |
| 131072 cold | 157.146 | 156.770 | −0.163 % | 1.00 % | yes |
| 262144 cold | 335.855 | 335.879 | +0.007 % | 1.00 % | yes |
| 262144 cont. 1–3 | 0.869 / 0.867 / 0.855 | 0.874 / 0.874 / 0.859 | −0.32 % / +0.30 % / +1.02 % | 2.17–3.73 % | yes |

Peak memory is within 0.00002 % on every case (8K is bit-identical), far below
the 1 % guardrail. The semantic precondition holds: the candidate receipt is
`conforms` with `adoption_eligible`, `evidence_verified` and
`coverage_complete` true, 30/30 required seams (archived as
`docs/semantic-edition/receipts/candidate-7a0ecbc/`).

## 4. Decision

`adoption_policy.performance` decides: an effect inside the noise band is not an
adoption reason; adopt only for an independent forcing reason with the measured
cost recorded. Neither condition holds:

- **Performance** — primary paired median −2.93 % < 14.94 % minimum effect.
- **Independent reason** — the candidate adds no security, ABI or capability
  change. Its only delta is the wheel provenance (`execution_manifest`
  `source_commit`, `RECORD`, `direct_url.json`, `uv_cache.json`); every
  executable file is byte-identical to the deployed arm, so the 30/30
  conformance evidence covers the code that is running.

The ledger therefore keeps `current_arm = prod-2026-12-03-capacity-freeze` and
records `bridge.status = measured` with `decision = not_adopted`. The candidate
receipt and its tracked evidence bundle remain the first real `conforms`
receipt on a candidate execution. A provenance-only adoption of the certified
wheel would not be justified by this bridge: it would be a policy exception
requiring a separately recorded independent adoption reason and explicit
operator authorization, and this campaign records neither. The measured
payload is identical, so such a step would change only wheel provenance, not
behavior; it is not proposed here.

## 5. Baseline implications for the next MLX update

This campaign fixes the comparison protocol for the platform update the
three-baseline split exists for:

- **Semantic baseline** — an MLX/MLX-LM/oMLX update does not change the edition.
  The edition changes only on an official checkpoint/reference/API event. The
  same 30 seams and predeclared tolerances apply; an out-of-tolerance seam is
  localized and the candidate is rejected or reworked, never accepted by
  widening a tolerance.
- **Execution baseline** — a new platform needs a new candidate wheel and its
  own 30-seam receipt. The certificate does not transfer between code trees;
  only a byte-identical rebuild (as here) shares it.
- **Performance baseline** — a platform-only update is **A/B**: A = current
  arm, B = the platform-only rebuild, and B is the adoption candidate (report
  `B−A`). A combined platform+code update is **A/B/C**: B = platform-only
  control, C = platform+code candidate (`B−A`, `C−B`, `C−A`). The minimum effect
  is recomputed from each bridge's own A control spread; the 2026-12-04 floor
  at 8K (7.47 % spread → 14.94 % threshold) calibrates this harness and host,
  but it is not a standing next-time threshold. A platform effect inside the
  band is not an adoption reason; the ledger appends the adopted arm and a new
  performance series only after the decision, and retains every earlier series.

## 6. Evidence

The capture-time raw runs stay under `.deploy/bridge/` (gitignored); the tracked
byte copies are `raw/*.json.gz` together with `raw/manifest.json`. The manifest
records each run's label, gzip hash, JSON hash, capture time and capture path;
each `json_sha256` equals the corresponding `bridge.json` `runs[].sha256`, so the
tracked bundle and the machine receipt verify each other in a clean checkout
(`gzip -dc raw/<file> | sha256sum`). `aggregate.py --raw-manifest` checks the
label, gzip hash, JSON hash and recorded AB/BA/AB capture order, and refuses the
same run bytes twice even when the mtime check is skipped.

| Run | End | Raw JSON SHA-256 | Worktree HEAD at capture |
| --- | --- | --- | --- |
| A1 | 12:51:12 JST | `9cfbf2c770f79dabfdffa34fa2e80b0948def62824ecb0ec7f52f23482695b78` | `fc19cf33723c` |
| C1 | 13:03:58 JST | `8413daa164f94191681cdf4df224ba7aa307a6289cf7a4948c3e0ba79465a823` | `fc19cf33723c` |
| C2 | 13:16:43 JST | `a4262d40087b7194c451077c18e13fdfb3ed5bd5f2d33afbd8fc5ca96473efd7` | `fc19cf33723c` |
| A2 | 16:40:08 JST | `54fbc244c6950faa5e65452d66f56f55481f2891680710de602a3573153d6319` | `16bd6e8cbd52` |
| A3 | 16:52:56 JST | `96a8b054d2326c1ef3877e0e0bf8f3717e402a4ddc2cd01f79a51a0ed1390665` | `16bd6e8cbd52` |
| C3 | 17:05:41 JST | `2d319516463bab362cb989c8064d4deeff953ec25e24fb829d58b873ca626184` | `16bd6e8cbd52` |

The first A1/C1 pair was re-run (`…-pair1b`) after the 128K case was added to
the harness; the earlier 8K/32K/256K-only run is not part of this bridge. The
harness bytes are identical in all six runs (`e12470d7…`); the later three runs
were taken with that change committed.

`bridge.json` (this directory) is the machine receipt: run paths/hashes, the
per-arm wheel and execution identity, the installation records that identify each
measured wheel, the tracked raw bundle, platform, per-case rates, paired deltas,
spreads, thresholds and guardrails. The strict edition checker regenerates every
case, guardrail and verdict from the hash-verified raw runs and the tracked
installation record (wheel and execution identity per arm), and compares them to
the receipt and the ledger. Future benchmark runs record the installed wheel in
each run receipt, so the installation record is captured at measurement time. `aggregate.py` regenerates it from the six raw runs and refuses a
non-counterbalanced, non-identical or duplicated set; it does not decide
adoption. The ledger records the decision and the receipt hash. The strict
edition checker cross-checks that ledger summary against `bridge.json`, verifies
the candidate conformance receipt (hash, `conforms`, execution wheel/identity,
and the pinned semantic-edition id/hash) and requires an independent reason when
a non-performance bridge is adopted.

```sh
python3 docs/performance-bridge-20261204/aggregate.py \
  --arm-a .deploy/bridge/arm-a-pair1b.json .deploy/bridge/arm-a-pair2.json .deploy/bridge/arm-a-pair3.json \
  --arm-c .deploy/bridge/arm-c-pair1b.json .deploy/bridge/arm-c-pair2.json .deploy/bridge/arm-c-pair3.json \
  --arm-a-venv /Volumes/SDXC-512/ds41f-1017 \
  --arm-c-venv /Volumes/SDXC-512/ds41f-candidate-a9bc961 \
  --installation-record docs/performance-bridge-20261204/installation-wheels.json \
  --raw-manifest docs/performance-bridge-20261204/raw/manifest.json \
  --out docs/performance-bridge-20261204/bridge.json
```

Replay from the tracked bundle (the manifest supplies the capture times and
paths, so this reproduces the committed `bridge.json` byte for byte):

```sh
tmp=$(mktemp -d)
for f in docs/performance-bridge-20261204/raw/*.json.gz; do
  gzip -dc "$f" > "$tmp/$(basename "$f" .gz)"
done
python3 docs/performance-bridge-20261204/aggregate.py \
  --arm-a "$tmp/arm-a-pair1b.json" "$tmp/arm-a-pair2.json" "$tmp/arm-a-pair3.json" \
  --arm-c "$tmp/arm-c-pair1b.json" "$tmp/arm-c-pair2.json" "$tmp/arm-c-pair3.json" \
  --arm-a-venv /Volumes/SDXC-512/ds41f-1017 \
  --arm-c-venv /Volumes/SDXC-512/ds41f-candidate-a9bc961 \
  --installation-record docs/performance-bridge-20261204/installation-wheels.json \
  --raw-manifest docs/performance-bridge-20261204/raw/manifest.json \
  --out "$tmp/bridge.json"
cmp "$tmp/bridge.json" docs/performance-bridge-20261204/bridge.json
```
