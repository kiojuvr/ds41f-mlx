# WP-V1 — few-row BF16 vocabulary head, built-overlay acceptance

**Implemented 2026-12-02; adopted into Production 2026-12-03.** This is the
implementation and acceptance evidence for WP-V1 of
[the DSpark Target Verify upstream audit](../dspark-target-verify-upstream-audit.md#f1-primary-work-package--wp-v1-adopt-the-upstream-few-row-bf16-head-alone).
The overlay is landed in the build chain (`third_party/mtp/head-weight-once.patch`,
last entry in `ds41f_mlx/mtp_setup.py:OVERLAYS`) and installed in the admitted
Production payload; the pre-adoption built-overlay measurements below remain the
acceptance evidence.

## What changed

One file: `omlx/patches/deepseek_v41/head.py`. The installed kernel launches one
threadgroup row per query and re-reads the 129,280 × 5,120 BF16 matrix
(1.323 GB) once per query. The overlay loops all `NQ` query rows inside one
weight load while keeping each query's dot/reduction order; the applicability
predicate and the FP32 matmul fallback stay byte for byte:

| Retained from the installed payload | Not adopted from upstream v0.7.1 |
| --- | --- |
| `1 <= rows <= 5` | `MAX_ROWS = 8` / later 16 |
| BF16, `x.shape[-1] == width`, `width % 4`, `width >= 256`, `rows >= 4096`, GPU | — |
| FP32 matmul fallback for every other input | — |
| kernel name `v41_bf16_head_fp32_output`, FP32 output layout | — |

The overlay's file hashes are pinned in `third_party/mtp/head-weight-once.json`
(upstream `jundot/omlx` #4658, commit `3bb91628`, v0.7.1, MIT-licensed file in an
Apache-2.0 repository).

## Candidate payload

Built from the retained source export plus the five ordered overlays, not from
the working tree:

```sh
mkdir -p /tmp/wpv1/build
tar -xzf third_party/mtp/omlx-source.tar.gz -C /tmp/wpv1/build
cd /tmp/wpv1/build
for p in compressed-growth bit-exact-kernels template-reuse context-copy head-weight-once; do
  patch --batch --forward --fuzz=0 -p1 -i "$OLDPWD/third_party/mtp/$p.patch"
done
python setup.py bdist_wheel        # setuptools 84.2.1 / wheel 0.48.0, Python 3.13.15
```

The wheel is `omlx-0.7.0-py3-none-any.whl`, SHA-256
`fbbf5525e4405a8bbc441ae07a6da60ae8870a734248fcc4911682cd056a73b3`. The source
export's own head.py reconstructs the installed payload's file byte for byte
(`4cc40064…`); the overlay yields `e53419fb…`.

The measurement venv is a copy of the admitted payload's venv with the candidate
wheel reinstalled (`--no-deps`) and the frozen native GLM bundle retained. A
recursive comparison of `site-packages/omlx` against the admitted payload
(excluding `__pycache__`/`*.dist-info`) reports **exactly one differing file**:
`patches/deepseek_v41/head.py`. No `ds41f_mlx` source was rebuilt for the
experiment; the installed Runtime wheel is the admitted one.

## Leaf check — predicate and arithmetic (`head_leaf_check.py`)

Run inside the candidate payload with the admitted payload's head.py as control
(`head-leaf.json`):

- 13/13 predicate cases select the same branch: 1-5 rows kernel; 6/8/0 rows,
  non-BF16 weight, `width % 4 != 0`, `width < 256`, `rows < 4096` and CPU fall
  back to matmul in both modules;
- 1-5 row outputs on the **real** 129,280 × 5,120 BF16 head weight are
  bit-identical (`max_abs_error = 0.0`, `mx.array_equal` true) in every case;
- a row from a 5-row call is bit-identical to the same row projected alone, in
  both modules (the weight-once loop does not couple rows).

`tests/test_head_weight_once.py` pins the same contract from the retained
archive (17 tests: overlay identity, predicate/fallback parity, bit identity,
row independence); it passes in the candidate payload. Run it with a >=120 s
timeout: the test module itself executes in under a second, but the session
`tests/conftest.py` admission fixture runs `inspect_payload()`, which spends
~40 s on this host walking the native closure with `otool`.

## Built-overlay A/B (E11 on)

Method: one process per context (`head_built_pair.py`), production
`ProductionMTPBackend` + `create_app` + `TestClient`, `mtp-serving-v1`,
`DecodePipeline(8)` installed exactly as `serve.py` does, temperature 0, 64
tokens, one prompt per context, 3 pairs of consecutive requests with alternating
order. The measured process runs the **candidate wheel**; the control arm
temporarily installs the admitted payload's own `project_logits` (loaded from the
admitted file, SHA-256 `4cc40064…`), so the paired requests differ in exactly the
one overlaid symbol. Every pair requires equal generated length, canonical
sequence, verify cycle count, rows per pass and settled tokens.

| Context | Prompt | off ms/token | on ms/token | Δ per token | Verify pass off → on |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2K | 2,026 | 40.748 | 37.961 | **−6.879 %** | 68.29 → 64.68 ms (−5.28 %) |
| 8K | 8,159 | 37.676 | 34.849 | **−7.510 %** | 71.22 → 67.22 ms (−5.62 %) |
| 32K | 33,143 | 35.634 | 32.667 | **−8.291 %** | 76.21 → 71.60 ms (−6.05 %) |
| 128K | 134,311 | 43.428 | 40.487 | **−6.771 %** | 71.42 → 67.64 ms (−5.29 %) |

- 12/12 pairs eligible; the canonical 64-token sequence, cycle count, rows and
  settled tokens are identical in every pair; E11 recorded 0 `async_eval`
  failures (1,300 / 1,160 / 1,035 / 1,275 attempts at 2K/8K/32K/128K).
- All six arms per context published **bit-identical 283-slot checkpoints** at
  the same frontier (2,090 / 8,223 / 33,207 / 134,375 tokens); `None` slots,
  shapes, dtypes and SHA-256 all match.
- Per-pair deltas: 2K −6.619/−6.833/−7.185; 8K −7.405/−7.628/−7.498;
  32K −8.020/−8.299/−8.555; 128K −6.946/−6.620/−6.746.
- `off_pass_ms` is `backbone_ms` per verify cycle; the pass falls 3.6-4.6 ms while
  the per-token effect is larger because the three-row draft head (also
  overlaid, outside the verify capture) is included in `decode_s`.
- Warm request wall time (same request, prompt prefix already cached by the
  warm-up; 64 tokens): 2.820 → 2.687 s (2K), 2.631 → 2.445 s (8K),
  2.541 → 2.350 s (32K), 3.209 → 3.021 s (128K); non-greedy 8K
  2.607 → 2.421 s. These are warm-decode request walls, not TTFT.

The per-token effect is smaller than the audit's in-process −8.1 to −8.4 %.
The controlled variables that moved: these runs produced different prompts
(2,026 vs 2,033; 8,159 vs 8,182 tokens) and, at 8K, a lower acceptance
(2.207 vs 2.56 settled tokens per pass, 29 vs 25 cycles per 64 tokens), so the
same absolute head saving is divided by more fixed per-cycle cost. Absolute
ms/token are also higher here than in the audit receipts (e.g. 8K off 37.68 vs
34.15), so cross-session absolute times are not comparable; only the paired
deltas are claimed.

## Non-greedy gate (temperature 0.8, fixed seed)

8K, 3 pairs, `temperature=0.8`, request `seed=20261202` (the production MTP
session applies it with `mx.random.seed` at session start):

- 3/3 pairs valid; identical 64-token sampled sequence in both arms and across
  all six requests; 16 rejections per arm and 28 cycles in every arm, i.e. the
  rejection → partial rollback → continuation path ran;
- the six arms' 283-slot checkpoints are bit-identical at frontier 8,246;
- Δ per token −7.579 / −7.935 / −7.522 % (mean −7.679 %).

## Live two-turn session (`session_built.py`)

`create_app` + `mtp-serving-v1` + `DecodePipeline(8)`, one fresh process per arm,
two turns through `/v1/sessions/{id}/chat/completions` (turn 2 continues turn 1,
prompt 30,000 chars ≈ 9,005 tokens):

| Arm | Load | Turn 1 | Turn 2 | Slots |
| --- | ---: | ---: | ---: | ---: |
| control (admitted head) | 93.5 s | 36.143 ms/token, 26 cycles, 0 cached | 29.868 ms/token, 20 cycles, 9,005 cached | 283 @ 9,081 |
| candidate (wheel head) | 93.6 s | 33.265 ms/token, 26 cycles, 0 cached | 27.127 ms/token, 20 cycles, 9,005 cached | 283 @ 9,081 |

Both turns: identical canonical tokens, identical response-content SHA-256,
identical prompt/cached accounting and cycle counts; turn-2 checkpoints are
bit-identical (`session.json`). Turn 2 wall time 2.364 → 2.125 s.

## Live HTTP session (`live_session.py`)

The same two turns through a real server, one arm at a time, `--host
127.0.0.1 --port 8111`. A copied venv's console scripts still carry the admitted
venv's shebang, so each arm is started by its **own interpreter** explicitly:

    <venv>/bin/python -I serve_arm.py --identity-out FILE \
        --profile mtp-serving-v1 --host 127.0.0.1 --port 8111

`serve_arm.py` imports the same `omlx.patches.deepseek_v41.head` module the
server will use and writes its resolved path and SHA-256 **from the serving
process** before handing control to `ds41f_mlx.serve`. The two arm identities
are therefore distinct and recorded:

| Arm | Interpreter | Loaded head SHA-256 |
| --- | --- | --- |
| control | `/Volumes/SDXC-512/ds41f-1017/bin/python` | `4cc40064…` (admitted) |
| candidate | `/tmp/wpv1/venv/bin/python` | `e53419fb…` (overlay) |

- both turns return HTTP 200 with **identical SSE content** (turn-1 SHA-256
  `0d0e48ae…`, turn-2 `732669ac…`) and identical usage: turn 1 8,941 prompt /
  64 completion / 0 cached, turn 2 9,017 prompt / 64 completion / **9,005 cached
  (12 miss)**;
- `/health` after the turns: `DecodePipeline` installed at **interval 8**, **287
  async_eval attempts, 0 failures** in both arms;
- `live-session.json` requires both serving identities to match the overlay's
  tracked `before`/`after` hashes (`4cc40064…` / `e53419fb…`), validates the
  mandatory usage fields (total = prompt + completion, cache hit/miss
  consistency, 64 completion tokens), requires the E11 interval to be 8,
  requires turn-2 cached tokens > 0 (the continuation really reused the prefix),
  and requires two turns per arm;
  raw arm receipts and identity files are under
  `artifacts/wpv1-head/live-raw/`.

## Production adoption (2026-12-03)

Authorized by the user ("採用に向けて進めてください"). The admitted Runtime at
`/Volumes/SDXC-512/ds41f-1017` was rebuilt with the five-overlay oMLX payload
and the `c035f55` Runtime manifest, installed in place, re-admitted and left
running on `127.0.0.1:8000`.

- Wheels: oMLX `935d8cec…`, ds41f_mlx `bfe2769e…`; installed head `e53419fb…`
  (was `4cc40064…`); manifest `provenance.overlays` lists five overlays and
  `source_commit=c035f55…`.
- `ds41f inspect` PASS with the **same** admitted identity `1c2c5c38…`;
  checkpoint, `flash-1017-pre-woa-fp8-v1` numerics, Recipe, native GLM and
  dependencies unchanged. A full installed-vs-rollback diff shows only
  `head.py`, `mtp_setup.py` (OVERLAYS tuple), the ds41f manifest and package
  metadata changed; capacity/vision/thinking code is byte-identical.
- Remaining F.1 gates on the installed payload: cold TTFT 20.50 → 20.93 s
  (+2.1 %, within the admitted payload's own 1.6 % run-to-run spread; content
  and usage identical), MLX peak after load and after an 8K request
  **bit-identical** (311,557,023,676 B and 319,454,592,220 B), seeded
  high-thinking reasoning SHA identical, 96×96 image request content/usage
  identical, 8K built A/B **−7.45 / −7.50 %** per token with identical canonical
  tokens and 4 arms × 283 slots at frontier 8,223, and an identical live
  two-turn session (cached 9,005, continuation true).
- Rollback: `/Volumes/SDXC-512/ds41f-1017-wpv1-rollback-20261202T151726Z/`
  (`previous-runtime.tar.gz`, `46e6ff5b…`, 1,018 files byte-identical to the
  admitted tree).
- Production E2E: two Chat Completions requests (2,314 prompt / 64 completion)
  at 200 with identical content; the second reused 2,312 cached tokens
  (10.775 s cold → 2.559 s paired hit); `/health` `DecodePipeline(8)` 355
  attempts, 0 failures. Full record:
  `artifacts/production-wpv1-20261202T151726Z/report.md`.
- Scope: multimodal is a synthetic PNG smoke (not the full image suite);
  capacity refusals are covered by byte-identical code plus admission PASS, not
  a driven refusal workload; TTFT is one cold code prompt.

## What this evidence is and is not

- It **is** a built-payload measurement: the candidate arm executes the wheel's
  installed `project_logits`; the control arm executes a byte-identical copy of
  the admitted payload's file. The rest of the payload is the admitted one.
- It is warm-cache, one prompt per context, greedy 64-token decode (plus one
  non-greedy 8K case), one active request. The A/B runs use the production app
  in-process; the session gate also runs through a real `ds41f-serve` HTTP
  process. It is **not** a whole-request or DeepSeek Harness session benchmark.
- **Not measured by this gate:** cold-start TTFT / prefill latency (every
  measured request reuses the warm-up prefix), peak memory / allocator headroom,
  and capacity/admission/multimodal/thinking-control workloads. The overlay
  changes only the post-layer vocabulary projection and its 1-5-row output is
  bit-identical, so those paths have no separate head behaviour; that is an
  argument from scope plus the leaf test, not a measurement. Admission did pass
  for the candidate payload, and no run failed or was killed under memory
  pressure.
- MTP admission does not hash Python sources by design
  (`execution_identity.check_installed_packages`: "the MTP manifest must not seal
  Python sources"; native payloads are hashed). The candidate therefore reports
  the admitted `identity_sha256` `1c2c5c38…`; the head SHA-256 pair above is the
  arm identity, not the admission identity. A Python-only overlay does not
  change the admission digest, so this evidence — not the identity — is what
  distinguishes the candidate.
- Production now runs this overlay (see "Production adoption"): the build chain,
  the installed payload and the deployment evidence all name the same five
  overlays and the same head hashes. The earlier "build chain only" state is
  historical.

## Files

| File | Contents |
| --- | --- |
| `head_built_pair.py` | Paired driver derived from the audit driver; adds `--paired-built` / `--built-head`, `--temperature` / `--seed`, per-pair validity, checkpoint dumps and the admitted-head control scope. |
| `head_leaf_check.py` | Predicate parity + bit identity on the real head weight, candidate vs admitted file. |
| `session_built.py` | In-process two-turn stateful session, one process per arm, turn-2 slot comparison. |
| `live_session.py` | Live two-turn HTTP client; records the serving process's head identity, compares SSE content, usage and the E11 pipeline snapshot, and refuses missing turns/arms. |
| `serve_arm.py` | Explicit-interpreter server launcher used by the live arms; writes the loaded head path/SHA-256 from the serving process. |
| `deploy_gate.py` | Deployment gates: cold TTFT, thinking (fixed seed), image request over HTTP, and in-process MLX/process peak memory with the loaded head identity. |
| `summarise.py` | Reads receipts + checkpoint dumps. Fails closed unless the inputs are exactly 2K/8K/32K/128K with prompt/target lengths in each context's range (±2 %), each has head hashes matching the overlay `before`/`after`, `DecodePipeline(8)` with attempts/failures, 3 valid pairs and 64 generated tokens per arm, and the non-greedy run has 3 pairs, 64 tokens, rejections on both arms. Every dump must carry the receipt's `run_id`, its `prompt_tokens`, and `tokens == prompt + 64`, and all six arm dumps must have 283 identical slots; empty/missing/mixed input is exit 2. |
| `head-experiment.json` | Tracked summary of the four greedy contexts and the non-greedy case. |
| `head-leaf.json` | Leaf-check output (13 guard cases, 5 bit-identity rows, 5 row-independence rows). |
| `session.json` | In-process two-turn session comparison (canonical/content/slots). |
| `live-session.json` | Live HTTP two-turn comparison: expected overlay hashes vs serving identities, content, validated usage, continuation cache and E11 snapshot. |
| `sha256sums.txt` | Hashes of this directory's files. |

Raw receipts and per-arm checkpoint dumps (untracked):
`artifacts/wpv1-head/full-{2k,8k,32k,128k}.json`,
`full-8k-ng.json`, `slots-*/`, `session-raw/`, `live-raw/`.

Both summaries were exercised against mutated copies: a single greedy context,
the same 8K receipt used as all four contexts, the valid four-context receipts
paired with the 8K checkpoint directory, one dump's `run_id` changed, a greedy
pair with 1 generated token, a candidate head hash equal to the admitted one,
`DecodePipeline(16)` in one greedy receipt, a non-greedy receipt with
`generation=1`, a missing arm dump, a live arm with a missing head hash, a live
receipt with `usage=null`, and a live candidate interval of 16 all fail (exit 2
for `summarise.py`, exit 1 for `live_session.py`). The tracked summaries are
produced only from the complete receipts.

## Reproduction

```sh
# candidate payload (once)
#   build the wheel as above, then copy the admitted venv and reinstall:
ditto /Volumes/SDXC-512/ds41f-1017 /tmp/wpv1/venv
uv pip install --python /tmp/wpv1/venv/bin/python --no-deps --reinstall \
  /tmp/wpv1/build/dist/omlx-0.7.0-py3-none-any.whl

cd docs/performance-wpv1-head
export DS41F_CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
export VERIFY_AUDIT_CORPUS_DIR=/tmp/omlx-client/omlx/admin/bench_corpora
CONTROL=/Volumes/SDXC-512/ds41f-1017/lib/python3.13/site-packages/omlx/patches/deepseek_v41/head.py

/tmp/wpv1/venv/bin/python -I head_leaf_check.py --installed-head "$CONTROL" \
  --output head-leaf.json

for spec in "2033 2k" "8182 8k" "33009 32k" "132864 128k"; do
  set -- $spec
  DS41F_KV_ROOT=/tmp/wpv1/kv-$2 /tmp/wpv1/venv/bin/python -I head_built_pair.py \
    --output /tmp/wpv1/full-$2.json --target-tokens "$1" --generation 64 \
    --repeats 0 --arms adaptive --paired-built 3 --built-head "$CONTROL" \
    --decode-pipeline --dump-checkpoint-dir /tmp/wpv1/slots-$2
done

DS41F_KV_ROOT=/tmp/wpv1/kv-ng /tmp/wpv1/venv/bin/python -I head_built_pair.py \
  --output /tmp/wpv1/full-8k-ng.json --target-tokens 8192 --generation 64 \
  --repeats 0 --arms adaptive --paired-built 3 --built-head "$CONTROL" \
  --decode-pipeline --temperature 0.8 --seed 20261202 \
  --dump-checkpoint-dir /tmp/wpv1/slots-ng

DS41F_KV_ROOT=/tmp/wpv1/kv-session /tmp/wpv1/venv/bin/python -I session_built.py \
  --both --built-head "$CONTROL" --out /tmp/wpv1/session.json

# live HTTP session: start one arm at a time with its own interpreter
PYTHONDONTWRITEBYTECODE=1 DS41F_KV_ROOT=/tmp/wpv1/kv-live-control \
  /Volumes/SDXC-512/ds41f-1017/bin/python -I serve_arm.py \
  --identity-out /tmp/wpv1/live-control-identity.json \
  --profile mtp-serving-v1 --host 127.0.0.1 --port 8111 &
/tmp/wpv1/venv/bin/python -I live_session.py --base-url http://127.0.0.1:8111 \
  --server-identity /tmp/wpv1/live-control-identity.json \
  --out /tmp/wpv1/live-control.json
# repeat with /tmp/wpv1/venv/bin/python for the candidate arm, then:
/tmp/wpv1/venv/bin/python -I live_session.py --summarise \
  /tmp/wpv1/live-control.json /tmp/wpv1/live-candidate.json \
  --out /tmp/wpv1/live-session.json
```

The corpus is `code_mixed.txt` from the upstream oMLX client tree
(`jundot/omlx@17fce1d9`, `admin/bench_corpora`), SHA-256
`ac3fbc6b16bf18cbc76fd022c1d9ff1b1c4484587815ea6a882b9c7731b2277a`.
One model instance at a time; Production was stopped for every run and was not
started again.
