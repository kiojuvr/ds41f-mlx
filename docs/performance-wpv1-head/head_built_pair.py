"""WP-V1 built-overlay A/B — upstream few-row BF16 head, built into a candidate wheel.

Derived from the audit driver `docs/dspark-target-verify-audit-20261202/
head_paired.py` (which is itself derived from the tracked WP-1 driver). The only
behavioural difference is the new `--paired-built` mode:

  * the measured process runs the **built candidate payload** (a venv whose oMLX
    differs from the admitted payload only in `patches/deepseek_v41/head.py`);
  * the control arm temporarily installs the admitted payload's own
    `project_logits` (loaded from `--built-head PATH`, never modified), so the
    paired requests differ in exactly the one overlaid symbol;
  * the candidate arm runs the wheel's installed `project_logits` unchanged;
  * every pair checks canonical tokens, verify cycle count, rows and settled
    tokens; `--temperature/--seed` exercise non-greedy sampling.

Decision metric is `decode_s` per settled token. `backbone_ms`, acceptance and
row counts explain the result; they do not decide it.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import uuid
from unittest.mock import patch
from pathlib import Path

# The benchmark corpus is the unmodified upstream oMLX client tree
# (jundot/omlx@17fce1d9, admin/bench_corpora); `load_corpus` takes the first
# *code* file, i.e. code_mixed.txt (sha256 ac3fbc6b...b2277a). Override for a
# different host with VERIFY_AUDIT_CORPUS_DIR (not DS41F_*: the Runtime's
# mtp_identity.config rejects unknown DS41F_* settings).
CORPUS_DIR = Path(os.environ.get(
    'VERIFY_AUDIT_CORPUS_DIR', '/tmp/omlx-client/omlx/admin/bench_corpora'))


def slot_hashes(cp) -> list:
    """Per-slot hash of a published checkpoint, with layer/slot/ring position.

    None slots are recorded so [A, None, B] and [A, B, None] cannot compare equal.
    Bit-preserving: every array is re-viewed as raw bytes in its own dtype.
    """
    import hashlib
    import numpy as np
    import mlx.core as mx
    out = []
    for li, layer in enumerate(cp.target):
        for si, arr in enumerate(layer.cache):
            if arr is None:
                out.append(dict(kind='target', layer=li, slot=si, none=True))
                continue
            a = mx.array(arr)
            raw = a.view(mx.uint8)
            mx.eval(raw)
            digest = hashlib.sha256()
            digest.update(str(list(a.shape)).encode())
            digest.update(str(a.dtype).encode())
            digest.update(np.asarray(raw, dtype=np.uint8).tobytes())
            out.append(dict(kind='target', layer=li, slot=si, shape=list(a.shape),
                            dtype=str(a.dtype), sha256=digest.hexdigest()))
    for ri, ring in enumerate(cp.rings):
        keys = ring.keys
        if keys is None:
            out.append(dict(kind='ring', ring=ri, none=True))
            continue
        a = mx.array(keys)
        raw = a.view(mx.uint8)
        mx.eval(raw)
        digest = hashlib.sha256()
        digest.update(str(list(a.shape)).encode())
        digest.update(str(a.dtype).encode())
        digest.update(np.asarray(raw, dtype=np.uint8).tobytes())
        out.append(dict(kind='ring', ring=ri, shape=list(a.shape), dtype=str(a.dtype),
                        sha256=digest.hexdigest()))
    return out


def load_corpus() -> str:
    for candidate in sorted(CORPUS_DIR.glob('*code*')) + sorted(CORPUS_DIR.glob('*')):
        if candidate.is_file():
            return candidate.read_text(errors='replace')
    raise SystemExit(f'no corpus under {CORPUS_DIR}')


def load_head_module(path):
    """Load the admitted payload's head.py as an isolated module (read only)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('wpv1_admitted_head', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--target-tokens', type=int, default=8192)
    ap.add_argument('--generation', type=int, default=128)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--arms', default='adaptive,1,2,3,4,5')
    ap.add_argument('--count-dispatches', action='store_true')
    ap.add_argument('--time-dispatches', action='store_true',
                    help='also time each counted site (3 passes) and report ms per verify cycle')
    ap.add_argument('--time-phases', action='store_true',
                    help='time the model-forward phases (3 passes) and report ms per verify cycle')
    ap.add_argument('--no-engram-prefetch', action='store_true',
                    help='disable the engram prefetch context and its async_eval calls (diagnostic)')
    ap.add_argument('--debug-depth', action='store_true')
    # The paired mode measures "no intervention vs intervention", so the
    # always-on option must not be combinable with it: otherwise both sides of
    # the pair carry the wrapper and the comparison means nothing.
    async_mode = ap.add_mutually_exclusive_group()
    async_mode.add_argument('--paired-async-every', type=int, default=0,
                            help='N>0: run N pairs of (no intervention, async_eval every K layers) in one process')
    async_mode.add_argument('--layer-async-every', type=int, default=0,
                            help='async_eval the layer output every N layers for every arm (0 = off)')
    ap.add_argument('--paired-async-k', type=int, default=8)
    ap.add_argument('--decode-pipeline', action='store_true',
                    help='install the shipped E11 DecodePipeline(8) exactly as ds41f_mlx.serve '
                         'does for mtp-serving-v1 (production default since 0af0910)')
    ap.add_argument('--paired-head', type=int, default=0, metavar='N',
                    help='N>0: run N pairs of (installed per-query BF16 head, upstream '
                         'weight-once NQ head) in one process; scheduling/arithmetic identical '
                         'per row, so canonical tokens and slot state must not move')
    ap.add_argument('--paired-built', type=int, default=0, metavar='N',
                    help='N>0: run N pairs of (admitted head from --built-head, the candidate '
                         'wheel head) in this built-overlay process')
    ap.add_argument('--built-head', default=None, metavar='PATH',
                    help='path to the admitted payload head.py used as the control arm; '
                         'read only, never modified')
    ap.add_argument('--dump-checkpoint', default=None,
                    help='write the newest published checkpoint slot hashes to this path')
    ap.add_argument('--dump-checkpoint-dir', default=None,
                    help='write one checkpoint slot dump per measured request label to this directory')
    ap.add_argument('--temperature', type=float, default=0.0,
                    help='sampling temperature for every measured request (0 = greedy)')
    ap.add_argument('--seed', type=int, default=None,
                    help='request seed; the production MTP session calls mx.random.seed '
                         'with it, so non-greedy arms share one RNG stream')
    ap.add_argument('--strict-async', action='store_true',
                    help='re-raise an async_eval failure instead of recording it')
    ap.add_argument('--host-stress-ms', type=float, default=0.0,
                    help='sleep this long in every Block call (host work injected into the pass)')
    args = ap.parse_args()
    if args.paired_async_every and args.layer_async_every:
        ap.error('--paired-async-every and --layer-async-every are mutually exclusive: '
                 'the paired comparison requires the off side to have no intervention')

    import mlx.core as mx
    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer, prepare_request

    pipeline = None
    if args.decode_pipeline:
        from ds41f_mlx.serve import DECODE_PIPELINE_INTERVAL
        from ds41f_mlx.serving.decode_pipeline import DecodePipeline
        pipeline = DecodePipeline(DECODE_PIPELINE_INTERVAL)
    backend = ProductionMTPBackend(runtime_config=cfg, decode_pipeline=pipeline)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)

    receipt = dict(schema='ds41f.wpv1.head-a.v1',
                   run_id=uuid.uuid4().hex,
                   identity=identity['identity_sha256'],
                   checkpoint=str(cfg.checkpoint_path),
                   generation=args.generation, repeats=args.repeats,
                   target_prompt_tokens=args.target_tokens,
                   temperature=args.temperature, seed=args.seed,
                   decode_pipeline=bool(args.decode_pipeline),
                   arms=args.arms.split(','), rows=[], dispatch=None)
    slot_state = {'label': None}

    def save():
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(receipt, indent=2) + '\n')

    corpus = load_corpus()

    def request_for(target_tokens: int) -> dict:
        # Deterministic: same text for every arm and repeat, so the paired
        # prefix is reused and every arm decodes from the same frontier.
        # Scale the corpus until the prepared prompt lands within 2% of target.
        chars = target_tokens * 4
        best = None
        for _ in range(8):
            body = corpus * (chars // max(1, len(corpus)) + 1)
            request = dict(model='deepseek-v4.1-flash', stream=False,
                           messages=[dict(role='user', content=body[:chars])],
                           max_tokens=args.generation, temperature=args.temperature,
                           reasoning_effort='none')
            if args.seed is not None:
                request['seed'] = args.seed
            prepared = prepare_request('chat_completions', json.dumps(request).encode(),
                                       tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                                       checkpoint=cfg.checkpoint_path, ordinary=True)
            got = len(prepared.token_ids)
            if best is None or abs(got - target_tokens) < abs(best[0] - target_tokens):
                best = (got, request)
            if abs(got - target_tokens) <= target_tokens // 50:
                return request
            chars = max(256, int(chars * target_tokens / max(1, got)))
        return best[1]

    request = request_for(args.target_tokens)
    prepared = prepare_request('chat_completions', json.dumps(request).encode(),
                               tokenizer=tokenizer, recipe_path=cfg.recipe_path,
                               checkpoint=cfg.checkpoint_path, ordinary=True)
    receipt['prompt_tokens'] = len(prepared.token_ids)

    with TestClient(app) as client:
        t0 = time.perf_counter()
        backend.load()
        mx.synchronize()
        receipt['model_load_s'] = round(time.perf_counter() - t0, 3)
        print(f"loaded in {receipt['model_load_s']} s; prompt {len(prepared.token_ids)} tokens",
              flush=True)

        import omlx.patches.mlx_lm_mtp.batch_generator as bg
        original_capture = bg._call_backbone_captured
        original_chain = bg._run_verify_cycle_chain
        # The same _call_backbone_captured also serves the one-token
        # initialisation forward, so only captures made from inside
        # _run_verify_cycle_chain describe a verify pass.
        probe: dict = {'in_chain': False}

        # The production session calls configure_mtp(True, n_mtp_layers=3) for
        # every request (mtp_lifecycle.py:447-449), so a per-request depth has to
        # pass through that call. Wrap it: enabled calls take the arm's depth,
        # disabled calls pass through untouched.
        lm_for_arm = backend._model.language_model
        original_configure = lm_for_arm.configure_mtp
        arm_state = {'depth': 3}

        def configure_mtp_arm(enabled, depth=None, *a, **kw):
            return original_configure(enabled, arm_state['depth'] if enabled else depth, *a, **kw)

        object.__setattr__(lm_for_arm, 'configure_mtp', configure_mtp_arm)

        def capture(model, inputs, cache, **kw):
            if not probe.get('in_chain'):
                return original_capture(model, inputs, cache, **kw)
            t = time.perf_counter()
            out = original_capture(model, inputs, cache, **kw)
            probe.setdefault('submit_ms', []).append((time.perf_counter() - t) * 1000.0)
            probe['captures'] = probe.get('captures', 0) + 1
            return out

        def chain(gen_batch, state, **kw):
            probe['chains'] = probe.get('chains', 0) + 1
            drafts = getattr(state, 'drafts', None)
            probe.setdefault('rows', []).append(
                (int(drafts.shape[0]) + 1) if drafts is not None else 1)
            model = getattr(gen_batch, 'model', None)
            probe['model_depth'] = getattr(model, '_omlx_mtp_depth', None)
            probe['in_chain'] = True
            if args.debug_depth and probe['chains'] <= 3:
                model = getattr(gen_batch, 'model', None)
                print('DEBUG chain', probe['chains'],
                      'state.depth', getattr(state, 'depth', None),
                      'controller', type(getattr(state, 'controller', None)).__name__,
                      'drafts', None if drafts is None else list(drafts.shape),
                      'model.depth', getattr(model, '_omlx_mtp_depth', None),
                      'model.fixed', getattr(model, '_omlx_mtp_depth_fixed', None),
                      'model.same', model is backend._model.language_model,
                      flush=True)
            try:
                return original_chain(gen_batch, state, **kw)
            finally:
                probe['in_chain'] = False

        bg._call_backbone_captured = capture
        bg._run_verify_cycle_chain = chain
        def make_async_installer(every):
            # Returns (scope, stats). `stats` must be inspected after the arm:
            # an async_eval that raises would otherwise be recorded as a normal
            # measurement of the intervention.
            import mlx.core as _mx
            from omlx.patches.deepseek_v41 import language as _lang
            original_block_call = _lang.Block.__call__
            stats = {'layers_seen': 0, 'attempts': 0, 'failures': 0, 'first_error': None}

            def async_block(self, *a, **kw):
                out = original_block_call(self, *a, **kw)
                stats['layers_seen'] += 1
                if stats['layers_seen'] % every == 0:
                    stats['attempts'] += 1
                    try:
                        if isinstance(out, tuple):
                            _mx.async_eval(*[v for v in out if v is not None])
                        elif out is not None:
                            _mx.async_eval(out)
                    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                        stats['failures'] += 1
                        if stats['first_error'] is None:
                            stats['first_error'] = f'{type(exc).__name__}: {exc}'[:300]
                        if args.strict_async:
                            raise
                return out

            return patch.object(_lang.Block, '__call__', async_block), stats

        # --- paired BF16-head experiment (audit 2026-12-02) -------------------
        # The installed head (omlx/patches/deepseek_v41/head.py) launches one
        # threadgroup row per query and re-reads the 129280 x 5120 weight matrix
        # once per query.  The upstream oMLX #4658 head (MIT) keeps the same
        # per-row accumulation order and reduction but loads each weight vector
        # once for all NQ rows.  Because the arithmetic per (query, row) is
        # unchanged, the canonical tokens and the cache slots may not move; only
        # wall time should.  Source: oMLX 3bb9162, omlx/patches/deepseek_v41/head.py.
        _HEAD_NQ_SOURCE = r"""
    const uint row = thread_position_in_grid.x / KL;
    if (row >= N) return;
    const uint lane = thread_index_in_simdgroup % KL;
    float sum[NQ];
    for (int q = 0; q < NQ; ++q) sum[q] = 0;
    for (uint k = lane * 4; k < K; k += KL * 4) {
        const size_t offset = size_t(row) * K + k;
        const float4 a = float4(w[offset], w[offset + 1],
                                w[offset + 2], w[offset + 3]);
        for (int q = 0; q < NQ; ++q) {
            const float4 b = float4(x[q * K + k], x[q * K + k + 1],
                                    x[q * K + k + 2], x[q * K + k + 3]);
            sum[q] += dot(a, b);
        }
    }
    for (int q = 0; q < NQ; ++q) {
        float s = sum[q];
        for (uint offset = KL / 2; offset > 0; offset /= 2)
            s += simd_shuffle_down(s, offset);
        if (lane == 0) y[q * N + row] = s;
    }
"""

        def make_head_patch():
            import mlx.core as _mx
            from functools import cache as _cache
            from omlx.patches.deepseek_v41 import dspark as _dspark
            from omlx.patches.deepseek_v41 import language as _lang

            @_cache
            def _kernel():
                return _mx.fast.metal_kernel(
                    name='audit_v41_bf16_head_nq',
                    input_names=['x', 'w'], output_names=['y'],
                    source=_HEAD_NQ_SOURCE)

            def project(x, weight):
                rows, width = weight.shape
                if (weight.dtype != _mx.bfloat16 or x.shape[-1] != width
                        or not 1 <= x.size // width <= 8 or width % 4 or width < 256
                        or _mx.default_device() == _mx.cpu):
                    return x.astype(_mx.float32) @ weight.astype(_mx.float32).T
                lanes = 16
                return _kernel()(
                    inputs=[x.astype(_mx.float32), weight],
                    template=[('N', rows), ('K', width), ('KL', lanes),
                              ('NQ', x.size // width)],
                    grid=(((rows * lanes + 63) // 64) * 64, 1, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(*x.shape[:-1], rows)],
                    output_dtypes=[_mx.float32])[0]

            head_weight = backend._model.language_model.head.weight
            # Compile every NQ variant the verify path can use before the pair,
            # so the on arm is not measured against a cold Metal pipeline.
            for nq in (1, 2, 3, 4):
                probe_x = _mx.zeros((nq, head_weight.shape[1]), dtype=_mx.bfloat16)
                _mx.eval(project(probe_x, head_weight))
            _mx.synchronize()
            return project, _lang, _dspark

        def head_installer():
            project, _lang, _dspark = make_head_patch()

            class _HeadScope:
                def __init__(self):
                    self.originals = None

                def __enter__(self):
                    self.originals = (_lang.project_logits, _dspark.project_logits)
                    _lang.project_logits = project
                    _dspark.project_logits = project
                    return self

                def __exit__(self, *exc):
                    _lang.project_logits, _dspark.project_logits = self.originals
                    return False

            return _HeadScope()

        # --- WP-V1 built-overlay mode ----------------------------------------
        # The process itself runs the candidate wheel. The control arm installs
        # the admitted payload's own `project_logits` (byte-identical copy at
        # --built-head), so a pair differs in exactly the overlaid symbol.
        from omlx.patches.deepseek_v41 import head as _head_module
        from omlx.patches.deepseek_v41 import language as _lang_module
        from omlx.patches.deepseek_v41 import dspark as _dspark_module

        built_control = None
        if args.built_head:
            built_control = load_head_module(args.built_head)
            receipt['built_head'] = dict(
                control=dict(path=str(Path(args.built_head)),
                             sha256=file_sha256(args.built_head)),
                candidate=dict(path=str(Path(_head_module.__file__)),
                               sha256=file_sha256(_head_module.__file__)),
                note='control is the admitted payload file; candidate is the wheel under test')
            head_weight = backend._model.language_model.head.weight
            # Compile every NQ variant of both kernels before the measured pairs
            # so no arm pays a cold Metal pipeline.
            for nq in (1, 2, 3, 4, 5):
                probe_x = mx.zeros((nq, head_weight.shape[1]), dtype=mx.bfloat16)
                mx.eval(built_control.project_logits(probe_x, head_weight),
                        _head_module.project_logits(probe_x, head_weight))
            mx.synchronize()

        def installed_head_scope():
            class _AdmittedScope:
                def __init__(self):
                    self.originals = None

                def __enter__(self):
                    self.originals = (_lang_module.project_logits,
                                      _dspark_module.project_logits)
                    _lang_module.project_logits = built_control.project_logits
                    _dspark_module.project_logits = built_control.project_logits
                    return self

                def __exit__(self, *exc):
                    _lang_module.project_logits, _dspark_module.project_logits = self.originals
                    return False

            return _AdmittedScope()

        # Per-cycle (rows, accepted, cycle_ms) from the production controller:
        # the raw material for the offline cost-aware scheduling comparison.
        from omlx.patches.deepseek_v41.mtp import AcceptanceDepthController
        cycle_log: list = []
        _orig_observe = AcceptanceDepthController.observe

        def observe_record(self, used, accepted, cycle_ms, time_sample=True):
            cycle_log.append((int(used), int(accepted), round(float(cycle_ms), 3)))
            return _orig_observe(self, used, accepted, cycle_ms, time_sample)

        AcceptanceDepthController.observe = observe_record

        layer_async = None
        layer_async_stats = None
        every = args.layer_async_every
        if every > 0:
            layer_async, layer_async_stats = make_async_installer(every)
            layer_async.start()
        stress = None
        if args.host_stress_ms > 0:
            # Inject host-side work into the SAME loop the model runs, to test
            # whether the pass has host slack (pipelined) or is host-bound.
            from omlx.patches.deepseek_v41 import language as _lang
            original_block = _lang.Block.__call__
            delay = args.host_stress_ms / 1000.0

            def stressed_block(self, *a, **kw):
                time.sleep(delay)
                return original_block(self, *a, **kw)

            stress = patch.object(_lang.Block, '__call__', stressed_block)
            stress.start()
        try:
            def set_arm(arm: str) -> None:
                lm = backend._model.language_model
                if arm == 'adaptive':
                    arm_state['depth'] = 3          # production n_mtp_layers
                    lm._omlx_mtp_depth_fixed = False
                elif arm.startswith('cap'):
                    # Adaptive controller with a different cap: the controller
                    # still returns accepted+1, but may not exceed the cap.
                    arm_state['depth'] = int(arm[3:])
                    lm._omlx_mtp_depth_fixed = False
                else:
                    arm_state['depth'] = int(arm)
                    lm._omlx_mtp_depth_fixed = True
                lm._omlx_mtp_depth = arm_state['depth']
                receipt['arms_applied'] = receipt.get('arms_applied', {})
                receipt['arms_applied'][arm] = dict(requested=arm_state['depth'],
                                                    fixed=lm._omlx_mtp_depth_fixed)

            def run(label: str, arm: str) -> dict:
                slot_state['label'] = label
                set_arm(arm)
                probe.clear()
                cycle_log.clear()
                wall0 = time.perf_counter()
                response = client.post('/v1/chat/completions', json=request)
                wall = time.perf_counter() - wall0
                if response.status_code != 200:
                    raise SystemExit(f'{label}: HTTP {response.status_code} '
                                     f'{response.text[:600]}')
                body = response.json()
                trace = dict(backend.serving_traces[-1])
                stats = trace['mtp_stats']
                cycles = int(probe.get('chains', 0))
                submit = probe.get('submit_ms', [])
                rows = probe.get('rows', [])
                generated = len(trace['canonical_generated'])
                backbone = float(stats.get('backbone_ms') or 0.0)
                submit_total = sum(submit)
                row = dict(
                    label=label, arm=arm, wall_s=round(wall, 3),
                    prompt_tokens=body['usage']['prompt_tokens'],
                    cached_tokens=trace['cached_tokens'],
                    generated=generated,
                    verify_captures=int(probe.get('captures', 0)),
                    canonical_generated=list(trace['canonical_generated']),
                    decode_s=round(float(trace['decode_s']), 4),
                    decode_ms_per_token=round(1000.0 * trace['decode_s'] / generated, 3),
                    decode_tokens_per_s=round(generated / trace['decode_s'], 3),
                    verify_chains=cycles,
                    verify_rows=rows,
                    model_depth=probe.get('model_depth'),
                    mean_rows=round(statistics.fmean(rows), 3) if rows else None,
                    settled_per_chain=round(generated / cycles, 3) if cycles else None,
                    stats=dict(
                        cycles=stats.get('cycles'), accepts=stats.get('accepts'),
                        rejects=stats.get('rejects'),
                        depth_drafted=stats.get('depth_drafted'),
                        depth_accepted=stats.get('depth_accepted'),
                        backbone_ms=round(backbone, 3),
                        mtp_head_ms=round(float(stats.get('mtp_head_ms') or 0.0), 3),
                        sample_ms=round(float(stats.get('sample_ms') or 0.0), 3),
                        cache_ops_ms=round(float(stats.get('cache_ops_ms') or 0.0), 3),
                    ),
                    backbone_per_chain_ms=round(backbone / cycles, 3) if cycles else None,
                    submit_ms_total=round(submit_total, 3),
                    submit_ms_per_chain=round(submit_total / cycles, 3) if cycles else None,
                    submit_share_of_pass=round(submit_total / backbone, 4) if backbone else None,
                    # Everything in backbone_ms outside the capture call.  This
                    # is NOT pure GPU wait: the acceptance/normalisation graph is
                    # built and host_arr.tolist() forces completion inside it.
                    outside_capture_ms_total=round(backbone - submit_total, 3),
                    outside_capture_ms_per_chain=round((backbone - submit_total) / cycles, 3) if cycles else None,
                    # everything in next_token that the five counters do not cover
                    residual_ms_per_token=round(
                        (1000.0 * trace['decode_s']
                         - backbone
                         - float(stats.get('mtp_head_ms') or 0.0)
                         - float(stats.get('sample_ms') or 0.0)
                         - float(stats.get('cache_ops_ms') or 0.0)) / generated, 3),
                    cycles_detail=list(cycle_log),
                )
                receipt['rows'].append(row)
                save()
                print(json.dumps({k: row[k] for k in (
                    'label', 'arm', 'generated', 'decode_ms_per_token', 'settled_per_chain',
                    'mean_rows', 'submit_ms_per_chain', 'outside_capture_ms_per_chain',
                    'residual_ms_per_token')}), flush=True)
                return row

            # One cold request publishes the paired checkpoint; every measured
            # arm then restores the same frontier and decodes the same workload.
            run('warmup', 'adaptive')
            if args.no_engram_prefetch:
                # Diagnostic: None disables both the prefetch context and the
                # engram-boundary async_eval calls in the model forward.
                object.__setattr__(backend._model.language_model,
                                   '_engram_prefetch', None)
                receipt['engram_prefetch_disabled'] = True
                print('engram prefetch disabled for the measured requests', flush=True)
            # Slot dumping must see the measured request's final checkpoint
            # before publish() drops it: the warm-up already published a block
            # for the same token sequence, so the measured request's publish is
            # skipped.  publish() still receives `final`, so hook that, and
            # record which request the checkpoint belongs to.
            slot_captured: list[dict] = []
            slot_restore = None
            if args.dump_checkpoint or args.dump_checkpoint_dir:
                scheduler = getattr(backend, 'scheduler', None)
                authority = (getattr(scheduler, 'checkpoints', None)
                             if scheduler is not None else None)
                if authority is None:
                    print('checkpoint dump: no checkpoint authority', flush=True)
                else:
                    original_publish = authority.publish
                    prompt_len = receipt.get('prompt_tokens') or 0

                    def publish_and_dump(checkpoint, *a, **kw):
                        if (len(checkpoint.tokens) > prompt_len
                                and slot_state['label'] != 'warmup'):
                            try:
                                slots = slot_hashes(checkpoint)
                            except Exception as exc:  # diagnostic must not fail the request
                                print(f'checkpoint dump: hashing failed '
                                      f'({type(exc).__name__}: {exc})', flush=True)
                            else:
                                dump = dict(
                                    run_id=receipt['run_id'],
                                    request=slot_state['label'],
                                    tokens=len(checkpoint.tokens),
                                    prompt_tokens=prompt_len,
                                    target_layers=len(checkpoint.target),
                                    slots_per_layer=(len(checkpoint.target[0].cache)
                                                     if checkpoint.target else 0),
                                    rings=len(checkpoint.rings), slots=slots)
                                slot_captured.append(dump)
                                if args.dump_checkpoint_dir:
                                    out_dir = Path(args.dump_checkpoint_dir)
                                    out_dir.mkdir(parents=True, exist_ok=True)
                                    (out_dir / f"{slot_state['label']}.json").write_text(
                                        json.dumps(dump, indent=1) + '\n')
                        return original_publish(checkpoint, *a, **kw)

                    authority.publish = publish_and_dump
                    slot_restore = (authority, original_publish)

            if args.paired_async_every > 0:
                # Paired design: same process, same prompt, same generation
                # length, intervention toggled between consecutive requests.
                pairs = []
                for i in range(args.paired_async_every):
                    base = run(f'pair{i}-off', 'adaptive')
                    scope, stats = make_async_installer(args.paired_async_k)
                    scope.start()
                    try:
                        interv = run(f'pair{i}-on', 'adaptive')
                    finally:
                        scope.stop()
                    pairs.append(dict(
                        async_attempts=stats['attempts'],
                        async_failures=stats['failures'],
                        async_first_error=stats['first_error'],
                        valid=stats['failures'] == 0 and stats['attempts'] > 0,
                        off_ms_per_token=base['decode_ms_per_token'],
                        on_ms_per_token=interv['decode_ms_per_token'],
                        delta_pct=round(100.0 * (interv['decode_ms_per_token']
                                                 - base['decode_ms_per_token'])
                                        / base['decode_ms_per_token'], 3),
                        off_pass_ms=base['backbone_per_chain_ms'],
                        on_pass_ms=interv['backbone_per_chain_ms'],
                        off_settled=base['settled_per_chain'],
                        on_settled=interv['settled_per_chain'],
                        off_generated=base['generated'], on_generated=interv['generated']))
                valid = [p for p in pairs if p['valid']]
                receipt['paired_async'] = dict(
                    interval_layers=args.paired_async_k, pairs=pairs,
                    pairs_valid=len(valid), pairs_invalid=len(pairs) - len(valid),
                    mean_delta_pct=round(statistics.fmean(p['delta_pct'] for p in valid), 3)
                    if valid else None)
            if args.paired_head > 0:
                # Paired design: consecutive requests, only the BF16 vocabulary
                # head kernel differs. Alternating order cancels thermal drift.
                hpairs = []
                for i in range(args.paired_head):
                    if i % 2 == 0:
                        base = run(f'head{i}-off', 'adaptive')
                        with head_installer():
                            interv = run(f'head{i}-on', 'adaptive')
                    else:
                        with head_installer():
                            interv = run(f'head{i}-on', 'adaptive')
                        base = run(f'head{i}-off', 'adaptive')
                    canonical_identical = (
                        base['canonical_generated'] == interv['canonical_generated'])
                    cycles_match = base['verify_chains'] == interv['verify_chains']
                    rows_match = base['mean_rows'] == interv['mean_rows']
                    settled_match = base['settled_per_chain'] == interv['settled_per_chain']
                    hpairs.append(dict(
                        off_ms_per_token=base['decode_ms_per_token'],
                        on_ms_per_token=interv['decode_ms_per_token'],
                        delta_pct=round(100.0 * (interv['decode_ms_per_token']
                                                 - base['decode_ms_per_token'])
                                        / base['decode_ms_per_token'], 3),
                        off_pass_ms=base['backbone_per_chain_ms'],
                        on_pass_ms=interv['backbone_per_chain_ms'],
                        off_settled=base['settled_per_chain'],
                        on_settled=interv['settled_per_chain'],
                        off_generated=base['generated'], on_generated=interv['generated'],
                        canonical_identical=canonical_identical,
                        cycles_match=cycles_match, rows_match=rows_match,
                        settled_match=settled_match,
                        valid=(base['generated'] == interv['generated']
                               and canonical_identical and cycles_match
                               and rows_match and settled_match)))
                valid = [p for p in hpairs if p['valid']]
                receipt['paired_head'] = dict(
                    kernel='upstream-oMLX-4658-NQ-weight-once, per-row arithmetic unchanged',
                    pairs=hpairs, pairs_valid=len(valid),
                    mean_delta_pct=round(statistics.fmean(p['delta_pct'] for p in valid), 3)
                    if valid else None)
            if args.paired_built > 0:
                if built_control is None:
                    ap.error('--paired-built requires --built-head PATH')
                bpairs = []
                for i in range(args.paired_built):
                    if i % 2 == 0:
                        with installed_head_scope():
                            base = run(f'built{i}-off', 'adaptive')
                        interv = run(f'built{i}-on', 'adaptive')
                    else:
                        interv = run(f'built{i}-on', 'adaptive')
                        with installed_head_scope():
                            base = run(f'built{i}-off', 'adaptive')
                    canonical_identical = (
                        base['canonical_generated'] == interv['canonical_generated'])
                    cycles_match = base['verify_chains'] == interv['verify_chains']
                    rows_match = base['mean_rows'] == interv['mean_rows']
                    settled_match = base['settled_per_chain'] == interv['settled_per_chain']
                    bpairs.append(dict(
                        off_ms_per_token=base['decode_ms_per_token'],
                        on_ms_per_token=interv['decode_ms_per_token'],
                        delta_pct=round(100.0 * (interv['decode_ms_per_token']
                                                 - base['decode_ms_per_token'])
                                        / base['decode_ms_per_token'], 3),
                        off_pass_ms=base['backbone_per_chain_ms'],
                        on_pass_ms=interv['backbone_per_chain_ms'],
                        off_settled=base['settled_per_chain'],
                        on_settled=interv['settled_per_chain'],
                        off_generated=base['generated'], on_generated=interv['generated'],
                        off_rejects=base['stats']['rejects'],
                        on_rejects=interv['stats']['rejects'],
                        off_cycles=base['stats']['cycles'],
                        on_cycles=interv['stats']['cycles'],
                        canonical_identical=canonical_identical,
                        cycles_match=cycles_match, rows_match=rows_match,
                        settled_match=settled_match,
                        valid=(base['generated'] == interv['generated']
                               and canonical_identical and cycles_match
                               and rows_match and settled_match)))
                valid = [p for p in bpairs if p['valid']]
                receipt['paired_head_built'] = dict(
                    control=receipt['built_head']['control'],
                    candidate=receipt['built_head']['candidate'],
                    pairs=bpairs, pairs_valid=len(valid),
                    mean_delta_pct=round(statistics.fmean(p['delta_pct'] for p in valid), 3)
                    if valid else None)
            for _ in range(args.repeats):
                for arm in args.arms.split(','):
                    run(f'{arm}-{_ + 1}', arm)

            if slot_restore is not None:
                slot_restore[0].publish = slot_restore[1]
            if args.dump_checkpoint:
                measured = [c for c in slot_captured if c['request'] != 'warmup']
                if not measured:
                    print('checkpoint dump: no measured-request capture', flush=True)
                else:
                    dump = measured[-1]
                    Path(args.dump_checkpoint).write_text(json.dumps(dump, indent=1) + '\n')
                    print(f'wrote checkpoint dump ({dump["tokens"]} tokens, '
                          f'request {dump["request"]}, {len(dump["slots"])} slots)',
                          flush=True)

            if args.count_dispatches or args.time_dispatches:
                receipt['dispatch'] = count_dispatches(
                    backend, client, request, run, time_sites=args.time_dispatches)
            if args.time_phases:
                receipt['phases'] = time_phases(backend, client, request, run)

            # Determinism: compare SEQUENCES (tuples), not the token ids inside
            # them.  `set().union(*tuples)` would union token ids and report a
            # difference even when every arm returns the same 128-token list.
            by_arm: dict[str, set] = {}
            for row in receipt['rows']:
                if row['label'] == 'warmup':
                    continue
                by_arm.setdefault(row['arm'], set()).add(tuple(row['canonical_generated']))
            receipt['canonical_tokens_identical_across_repeats'] = {
                arm: len(seqs) == 1 for arm, seqs in by_arm.items()}
            receipt['canonical_sequences_identical_to_adaptive'] = {
                arm: seqs == by_arm['adaptive'] for arm, seqs in by_arm.items()} \
                if 'adaptive' in by_arm else {}
            receipt['canonical_distinct_sequences_across_arms'] = len(
                set().union(*by_arm.values())) if by_arm else 0
            receipt['canonical_tokens_identical_across_arms'] = (
                receipt['canonical_distinct_sequences_across_arms'] == 1)

            # Verify-scope check and explicit marginal costs: the per-row
            # numbers must come from the same rows the tables are built from.
            fixed = []
            consistency = {}
            for row in receipt['rows']:
                if row['label'] == 'warmup':
                    continue
                consistency[row['label']] = dict(chains=row['verify_chains'],
                                                 captures=row['verify_captures'])
                # Only arms that really used a fixed width feed the row-cost
                # slope; a cap<N> arm is adaptive and does not.
                applied = receipt.get('arms_applied', {}).get(row['arm'], {})
                if applied.get('fixed') is True:
                    fixed.append(row)
            receipt['verify_cycle_consistency'] = consistency
            receipt['aggregation'] = dict(
                decode_tokens_per_s='median over repeats',
                decode_ms_per_token='median over repeats',
                mean_rows='mean over repeats',
                settled_per_chain='mean over repeats',
                pass_and_submit_ms='mean over repeats',
                per_row_marginal='least-squares slope over fixed-depth arms, '
                                 'mean pass (or mean settled tokens) versus mean rows')

            def slope(pairs):
                n = len(pairs)
                if n < 2:
                    return None
                mx_ = sum(x for x, _ in pairs) / n
                my = sum(y for _, y in pairs) / n
                num = sum((x - mx_) * (y - my) for x, y in pairs)
                den = sum((x - mx_) ** 2 for x, _ in pairs)
                return None if not den else num / den

            widths = {round(r['mean_rows'], 3) for r in fixed}
            if len(widths) >= 2:
                rows_vs_pass = [(r['mean_rows'], r['backbone_per_chain_ms']) for r in fixed]
                rows_vs_submit = [(r['mean_rows'], r['submit_ms_per_chain']) for r in fixed]
                rows_vs_tokens = [(r['mean_rows'], r['settled_per_chain']) for r in fixed]
                receipt['derived'] = dict(
                    pass_ms_per_row=round(slope(rows_vs_pass) or 0, 3),
                    submit_ms_per_row=round(slope(rows_vs_submit) or 0, 3),
                    tokens_per_row=round(slope(rows_vs_tokens) or 0, 4),
                    arms_in_fit=len(fixed), distinct_widths=len(widths))
            elif fixed:
                # A slope needs two different widths; one fixed arm has none.
                receipt['derived'] = dict(pass_ms_per_row=None, submit_ms_per_row=None,
                                          tokens_per_row=None, arms_in_fit=len(fixed),
                                          distinct_widths=len(widths))
            health = client.get('/health').json()
            if layer_async_stats is not None:
                receipt['layer_async'] = dict(site='Block.__call__ after each layer group',
                                              **layer_async_stats)
            receipt['decode_pipeline'] = health.get('decode_pipeline')
            receipt['final_health'] = {k: health.get(k) for k in
                                       ('status', 'model_ready', 'active_requests',
                                        'queued_requests', 'fatal_error')}
        finally:
            if layer_async is not None:
                layer_async.stop()
            if stress is not None:
                stress.stop()
            bg._call_backbone_captured = original_capture
            bg._run_verify_cycle_chain = original_chain
            AcceptanceDepthController.observe = _orig_observe
    save()
    print('wrote', args.output, flush=True)
    return 0


def time_phases(backend, client, request, run, passes=3) -> dict:
    """Time the model-forward phases inside the verify capture.

    The counting flag is raised only around `_call_backbone_captured` calls made
    from `_run_verify_cycle_chain` -- the exact region the inside-capture
    denominator measures.  (An earlier version raised it for the whole chain,
    which also timed calls outside the capture.)  `mx.async_eval` is keyed by
    caller and thread because it is called from more than one place and may run
    on a prefetch thread, whose wall time overlaps the main thread instead of
    nesting inside it.
    """
    import mlx.core as mx
    from unittest.mock import patch
    import omlx.patches.mlx_lm_mtp.batch_generator as bg
    from omlx.patches.deepseek_v41 import language as lang
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
    from omlx.patches.deepseek_v41.engram import Engram, NgramHash
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection
    from mlx_lm.models import cache as mlx_cache

    timings: dict[str, float] = {}
    calls: dict[str, int] = {}
    state = {'layer': None, 'counting': False, 'in_chain': False,
             'chain_thread': None, 'captures': 0, 'chains': 0}

    def bump(name: str) -> None:
        calls[name] = calls.get(name, 0) + 1

    def timed(name: str, original, split: bool = False, caller: bool = False):
        def call(*a, **kw):
            if not state['counting']:
                return original(*a, **kw)
            key = name
            if caller:
                frame = sys._getframe(1)
                thread = ('chain' if threading.get_ident() == state['chain_thread']
                          else 'other')
                where = 'in_block' if state['layer'] is not None else 'outside'
                key = (f'{name}@{frame.f_code.co_name}:{frame.f_lineno}@{thread}'
                       f'__{where}')
            elif split:
                key = f'{name}__{"in_block" if state["layer"] is not None else "outside"}'
            bump(key)
            t0 = time.perf_counter()
            try:
                return original(*a, **kw)
            finally:
                timings[key] = timings.get(key, 0.0) + (time.perf_counter() - t0) * 1000.0
        return call

    lm = backend._model.language_model
    layer_count = len(lm.layers)
    block_calls = {'n': 0}

    def block_wrapper(original):
        def call(*a, **kw):
            state['layer'] = block_calls['n'] % layer_count
            block_calls['n'] += 1
            if not state['counting']:
                try:
                    return original(*a, **kw)
                finally:
                    state['layer'] = None
            bump('Block')
            t0 = time.perf_counter()
            try:
                return original(*a, **kw)
            finally:
                timings['Block'] = timings.get('Block', 0.0) + (time.perf_counter() - t0) * 1000.0
                state['layer'] = None
        return call

    original_chain = bg._run_verify_cycle_chain

    def chain(gen_batch, mtp_state, **kw):
        state['in_chain'] = True
        state['chain_thread'] = threading.get_ident()
        state['chains'] += 1
        try:
            return original_chain(gen_batch, mtp_state, **kw)
        finally:
            state['in_chain'] = False

    original_capture = bg._call_backbone_captured

    def capture_scope(model, inputs, cache, **kw):
        if not state['in_chain']:
            return original_capture(model, inputs, cache, **kw)
        state['counting'] = True
        state['captures'] += 1
        try:
            return original_capture(model, inputs, cache, **kw)
        finally:
            state['counting'] = False

    scopes = [patch.object(bg, '_run_verify_cycle_chain', chain),
              patch.object(bg, '_call_backbone_captured', capture_scope),
              patch.object(lang.Block, '__call__', block_wrapper(lang.Block.__call__))]
    for name, owner, attr, split in (
            ('backbone_impl', bg, '_call_backbone_impl', False),
            ('forward', lang.LanguageModel, '_forward', False),
            ('extract', DeepseekV41Cache, 'extract', False),
            ('make_mask', mlx_cache.ArraysCache, 'make_mask', False),
            ('engram_hash', NgramHash, '__call__', False),
            ('quantized_matmul', mx, 'quantized_matmul', True),
            ('mean', mx, 'mean', True),
            ('repeat', mx, 'repeat', True),
            ('broadcast_to', mx, 'broadcast_to', True),
            ('projection', QuantizedProjection, '__call__', True),
            ('engram', Engram, '__call__', False),
            ('async_eval', mx, 'async_eval', True)):
        original = getattr(owner, attr)
        scopes.append(patch.object(owner, attr,
                                   timed(name, original, split, caller=(name == 'async_eval'))))
    for scope in scopes:
        scope.start()
    rows = []
    try:
        for index in range(passes):
            block_calls['n'] = 0
            rows.append(run(f'phase-{index + 1}', 'adaptive'))
    finally:
        for scope in reversed(scopes):
            scope.stop()

    cycles = max(1, state['captures'])
    inside = statistics.fmean(r['submit_ms_per_chain'] for r in rows)
    per_phase = {name: dict(calls_per_cycle=round(calls.get(name, 0) / cycles, 2),
                            ms_per_cycle=round(total / cycles, 3),
                            share_of_inside=round(total / cycles / inside, 4) if inside else None)
                 for name, total in sorted(timings.items(), key=lambda kv: -kv[1])}

    # Chain-thread calls only: a prefetch-thread eval overlaps the main thread
    # and must not be subtracted from _forward.
    async_model = sum(total for name, total in timings.items()
                      if name.startswith('async_eval@') and '@chain__outside' in name)
    async_in_block = sum(total for name, total in timings.items()
                         if name.startswith('async_eval@') and '@chain__in_block' in name)
    async_other = sum(total for name, total in timings.items()
                      if name.startswith('async_eval@') and '@other__' in name)
    # Disjoint, main-thread terms only.  `__outside` means "outside a Block
    # frame", not "disjoint from the other phases" -- a projection outside Block
    # contains quantized_matmul outside Block, so those are not added.
    exclusive = ('extract', 'make_mask', 'engram_hash', 'engram',
                 'repeat__outside', 'broadcast_to__outside', 'mean__outside')
    outside_exclusive = sum(timings.get(name, 0.0) for name in exclusive
                            if not name.startswith('async_eval'))
    forward = timings.get('forward', 0.0)
    residual = forward - timings.get('Block', 0.0) - async_model - outside_exclusive
    over = (timings.get('Block', 0.0) + async_model + outside_exclusive - forward) / cycles
    return dict(
        scope=('perf_counter around the model-forward phases while counting is active only '
               'inside _call_backbone_captured calls made from _run_verify_cycle_chain (the '
               'same region as the inside-capture denominator); forward/backbone_impl are '
               'cumulative and contain Block; mx.async_eval is keyed by caller:line@thread'),
        chains=state['chains'],
        captures=state['captures'],
        passes=cycles,
        inside_capture_ms_per_cycle=round(inside, 3),
        forward_ms_per_cycle=round(forward / cycles, 3),
        block_ms_per_cycle=round(timings.get('Block', 0.0) / cycles, 3),
        async_eval_model_ms_per_cycle=round(async_model / cycles, 3),
        async_eval_in_block_ms_per_cycle=round(async_in_block / cycles, 3),
        async_eval_other_thread_ms_per_cycle=round(async_other / cycles, 3),
        block_exclusive_ms_per_cycle=round(
            (timings.get('Block', 0.0) - async_in_block) / cycles, 3),
        outside_exclusive_ms_per_cycle=round(outside_exclusive / cycles, 3),
        forward_residual_ms_per_cycle=round(residual / cycles, 3),
        residual_interpretable=(residual >= 0),
        residual_note=('Block + chain-thread model-side async_eval + the disjoint outside '
                       'phases exceed _forward by %.3f ms/cycle; a negative residual means '
                       'the phases overlap or the timer sees a region the denominator does '
                       'not, so it must not be read as overhead' % over) if residual < 0 else
                      'residual = _forward - Block - chain-thread model-side async_eval - '
                      'disjoint outside; async_eval inside a Block frame is a sub-term of '
                      'Block and other-thread async_eval is listed separately, not subtracted',
        by_phase=per_phase,
        overhead_note=('each wrapped call adds one perf_counter pair (~0.1-2 us depending on '
                       'nesting); the inside-capture time is measured in the same run'),
    )


def count_dispatches(backend, client, request, run, time_sites=False) -> dict:
    """Counting pass — never timed; every wrapper only increments an int.

    Wraps the production call sites *imported into* the oMLX language module
    (so the wrappers are the ones the model actually calls) plus the native
    `glm_moe_dsa.fast` symbols and the MLX ops used by the projections.
    Per-layer attribution comes from swapping `lm.layers[i]` with a proxy, the
    same mechanism the prefill tap uses.
    """
    from unittest.mock import patch
    import omlx.patches.mlx_lm_mtp.batch_generator as bg
    from omlx.patches.deepseek_v41 import language as lang
    from omlx.custom_kernels.glm_moe_dsa import fast

    counters: dict[str, int] = {}
    timings: dict[str, float] = {}
    per_layer: dict[int, dict[str, int]] = {}
    # Counting is enabled only while the verify forward is being built, so the
    # totals describe ONE verify pass and not the whole request (which also
    # contains the terminal/bootstrap forwards).
    state = {'layer': None, 'counting': False, 'passes': 0}

    def bump(name: str) -> None:
        if not state['counting']:
            return
        counters[name] = counters.get(name, 0) + 1
        if state['layer'] is not None:
            bucket = per_layer.setdefault(state['layer'], {})
            bucket[name] = bucket.get(name, 0) + 1

    lang_names = ('quantize_paired_swiglu_activation', 'quantize_swiglu_activation',
                  'project_logits', 'fused_hc_post', 'fused_hc_pre_norm',
                  'fused_hc_projection', 'sinkhorn', 'packed_index_scores',
                  'packed_index_topk', 'packed_sparse_attention', 'pack_activation',
                  'quantize_activation', 'combine_sorted_experts')
    fast_names = ('deepseek_v41_packed_attention', 'deepseek_v41_grouped_expert',
                  'deepseek_mxfp4_gather_qmm_pair_concat_blocks',
                  'deepseek_mxfp4_gather_qmm_blocks', 'glm_moe_weighted_sum')

    def counting(original, name):
        def call(*a, **kw):
            # The numerator must cover the same region as the denominator: only
            # verify-forward calls are timed (the initialisation/terminal
            # forwards also traverse these symbols).
            if not state['counting']:
                return original(*a, **kw)
            bump(name)
            if not time_sites:
                return original(*a, **kw)
            t0 = time.perf_counter()
            try:
                return original(*a, **kw)
            finally:
                timings[name] = timings.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0
        return call

    lm = backend._model.language_model
    layer_count = len(lm.layers)
    block_calls = {'n': 0}

    def block_wrapper(original):
        def call(*a, **kw):
            state['layer'] = block_calls['n'] % layer_count
            bump('Block')
            block_calls['n'] += 1
            timed = time_sites and state['counting']
            t0 = time.perf_counter() if timed else 0.0
            try:
                return original(*a, **kw)
            finally:
                if timed:
                    timings['Block'] = (timings.get('Block', 0.0)
                                        + (time.perf_counter() - t0) * 1000.0)
                state['layer'] = None
        return call

    # Counting covers exactly one verify cycle: it is enabled around
    # _run_verify_cycle_chain, so the one-token initialisation forward (which
    # uses the same _call_backbone_captured) is excluded.
    original_chain_for_count = bg._run_verify_cycle_chain

    def chain_counting(gen_batch, mtp_state, **kw):
        state['counting'] = True
        state['passes'] += 1
        try:
            return original_chain_for_count(gen_batch, mtp_state, **kw)
        finally:
            state['counting'] = False

    # No proxy objects: the model does membership/iteration checks on
    # lm.layers, and a proxy it does not recognise breaks the request.
    scopes = [patch.object(bg, '_run_verify_cycle_chain', chain_counting),
              patch.object(lang.Block, '__call__', block_wrapper(lang.Block.__call__))]
    scopes += [patch.object(lang, name, counting(getattr(lang, name), name))
               for name in lang_names]
    scopes += [patch.object(fast, name, counting(getattr(fast, name), name))
               for name in fast_names]
    for scope in scopes:
        scope.start()
    try:
        counters.clear(); timings.clear(); per_layer.clear(); block_calls['n'] = 0
        # Timing perturbs the pass, so sample three requests; counting alone
        # keeps its original single-pass behaviour.
        timing_rows = []
        for index in range(3 if time_sites else 1):
            block_calls['n'] = 0
            timing_rows.append(run(f'dispatch-count-{index + 1}', 'adaptive'))
        row = timing_rows[-1]
    finally:
        for scope in reversed(scopes):
            scope.stop()

    total = sum(counters.values())
    passes = max(1, state['passes'])
    result = dict(
                scope='inside _run_verify_cycle_chain only (one verify cycle; excludes the initialisation forward)',
                verify_cycles=state['passes'],
                stats_cycles=sum(r['stats']['cycles'] for r in timing_rows),
                counts_match_cycles=(state['passes']
                                     == sum(r['stats']['cycles'] for r in timing_rows)),
                verify_forwards_counted=state['passes'],
                per_verify_forward_total=round(total / passes, 1),
                per_verify_forward_by_site={k: round(v / passes, 2)
                                            for k, v in sorted(counters.items(), key=lambda kv: -kv[1])},
                per_layer_mean=round(total / passes / max(1, len(per_layer)), 2),
                layers_observed=sorted(per_layer),
                counted_row=dict(label=row['label'], generated=row['generated'],
                                 decode_ms_per_token=row['decode_ms_per_token']))
    if time_sites:
        passes = max(1, state['passes'])
        inside = statistics.fmean(r['submit_ms_per_chain'] for r in timing_rows)
        result['timing'] = dict(
            scope=('perf_counter around each wrapped site while counting is enabled inside '
                   '_run_verify_cycle_chain; Block is the whole layer and contains the leaf sites'),
            passes=passes,
            inside_capture_ms_per_cycle=round(inside, 3),
            ms_per_cycle_by_site={name: round(total / passes, 3)
                                  for name, total in sorted(timings.items(), key=lambda kv: -kv[1])},
            share_of_inside_capture={name: round(total / passes / inside, 4) if inside else None
                                     for name, total in sorted(timings.items(), key=lambda kv: -kv[1])},
            overhead_note=('each wrapped call adds one perf_counter pair (~0.1 us); the '
                           'inside-capture time is measured in the same run, so the shares '
                           'include that overhead'))
    return result


if __name__ == '__main__':
    raise SystemExit(main())
