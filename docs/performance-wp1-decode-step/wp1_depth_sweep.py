"""WP-1 — decode step economics: forced verify-depth sweep on the production path.

Diagnostic only. No `ds41f_mlx/` or installed-oMLX file is modified:

  * the in-process HTTP app is the ordinary production app (`create_app`),
  * the arm is forced through the model's own `_omlx_mtp_depth` and
    `_omlx_mtp_depth_fixed` attributes — the same per-instance values the
    upstream `set_mtp_depth()` copies onto the model at load, read again by
    `_mtp_depth_fixed(model)` on every request,
  * two module-level call sites are wrapped with `perf_counter` only, to split
    the cycle into graph-submission and host-sync time:
    `_call_backbone_captured` (submission) and `_run_verify_cycle_chain` (cycle,
    row count),
  * `--count-dispatches` adds a counting pass (never timed) that wraps the
    production call sites imported into `omlx.patches.deepseek_v41.language` and
    the `glm_moe_dsa.fast` symbols.

Decision metric is `decode_s` per settled token. `backbone_ms`, acceptance and
row counts explain the result; they do not decide it.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

CORPUS_DIR = Path('/tmp/omlx-client/omlx/admin/bench_corpora')


def load_corpus() -> str:
    for candidate in sorted(CORPUS_DIR.glob('*code*')) + sorted(CORPUS_DIR.glob('*')):
        if candidate.is_file():
            return candidate.read_text(errors='replace')
    raise SystemExit(f'no corpus under {CORPUS_DIR}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--target-tokens', type=int, default=8192)
    ap.add_argument('--generation', type=int, default=128)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--arms', default='adaptive,1,2,3,4,5')
    ap.add_argument('--count-dispatches', action='store_true')
    ap.add_argument('--debug-depth', action='store_true')
    args = ap.parse_args()

    import mlx.core as mx
    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile='mtp-serving-v1')
    identity = inspect(cfg)
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app, load_v41_tokenizer, prepare_request

    backend = ProductionMTPBackend(runtime_config=cfg)
    backend.dependency_identity = identity['identity_sha256']
    tokenizer = load_v41_tokenizer(cfg.recipe_path)
    app = create_app(profile='mtp-serving-v1', runtime_config=cfg, backend=backend)

    receipt = dict(schema='ds41f.wp1.decode-step.v1',
                   identity=identity['identity_sha256'],
                   checkpoint=str(cfg.checkpoint_path),
                   generation=args.generation, repeats=args.repeats,
                   target_prompt_tokens=args.target_tokens,
                   arms=args.arms.split(','), rows=[], dispatch=None)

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
                           max_tokens=args.generation, temperature=0,
                           reasoning_effort='none')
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
        probe: dict = {}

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
            t = time.perf_counter()
            out = original_capture(model, inputs, cache, **kw)
            probe.setdefault('submit_ms', []).append((time.perf_counter() - t) * 1000.0)
            return out

        def chain(gen_batch, state, **kw):
            probe['chains'] = probe.get('chains', 0) + 1
            drafts = getattr(state, 'drafts', None)
            probe.setdefault('rows', []).append(
                (int(drafts.shape[0]) + 1) if drafts is not None else 1)
            model = getattr(gen_batch, 'model', None)
            probe['model_depth'] = getattr(model, '_omlx_mtp_depth', None)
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
            return original_chain(gen_batch, state, **kw)

        bg._call_backbone_captured = capture
        bg._run_verify_cycle_chain = chain
        try:
            def set_arm(arm: str) -> None:
                lm = backend._model.language_model
                if arm == 'adaptive':
                    arm_state['depth'] = 3          # production n_mtp_layers
                    lm._omlx_mtp_depth_fixed = False
                else:
                    arm_state['depth'] = int(arm)
                    lm._omlx_mtp_depth_fixed = True
                lm._omlx_mtp_depth = arm_state['depth']
                receipt['arms_applied'] = receipt.get('arms_applied', {})
                receipt['arms_applied'][arm] = dict(requested=arm_state['depth'],
                                                    fixed=lm._omlx_mtp_depth_fixed)

            def run(label: str, arm: str) -> dict:
                set_arm(arm)
                probe.clear()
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
                    submit_share_of_backbone=round(submit_total / backbone, 4) if backbone else None,
                    sync_ms_total=round(backbone - submit_total, 3),
                    sync_ms_per_chain=round((backbone - submit_total) / cycles, 3) if cycles else None,
                    # everything in next_token that the five counters do not cover
                    residual_ms_per_token=round(
                        (1000.0 * trace['decode_s']
                         - backbone
                         - float(stats.get('mtp_head_ms') or 0.0)
                         - float(stats.get('sample_ms') or 0.0)
                         - float(stats.get('cache_ops_ms') or 0.0)) / generated, 3),
                )
                receipt['rows'].append(row)
                save()
                print(json.dumps({k: row[k] for k in (
                    'label', 'arm', 'generated', 'decode_ms_per_token', 'settled_per_chain',
                    'mean_rows', 'submit_ms_per_chain', 'sync_ms_per_chain',
                    'residual_ms_per_token')}), flush=True)
                return row

            # One cold request publishes the paired checkpoint; every measured
            # arm then restores the same frontier and decodes the same workload.
            run('warmup', 'adaptive')
            for _ in range(args.repeats):
                for arm in args.arms.split(','):
                    run(f'{arm}-{_ + 1}', arm)

            # Determinism across widths: greedy output must not depend on depth.
            by_arm: dict[str, set] = {}
            for row in receipt['rows']:
                if row['label'] == 'warmup':
                    continue
                by_arm.setdefault(row['arm'], set()).add(tuple(row['canonical_generated']))
            receipt['canonical_tokens_identical_across_repeats'] = {
                arm: len(set(seqs)) == 1 for arm, seqs in by_arm.items()}
            union = set().union(*[s for seqs in by_arm.values() for s in seqs])
            receipt['canonical_tokens_identical_across_arms'] = len(union) == 1

            if args.count_dispatches:
                receipt['dispatch'] = count_dispatches(backend, client, request, run)

            health = client.get('/health').json()
            receipt['final_health'] = {k: health.get(k) for k in
                                       ('status', 'model_ready', 'active_requests',
                                        'queued_requests', 'fatal_error')}
        finally:
            bg._call_backbone_captured = original_capture
            bg._run_verify_cycle_chain = original_chain
    save()
    print('wrote', args.output, flush=True)
    return 0


def count_dispatches(backend, client, request, run) -> dict:
    """Counting pass — never timed; every wrapper only increments an int.

    Wraps the production call sites *imported into* the oMLX language module
    (so the wrappers are the ones the model actually calls) plus the native
    `glm_moe_dsa.fast` symbols and the MLX ops used by the projections.
    Per-layer attribution comes from swapping `lm.layers[i]` with a proxy, the
    same mechanism the prefill tap uses.
    """
    import mlx.core as mx
    from unittest.mock import patch
    from omlx.patches.deepseek_v41 import language as lang
    from omlx.custom_kernels.glm_moe_dsa import fast

    counters: dict[str, int] = {}
    per_layer: dict[int, dict[str, int]] = {}
    state = {'layer': None}

    def bump(name: str) -> None:
        counters[name] = counters.get(name, 0) + 1
        if state['layer'] is not None:
            bucket = per_layer.setdefault(state['layer'], {})
            bucket[name] = bucket.get(name, 0) + 1

    class Proxy:
        def __init__(self, index, inner):
            self._index, self._inner = index, inner

        def __call__(self, *a, **kw):
            state['layer'] = self._index
            try:
                return self._inner(*a, **kw)
            finally:
                state['layer'] = None

        def __getattr__(self, name):
            return getattr(self._inner, name)

    lang_names = ('quantize_paired_swiglu_activation', 'quantize_swiglu_activation',
                  'project_logits', 'fused_hc_post', 'fused_hc_pre_norm',
                  'fused_hc_projection', 'sinkhorn', 'packed_index_scores',
                  'packed_index_topk', 'packed_sparse_attention', 'pack_activation',
                  'quantize_activation', 'combine_sorted_experts')
    fast_names = ('deepseek_v41_packed_attention', 'deepseek_v41_grouped_expert',
                  'deepseek_mxfp4_gather_qmm_pair_concat_blocks',
                  'deepseek_mxfp4_gather_qmm_blocks', 'glm_moe_weighted_sum')
    mx_names = ('quantized_matmul', 'gather_qmm', 'fast.rms_norm', 'logsumexp',
                'argpartition', 'argsort', 'take_along_axis')

    def counting(original, name):
        def call(*a, **kw):
            bump(name)
            return original(*a, **kw)
        return call

    lm = backend._model.language_model
    block_calls = {'n': 0}

    def block_wrapper(original):
        def call(*a, **kw):
            # LanguageModel.__call__ walks layers in index order, so the call
            # ordinal modulo 40 is the layer index.  No proxy objects, no
            # mx.* patching: both perturbed the cached authority in a trial.
            state['layer'] = block_calls['n'] % len(lm.layers)
            bump('Block')
            block_calls['n'] += 1
            try:
                return original(*a, **kw)
            finally:
                state['layer'] = None
        return call

    scopes = [patch.object(lang.Block, '__call__', block_wrapper(lang.Block.__call__))]
    scopes += [patch.object(lang, name, counting(getattr(lang, name), name))
               for name in lang_names]
    scopes += [patch.object(fast, name, counting(getattr(fast, name), name))
               for name in fast_names]
    for scope in scopes:
        scope.start()
    try:
        counters.clear(); per_layer.clear(); block_calls['n'] = 0
        row = run('dispatch-count', 'adaptive')
    finally:
        for scope in reversed(scopes):
            scope.stop()

    total = sum(counters.values())
    return dict(per_cycle_total=total,
                per_cycle_by_site=dict(sorted(counters.items(), key=lambda kv: -kv[1])),
                per_layer_mean=round(total / max(1, len(per_layer)), 2),
                per_layer_sites=len(per_layer),
                layers_observed=sorted(per_layer),
                per_layer_by_site={str(k): v for k, v in sorted(per_layer.items())},
                counted_row=dict(label=row['label'], generated=row['generated'],
                                 decode_ms_per_token=row['decode_ms_per_token']))


if __name__ == '__main__':
    raise SystemExit(main())
