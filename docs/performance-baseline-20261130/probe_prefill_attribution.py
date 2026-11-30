"""Prefill attribution probe on the *production* (MTP/oMLX donor) model.

Temporary diagnostic scaffolding.  Loads the model exactly as the production
`mtp-serving-v1` backend does (oMLX donor loader, preserve_mtp=True,
engram_ssd_offload=True), then runs the same P6 bulk sweep the Runtime runs and
attributes wall time to layer types / kernels by synchronising around each
region.  Synchronisation is the diagnostic perturbation: it inflates dispatch
overlap, so absolute totals are compared against an unwrapped sweep and the
shares are reported, not the inflated sum.

This measures the bulk encoder/decoder sweep only.  The production request also
runs a 128-row tap tail, checkpoint capture and the P5 handoff; those are
measured from the Runtime's own request traces, not here.
"""
import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

CORPUS = ('Explain why a computer uses a cache. Compare latency, throughput, '
          'locality, and memory bandwidth. ')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--lengths', default='8192,32768,131072')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--no-probe', action='store_true')
    ap.add_argument('--tap-tail', action='store_true', default=True)
    ap.add_argument('--no-tap-tail', dest='tap_tail', action='store_false')
    a = ap.parse_args()

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from ds41f_mlx.config import load_runtime_config
    cfg = load_runtime_config()
    cfg.apply_import_paths()

    def ready(value):
        arrays = [x for _, x in tree_flatten(value) if isinstance(x, mx.array)]
        if arrays:
            mx.eval(arrays)
        mx.synchronize()

    def memory():
        return dict(active=mx.get_active_memory(), cached=mx.get_cache_memory(),
                    peak=mx.get_peak_memory())

    result = dict(schema='ds41f.perf.prefill-attribution.v1', device=mx.device_info(),
                  length_rows=[], commit=git_head())
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    import os as _os
    import subprocess
    os_environ_checkpoint = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
    _os.environ['DS41F_CHECKPOINT'] = os_environ_checkpoint
    # Bind the installed admission so numerical execution (pre_woa) is allowed;
    # this is the same check the Runtime performs before loading.
    from ds41f_mlx.mtp_identity import config as mtp_config, inspect as mtp_inspect
    _cfg = mtp_config('127.0.0.1', 8101, profile='mtp-serving-v1')
    _report = mtp_inspect(_cfg)
    result['admission_identity'] = _report.get('identity_sha256')
    t = time.perf_counter()
    import omlx.scheduler  # install ordinary native patches
    from omlx.patches.deepseek_v41.loading import load
    from omlx.patches.mlx_lm_mtp import batch_generator, cache_rollback
    assert batch_generator.apply() and cache_rollback.apply()
    model, processor = load(os_environ_checkpoint, preserve_mtp=True, engram_ssd_offload=True)
    tok = processor.tokenizer
    lm = model.language_model
    lm.configure_mtp(True, 5)
    lm._p7_enable_overlap = True
    result['load_s'] = time.perf_counter() - t
    result['config'] = dict(n_layers=len(lm.layers), head_dim=lm._config.head_dim,
                            n_heads=lm._config.n_heads, hc_mult=lm._config.hc_mult,
                            engram_layers=list(lm._config.engram_layer_ids),
                            index_layers=list(lm._config.index_source_layers),
                            device=mx.device_info())

    from ds41f_mlx.prefill_fp8_mlx import DeferredPrefillAppend
    # The production model is the oMLX donor class, NOT ds41f_mlx.model_execution
    # (which is the retired standard-OFF lane).  Patch the module that actually
    # executes.
    from omlx.patches.deepseek_v41 import language as lang
    from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding
    from omlx.custom_kernels.glm_moe_dsa import fast

    source = tok.encode(CORPUS * 6000)
    for n in [int(x) for x in a.lengths.split(',')]:
        ids = source[:n]
        assert len(ids) == n
        for repeat in range(a.repeats):
            cache = lm.make_cache()
            row = dict(length=n, repeat=repeat, before=memory(), regions={},
                       native_has={name: fast.has_symbol(name) for name in (
                           'deepseek_v41_packed_attention',
                           'deepseek_mxfp4_gather_qmm_pair_concat_blocks',
                           'deepseek_mxfp4_gather_qmm_blocks')})
            stack = []

            def wrap(cls):
                original = cls.__call__

                def call(obj, *args, **kw):
                    # The native one/few-row Expert epilogue consumes lazily
                    # built GatherQMM nodes as a single pipeline; a stopwatch
                    # that evaluates them changes production structure.
                    if cls is lang.Expert and len(args) > 0:
                        rows = args[0].size // args[0].shape[-1] if hasattr(args[0], 'shape') else 99
                        if rows <= 8:
                            return original(obj, *args, **kw)
                    ready((args, kw))
                    name = cls.__name__
                    if cls is lang.Expert:
                        name += ':routed' if len(args) > 1 and args[1] is not None else ':shared'
                    frame = [0.0]
                    stack.append(frame)
                    t0 = time.perf_counter()
                    value = original(obj, *args, **kw)
                    ready(value)
                    elapsed = time.perf_counter() - t0
                    stack.pop()
                    if stack:
                        stack[-1][0] += elapsed
                    region = row['regions'].setdefault(
                        name, dict(calls=0, inclusive_s=0.0, exclusive_s=0.0))
                    region['calls'] += 1
                    region['inclusive_s'] += elapsed
                    region['exclusive_s'] += elapsed - frame[0]
                    return value
                return call

            def leaf(name, original):
                def call(*args, **kw):
                    ready((args, kw))
                    t0 = time.perf_counter()
                    value = original(*args, **kw)
                    ready(value)
                    elapsed = time.perf_counter() - t0
                    region = row['regions'].setdefault(
                        'kernel:' + name, dict(calls=0, inclusive_s=0.0, exclusive_s=0.0))
                    region['calls'] += 1
                    region['inclusive_s'] += elapsed
                    region['exclusive_s'] += elapsed
                    return value
                return call

            with ExitStack() as scope:
                if not a.no_probe:
                    for name in ('deepseek_v41_packed_attention',
                                 'deepseek_mxfp4_gather_qmm_pair_concat_blocks',
                                 'deepseek_mxfp4_gather_qmm_blocks'):
                        scope.enter_context(patch.object(fast, name, leaf(name, getattr(fast, name))))
                    scope.enter_context(patch.object(DiskEngramEmbedding, '__call__',
                                                     leaf('engram_read', DiskEngramEmbedding.__call__)))
                    for cls in (lang.Attention, lang.MoE, lang.Expert, lang.Gate, lang.Block,
                                lang.Indexer):
                        scope.enter_context(patch.object(cls, '__call__', wrap(cls)))
                # Reproduce the production append structure: the ordinary path
                # reserves a 128-row DSpark tap tail, then appends to n-2 and
                # n-1 (internal_mtp._start).  Taps are not installed here, so the
                # tap-tail append is measured without its hidden-state capture.
                # production_mtp._prefill_tap_start: the tap tail is reserved
                # when prompt_capture - frontier >= 8192, where prompt_capture
                # is len(ids)-2 and the 128-row capacity is subtracted
                # afterwards.  Comparing (n-2-128) instead keeps the bulk append
                # below the FINAL_ENCODER_DECODER gate for 8,200-8,320 tokens and
                # measures a plan Production does not use there.
                ends = [n - 1, n - 2]
                if a.tap_tail and (n - 2) >= 8192:
                    ends.insert(0, (n - 2) - 128)
                ends = sorted({e for e in ends if 0 < e < n})
                t0 = time.perf_counter()
                row['segments'] = []
                row['append_s'] = []
                app = None
                for end in ends:
                    ta = time.perf_counter()
                    if app is None:
                        app = DeferredPrefillAppend.create(lm, cache, ids[:end],
                                                           committed_frontier=0, mx=mx)
                    else:
                        app = DeferredPrefillAppend.continue_from_commit(
                            lm, app.commit_certificate, ids[:end], mx=mx)
                    app.execute_all()
                    row['append_s'].append(dict(end=end, seconds=time.perf_counter() - ta))
                    row['segments'] += [dict(end=end, mode=s.mode.value, start=s.start,
                                             count=s.count, commands=len(s.commands))
                                        for s in app.plan.segments]
                row['build_s'] = time.perf_counter() - t0
                t1 = time.perf_counter()
                mx.eval([c.state for c in cache])
                mx.synchronize()
                row['materialize_s'] = time.perf_counter() - t1
                row['prefill_s'] = time.perf_counter() - t0
            row['tokens_per_s'] = n / row['prefill_s']

            # Row-scaling of the decode/verify forward on the real populated
            # cache.  MTP economics depend on cost(k+1 rows) / cost(1 row): if a
            # verify forward costs about as much as a single-token forward, the
            # accepted tokens are nearly free; if it is linear in rows, MTP only
            # pays back the acceptance depth.
            def clone_cache(src):
                cloned = []
                for layer in src:
                    clone_type = type(layer)
                    arrays = [None if v is None else
                              (v.copy() if hasattr(v, 'copy') else mx.array(v))
                              for v in layer.cache]
                    cloned.append(clone_type.from_state(arrays, layer.meta_state))
                return cloned

            row['forward_rows'] = []
            sample = ids[100:100 + 8]
            for rows in (1, 2, 6):
                times = []
                for _ in range(3):
                    trial = clone_cache(cache)
                    tokens = mx.array([sample[:rows]])
                    t0 = time.perf_counter()
                    forward_out = lm(tokens, cache=trial, return_hidden=True)
                    mx.eval(forward_out)
                    mx.synchronize()
                    times.append(time.perf_counter() - t0)
                    del forward_out, trial
                    mx.clear_cache()
                times.sort()
                row['forward_rows'].append(dict(rows=rows, median_s=times[len(times) // 2],
                                                times_s=times))
            row['after'] = memory()
            result['length_rows'].append(row)
            out.write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({k: row[k] for k in ('length', 'prefill_s', 'tokens_per_s', 'segments')}), flush=True)
            del cache, app
            mx.clear_cache()
    return 0


def git_head():
    import subprocess
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return None


if __name__ == '__main__':
    raise SystemExit(main())
