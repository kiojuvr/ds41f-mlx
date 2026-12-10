"""Phase 0 holistic profiling suite on the exact promoted prod-2026-12-09-wpae runtime.

Runs all 5 diagnostic experiments in a SINGLE model load (~320 GB on M3 Ultra):
  - Exp A1: WP-C/D row-cost curve (fixed k=0..5, R=1..6) + cycle attribution + bit-exact invariance
  - Exp A2: DSpark GPU vs CPU micro-breakdown (isolated synced cycles)
  - Exp B:  DSPARK_CONFIDENCE_THRESHOLD sweep at 8K (and 32K in Exp E), greedy + stochastic
  - Exp C:  DecodePipeline (off / global-8 / decode-only layer-aligned) & draft_first matrix
  - Exp D:  DeepSeek Harness /v1/messages multi-turn + tools + _TAIL_INDEX_PER_PARENT=8 eviction + settlement
  - Exp E:  32K cold prefill P6 phase attribution + omlx_suffix_math.py GPU op micro-breakdown + 32K Exp B/C

Read-only / non-invasive: never modifies installed venvs or Production state.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "omlx-external-benchmark-20261209"


def _sha256_ints(tokens: list[int]) -> str:
    h = hashlib.sha256()
    h.update(",".join(str(int(t)) for t in tokens).encode())
    return h.hexdigest()


def slot_digest(cp) -> str:
    """Single bit-preserving SHA-256 over all 283 target + DSpark ring slots."""
    import mlx.core as mx
    import numpy as np

    h = hashlib.sha256()
    for li, layer in enumerate(cp.target):
        for si, arr in enumerate(layer.cache):
            h.update(f"T:{li}:{si}:".encode())
            if arr is None:
                h.update(b"NONE;")
                continue
            a = mx.array(arr)
            raw = a.view(mx.uint8)
            mx.eval(raw)
            h.update(f"{list(a.shape)}:{a.dtype}:".encode())
            h.update(np.asarray(raw, dtype=np.uint8).tobytes())
    for ri, ring in enumerate(cp.rings):
        h.update(f"R:{ri}:{ring.offset}:".encode())
        if ring.keys is None:
            h.update(b"NONE;")
            continue
        a = mx.array(ring.keys)
        raw = a.view(mx.uint8)
        mx.eval(raw)
        h.update(f"{list(a.shape)}:{a.dtype}:".encode())
        h.update(np.asarray(raw, dtype=np.uint8).tobytes())
    return h.hexdigest()


class ProfileCollector:
    """Per-request pure perf_counter attribution (no extra syncs in normal mode)."""

    def __init__(self):
        self.reset()
        self.dspark_sync_mode = False
        self.record_prefill_phases = False

    def reset(self):
        self.cycle_records: list[dict[str, Any]] = []
        self.draft_wait_ms = 0.0
        self.backbone_build_ms = 0.0
        self.rollback_ms = 0.0
        self.dspark_draft_ms = 0.0
        self.dspark_draft_calls = 0
        self.dspark_sync_breakdown: list[dict[str, float]] = []
        self.context_copy_build_ms = 0.0
        self.context_copy_build_calls = 0
        self.context_copy_sync_ms = 0.0
        self.context_copy_propose_ms = 0.0
        self.guard_preview_ms = 0.0
        self.guard_preview_calls = 0
        self.guard_preview_forks = 0
        self.guard_emit_ms = 0.0
        self.guard_emit_calls = 0
        self.cp_capture_ms: list[float] = []
        self.cp_publish_ms: list[float] = []
        self.cp_acquire_ms: list[float] = []
        self.settle_ms = 0.0
        self.retire_ms = 0.0
        self.prefill_cmd_ms: dict[str, float] = {}
        self.prefill_cmd_counts: Counter = Counter()
        self.suffix_math_ms: dict[str, float] = {}
        self.suffix_math_counts: Counter = Counter()

    def summary(self, trace: dict[str, Any]) -> dict[str, Any]:
        stats = trace.get("mtp_stats") or {}
        cycles = int(stats.get("cycles") or 0)
        generated = int(trace.get("generated") or 0)
        decode_s = float(trace.get("decode_s") or 0.0)
        bb_ms = float(stats.get("backbone_ms") or 0.0)
        hd_ms = float(stats.get("mtp_head_ms") or 0.0)
        co_ms = float(stats.get("cache_ops_ms") or 0.0)
        sm_ms = float(stats.get("sample_ms") or 0.0)
        decode_ms = decode_s * 1000.0
        k_hist = Counter(r["k_after_cut"] for r in self.cycle_records)
        m_hist = Counter(r["m"] for r in self.cycle_records)
        div = max(1, cycles)
        return dict(
            generated=generated,
            cached_tokens=int(trace.get("cached_tokens") or 0),
            remaining_suffix_tokens=int(trace.get("remaining_suffix_tokens") or 0),
            decode_s=round(decode_s, 4),
            decode_tok_s=round(generated / decode_s, 3) if decode_s > 0 else 0.0,
            elapsed_s=round(float(trace.get("elapsed_s") or 0.0), 4),
            ttft_s=round(float(trace.get("total_ttft_s") or 0.0), 4),
            cycles=cycles,
            tok_per_cycle=round(generated / div, 3) if cycles else 0.0,
            avg_k=round(sum(r["k_after_cut"] for r in self.cycle_records) / div, 3) if cycles else 0.0,
            k_hist=dict(sorted(k_hist.items())),
            m_hist=dict(sorted(m_hist.items())),
            backbone_ms_per_c=round(bb_ms / div, 3),
            backbone_build_ms_per_c=round(self.backbone_build_ms / div, 3),
            backbone_sync_ms_per_c=round((bb_ms - self.backbone_build_ms) / div, 3),
            mtp_head_ms_per_c=round(hd_ms / div, 3),
            draft_wait_ms_per_c=round(self.draft_wait_ms / div, 3),
            cache_ops_ms_per_c=round(co_ms / div, 3),
            rollback_ms_per_c=round(self.rollback_ms / div, 3),
            sample_ms_per_c=round(sm_ms / div, 3),
            guard_preview_ms_per_c=round(self.guard_preview_ms / div, 3),
            guard_emit_ms_per_c=round(self.guard_emit_ms / div, 3),
            unattributed_ms_per_c=round(
                (decode_ms - bb_ms - hd_ms - co_ms - sm_ms - self.draft_wait_ms) / div, 3
            ),
            decode_ms_total=round(decode_ms, 2),
            backbone_ms_total=round(bb_ms, 2),
            mtp_head_ms_total=round(hd_ms, 2),
            draft_wait_ms_total=round(self.draft_wait_ms, 2),
            cache_ops_ms_total=round(co_ms, 2),
            sample_ms_total=round(sm_ms, 2),
            confidence_cuts=int(stats.get("confidence_cuts") or 0),
            confidence_saved_rows=int(stats.get("confidence_saved_rows") or 0),
            copy_proposed=int(stats.get("copy_proposed") or 0),
            copy_verified=int(stats.get("copy_verified") or 0),
            copy_accepted=int(stats.get("copy_accepted") or 0),
            native_proposed=int(stats.get("native_proposed") or 0),
            native_verified=int(stats.get("native_verified") or 0),
            native_accepted=int(stats.get("native_accepted") or 0),
            context_copy_build_ms=round(self.context_copy_build_ms, 3),
            context_copy_build_calls=self.context_copy_build_calls,
            context_copy_sync_ms=round(self.context_copy_sync_ms, 3),
            context_copy_propose_ms=round(self.context_copy_propose_ms, 3),
            guard_preview_ms=round(self.guard_preview_ms, 3),
            guard_preview_calls=self.guard_preview_calls,
            guard_preview_forks=self.guard_preview_forks,
            guard_emit_ms=round(self.guard_emit_ms, 3),
            guard_emit_calls=self.guard_emit_calls,
            cp_capture_ms=[round(x, 3) for x in self.cp_capture_ms],
            cp_publish_ms=[round(x, 3) for x in self.cp_publish_ms],
            cp_acquire_ms=[round(x, 3) for x in self.cp_acquire_ms],
            settle_ms=round(self.settle_ms, 3),
            retire_ms=round(self.retire_ms, 3),
            prompt_checkpoint_capture_ms=round(float(trace.get("prompt_checkpoint_capture_s") or 0.0) * 1000.0, 3),
            suffix_append_s=round(float(trace.get("suffix_append_s") or 0.0), 4),
            p5_handoff_ms=round(float(trace.get("p5_handoff_s") or 0.0) * 1000.0, 3),
            cache_lookup_ms=round(float(trace.get("cache_lookup_s") or 0.0) * 1000.0, 3),
            paired_restore_ms=round(float(trace.get("paired_restore_s") or 0.0) * 1000.0, 3),
            recipe_convert_ms=round(float(trace.get("recipe_convert_s") or 0.0) * 1000.0, 3),
            recipe_render_ms=round(float(trace.get("recipe_render_s") or 0.0) * 1000.0, 3),
            recipe_encode_ms=round(float(trace.get("recipe_encode_s") or 0.0) * 1000.0, 3),
            canonical_tokens_sha256=_sha256_ints(trace.get("canonical_generated") or []),
            canonical_frontier=trace.get("canonical_frontier"),
            execution_sampling=trace.get("execution_sampling"),
        )


def install_wrappers(collector: ProfileCollector):
    """Install non-invasive perf_counter wrappers on the active runtime modules."""
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import context_copy as cc_mod
    from ds41f_mlx.runtime.recipe_semantic_guard import RecipeSemanticGuard
    from ds41f_mlx.serving.paired_checkpoint import PairedCheckpointAuthority
    from ds41f_mlx.serving.internal_mtp import InternalMTPQualificationBackend
    from ds41f_mlx.prefill_fp8_mlx.block_runner import OfficialFP8MLXBlockRunner
    from ds41f_mlx.prefill_fp8_mlx.omlx_suffix_math import OmlxV41SuffixMath

    # 1. _run_verify_cycle_chain: time draft_cut_k wait + per-cycle k & m
    orig_verify = bg._run_verify_cycle_chain

    def wrapped_verify(gen_batch, state, *args, **kwargs):
        verify_result = kwargs.get("verify_result", None)
        k_before = int(state.drafts.shape[0]) if state.drafts is not None else 0
        copy_cycle = bool(getattr(state, "copy_drafts", False))
        draft_cut_k = getattr(state, "draft_cut_k", None)
        wait_ms = 0.0
        if draft_cut_k is not None and not copy_cycle and verify_result is None:
            t0 = time.perf_counter()
            mx.eval(draft_cut_k)
            wait_ms = (time.perf_counter() - t0) * 1000.0
            collector.draft_wait_ms += wait_ms
        acc_before = int(state.stats.accepts)
        t_cyc = time.perf_counter()
        res = orig_verify(gen_batch, state, *args, **kwargs)
        cyc_ms = (time.perf_counter() - t_cyc) * 1000.0
        # k_after_cut: if cut happened, state.drafts was sliced inside orig_verify before draft_next replaced it,
        # so compute exact k_after_cut from delta(copy_verified + native_verified) or k_before!
        m = int(state.stats.accepts) - acc_before
        collector.cycle_records.append(dict(
            k_before=k_before,
            k_after_cut=k_before,  # updated below if needed via stats delta
            m=m,
            copy_cycle=copy_cycle,
            wait_ms=round(wait_ms, 3),
            cyc_ms=round(cyc_ms, 3),
        ))
        return res

    # Better: capture exact k_after_cut using stats verified delta!
    def wrapped_verify_exact(gen_batch, state, *args, **kwargs):
        verify_result = kwargs.get("verify_result", None)
        k_before = int(state.drafts.shape[0]) if state.drafts is not None else 0
        copy_cycle = bool(getattr(state, "copy_drafts", False))
        draft_cut_k = getattr(state, "draft_cut_k", None)
        wait_ms = 0.0
        if draft_cut_k is not None and not copy_cycle and verify_result is None:
            t0 = time.perf_counter()
            mx.eval(draft_cut_k)
            wait_ms = (time.perf_counter() - t0) * 1000.0
            collector.draft_wait_ms += wait_ms
        acc_before = int(state.stats.accepts)
        nv_before = int(getattr(state.stats, "native_verified", 0))
        cv_before = int(getattr(state.stats, "copy_verified", 0))
        t_cyc = time.perf_counter()
        res = orig_verify(gen_batch, state, *args, **kwargs)
        cyc_ms = (time.perf_counter() - t_cyc) * 1000.0
        m = int(state.stats.accepts) - acc_before
        k_ver = (int(getattr(state.stats, "native_verified", 0)) - nv_before) + (
            int(getattr(state.stats, "copy_verified", 0)) - cv_before
        )
        collector.cycle_records.append(dict(
            k_before=k_before,
            k_after_cut=k_ver,
            m=m,
            copy_cycle=copy_cycle,
            wait_ms=round(wait_ms, 3),
            cyc_ms=round(cyc_ms, 3),
        ))
        return res

    bg._run_verify_cycle_chain = wrapped_verify_exact

    # 2. _call_backbone_captured: graph-build time (not final .tolist() sync)
    orig_bb = bg._call_backbone_captured

    def wrapped_bb(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_bb(*args, **kwargs)
        collector.backbone_build_ms += (time.perf_counter() - t0) * 1000.0
        return out

    bg._call_backbone_captured = wrapped_bb

    # 3. _chain_rollback
    orig_rb = bg._chain_rollback

    def wrapped_rb(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_rb(*args, **kwargs)
        collector.rollback_ms += (time.perf_counter() - t0) * 1000.0
        return out

    bg._chain_rollback = wrapped_rb

    # 4. _dspark_next_drafts (+ optional synced micro-breakdown mode for Exp A2)
    orig_dspark_draft = bg._dspark_next_drafts

    def wrapped_dspark_draft(gen_batch, state, hidden_rows, committed, prev_buf, depth=None):
        if not collector.dspark_sync_mode:
            t0 = time.perf_counter()
            res = orig_dspark_draft(gen_batch, state, hidden_rows, committed, prev_buf, depth)
            collector.dspark_draft_ms += (time.perf_counter() - t0) * 1000.0
            collector.dspark_draft_calls += 1
            return res

        # Synced micro-breakdown mode (ONLY used in Exp A2!)
        host = bg._dspark_host(gen_batch.model)
        orig_fwd = host.dspark_forward
        orig_mkv = host.dspark_markov
        orig_mkv_argmax = getattr(host, "dspark_markov_argmax", None)
        orig_conf = getattr(host, "dspark_confidence", None)
        rec = dict(fwd_build_ms=0.0, fwd_gpu_ms=0.0, mkv_build_ms=0.0, mkv_gpu_ms=0.0,
                   conf_build_ms=0.0, conf_gpu_ms=0.0, tail_gpu_ms=0.0, mkv_calls=0, mkv_argmax_calls=0)

        def timed_fwd(*a, **kw):
            t0 = time.perf_counter()
            out = orig_fwd(*a, **kw)
            t1 = time.perf_counter()
            mx.eval(*[x for x in out if x is not None])
            mx.synchronize()
            t2 = time.perf_counter()
            rec["fwd_build_ms"] += (t1 - t0) * 1000.0
            rec["fwd_gpu_ms"] += (t2 - t1) * 1000.0
            return out

        def timed_mkv(*a, **kw):
            t0 = time.perf_counter()
            out = orig_mkv(*a, **kw)
            t1 = time.perf_counter()
            mx.eval(*[x for x in out if x is not None])
            mx.synchronize()
            t2 = time.perf_counter()
            rec["mkv_build_ms"] += (t1 - t0) * 1000.0
            rec["mkv_gpu_ms"] += (t2 - t1) * 1000.0
            rec["mkv_calls"] += 1
            return out

        def timed_mkv_argmax(*a, **kw):
            t0 = time.perf_counter()
            out = orig_mkv_argmax(*a, **kw)
            t1 = time.perf_counter()
            mx.eval(*[x for x in out if x is not None])
            mx.synchronize()
            t2 = time.perf_counter()
            rec["mkv_build_ms"] += (t1 - t0) * 1000.0
            rec["mkv_gpu_ms"] += (t2 - t1) * 1000.0
            rec["mkv_calls"] += 1
            rec["mkv_argmax_calls"] += 1
            return out

        def timed_conf(*a, **kw):
            t0 = time.perf_counter()
            out = orig_conf(*a, **kw)
            t1 = time.perf_counter()
            if out is not None:
                mx.eval(out)
                mx.synchronize()
            t2 = time.perf_counter()
            rec["conf_build_ms"] += (t1 - t0) * 1000.0
            rec["conf_gpu_ms"] += (t2 - t1) * 1000.0
            return out

        host.dspark_forward = timed_fwd
        host.dspark_markov = timed_mkv
        if orig_mkv_argmax is not None:
            host.dspark_markov_argmax = timed_mkv_argmax
        if orig_conf is not None:
            host.dspark_confidence = timed_conf
        try:
            mx.synchronize()
            t_all = time.perf_counter()
            res = orig_dspark_draft(gen_batch, state, hidden_rows, committed, prev_buf, depth)
            t_post = time.perf_counter()
            if state.drafts is not None:
                mx.eval(state.drafts)
            if getattr(state, "draft_cut_k", None) is not None:
                mx.eval(state.draft_cut_k)
            mx.synchronize()
            rec["tail_gpu_ms"] = (time.perf_counter() - t_post) * 1000.0
            rec["total_synced_ms"] = (time.perf_counter() - t_all) * 1000.0
            collector.dspark_sync_breakdown.append(rec)
            return res
        finally:
            host.dspark_forward = orig_fwd
            host.dspark_markov = orig_mkv
            if orig_mkv_argmax is not None:
                host.dspark_markov_argmax = orig_mkv_argmax
            if orig_conf is not None:
                host.dspark_confidence = orig_conf

    bg._dspark_next_drafts = wrapped_dspark_draft

    # 5. ContextCopy timing
    orig_cc_build = cc_mod.ContextCopy._build
    orig_cc_sync = cc_mod.ContextCopy.sync
    orig_cc_propose = cc_mod.ContextCopy.propose

    def wrapped_cc_build(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_cc_build(self, *args, **kwargs)
        collector.context_copy_build_ms += (time.perf_counter() - t0) * 1000.0
        collector.context_copy_build_calls += 1
        return out

    def wrapped_cc_sync(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_cc_sync(self, *args, **kwargs)
        collector.context_copy_sync_ms += (time.perf_counter() - t0) * 1000.0
        return out

    def wrapped_cc_propose(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_cc_propose(self, *args, **kwargs)
        collector.context_copy_propose_ms += (time.perf_counter() - t0) * 1000.0
        return out

    cc_mod.ContextCopy._build = wrapped_cc_build
    cc_mod.ContextCopy.sync = wrapped_cc_sync
    cc_mod.ContextCopy.propose = wrapped_cc_propose

    # 6. RecipeSemanticGuard preview + emit timing & exact fork count
    orig_preview = RecipeSemanticGuard.preview
    orig_emit = RecipeSemanticGuard.observe_canonical_emit

    def wrapped_preview(self, candidate_ids):
        before_forks = getattr(self, "preview_forks", None)
        t0 = time.perf_counter()
        pred = orig_preview(self, candidate_ids)
        collector.guard_preview_ms += (time.perf_counter() - t0) * 1000.0
        collector.guard_preview_calls += 1
        after_forks = getattr(self, "preview_forks", None)
        if before_forks is not None and after_forks is not None:
            forks = int(after_forks) - int(before_forks)
        else:
            ids = tuple(map(int, candidate_ids))
            controls = [i for i, t in enumerate(ids) if t in self.control_token_ids]
            recipe_n = len(ids) - (1 if controls else 0)
            if pred is not None:
                forks = int(pred.index) + 1 + (1 if pred.kind == "CONSUMING_TOOL_EOF" else 0)
            else:
                forks = recipe_n
        collector.guard_preview_forks += forks
        return pred

    def wrapped_emit(self, token_id, expected):
        t0 = time.perf_counter()
        out = orig_emit(self, token_id, expected)
        collector.guard_emit_ms += (time.perf_counter() - t0) * 1000.0
        collector.guard_emit_calls += 1
        return out

    RecipeSemanticGuard.preview = wrapped_preview
    RecipeSemanticGuard.observe_canonical_emit = wrapped_emit

    # 7. PairedCheckpointAuthority capture / publish / acquire
    orig_cap = PairedCheckpointAuthority.capture
    orig_pub = PairedCheckpointAuthority.publish
    orig_acq = PairedCheckpointAuthority.acquire

    def wrapped_cap(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_cap(self, *args, **kwargs)
        collector.cp_capture_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    def wrapped_pub(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_pub(self, *args, **kwargs)
        collector.cp_publish_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    def wrapped_acq(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_acq(self, *args, **kwargs)
        collector.cp_acquire_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    PairedCheckpointAuthority.capture = wrapped_cap
    PairedCheckpointAuthority.publish = wrapped_pub
    PairedCheckpointAuthority.acquire = wrapped_acq

    # 8. InternalMTPQualificationBackend _settle / _retire
    orig_settle = InternalMTPQualificationBackend._settle
    orig_retire = InternalMTPQualificationBackend._retire

    def wrapped_settle(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_settle(self, *args, **kwargs)
        collector.settle_ms += (time.perf_counter() - t0) * 1000.0
        return out

    def wrapped_retire(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_retire(self, *args, **kwargs)
        collector.retire_ms += (time.perf_counter() - t0) * 1000.0
        return out

    InternalMTPQualificationBackend._settle = wrapped_settle
    InternalMTPQualificationBackend._retire = wrapped_retire

    # 9. Prefill command & suffix_math timing (only active when collector.record_prefill_phases is True)
    orig_exec_cmd = OfficialFP8MLXBlockRunner.execute_command

    def wrapped_exec_cmd(self, command, arena):
        if not collector.record_prefill_phases:
            return orig_exec_cmd(self, command, arena)
        p = getattr(command.phase, "value", str(command.phase))
        k = getattr(command.kind, "value", str(command.kind))
        key = f"{p}:{k}"
        t0 = time.perf_counter()
        out = orig_exec_cmd(self, command, arena)
        dt = (time.perf_counter() - t0) * 1000.0
        collector.prefill_cmd_ms[key] = collector.prefill_cmd_ms.get(key, 0.0) + dt
        collector.prefill_cmd_counts[key] += 1
        return out

    OfficialFP8MLXBlockRunner.execute_command = wrapped_exec_cmd

    for method_name in ("publish_full_source", "prepare_local_window", "execute_suffix_query", "_index_query", "_attention"):
        orig_m = getattr(OmlxV41SuffixMath, method_name)

        def _make_wrap(fn, name):
            def wrapped(self, *args, **kwargs):
                if not collector.record_prefill_phases:
                    return fn(self, *args, **kwargs)
                t0 = time.perf_counter()
                out = fn(self, *args, **kwargs)
                dt = (time.perf_counter() - t0) * 1000.0
                collector.suffix_math_ms[name] = collector.suffix_math_ms.get(name, 0.0) + dt
                collector.suffix_math_counts[name] += 1
                return out
            return wrapped

        setattr(OmlxV41SuffixMath, method_name, _make_wrap(orig_m, method_name))


@contextmanager
def patch_decode_pipeline_mode(mode: str, param: Any = None):
    """Install one DecodePipeline scheduling mode for a single arm, then restore."""
    import mlx.core as mx
    from omlx.patches.deepseek_v41 import language

    if mode == "off":
        yield {"mode": "off", "attempts": 0}
        return

    orig = language.Block.__call__
    state = {"mode": mode, "param": param, "blocks": 0, "attempts": 0, "skipped_prefill": 0}

    if mode == "global":
        interval = int(param)

        def pipelined(block, *args, **kwargs):
            out = orig(block, *args, **kwargs)
            state["blocks"] += 1
            if state["blocks"] % interval == 0:
                vals = [v for v in out if v is not None] if isinstance(out, tuple) else ([] if out is None else [out])
                if vals:
                    state["attempts"] += 1
                    mx.async_eval(*vals)
            return out

    elif mode == "decode_only_layers":
        target_layers = frozenset(int(x) for x in param)

        def pipelined(block, *args, **kwargs):
            out = orig(block, *args, **kwargs)
            state["blocks"] += 1
            h = args[0] if args else kwargs.get("h")
            if h is not None and getattr(h, "ndim", 0) >= 2 and int(h.shape[1]) > 16:
                state["skipped_prefill"] += 1
                return out
            layer_id = getattr(getattr(block, "attn", None), "_layer", None)
            if layer_id in target_layers:
                vals = [v for v in out if v is not None] if isinstance(out, tuple) else ([] if out is None else [out])
                if vals:
                    state["attempts"] += 1
                    mx.async_eval(*vals)
            return out
    elif mode == "decode_pipeline_real":
        from ds41f_mlx.serving.decode_pipeline import DecodePipeline
        pipe = DecodePipeline(int(param))

        class _LivePipeDict(dict):
            def _snap(self):
                return pipe.to_json()
            def __getitem__(self, k):
                return self._snap()[k]
            def keys(self):
                return self._snap().keys()
            def items(self):
                return self._snap().items()
            def __iter__(self):
                return iter(self._snap())

        pipe.install()
        try:
            yield _LivePipeDict()
        finally:
            pipe.uninstall()
        return
    else:
        raise ValueError(f"unknown mode {mode}")

    language.Block.__call__ = pipelined
    try:
        yield state
    finally:
        language.Block.__call__ = orig


def load_bench_prompt(name: str) -> str:
    data = json.loads((BENCH_DIR / f"{name}.request.json").read_text())
    return data["messages"][0]["content"]


def run_chat_request(client, backend, collector: ProfileCollector, prompt_text: str, *,
                     max_tokens: int, temperature: float = 0.0, top_p: float | None = None,
                     seed: int | None = None, stream: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    collector.reset()
    body: dict[str, Any] = dict(
        model="deepseek-v4.1-flash",
        messages=[dict(role="user", content=prompt_text)],
        max_tokens=max_tokens,
        temperature=temperature,
        stream=stream,
        reasoning_effort="none",
    )
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed
    t0 = time.perf_counter()
    resp = client.post("/v1/chat/completions", json=body)
    wall_s = time.perf_counter() - t0
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:500]}"
    trace = backend.scheduler.last_settlement
    row = collector.summary(trace)
    row["http_wall_s"] = round(wall_s, 4)
    return row, trace


def run_messages_stream_request(client, backend, collector: ProfileCollector, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Send streaming /v1/messages and measure exact SSE tail latency after final content delta."""
    collector.reset()
    body = dict(body, stream=True)
    t0 = time.perf_counter()
    first_event_s = None
    first_delta_s = None
    last_delta_s = None
    message_stop_s = None
    event_counts: Counter = Counter()
    with client.stream("POST", "/v1/messages", json=body) as resp:
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.read().decode()[:500]}"
        current_event = None
        for line in resp.iter_lines():
            if not line:
                continue
            now = time.perf_counter() - t0
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
                event_counts[current_event] += 1
                if first_event_s is None:
                    first_event_s = now
                if current_event == "content_block_delta":
                    if first_delta_s is None:
                        first_delta_s = now
                    last_delta_s = now
                elif current_event == "message_stop":
                    message_stop_s = now
    wall_s = time.perf_counter() - t0
    trace = backend.scheduler.last_settlement
    row = collector.summary(trace)
    row["http_wall_s"] = round(wall_s, 4)
    row["sse_first_event_s"] = round(first_event_s or 0.0, 4)
    row["sse_first_delta_s"] = round(first_delta_s or 0.0, 4)
    row["sse_tail_after_last_delta_ms"] = round(((wall_s - last_delta_s) * 1000.0) if last_delta_s is not None else 0.0, 3)
    row["sse_tail_to_message_stop_ms"] = round(((message_stop_s - last_delta_s) * 1000.0) if (message_stop_s and last_delta_s) else 0.0, 3)
    row["sse_event_counts"] = dict(event_counts)
    row["paged_stats"] = backend.scheduler.checkpoints.paged.get_stats().to_dict()
    row["retained_payload_count"] = len(backend.scheduler.checkpoints._payloads)
    row["root_tail_count"] = len(backend.scheduler.checkpoints.paged._tail_index.get(None, []))
    return row, trace, trace.get("response") or {}


def run_suffix_math_microbenchmark(lm, mx) -> dict[str, Any]:
    """Synced GPU op-by-op micro-breakdown of OmlxV41SuffixMath on L20 + next index_source_layer (throwaway cache)."""
    from ds41f_mlx.model_execution.activation import pre_woa
    import importlib

    lang = importlib.import_module(type(lm.layers[20]).__module__)
    c = lm._config
    B, L = 1, 512
    start = 28672  # realistic 32K cone position
    h = mx.random.normal((B, L, c.hc_mult, c.dim)).astype(mx.bfloat16)
    pre = mx.ones((B, L, c.hc_mult), dtype=mx.float32)
    mx.eval(h, pre)
    mx.synchronize()

    cand_layer = int(c.candidate_source_layer)
    next_idx_layer = next(int(x) for x in c.index_source_layers if int(x) > cand_layer)
    ratio = c.compress_ratios[cand_layer]
    hist_comp = start // ratio
    kv_local = lang.pack_activation(mx.zeros((1, c.window_size, c.head_dim), mx.bfloat16))
    kv_comp = lang.pack_activation(mx.zeros((1, hist_comp, c.head_dim), mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
    idx_k = lang.pack_activation(mx.zeros((1, hist_comp, c.index_head_dim), mx.bfloat16), bits=4)
    mx.eval(kv_local, kv_comp, idx_k)
    mx.synchronize()

    out: dict[str, Any] = {
        "chunk_rows": L,
        "history_start": start,
        "hist_comp_rows": hist_comp,
        "candidate_source_layer": cand_layer,
        "next_index_source_layer": next_idx_layer,
        "index_source_layers": list(c.index_source_layers),
    }

    def measure(fn, repeats=3):
        res = fn()
        if isinstance(res, tuple):
            mx.eval(*[r for r in res if r is not None])
        elif res is not None:
            mx.eval(res)
        mx.synchronize()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = fn()
            if isinstance(res, tuple):
                mx.eval(*[r for r in res if r is not None])
            elif res is not None:
                mx.eval(res)
            mx.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        return round(statistics.median(times), 3), res

    cand_blocks = None
    for lid in (cand_layer, next_idx_layer):
        layer = lm.layers[lid]
        attn = layer.attn
        c_ratio = c.compress_ratios[lid]
        positions = mx.arange(start, start + L)
        mx.eval(positions)

        t_hc_pre, x = measure(lambda: lang.hc_pre_norm(h, pre, layer.attn_norm.weight, layer.attn_norm.eps))
        t_in_proj, (query, kv_input) = measure(lambda: attn._input_projections(x))
        t_q_rope, (qr, q) = measure(lambda: (
            (qr_ := attn.q_norm(query)),
            lang.rope(attn.wq_b(qr_).reshape(1, L, c.n_heads, c.head_dim), positions, c, bool(c_ratio)),
        ))
        t_kv_pack, new_kv = measure(lambda: lang.pack_activation(lang.rope(attn.kv_norm(kv_input), positions, c, bool(c_ratio))))
        kv = mx.concatenate([kv_local, new_kv], 1)
        local = positions[:, None] - c.window_size + 1 + mx.arange(c.window_size)
        valid = (local >= max(0, start - c.window_size)) & (local <= positions[:, None])
        local_idx = mx.where(valid, local - (start - c.window_size), -1)[None]
        mx.eval(kv, local_idx)

        indexer = attn.indexer
        t_idx_q, idx_q = measure(lambda: lang.quantize_activation(
            lang.rope(indexer.wq_b(qr).reshape(1, L, c.index_n_heads, c.index_head_dim), positions, c, True), bits=4
        ))
        t_idx_w, weights = measure(lambda: indexer.weights_proj(x).astype(mx.float32) * (c.index_head_dim**-0.5 * c.index_n_heads**-0.5))
        if lid == cand_layer:
            t_idx_topk, (ci, cand_blocks) = measure(lambda: lang.packed_index_topk(
                idx_q, idx_k, weights, start, c_ratio, c.index_topk,
                block_count=c.candidate_topk_blocks, block_size=c.candidate_block_size
            ))
            idx_breakdown = dict(q_rope_quant_ms=t_idx_q, weights_ms=t_idx_w, packed_index_topk_ms=t_idx_topk)
        else:
            candidates = cand_blocks[..., None] * c.candidate_block_size + mx.arange(c.candidate_block_size)
            candidates = mx.where(cand_blocks[..., None] >= 0, candidates, -1).reshape(1, L, cand_blocks.shape[-1] * c.candidate_block_size)
            mx.eval(candidates)
            t_idx_scores, scores = measure(lambda: lang.packed_index_scores(idx_q, idx_k, weights, start, c_ratio, candidates))
            count = min(c.index_topk, scores.shape[-1])
            def _argsort_select():
                order = mx.argsort(-scores, axis=-1)[..., :count].astype(mx.int32)
                val = mx.take_along_axis(scores, order, axis=-1) > -float("inf")
                sel = mx.take_along_axis(candidates, order, -1)
                return mx.sort(mx.where(val, sel, -1), axis=-1)
            t_idx_argsort, ci = measure(_argsort_select)
            t_idx_fused = None
            idx_select_exact = None
            if hasattr(lang, "index_select"):
                t_idx_fused, ci_fused = measure(lambda: lang.index_select(scores, count, candidates))
                idx_select_exact = bool(mx.array_equal(ci, ci_fused).item())
            idx_breakdown = dict(
                q_rope_quant_ms=t_idx_q,
                weights_ms=t_idx_w,
                packed_index_scores_ms=t_idx_scores,
                argsort_sort_ms=t_idx_argsort,
                fused_index_select_ms=t_idx_fused,
                index_select_bit_exact=idx_select_exact,
            )

        t_sparse_attn, attn_out = measure(lambda: lang.packed_sparse_attention(q, kv, kv_comp, local_idx, ci, attn.attn_sink, c.head_dim**-0.5))
        t_inv_rope_prewoa, grouped = measure(lambda: pre_woa(lang.rope(attn_out, positions, c, bool(c_ratio), inverse=True).reshape(1, L, c.o_groups, -1)))
        weight = attn.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
        mx.eval(weight)
        t_einsum, einsum_out = measure(lambda: mx.einsum("bsgd,grd->bsgr", grouped, weight).flatten(-2))

        t_wpe_rope_act = None
        t_wpe_matmul = None
        t_wpe_idx_q = None
        wpe_wo_a_max_diff = None
        pos_range = range(start, start + L)
        if hasattr(lang, "rope_activation"):
            t_wpe_idx_q, _ = measure(lambda: lang.rope(
                indexer.wq_b(qr).reshape(1, L, c.index_n_heads, c.index_head_dim),
                pos_range, c, True, quantize="fp4"
            ))
            t_wpe_rope_act, fused_grouped = measure(lambda: lang.rope(
                attn_out, pos_range, c, bool(c_ratio), inverse=True, quantize=True, out_groups=c.o_groups
            ))
            weight_t = weight.swapaxes(-1, -2)
            mx.eval(weight_t)
            t_wpe_matmul, fused_out = measure(lambda: mx.matmul(
                fused_grouped, weight_t
            ).transpose(0, 2, 1, 3).flatten(-2))
            wpe_wo_a_max_diff = float(mx.max(mx.abs(einsum_out.astype(mx.float32) - fused_out.astype(mx.float32))).item())

        t_wo_b, _ = measure(lambda: attn.wo_b(einsum_out))
        t_ffn, _ = measure(lambda: layer.ffn(x, None))

        out[f"layer_{lid}"] = dict(
            hc_pre_norm_ms=t_hc_pre,
            in_proj_ms=t_in_proj,
            q_rope_ms=t_q_rope,
            kv_pack_ms=t_kv_pack,
            indexer=dict(idx_breakdown, wpe_fused_q_rope_fp4_ms=t_wpe_idx_q),
            packed_sparse_attention_ms=t_sparse_attn,
            inv_rope_plus_pre_woa_ms=t_inv_rope_prewoa,
            einsum_wo_a_ms=t_einsum,
            wpe_fused_rope_activation_ms=t_wpe_rope_act,
            wpe_matmul_wo_a_ms=t_wpe_matmul,
            wpe_wo_a_max_diff=wpe_wo_a_max_diff,
            wo_b_ms=t_wo_b,
            ffn_ms=t_ffn,
        )

    return out


def run_dspark_detailed_micro(lm, mx) -> dict[str, Any]:
    """Synced GPU op-by-op breakdown of DSpark stages (0..2), head projection, and MarkovHead."""
    from omlx.patches.deepseek_v41.head import project_logits
    from omlx.patches.deepseek_v41.language import hc_mixes, hc_post, hc_pre, rope
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    c = lm._config
    W = int(c.dspark_block_size)
    ring_len = int(c.window_size)
    caches = lm.make_mtp_cache()
    # Fill throwaway ring caches to full 2048 window (realistic steady-state decode)
    dummy_kv = mx.zeros((1, 1, ring_len, c.head_dim), mx.bfloat16)
    for item in caches:
        item.append(dummy_kv, start_offset=0)
    mx.eval(*[item.keys for item in caches])
    mx.synchronize()

    main_hidden = mx.random.normal((1, 3, c.dim * len(c.dspark_target_layer_ids))).astype(mx.bfloat16)
    ids = mx.array([[100] + [c.dspark_noise_token_id] * (W - 1)], dtype=mx.uint32)
    h0 = mx.repeat(lm.embed(ids)[..., None, :], c.hc_mult, -2)
    pre0 = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), h0.shape[:-1])
    tok1 = mx.array([100], dtype=mx.uint32)
    mx.eval(main_hidden, ids, h0, pre0, tok1)
    mx.synchronize()

    def measure(fn, repeats=5):
        res = fn()
        if isinstance(res, tuple):
            mx.eval(*[r for r in res if r is not None])
        elif res is not None:
            mx.eval(res)
        mx.synchronize()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = fn()
            if isinstance(res, tuple):
                mx.eval(*[r for r in res if r is not None])
            elif res is not None:
                mx.eval(res)
            mx.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        return round(statistics.median(times), 3), res

    first = lm.mtp[0]
    t_main_proj, main_x = measure(lambda: first.main_norm(first.main_proj(main_hidden)))
    def _append_all():
        out_list = []
        for stage, item in zip(lm.mtp, caches):
            pos = mx.arange(item.offset, item.offset + main_x.shape[1])
            kv = quantize_activation(rope(stage.attn.kv_norm(stage.attn.wkv(main_x)), pos, c, False))
            out_list.append(kv)
        return tuple(out_list)
    t_append_kv, _ = measure(_append_all)

    stage_details = []
    h, pre = h0, pre0
    for si, (stage, item) in enumerate(zip(lm.mtp, caches)):
        attn = stage.attn
        sc = stage._config
        t_hc1, (ap, ao, ac, x) = measure(lambda: (
            (m_ := hc_mixes(h, stage.hc_attn_fn, stage.hc_attn_scale, stage.hc_attn_base, sc)),
            m_[0], m_[1], m_[2], stage.attn_norm(hc_pre(h, pre))
        )[1:])
        pos = mx.arange(item.offset, item.offset + W)
        t_qkv, (q, dkv) = measure(lambda: (
            rope(attn.wq_b(attn.q_norm(attn.wq_a(x))).reshape(1, W, sc.n_heads, sc.head_dim), pos, sc, False),
            quantize_activation(rope(attn.kv_norm(attn.wkv(x)), pos, sc, False)),
        ))
        kv = mx.concatenate([item.keys[:, 0], dkv], axis=1)
        mx.eval(kv)
        t_sdpa_fp32, attn_raw = measure(lambda: (
            mx.fast.scaled_dot_product_attention(
                q.astype(mx.float32).transpose(0, 2, 1, 3),
                kv[:, None].astype(mx.float32),
                kv[:, None].astype(mx.float32),
                scale=sc.head_dim**-0.5,
                sinks=attn.attn_sink.astype(mx.float32),
            ).transpose(0, 2, 1, 3).astype(q.dtype)
        ))
        # Also test cast kv to bf16 or compare SDPA cost vs attn_wo
        weight = attn.wo_a.weight.reshape(sc.o_groups, sc.o_lora_rank, -1)
        mx.eval(weight)
        t_out_proj, attn_out = measure(lambda: attn.wo_b(
            mx.einsum("bsgd,grd->bsgr", rope(attn_raw, pos, sc, False, inverse=True).reshape(1, W, sc.o_groups, -1), weight).flatten(-2)
        ))
        h1 = hc_post(attn_out, h, ao, ac)
        fp, fo, fc = hc_mixes(h1, stage.hc_ffn_fn, stage.hc_ffn_scale, stage.hc_ffn_base, sc)
        fx = stage.ffn_norm(hc_pre(h1, ap))
        mx.eval(h1, fp, fo, fc, fx)
        t_ffn, ffn_out = measure(lambda: stage.ffn(fx, None))
        h = hc_post(ffn_out, h1, fo, fc)
        pre = fp
        mx.eval(h, pre)
        stage_details.append(dict(
            stage=si,
            n_routed_experts=sc.n_routed_experts,
            n_activated_experts=sc.n_activated_experts,
            ffn_type=type(stage.ffn).__name__,
            hc_attn_norm_ms=t_hc1,
            qkv_rope_ms=t_qkv,
            sdpa_fp32_ring2048_ms=t_sdpa_fp32,
            inv_rope_wo_ms=t_out_proj,
            ffn_ms=t_ffn,
        ))

    final = lm.mtp[-1]
    h_final = final.norm(hc_pre(h, pre))
    mx.eval(h_final)
    t_lm_head, _ = measure(lambda: project_logits(h_final, lm.head.weight))
    mkv = final.markov_head
    t_markov_1, (bias1, emb1) = measure(lambda: mkv(tok1))
    emb5 = mx.repeat(emb1[:, None, :], W, axis=1)
    mx.eval(emb5)
    t_conf, _ = measure(lambda: final.confidence_head(hc_pre(h, pre), emb5))
    return dict(
        draft_width=W,
        ring_len=ring_len,
        main_proj_3rows_ms=t_main_proj,
        append_kv_3stages_ms=t_append_kv,
        stages=stage_details,
        proposal_lm_head_5rows_ms=t_lm_head,
        lm_head_weight_shape=list(lm.head.weight.shape),
        lm_head_weight_dtype=str(lm.head.weight.dtype),
        markov_1call_ms=t_markov_1,
        markov_weight_shape=list(mkv.head.weight.shape),
        markov_weight_dtype=str(mkv.head.weight.dtype),
        confidence_head_ms=t_conf,
    )


def measure_moe_expert_overlap(lm, mx, client, backend, collector, prompt_text: str) -> dict[str, Any]:
    """Count exact unique vs total routed MoE expert activations across real verify rows."""
    import numpy as np
    from omlx.patches.deepseek_v41 import decode_moe

    orig_gate = decode_moe._gate
    captured: list[tuple[int, int, int, Any, Any]] = []

    def wrapped_gate(moe, x, config):
        scores, xq = orig_gate(moe, x, config)
        nb = int(x.shape[0])
        if nb >= 2 and len(captured) < 400:  # ~10 verify cycles x 40 layers
            captured.append((nb, int(config.n_routed_experts), int(config.n_activated_experts), scores, moe.gate.bias))
        return scores, xq

    decode_moe._gate = wrapped_gate
    try:
        run_chat_request(client, backend, collector, prompt_text, max_tokens=24, temperature=0.0)
    finally:
        decode_moe._gate = orig_gate

    by_nb: dict[int, list[float]] = {}
    for nb, ne, topk, scores, bias in captured:
        mx.eval(scores, bias)
        sc = np.asarray(scores.astype(mx.float32)).reshape(nb, ne)
        b = np.asarray(bias.astype(mx.float32)).reshape(1, ne)
        sel = sc + b
        topk_idx = np.argpartition(-sel, topk - 1, axis=-1)[:, :topk]
        uniq = len(np.unique(topk_idx))
        by_nb.setdefault(nb, []).append(uniq / float(nb * topk))

    summary = {}
    for nb, ratios in sorted(by_nb.items()):
        summary[str(nb)] = dict(
            samples=len(ratios),
            mean_unique_ratio=round(sum(ratios) / len(ratios), 4),
            mean_dup_fraction=round(1.0 - sum(ratios) / len(ratios), 4),
            min_unique_ratio=round(min(ratios), 4),
            max_unique_ratio=round(max(ratios), 4),
        )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True)
    ap.add_argument("--skip-exp", default="", help="comma-separated experiment letters to skip, e.g. E")
    ap.add_argument("--merge-existing", action="store_true", help="preserve existing keys in --output JSON")
    args = ap.parse_args()
    skip = {s.strip().upper() for s in args.skip_exp.split(",") if s.strip()}

    import mlx.core as mx
    from fastapi.testclient import TestClient
    from ds41f_mlx.mtp_identity import config, inspect

    cfg = config(profile="mtp-serving-v1")
    identity = inspect(cfg)

    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app
    from ds41f_mlx.runtime import mtp_lifecycle
    from omlx.patches.mlx_lm_mtp import context_copy as cc_mod
    from omlx.patches.deepseek_v41.mtp import AcceptanceDepthController

    backend = ProductionMTPBackend(runtime_config=cfg, decode_pipeline=None)
    backend.dependency_identity = identity["identity_sha256"]
    app = create_app(profile="mtp-serving-v1", runtime_config=cfg, backend=backend)

    collector = ProfileCollector()
    install_wrappers(collector)

    receipt: dict[str, Any] = dict(
        schema="ds41f.holistic.phase0.v1",
        identity_sha256=identity["identity_sha256"],
        checkpoint=str(cfg.checkpoint_path),
        default_confidence_threshold=mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD,
        default_confidence_min_depth=mtp_lifecycle.DSPARK_CONFIDENCE_MIN_DEPTH,
    )

    out_path = Path(args.output)
    if args.merge_existing and out_path.exists():
        prev = json.loads(out_path.read_text())
        prev.update(receipt)
        receipt = prev

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")

    pp1024 = load_bench_prompt("pp1024")
    pp8192 = load_bench_prompt("pp8192")
    pp32768 = load_bench_prompt("pp32768")

    class FixedDepthController(AcceptanceDepthController):
        def __init__(self, fixed_k: int, max_depth: int = 5):
            super().__init__(max_depth)
            self.cur = int(fixed_k)
            self._warmup = False

        def observe(self, used, accepted, cycle_ms, time_sample=True):
            pass

    with TestClient(app) as client:
        t_load = time.perf_counter()
        backend.load()
        mx.synchronize()
        receipt["model_load_s"] = round(time.perf_counter() - t_load, 3)
        lm = backend._model.language_model
        receipt["engram_layer_ids"] = list(getattr(lm._config, "engram_layer_ids", ()))
        receipt["dspark_target_layer_ids"] = list(getattr(lm._config, "dspark_target_layer_ids", ()))
        receipt["dspark_block_size"] = int(getattr(lm._config, "dspark_block_size", 5))
        print(f"[Phase0] loaded model in {receipt['model_load_s']}s; engram={receipt['engram_layer_ids']}", flush=True)
        save()

        # Warmup
        w_row, _ = run_chat_request(client, backend, collector, pp1024, max_tokens=16, temperature=0.0)
        receipt.setdefault("warmup", w_row)
        print(f"[Phase0] warmup done: {w_row['decode_tok_s']} tok/s", flush=True)

        # Seed 8K paired cache only if any 8K experiment (A/B/C) is running
        if not ({"A", "B", "C"} <= skip):
            seed8_row, _ = run_chat_request(client, backend, collector, pp8192, max_tokens=16, temperature=0.0)
            receipt["seed_8k"] = seed8_row
            print(f"[Phase0] seeded 8K: suffix={seed8_row['suffix_append_s']}s, prompt_cap={seed8_row['prompt_checkpoint_capture_ms']}ms", flush=True)
            save()

        # =====================================================================
        # EXP A1: WP-C/D Row-Cost Curve & Bit-Exact Invariance (R=1..6, 8K warm)
        # =====================================================================
        if "A" not in skip:
            print("[Phase0] === Exp A1: WP-C/D Row-Cost Curve (R=1..6, 8K warm, 128 tok greedy) ===", flush=True)
            orig_make_ctrl = lm.make_mtp_depth_controller
            orig_thr = mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD
            orig_cc = cc_mod.ENABLED
            exp_a1 = []
            try:
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = None
                cc_mod.ENABLED = False
                for k in (0, 1, 2, 3, 4, 5):
                    lm.make_mtp_depth_controller = lambda depth, _k=k: FixedDepthController(_k, depth)
                    row, _ = run_chat_request(client, backend, collector, pp8192, max_tokens=128, temperature=0.0)
                    row["fixed_k"] = k
                    row["verify_rows_R"] = k + 1
                    # Capture exact slot digest of newest published checkpoint (final checkpoint of this 128-tok run)
                    payloads = list(backend.scheduler.checkpoints._payloads.values())
                    newest = max(payloads, key=lambda cp: len(cp.tokens))
                    row["final_cp_tokens"] = len(newest.tokens)
                    row["final_cp_slot_sha256"] = slot_digest(newest)
                    exp_a1.append(row)
                    print(
                        f"  R={k+1} (k={k}): {row['decode_tok_s']:6.2f} tok/s | cyc={row['cycles']:3d} "
                        f"| tok/c={row['tok_per_cycle']:.2f} | bb={row['backbone_ms_per_c']:5.2f}ms "
                        f"(build={row['backbone_build_ms_per_c']:4.2f}, sync={row['backbone_sync_ms_per_c']:5.2f}) "
                        f"| hd={row['mtp_head_ms_per_c']:4.2f} | rb={row['rollback_ms_per_c']:.2f} "
                        f"| tok_sha={row['canonical_tokens_sha256'][:10]} cp_sha={row['final_cp_slot_sha256'][:10]}",
                        flush=True,
                    )
            finally:
                lm.make_mtp_depth_controller = orig_make_ctrl
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = orig_thr
                cc_mod.ENABLED = orig_cc

            tok_shas = {r["canonical_tokens_sha256"] for r in exp_a1}
            cp_shas = {r["final_cp_slot_sha256"] for r in exp_a1}
            receipt["exp_a1_row_cost"] = dict(
                rows=exp_a1,
                all_tokens_identical=(len(tok_shas) == 1),
                all_checkpoints_bit_exact=(len(cp_shas) == 1),
            )
            print(f"  [Exp A1 invariance] tokens_identical={len(tok_shas)==1} cp_bit_exact={len(cp_shas)==1}", flush=True)
            save()

            # EXP A2: DSpark GPU vs CPU micro-breakdown (greedy + stochastic)
            print("[Phase0] === Exp A2: DSpark GPU vs CPU Micro-Breakdown ===", flush=True)
            collector.dspark_sync_mode = True
            cc_mod.ENABLED = False
            try:
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = 0.45
                a2_row, _ = run_chat_request(client, backend, collector, pp8192, max_tokens=36, temperature=0.0)
                bd = list(collector.dspark_sync_breakdown)
                a2_row_s, _ = run_chat_request(client, backend, collector, pp8192, max_tokens=36, temperature=1.0, top_p=0.95, seed=42)
                bd_s = list(collector.dspark_sync_breakdown)
            finally:
                collector.dspark_sync_mode = False
                cc_mod.ENABLED = orig_cc
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = orig_thr

            def _summarize_bd(items):
                def _med(key):
                    vals = [x[key] for x in items]
                    return round(statistics.median(vals), 3) if vals else 0.0
                return dict(
                    cycles_measured=len(items),
                    median_fwd_build_ms=_med("fwd_build_ms"),
                    median_fwd_gpu_ms=_med("fwd_gpu_ms"),
                    median_mkv_build_ms=_med("mkv_build_ms"),
                    median_mkv_gpu_ms=_med("mkv_gpu_ms"),
                    median_conf_build_ms=_med("conf_build_ms"),
                    median_conf_gpu_ms=_med("conf_gpu_ms"),
                    median_tail_gpu_ms=_med("tail_gpu_ms"),
                    median_total_synced_ms=_med("total_synced_ms"),
                    samples=items[:5],
                )

            exp_a2_summary = _summarize_bd(bd)
            exp_a2_stoch = _summarize_bd(bd_s)
            receipt["exp_a2_dspark_breakdown"] = exp_a2_summary
            receipt["exp_a2_dspark_breakdown_stochastic"] = exp_a2_stoch
            print(f"  [Exp A2 greedy] {json.dumps({k: v for k, v in exp_a2_summary.items() if k != 'samples'})}", flush=True)
            print(f"  [Exp A2 stoch]  {json.dumps({k: v for k, v in exp_a2_stoch.items() if k != 'samples'})}", flush=True)
            save()

        # =====================================================================
        # EXP B (8K): DSPARK_CONFIDENCE_THRESHOLD Sweep (greedy & stochastic)
        # =====================================================================
        best_thr_greedy = 0.25
        best_thr_stoch = 0.25
        if "B" not in skip:
            print("[Phase0] === Exp B (8K): DSPARK_CONFIDENCE_THRESHOLD Sweep (192 tok) ===", flush=True)
            exp_b_8k: dict[str, list[dict[str, Any]]] = {"greedy": [], "stochastic": []}
            orig_thr = mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD
            try:
                for mode_name, kwargs in [
                    ("greedy", dict(temperature=0.0)),
                    ("stochastic", dict(temperature=1.0, top_p=0.95, seed=42)),
                ]:
                    for thr in (None, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45):
                        mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = thr
                        row, _ = run_chat_request(client, backend, collector, pp8192, max_tokens=192, **kwargs)
                        row["confidence_threshold"] = thr
                        exp_b_8k[mode_name].append(row)
                        print(
                            f"  8K {mode_name:10s} thr={str(thr):4s}: {row['decode_tok_s']:6.2f} tok/s "
                            f"| cyc={row['cycles']:3d} | avg_k={row['avg_k']:.2f} | tok/c={row['tok_per_cycle']:.2f} "
                            f"| bb={row['backbone_ms_per_c']:5.2f} | wait={row['draft_wait_ms_per_c']:4.2f} "
                            f"| hd={row['mtp_head_ms_per_c']:4.2f} | cuts={row['confidence_cuts']:3d} "
                            f"| sha={row['canonical_tokens_sha256'][:10]}",
                            flush=True,
                        )
            finally:
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = orig_thr

            greedy_shas = {r["canonical_tokens_sha256"] for r in exp_b_8k["greedy"]}
            best_g = max(exp_b_8k["greedy"], key=lambda r: r["decode_tok_s"])
            best_s = max(exp_b_8k["stochastic"], key=lambda r: r["decode_tok_s"])
            best_thr_greedy = best_g["confidence_threshold"]
            best_thr_stoch = best_s["confidence_threshold"]
            receipt["exp_b_8k"] = dict(
                greedy=exp_b_8k["greedy"],
                stochastic=exp_b_8k["stochastic"],
                greedy_tokens_identical=(len(greedy_shas) == 1),
                best_greedy_thr=best_thr_greedy,
                best_stochastic_thr=best_thr_stoch,
            )
            print(f"  [Exp B 8K] greedy_identical={len(greedy_shas)==1} best_g={best_thr_greedy} best_s={best_thr_stoch}", flush=True)
            save()

        # =====================================================================
        # EXP C (8K): DecodePipeline & draft_first Matrix (paired A/B)
        # =====================================================================
        if "C" not in skip:
            print("[Phase0] === Exp C (8K): draft_first & DecodePipeline Matrix (192 tok) ===", flush=True)
            orig_thr = mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD
            lm_cls = type(lm)
            had_attr = hasattr(lm_cls.mtp_forward, "_omlx_head_cache_only")
            orig_attr = getattr(lm_cls.mtp_forward, "_omlx_head_cache_only", None)

            # C1: draft_first False vs True across thr in (None, best_thr_stoch, 0.45), 2 interleaved repeats
            c1_rows = []
            try:
                test_thrs = []
                for t in (None, best_thr_stoch, 0.45):
                    if t not in test_thrs:
                        test_thrs.append(t)
                for thr in test_thrs:
                    mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = thr
                    for rep in range(2):
                        for df in (False, True):
                            lm_cls.mtp_forward._omlx_head_cache_only = df
                            row, _ = run_chat_request(client, backend, collector, pp8192, max_tokens=192, temperature=0.0)
                            row["confidence_threshold"] = thr
                            row["draft_first"] = df
                            row["repeat"] = rep
                            c1_rows.append(row)
                            print(
                                f"  C1 thr={str(thr):4s} draft_first={str(df):5s} rep={rep}: "
                                f"{row['decode_tok_s']:6.2f} tok/s | bb={row['backbone_ms_per_c']:5.2f} "
                                f"| wait={row['draft_wait_ms_per_c']:4.2f} | hd={row['mtp_head_ms_per_c']:4.2f} "
                                f"| co={row['cache_ops_ms_per_c']:.2f} | sha={row['canonical_tokens_sha256'][:10]}",
                                flush=True,
                            )
            finally:
                if had_attr:
                    lm_cls.mtp_forward._omlx_head_cache_only = orig_attr
                elif hasattr(lm_cls.mtp_forward, "_omlx_head_cache_only"):
                    delattr(lm_cls.mtp_forward, "_omlx_head_cache_only")
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = orig_thr

            # C2: DecodePipeline sweep (OFF vs global-8 vs decode-only layer-aligned sets)
            # Remember Engram layers are (1, 15), which already async_eval before & after layers 1 and 15.
            pipeline_configs = [
                ("off", "off", None),
                ("global_8", "global", 8),
                ("decode_pipeline_real_8", "decode_pipeline_real", 8),
                ("decode_every_8", "decode_only_layers", [7, 15, 23, 31]),
                ("decode_engram_aware_3", "decode_only_layers", [7, 23, 31]),
                ("decode_every_10", "decode_only_layers", [9, 19, 29]),
            ]
            c2_rows = []
            try:
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = 0.45
                lm_cls.mtp_forward._omlx_head_cache_only = False
                for rep in range(2):
                    for label, mode, param in pipeline_configs:
                        with patch_decode_pipeline_mode(mode, param) as pstate:
                            row, _ = run_chat_request(client, backend, collector, pp8192, max_tokens=192, temperature=0.0)
                            row["pipeline_label"] = label
                            row["pipeline_state"] = dict(pstate)
                            row["confidence_threshold"] = 0.45
                            row["draft_first"] = False
                            row["repeat"] = rep
                            c2_rows.append(row)
                            print(
                                f"  C2 {label:22s} rep={rep}: {row['decode_tok_s']:6.2f} tok/s "
                                f"| bb={row['backbone_ms_per_c']:5.2f} (b={row['backbone_build_ms_per_c']:4.2f}, s={row['backbone_sync_ms_per_c']:5.2f}) "
                                f"| wait={row['draft_wait_ms_per_c']:4.2f} | att={pstate['attempts']} "
                                f"| sha={row['canonical_tokens_sha256'][:10]}",
                                flush=True,
                            )
            finally:
                if had_attr:
                    lm_cls.mtp_forward._omlx_head_cache_only = orig_attr
                elif hasattr(lm_cls.mtp_forward, "_omlx_head_cache_only"):
                    delattr(lm_cls.mtp_forward, "_omlx_head_cache_only")
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = orig_thr

            receipt["exp_c_pipeline_and_draft_first"] = dict(
                c1_draft_first=c1_rows,
                c1_tokens_identical=(len({r["canonical_tokens_sha256"] for r in c1_rows}) == 1),
                c2_decode_pipeline=c2_rows,
                c2_tokens_identical=(len({r["canonical_tokens_sha256"] for r in c2_rows}) == 1),
            )
            save()

        # =====================================================================
        # EXP D: DeepSeek Harness /v1/messages Multi-Turn + Tool + Eviction
        # =====================================================================
        if "D" not in skip:
            print("[Phase0] === Exp D: Harness /v1/messages Multi-Turn + Tools + Eviction ===", flush=True)
            tools = [
                {
                    "name": f"tool_{name}",
                    "description": f"Execute {name} operation on the workspace repository and return structured JSON.",
                    "eager_input_streaming": True,
                    "cache_control": {"type": "ephemeral"},
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Target file path"},
                            "query": {"type": "string", "description": "Search pattern or argument"},
                        },
                        "required": ["path"],
                    },
                }
                for name in ("read_file", "search_code", "list_dir", "run_tests", "git_diff", "edit_file")
            ]
            system_blocks = [
                {
                    "type": "text",
                    "text": (
                        "You are an autonomous software engineering assistant operating inside the DeepSeek Harness.\n"
                        "Always explain your findings concisely and cite file paths.\n\n"
                        + pp8192[:24000]  # ~6K tokens of cached system/codebase context
                    ),
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            messages: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": "Summarize the package initialization architecture shown in the context above in 4 concise bullet points.",
                }
            ]
            exp_d_turns = []

            def _make_msg_body(msgs, max_tok=128):
                return dict(
                    model="deepseek-v4.1-flash",
                    max_tokens=max_tok,
                    temperature=0.0,
                    thinking={"type": "disabled"},
                    system=system_blocks,
                    tools=tools,
                    messages=msgs,
                )

            # Turn 1 (cold) + Turns 2, 3, 4 (paired-hit continuations)
            followups = [
                "Now list 3 potential maintenance risks in the module lazy-loading pattern you just described.",
                "Propose a 3-step verification checklist for refactoring those modules safely.",
                "Finally, give a 2-sentence executive summary of the overall design.",
            ]
            for turn_idx in range(1, 5):
                row, trace, resp_obj = run_messages_stream_request(client, backend, collector, _make_msg_body(messages, max_tok=128))
                row["turn"] = f"main_turn_{turn_idx}"
                exp_d_turns.append(row)
                print(
                    f"  {row['turn']:14s}: cached={row['cached_tokens']:5d} rem={row['remaining_suffix_tokens']:5d} "
                    f"| tok/s={row['decode_tok_s']:5.2f} | look={row['cache_lookup_ms']:5.1f}ms "
                    f"rest={row['paired_restore_ms']:5.1f}ms | cap={row['cp_capture_ms']} pub={row['cp_publish_ms']} "
                    f"| settle={row['settle_ms']:5.1f}ms ret={row['retire_ms']:5.1f}ms "
                    f"| sse_tail={row['sse_tail_after_last_delta_ms']:5.1f}ms "
                    f"| guard_prev={row['guard_preview_ms']:.1f}ms ({row['guard_preview_forks']} forks) "
                    f"| cc_build={row['context_copy_build_ms']:.1f}ms "
                    f"| tails={row['root_tail_count']}/payloads={row['retained_payload_count']}",
                    flush=True,
                )
                # Append exact official assistant content blocks
                assistant_content = resp_obj.get("content") or [{"type": "text", "text": "Acknowledged."}]
                messages.append({"role": "assistant", "content": assistant_content})
                if turn_idx <= len(followups):
                    tool_uses = [b for b in assistant_content if b.get("type") == "tool_use"]
                    if tool_uses:
                        messages.append({
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": tu["id"], "content": "{\"status\": \"ok\", \"items\": 12}"}
                                for tu in tool_uses
                            ] + [{"type": "text", "text": followups[turn_idx - 1]}],
                        })
                    else:
                        messages.append({"role": "user", "content": followups[turn_idx - 1]})

            # Fire 4 short independent auxiliary /v1/messages calls (each publishes 2 root tails -> 8 root tails!)
            for aux_i in range(1, 5):
                aux_body = dict(
                    model="deepseek-v4.1-flash",
                    max_tokens=16,
                    temperature=0.0,
                    thinking={"type": "disabled"},
                    messages=[{"role": "user", "content": f"Auxiliary title task #{aux_i}: reply with two words."}],
                )
                row, _, _ = run_messages_stream_request(client, backend, collector, aux_body)
                row["turn"] = f"aux_call_{aux_i}"
                exp_d_turns.append(row)
                print(
                    f"  {row['turn']:14s}: cached={row['cached_tokens']:5d} | tails={row['root_tail_count']}/payloads={row['retained_payload_count']}",
                    flush=True,
                )

            # Turn 5: Resume main conversation! Does _TAIL_INDEX_PER_PARENT=8 cause a cold miss despite free blocks?
            messages.append({"role": "user", "content": "One last question: name the top-level package mentioned above."})
            row5, _, _ = run_messages_stream_request(client, backend, collector, _make_msg_body(messages, max_tok=64))
            row5["turn"] = "main_turn_5_after_4_aux"
            exp_d_turns.append(row5)
            print(
                f"  {row5['turn']:24s}: cached={row5['cached_tokens']:5d} rem={row5['remaining_suffix_tokens']:5d} "
                f"| suffix_s={row5['suffix_append_s']:.3f}s | tails={row5['root_tail_count']}/payloads={row5['retained_payload_count']}",
                flush=True,
            )
            receipt["exp_d_harness_messages"] = dict(
                turns=exp_d_turns,
                tail_index_eviction_confirmed=(row5["cached_tokens"] == 0),
            )
            save()

        # =====================================================================
        # EXP E: 32K Cold Prefill P6 + omlx_suffix_math Micro + 32K Exp B/C
        # =====================================================================
        if "E" not in skip:
            print("[Phase0] === Exp E: 32K Cold Prefill + omlx_suffix_math Micro + 32K Sweep ===", flush=True)
            collector.record_prefill_phases = True
            try:
                seed32_row, _ = run_chat_request(client, backend, collector, pp32768, max_tokens=16, temperature=0.0)
                prefill_cmd_ms = {k: round(v, 2) for k, v in sorted(collector.prefill_cmd_ms.items())}
                prefill_cmd_counts = dict(sorted(collector.prefill_cmd_counts.items()))
                suffix_math_ms = {k: round(v, 2) for k, v in sorted(collector.suffix_math_ms.items())}
                suffix_math_counts = dict(sorted(collector.suffix_math_counts.items()))
            finally:
                collector.record_prefill_phases = False

            print(
                f"  32K cold: suffix={seed32_row['suffix_append_s']:.2f}s "
                f"| prompt_cap={seed32_row['prompt_checkpoint_capture_ms']:.1f}ms "
                f"| handoff={seed32_row['p5_handoff_ms']:.1f}ms | cc_build={seed32_row['context_copy_build_ms']:.1f}ms",
                flush=True,
            )
            print(f"  32K P6 cmd_ms: {json.dumps(prefill_cmd_ms)}", flush=True)
            print(f"  32K suffix_math_ms (enqueue/wall): {json.dumps(suffix_math_ms)}", flush=True)

            # Synced GPU op-by-op micro-breakdown of omlx_suffix_math on candidate_source + next index_source layer
            micro = run_suffix_math_microbenchmark(lm, mx)
            for lid_key in [k for k in micro if k.startswith("layer_")]:
                print(f"  [Exp E micro] {lid_key}={json.dumps(micro[lid_key])}", flush=True)

            # Detailed DSpark op-by-op GPU micro-breakdown (for Phase 3!)
            dspark_micro = run_dspark_detailed_micro(lm, mx)
            print(f"  [Exp E DSpark micro] {json.dumps(dspark_micro)}", flush=True)

            # 32K Exp B threshold sweep (greedy + stochastic, 192 tok, draft_first=False)
            exp_b_32k: dict[str, list[dict[str, Any]]] = {"greedy": [], "stochastic": []}
            orig_thr = mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD
            try:
                for mode_name, kwargs in [
                    ("greedy", dict(temperature=0.0)),
                    ("stochastic", dict(temperature=1.0, top_p=0.95, seed=42)),
                ]:
                    for thr in (None, 0.30, 0.35, 0.40, 0.45, 0.50):
                        mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = thr
                        row, _ = run_chat_request(client, backend, collector, pp32768, max_tokens=192, **kwargs)
                        row["confidence_threshold"] = thr
                        exp_b_32k[mode_name].append(row)
                        print(
                            f"  32K {mode_name:10s} thr={str(thr):4s}: {row['decode_tok_s']:6.2f} tok/s "
                            f"| cyc={row['cycles']:3d} | avg_k={row['avg_k']:.2f} | tok/c={row['tok_per_cycle']:.2f} "
                            f"| bb={row['backbone_ms_per_c']:5.2f} | wait={row['draft_wait_ms_per_c']:4.2f} "
                            f"| hd={row['mtp_head_ms_per_c']:4.2f} | cuts={row['confidence_cuts']:3d} "
                            f"| cap={row['cp_capture_ms']} | rest={row['paired_restore_ms']:.1f}ms "
                            f"| sha={row['canonical_tokens_sha256'][:10]}",
                            flush=True,
                        )
            finally:
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = orig_thr

            # 32K DecodePipeline A/B (off vs global_8 vs decode_engram_aware_3 vs decode_every_10) with draft_first=False!
            exp_c_32k = []
            try:
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = 0.45
                for rep in range(2):
                    for label, mode, param in [
                        ("off", "off", None),
                        ("global_8", "global", 8),
                        ("decode_pipeline_real_8", "decode_pipeline_real", 8),
                        ("decode_engram_aware_3", "decode_only_layers", [7, 23, 31]),
                        ("decode_every_10", "decode_only_layers", [9, 19, 29]),
                    ]:
                        with patch_decode_pipeline_mode(mode, param) as pstate:
                            row, _ = run_chat_request(client, backend, collector, pp32768, max_tokens=192, temperature=0.0)
                            row["pipeline_label"] = label
                            row["pipeline_state"] = dict(pstate)
                            row["confidence_threshold"] = 0.45
                            row["draft_first"] = False
                            row["repeat"] = rep
                            exp_c_32k.append(row)
                            print(
                                f"  32K C {label:22s} rep={rep}: {row['decode_tok_s']:6.2f} tok/s "
                                f"| bb={row['backbone_ms_per_c']:5.2f} (b={row['backbone_build_ms_per_c']:4.2f}, s={row['backbone_sync_ms_per_c']:5.2f}) "
                                f"| wait={row['draft_wait_ms_per_c']:4.2f} | att={pstate['attempts']} "
                                f"| sha={row['canonical_tokens_sha256'][:10]}",
                                flush=True,
                            )
            finally:
                mtp_lifecycle.DSPARK_CONFIDENCE_THRESHOLD = orig_thr

            # Measure routed MoE expert overlap on real 32K decode cycles (R=2..6)
            moe_overlap = measure_moe_expert_overlap(lm, mx, client, backend, collector, pp32768)

            receipt["exp_e_32k"] = dict(
                seed_32k=seed32_row,
                prefill_cmd_ms=prefill_cmd_ms,
                prefill_cmd_counts=prefill_cmd_counts,
                suffix_math_ms=suffix_math_ms,
                suffix_math_counts=suffix_math_counts,
                suffix_math_micro_gpu=micro,
                dspark_detailed_micro_gpu=dspark_micro,
                moe_overlap_probe=moe_overlap,
                exp_b_32k=exp_b_32k,
                exp_b_32k_greedy_identical=(len({r["canonical_tokens_sha256"] for r in exp_b_32k["greedy"]}) == 1),
                exp_c_32k=exp_c_32k,
                exp_c_32k_tokens_identical=(len({r["canonical_tokens_sha256"] for r in exp_c_32k}) == 1),
            )
            save()

    print(f"[Phase0] ALL COMPLETE -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
