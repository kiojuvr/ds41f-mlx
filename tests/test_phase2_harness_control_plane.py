"""Phase 2 unit tests: tail-index retention, zero-copy final transfer, O(k) preview, and Harness control plane."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import re
import sys
import types

import deepseek_recipe as d
import mlx.core as mx
import pytest

from ds41f_mlx.runtime.recipe_semantic_guard import MessagesSemanticGuard, RecipeSemanticGuard
from ds41f_mlx.serving.internal_mtp import InternalMTPQualificationBackend, QualificationSession
from ds41f_mlx.serving.paired_checkpoint import PairedCheckpoint, PairedCheckpointAuthority
from ds41f_mlx.serving.production_mtp import ProductionScheduler

RECIPE = Path(sys.prefix) / 'share/ds41f-mtp/recipe'
TOKENIZER = RECIPE / 'static/tokenizers/v41/tokenizer.json'


class _FakeTargetLayer:
    def __init__(self, frontier: int, compress_ratio: int = 0):
        self.compress_ratio = compress_ratio
        self.cache = [
            mx.array([frontier], dtype=mx.int32),
            mx.zeros((1, min(frontier, 128), 8), dtype=mx.bfloat16),
            None, None, None, None, None,
        ]
        self.meta_state = (compress_ratio,)
        self.left_padding = None
        self.lengths = None

    def size(self):
        return int(self.cache[0].item())

    @classmethod
    def from_state(cls, state, meta_state):
        obj = cls.__new__(cls)
        obj.cache = list(state)
        obj.meta_state = tuple(meta_state)
        obj.compress_ratio = meta_state[0]
        obj.left_padding = None
        obj.lengths = None
        return obj


class _FakeRing:
    def __init__(self, max_size: int = 128):
        self.max_size = max_size
        self.offset = 0
        self.keys = None


def _make_pair(frontier: int):
    target = [_FakeTargetLayer(frontier) for _ in range(40)]
    rings = []
    for _ in range(3):
        r = _FakeRing(128)
        r.offset = frontier
        r.keys = mx.zeros((1, 1, min(frontier, 128), 8), dtype=mx.bfloat16)
        rings.append(r)
    return target, rings


def test_paired_checkpoint_retains_all_18_root_tails_across_aux_calls():
    """Reproduces Phase 0 Exp D: 4 main turns (8 tails) + 4 short aux calls (8 tails) must NOT evict main turn 4."""
    auth = PairedCheckpointAuthority(
        'ident-v1', mx, retained_checkpoints=18, context_tokens=4096, tail_index_limit=18
    )

    # 4 main conversation turns (prompt + final checkpoints = 8 root tails)
    main_tokens = list(range(1000, 1300))
    for turn_len in (150, 180, 200, 230, 250, 270, 280, 295):
        toks = main_tokens[:turn_len]
        t, r = _make_pair(len(toks))
        cp = auth.capture(t, r, toks, transfer=True)
        auth.publish(cp)

    # 4 independent short auxiliary calls (each publishes prompt + final = 8 more tails -> 16 total <= 18)
    for aux_i in range(4):
        base = 9000 + aux_i * 100
        for sz in (12, 20):
            toks = list(range(base, base + sz))
            t, r = _make_pair(len(toks))
            cp = auth.capture(t, r, toks, transfer=True)
            auth.publish(cp)

    assert len(auth._payloads) == 16
    assert len(auth.paged._tail_index[None]) == 16

    # Main turn 5 extends main_tokens[:295] -> MUST hit frontier 295 (was 0 under _TAIL_INDEX_PER_PARENT=8!)
    turn5_prompt = main_tokens[:295] + [9991, 9992, 9993, 9994]
    restored = auth.acquire(turn5_prompt)
    assert restored is not None
    assert len(restored[2]) == 295

    # Publishing 3 more distinct checkpoints pushes past capacity=18 -> evicted blocks leave _tail_index too
    for extra in range(3):
        toks = list(range(50000 + extra * 50, 50000 + extra * 50 + 15))
        t, r = _make_pair(len(toks))
        auth.publish(auth.capture(t, r, toks, transfer=True))
    assert len(auth._payloads) == 18
    assert len(auth.paged._tail_index[None]) == 18
    assert set(auth.paged._tail_index[None].keys()) == set(auth._payloads.keys())


def test_zero_copy_transfer_detaches_sources_and_restores_independently():
    auth = PairedCheckpointAuthority('ident-zc', mx, retained_checkpoints=4, context_tokens=1024)
    tokens = list(range(1, 65))
    target, rings = _make_pair(len(tokens))
    orig_arr = target[0].cache[1]
    cp = auth.capture(target, rings, tokens, transfer=True)

    # Source containers are revoked so aliasing/mutation is impossible.
    assert all(all(slot is None for slot in layer.cache) for layer in target)
    assert all(r.keys is None for r in rings)
    # Immutable MLX backing transferred without intermediate copy.
    assert cp.target[0].cache[1] is orig_arr

    # Restore yields fresh mutable containers matching exact tokens.
    rt, rr, rtoks = cp.restore('ident-zc', tokens + [70, 71, 72], mx)
    assert rtoks == tokens
    assert len(rt) == 40 and len(rr) == 3
    assert rt[0].size() == len(tokens)
    rt[0].cache[1] = mx.ones_like(orig_arr)
    assert mx.array_equal(cp.target[0].cache[1], orig_arr).item()


def _encode(tok, text):
    added = {t['content']: t['id'] for t in json.loads(TOKENIZER.read_text())['added_tokens']}
    pattern = '(' + '|'.join(re.escape(s) for s in sorted(added, key=len, reverse=True)) + ')'
    return [i for p in re.split(pattern, text) if p for i in ([added[p]] if p in added else tok.encode(p))]


def test_semantic_guard_preview_is_o_k_single_fork_and_handles_tool_and_stop():
    tok = d.Tokenizer.from_file(str(TOKENIZER))
    converted = d.ChatCompletionRequest({
        'model': 'DeepSeek-V4.1-Flash',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'reasoning_effort': 'none',
        'tools': [{'type': 'function', 'function': {'name': 'f'}}],
    }).convert(d.ConversionOptions())
    opts = converted.parsing_options
    opts.stop_sequences = ['HALT']
    session = d.ChatCompletionSemanticSession(
        d.ChatCompletionRequest.chunk_generator(converted, 'r1', 'm'), opts, tok
    )
    guard = RecipeSemanticGuard(session, frontier=10)
    guard._push(d.InferenceChunk.ready(prompt_usage=d.PromptUsage(prompt_tokens=10)))
    try:
        # 1. Plain multi-token candidate -> exactly 1 native fork (O(k), not O(k^2))
        plain = _encode(tok, 'The quick brown fox jumps over the lazy dog.')
        assert len(plain) >= 6
        assert guard.preview(plain) is None
        assert guard.preview_forks == 1
        for tid in plain:
            assert guard.observe_canonical_emit(tid, None) is None

        # 2. User stop sequence with trailing tokens -> fallback finds exact stop cleanly
        stop_ids = _encode(tok, 'before HALT trailing words')
        pred_stop = guard.preview(stop_ids)
        assert pred_stop is not None and pred_stop.kind == 'RECIPE_STOP'
        assert pred_stop.index < len(stop_ids) - 1

        # 3. Tool block terminal with trailing suffix -> 2 forks (1 full preview + 1 finish=stop)
        before_forks = guard.preview_forks
        tool_ids = _encode(
            tok,
            '<｜DSML｜tool_calls><｜DSML｜invoke name="f"></｜DSML｜invoke></｜DSML｜tool_calls>trailing',
        )
        pred_tool = guard.preview(tool_ids)
        assert pred_tool is not None and pred_tool.kind == 'CONSUMING_TOOL_EOF'
        assert guard.preview_forks - before_forks == 2
        for i, tid in enumerate(tool_ids[: pred_tool.index + 1]):
            expected = pred_tool.identity if i == pred_tool.index else None
            res = guard.observe_canonical_emit(tid, expected)
            if i == pred_tool.index:
                assert res == 'stop'
            else:
                assert res is None
        assert guard.finished and guard.tool_complete
    finally:
        guard.close()


def test_scheduler_step_batch_drains_committed_queue_and_defers_cache_clear():
    """Verify ProductionScheduler.step() drains committed state.queue in one step and defers mx.clear_cache."""
    calls = []

    class StubBackend(InternalMTPQualificationBackend):
        def __init__(self):
            self.fatal_error = None
            self.telemetry = None
            self._clear_calls = 0

        def _advance_application(self, rec, trace):
            calls.append(('advance', getattr(self, '_defer_step_metrics', False)))
            st = rec.owner._bg._generation_batch._omlx_mtp_state
            if not st.queue:
                # Simulate one verify cycle producing 3 committed tokens (1 emitted now + 2 queued)
                st.queue.extend([(102, None, 'draft'), (103, None, 'bonus')])
                rec.append_pending_delivery(['{"type":"content_block_delta","delta":{"text":"a"}}'], ['content_block_delta'])
            else:
                tok, _, _ = st.queue.popleft()
                rec.append_pending_delivery([f'{{"type":"content_block_delta","delta":{{"text":"{tok}"}}}}'], ['content_block_delta'])
            trace['generated'] = trace.get('generated', 0) + 1

        def _settle(self, rec, trace):
            rec.owner = None
            trace['quiescence'] = {'ok': True}
            trace['response'] = {'stop_reason': 'end_turn', 'content': []}
            trace['canonical_generated'] = [101, 102, 103]

        def _retire(self, rec):
            calls.append(('retire', not getattr(self, '_defer_cache_clear', False)))

        def clear_mlx_cache(self):
            self._clear_calls += 1
            calls.append(('clear_mlx_cache',))

    backend = StubBackend()
    sched = object.__new__(ProductionScheduler)
    sched.backend = backend
    sched.checkpoints = types.SimpleNamespace(
        context_tokens=1024,
        capture=lambda *a, **kw: types.SimpleNamespace(images=(), tokens=(1,)),
        publish=lambda cp: None,
        paged=types.SimpleNamespace(get_stats=lambda: types.SimpleNamespace(to_dict=lambda: {})),
    )
    sched.session_leases = {}
    sched.waiting = deque()
    sched.running = {}
    sched.requests = {}
    sched.request_id_to_uid = {}
    sched.uid_to_request_id = {}
    sched.batch_generator = None
    sched.total_completion_tokens = 0
    sched.last_settlement = None
    sched._completed = []
    sched._pending_cache_clear = False
    sched._pending_aborts = set()
    sched._process_pending_aborts = lambda: None

    mtp_state = types.SimpleNamespace(queue=deque())
    owner = types.SimpleNamespace(_bg=types.SimpleNamespace(_generation_batch=types.SimpleNamespace(_omlx_mtp_state=mtp_state)))
    rec = QualificationSession('s1', owner=owner, canonical=[1, 2, 3])
    req = types.SimpleNamespace(
        request_id='r1',
        execution=rec,
        prepared=types.SimpleNamespace(multimodal=None, protocol='messages'),
        image_identities=(),
        prompt_checkpoint=None,
        native_started=True,
        cached_tokens=0,
        delivery_cursor=0,
        trace={'t0': 0.0, 'failure_stage': 'native_execution'},
    )
    sched.running['r1'] = req
    sched.requests['r1'] = req

    out = sched.step()
    # One step drained all 3 committed tokens (1 verify + 2 queued) with deferred metrics inside loop!
    assert calls == [('advance', True), ('advance', True), ('advance', True)]
    assert getattr(backend, '_defer_step_metrics', False) is False
    assert len(out.outputs) == 1
    assert len(out.outputs[0].recipe_events) == 3
    assert out.outputs[0].recipe_event_names == ('content_block_delta',) * 3

    # Retire defers clear_cache until flush_deferred_cache_clear()
    sched._retire(req)
    assert ('retire', False) in calls
    assert sched._pending_cache_clear is True
    assert backend._clear_calls == 0
    sched.flush_deferred_cache_clear()
    assert sched._pending_cache_clear is False
    assert backend._clear_calls == 1
