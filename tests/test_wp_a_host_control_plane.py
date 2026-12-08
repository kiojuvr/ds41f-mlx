"""WP-A unit and complexity-regression tests for the host decode control plane."""
from __future__ import annotations

import json
from threading import RLock
from time import perf_counter
import types

import deepseek_recipe as d
import pytest

from ds41f_mlx.runtime.mtp_lifecycle import (
    CanonicalPhysicalConnection,
    CanonicalTransportHistory,
    MTPLifecycleError,
    OMLXMTPGenerationSession,
)
from ds41f_mlx.runtime.recipe_semantic_guard import MessagesSemanticGuard, RecipeSemanticGuard
from ds41f_mlx.serving.internal_mtp import InternalMTPQualificationBackend, QualificationSession


def _rings(offset: int):
    return [types.SimpleNamespace(offset=offset) for _ in range(3)]


def _state(offset: int, queue):
    return types.SimpleNamespace(mtp_cache=_rings(offset), hist_offset=offset, queue=list(queue))


def test_canonical_connection_incremental_bind_full_lifecycle_and_fail_closed():
    prompt = tuple(range(1000))
    h = CanonicalTransportHistory(prompt_tokens=prompt)
    conn = CanonicalPhysicalConnection(rng_draws=0)

    # Initial bind after terminal bootstrap (delta = 0).
    conn.bind(h, _rings(1000), None)
    assert conn.consumed_frontier == 1000
    assert conn.consumed_tokens == prompt

    # Verify cycle commits tokens 1000, 1001, 1002 and leaves bonus 1003 unconsumed.
    h.commit_undelivered([1000])
    st = _state(1003, [(1001, None, 'draft'), (1002, None, 'draft'), (1003, None, 'bonus')])
    conn.bind(h, st.mtp_cache, st)
    assert conn.consumed_frontier == 1003
    assert conn.queue_ahead == (1001, 1002)
    assert conn.pending_prediction == 1003
    assert conn.matches_emitted_prefix(h, 1000)

    # Drain queue: 1001, then 1002, then bonus 1003 (delta = -1).
    h.commit_undelivered([1001])
    st = _state(1003, [(1002, None, 'draft'), (1003, None, 'bonus')])
    conn.bind(h, st.mtp_cache, st)
    assert conn.matches_emitted_prefix(h, 1001)

    h.commit_undelivered([1002])
    st = _state(1003, [(1003, None, 'bonus')])
    conn.bind(h, st.mtp_cache, st)
    assert conn.matches_emitted_prefix(h, 1002)

    h.commit_undelivered([1003])
    st = _state(1003, [])
    conn.bind(h, st.mtp_cache, st)
    assert conn.pending_prediction == 1003
    assert conn.matches_emitted_prefix(h, 1003)

    # Next verify cycle consumes 1003 and commits 1004; bonus 1005 unconsumed.
    h.commit_undelivered([1004])
    st = _state(1005, [(1005, None, 'bonus')])
    conn.bind(h, st.mtp_cache, st)
    assert conn.consumed_frontier == 1005
    assert conn.consumed_tokens == prompt + (1000, 1001, 1002, 1003, 1004)
    assert conn.matches_emitted_prefix(h, 1004)

    # Fail-closed: shrinking physical frontier must raise.
    with pytest.raises(MTPLifecycleError, match='committed consumed history changed'):
        conn.bind(h, _rings(1004), _state(1004, []))


def test_canonical_connection_detects_queue_ahead_divergence_and_prompt_swap():
    prompt = (10, 20, 30)
    h = CanonicalTransportHistory(prompt_tokens=prompt)
    conn = CanonicalPhysicalConnection()
    h.commit_undelivered([40])
    st = _state(6, [(41, None, 'draft'), (42, None, 'draft'), (99, None, 'bonus')])
    conn.bind(h, st.mtp_cache, st)

    # Emitting a token that disagrees with previously committed queue_ahead must fail closed.
    h.commit_undelivered([999])
    st_bad = _state(6, [(42, None, 'draft'), (99, None, 'bonus')])
    with pytest.raises(MTPLifecycleError, match='committed consumed history changed'):
        conn.bind(h, st_bad.mtp_cache, st_bad)

    # Swapping prompt_tokens to a divergent tuple must also fail closed.
    h2 = CanonicalTransportHistory(prompt_tokens=(10, 20, 31))
    h2.commit_undelivered([40, 41, 42])
    with pytest.raises(MTPLifecycleError, match='committed consumed history changed'):
        conn.bind(h2, _rings(6), None)


def test_next_token_skips_per_token_stream_synchronize_and_keeps_prefix_view():
    sess = object.__new__(OMLXMTPGenerationSession)
    sess._operation_lock = RLock()
    sess._operation_failed = sess._closed = sess._quiesced = False
    sess._started = True
    sess.semantic_guard = None
    sess.connection = CanonicalPhysicalConnection(rng_draws=0)
    sess.history = CanonicalTransportHistory(prompt_tokens=(1, 2, 3))
    sess.uid = 11
    sess.dspark_context = types.SimpleNamespace(caches=_rings(3))
    sync_calls = []
    sess.mx = types.SimpleNamespace(synchronize=lambda stream: sync_calls.append(stream))
    sess.stream = 'gen-stream'

    tokens = [10, 11, 12]
    queue = [(11, None, 'draft'), (12, None, 'bonus')]
    st = _state(5, queue)
    gb = types.SimpleNamespace(_omlx_mtp_state=None)

    def native_next():
        tok = tokens.pop(0)
        if tok == 10:
            gb._omlx_mtp_state = st
        elif tok == 11:
            st.queue.pop(0)
        elif tok == 12:
            st.queue.pop(0)
        return [], [types.SimpleNamespace(uid=11, token=tok, logprobs=None, finish_reason=None)]

    sess._bg = types.SimpleNamespace(next=native_next, _generation_batch=gb, remove=lambda ids: None, close=lambda: None)

    sess._bind_connection()
    assert sess.next_token(transport_delivered=False) == 10
    assert sess.next_token(transport_delivered=False) == 11
    assert sess.next_token(transport_delivered=False) == 12
    # next_token must NOT synchronize the GPU stream on every emitted token.
    assert sync_calls == []
    assert tuple(sess.bound_observation[2]) == (1, 2, 3, 10, 11)
    assert sess.bound_observation[3] == 12


def test_canonical_connection_200k_bind_is_constant_time():
    # 200K context × 256 tokens must complete well below 50 ms (was ~900 ms before WP-A).
    prompt = tuple(range(200_000))
    h = CanonicalTransportHistory(prompt_tokens=prompt)
    conn = CanonicalPhysicalConnection()
    conn.bind(h, _rings(200_000), None)

    t0 = perf_counter()
    for step in range(256):
        tok = 1000 + step
        h.commit_undelivered([tok])
        physical = 200_000 + step + 1
        st = _state(physical, [(tok + 1, None, 'bonus')])
        conn.bind(h, st.mtp_cache, st)
        assert conn.matches_emitted_prefix(h, physical - 1)
    elapsed_ms = (perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f'expected O(1) bind at 200K, took {elapsed_ms:.1f} ms'
    assert conn.consumed_frontier == 200_256


def test_recipe_semantic_guard_skips_whole_response_json_on_ordinary_tokens(monkeypatch):
    from test_recipe02_semantic_guard import ARG_END, PREFIX, TAIL, encode, feed, owner

    tok, guard = owner()
    plain_ids = encode(tok, 'The quick brown fox jumps over the lazy dog. ' * 4)

    to_json_calls = 0
    fork_calls = 0
    orig_to_json = guard.response.to_json
    orig_fork = guard.response.fork

    class CountingResponse:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def to_json(self):
            nonlocal to_json_calls
            to_json_calls += 1
            return self._inner.to_json()

        def fork(self):
            nonlocal fork_calls
            fork_calls += 1
            return self._inner.fork()

    guard.response = CountingResponse(guard.response)

    # Feed non-terminal plain text in 4-token speculative verify blocks.
    for i in range(0, len(plain_ids), 4):
        feed(guard, plain_ids[i:i + 4])

    assert to_json_calls == 0, f'expected 0 response.to_json() on plain text, got {to_json_calls}'
    assert fork_calls == 0, f'expected 0 response.fork() on plain text, got {fork_calls}'
    assert not guard.finished

    # Terminal tool call must STILL materialize proof.outcome, certify calls, and match exact response JSON.
    tool_ids = encode(tok, PREFIX + 'Tokyo' + ARG_END + TAIL)
    pred = guard.preview(tool_ids)
    assert pred is not None and pred.identity[1].outcome is not None
    assert feed(guard, tool_ids) == len(tool_ids)
    assert guard.finished and guard.tool_complete
    assert len(guard.call_certificates) == 1
    assert orig_to_json() == pred.identity[1].outcome
    assert json.loads(orig_to_json())['choices'][0]['message']['tool_calls'][0]['function']['arguments'] == '{"x": "Tokyo"}'
    assert to_json_calls > 0 and fork_calls > 0
    guard.processor.close()


def test_pending_delivery_o1_append_and_tuple_contract():
    rec = QualificationSession('sess-wp-a')
    assert rec.pending_delivery == ()
    assert rec.pending_delivery_len() == 0

    t0 = perf_counter()
    for i in range(10_000):
        rec.append_pending_delivery([f'{{"i":{i}}}'])
        assert rec.pending_delivery_slice(i, i + 1) == (f'{{"i":{i}}}',)
    elapsed_ms = (perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f'expected O(1) append/slice for 10K events, took {elapsed_ms:.1f} ms'
    assert rec.pending_delivery_len() == 10_000
    frozen = rec.pending_delivery
    assert isinstance(frozen, tuple) and len(frozen) == 10_000
    assert frozen[0] == '{"i":0}' and frozen[-1] == '{"i":9999}'

    # Setter remains compatible with tuple/list assignment.
    rec.pending_delivery = ('a', 'b')
    assert rec.pending_delivery == ('a', 'b')
    assert rec.pending_delivery_len() == 2


def test_messages_semantic_guard_skips_whole_response_json_on_ordinary_tokens():
    from test_recipe02_messages_serving import owner as messages_owner
    from test_recipe02_semantic_guard import ARG_END, PREFIX, TAIL, encode, feed

    tok, guard, _body = messages_owner(thinking=False, deferred=False)
    plain_ids = encode(tok, 'Messages streaming plain text without tool calls. ' * 4)

    to_json_calls = 0
    fork_calls = 0
    orig_to_json = guard.response.to_json

    class CountingResponse:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def to_json(self):
            nonlocal to_json_calls
            to_json_calls += 1
            return self._inner.to_json()

        def fork(self):
            nonlocal fork_calls
            fork_calls += 1
            return self._inner.fork()

    guard.response = CountingResponse(guard.response)
    for i in range(0, len(plain_ids), 4):
        feed(guard, plain_ids[i:i + 4])

    assert to_json_calls == 0
    assert fork_calls == 0
    assert not guard.finished

    tool_ids = encode(tok, PREFIX + 'Osaka' + ARG_END + TAIL)
    pred = guard.preview(tool_ids)
    assert pred is not None and pred.identity[1].outcome is not None
    assert feed(guard, tool_ids) == len(tool_ids)
    assert guard.finished and guard.tool_complete
    assert len(guard.call_certificates) == 1
    assert orig_to_json() == pred.identity[1].outcome
    assert json.loads(orig_to_json())['content'][-1]['input'] == {'x': 'Osaka'}
    assert to_json_calls > 0 and fork_calls > 0
    guard.close()
