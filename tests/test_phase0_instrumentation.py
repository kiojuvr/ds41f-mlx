"""Phase 0 unit tests for lightweight runtime phase-attribution instrumentation."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import sys
import types

import deepseek_recipe as d
import pytest

from ds41f_mlx.observability import Projection
from ds41f_mlx.runtime.recipe_semantic_guard import MessagesSemanticGuard, RecipeSemanticGuard
from ds41f_mlx.serving.production_mtp import ProductionScheduler

RECIPE = Path(sys.prefix) / 'share/ds41f-mtp/recipe'
TOKENIZER = RECIPE / 'static/tokenizers/v41/tokenizer.json'


def _chat_guard():
    tok = d.Tokenizer.from_file(str(TOKENIZER))
    converted = d.ChatCompletionRequest({
        'model': 'DeepSeek-V4.1-Flash',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'reasoning_effort': 'none',
        'tools': [{'type': 'function', 'function': {'name': 'f'}}],
    }).convert(d.ConversionOptions())
    generator = d.ChatCompletionRequest.chunk_generator(converted, 'response', 'model')
    session = d.ChatCompletionSemanticSession(generator, converted.parsing_options, tok)
    guard = RecipeSemanticGuard(session, frontier=10)
    guard._push(d.InferenceChunk.ready(prompt_usage=d.PromptUsage(prompt_tokens=10)))
    return tok, guard


def _messages_guard():
    tok = d.Tokenizer.from_file(str(TOKENIZER))
    converted = d.MessagesRequest({
        'model': 'DeepSeek-V4.1-Flash',
        'max_tokens': 64,
        'messages': [{'role': 'user', 'content': 'hi'}],
        'tools': [{'name': 'f', 'input_schema': {'type': 'object', 'properties': {}}}],
    }).convert(d.ConversionOptions())
    generator = d.MessagesRequest.chunk_generator(converted, 'msg_1', 'model')
    session = d.MessagesSemanticSession(generator, converted.parsing_options, tok)
    guard = MessagesSemanticGuard(session, frontier=10)
    guard._push(d.InferenceChunk.ready(prompt_usage=d.PromptUsage(prompt_tokens=10)))
    return tok, guard


@pytest.mark.parametrize('factory', [_chat_guard, _messages_guard])
def test_guard_stats_track_preview_forks_and_emit_timings(factory):
    tok, guard = factory()
    try:
        ids = tok.encode('Hello world from DeepSeek.')
        assert len(ids) >= 3
        pred = guard.preview(ids)
        assert pred is None
        for tid in ids:
            assert guard.observe_canonical_emit(tid, None) is None
        stats = guard.stats()
        assert stats['preview_calls'] == 1
        assert stats['preview_candidate_ids'] == len(ids)
        assert stats['preview_forks'] == 1
        assert stats['preview_s'] >= stats['preview_native_s'] > 0.0
        assert stats['emit_calls'] == len(ids)
        assert stats['emit_s'] > 0.0
    finally:
        guard.close()


def test_observability_projection_forwards_phase0_scalars_only():
    p = Projection()
    p.begin('req-phase0')
    p.metrics('req-phase0', {
        'quiesce_s': 0.012,
        'cleanup_s': 0.025,
        'final_checkpoint_capture_s': 0.045,
        'checkpoint_publish_s': 0.004,
        'retire_s': 0.031,
        'guard_preview_s': 0.008,
        'guard_preview_forks': 123,
        'guard_emit_s': 0.006,
        'guard_stats': {'secret': 'must-not-leak'},
    })
    snap = p.snapshot()
    m = snap['current_request']['metrics']
    assert m['quiesce_s'] == pytest.approx(0.012)
    assert m['cleanup_s'] == pytest.approx(0.025)
    assert m['final_checkpoint_capture_s'] == pytest.approx(0.045)
    assert m['checkpoint_publish_s'] == pytest.approx(0.004)
    assert m['retire_s'] == pytest.approx(0.031)
    assert m['guard_preview_s'] == pytest.approx(0.008)
    assert m['guard_preview_forks'] == 123
    assert m['guard_emit_s'] == pytest.approx(0.006)
    assert 'must-not-leak' not in json.dumps(snap)


def test_production_scheduler_retire_records_capture_publish_and_retire_timings():
    events = []

    class FakeCheckpoints:
        context_tokens = 1024

        def capture(self, cache, rings, canonical, images):
            events.append('capture')
            return types.SimpleNamespace(images=images, tokens=tuple(canonical))

        def publish(self, cp):
            events.append('publish')

        @property
        def paged(self):
            return types.SimpleNamespace(get_stats=lambda: types.SimpleNamespace(to_dict=lambda: {}))

    class FakeBackend:
        fatal_error = None
        telemetry = None

        def _settle(self, rec, trace):
            events.append('settle')
            rec.owner = None
            trace['quiescence'] = {'ok': True}
            trace['response'] = {'choices': [{'finish_reason': 'stop'}]}
            trace['canonical_generated'] = [42]

        def _retire(self, rec):
            events.append('retire')

    sched = object.__new__(ProductionScheduler)
    sched.backend = FakeBackend()
    sched.checkpoints = FakeCheckpoints()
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

    rec = types.SimpleNamespace(
        owner=object(),
        poisoned=False,
        cache=[],
        rings=[],
        canonical=[1, 2, 3, 4],
        pending_delivery=('{}',),
        certificate=None,
    )
    req = types.SimpleNamespace(
        request_id='r1',
        execution=rec,
        prepared=types.SimpleNamespace(multimodal=None, protocol='chat_completions'),
        image_identities=(),
        prompt_checkpoint=types.SimpleNamespace(tokens=(1, 2)),
        native_started=True,
        cached_tokens=0,
        delivery_cursor=0,
        trace={'t0': 0.0, 'failure_stage': 'native_execution'},
    )
    sched._retire(req)
    assert len(sched._completed) == 1
    out = sched._completed[0]
    assert events == ['settle', 'capture', 'publish', 'publish', 'retire']
    assert out.finished is True
    t = out.serving_trace
    assert t['cache_published'] is True
    assert t['final_checkpoint_capture_s'] >= 0.0
    assert t['checkpoint_publish_s'] >= 0.0
    assert t['retire_s'] >= 0.0
    assert t['elapsed_s'] > 0.0
