"""Fresh Vision patch admission: reproduce the 2026-11-20 refusal and keep its boundaries.

Synthetic images only, no model weights, no production installation. Every
diagnostic asserted here is bounded: rejection codes, numeric workload facts and
cache-outcome enums, never prompts, images, bodies, paths or tracebacks.
"""
import base64
import json
import sys
from collections import deque
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from ds41f_mlx.capacity_rejection import (
    CACHE_OUTCOMES, COVERAGE, NUMERIC_FIELDS, PATCH_BUDGET, CapacityRejection,
)
from ds41f_mlx.model_execution.config import ModelConfig
from ds41f_mlx.observability import FAILURE_STAGES, Projection
from ds41f_mlx.runtime import multimodal as mm
from ds41f_mlx.serving import paired_checkpoint as pc
from ds41f_mlx.serving.production_mtp import ProductionMTPBackend, ProductionScheduler
from ds41f_mlx.serving.server import create_app, prepare_request, load_v41_tokenizer
from test_metadata_first_vision import source, forbidden, scheduler_request
from test_production_mtp import MX, pair

IMAGE_SIZE = (1280, 720)  # 52x92 = 4,784 fresh patches; 578 expanded positions.
PATCHES = 4784
POSITIONS = 578
COUNT = 8  # 8 x 4,784 = 38,272 > 36,864 while one fresh image stays admissible.
TOTAL_PATCHES = COUNT * PATCHES


@pytest.fixture(scope='module')
def images():
    values = []
    for i in range(COUNT):
        stream = BytesIO()
        with Image.new('RGB', IMAGE_SIZE, 'white') as image:
            ImageDraw.Draw(image).rectangle((20, 20, 100, 80), fill=(30 + i * 7, 60, 100))
            image.save(stream, format='PNG')
        values.append(stream.getvalue())
    return values


def inline(data, media='image/png'):
    return dict(type='image', source=dict(type='base64', media_type=media,
                                          data=base64.b64encode(data).decode()))


def inline_url(data, media='image/png'):
    return dict(type='image_url', image_url=dict(
        url=f'data:{media};base64,' + base64.b64encode(data).decode()))


def messages_body(images, stream=False, marker='incident-marker'):
    """Seven historical occurrences plus one fresh image in the final turn."""
    content = [inline(data) for data in images[:-1]] + [dict(type='text', text=marker)]
    return dict(model='deepseek-flash', max_tokens=16, stream=stream,
                thinking={'type': 'disabled'},
                messages=[dict(role='user', content=content),
                          dict(role='assistant', content='OK'),
                          dict(role='user', content=[inline(images[-1]),
                                                     dict(type='text', text='and now')])])


def chat_body(images, stream=False):
    content = [inline_url(data) for data in images[:-1]] + [dict(type='text', text='look')]
    return dict(model='deepseek-flash', max_tokens=16, stream=stream,
                thinking={'type': 'disabled'},
                messages=[dict(role='user', content=content),
                          dict(role='assistant', content='OK'),
                          dict(role='user', content=[inline_url(images[-1]),
                                                     dict(type='text', text='and now')])])


def session_body(images, stream=True):
    """First session turn: prior occurrences in an earlier user turn, no replay."""
    content = [inline_url(data) for data in images[:-1]] + [dict(type='text', text='look')]
    return dict(model='deepseek-flash', max_tokens=16, stream=stream,
                thinking={'type': 'disabled'},
                messages=[dict(role='user', content=content),
                          dict(role='user', content=[inline_url(images[-1]),
                                                     dict(type='text', text='and now')])])


def history(count=COUNT, size=IMAGE_SIZE):
    """Real prepared ordinary request with prior-turn occurrences + one fresh."""
    config = ModelConfig(vision_n_layers=1, max_seq_len=1_048_576)
    sources = [source(size=size) for _ in range(count)]
    ids = [7] + [config.image_token_id] * count + [8, 9]
    return mm.prepare_multimodal(ids, sources, config, ordinary=True,
                                 historical=(True,) * (count - 1) + (False,))


def model_free_backend(monkeypatch):
    """Real Production backend/Scheduler objects; no model load or native start."""
    from ds41f_mlx import execution_identity
    from ds41f_mlx.mtp_identity import config, checkpoint_variant
    import json as _json
    import sysconfig as _sysconfig
    manifest = Path(_sysconfig.get_paths()['purelib'])/'ds41f_mlx/execution_manifest.json'
    monkeypatch.setattr(execution_identity, '_admitted_variant',
                        checkpoint_variant(_json.loads(manifest.read_text())))
    backend = ProductionMTPBackend(runtime_config=config(profile='mtp-serving-v1'))
    backend.dependency_identity = 'controlled-model-free'
    scheduler = object.__new__(ProductionScheduler)
    scheduler.checkpoints = pc.PairedCheckpointAuthority('identity', MX)
    scheduler.waiting, scheduler.running, scheduler.requests = deque(), {}, {}
    scheduler.request_id_to_uid, scheduler.uid_to_request_id = {}, {}
    scheduler._pending_abort_ids, scheduler._completed = set(), []
    scheduler.last_settlement = None
    scheduler.session_leases = {}
    scheduler.total_prompt_tokens = scheduler.total_completion_tokens = 0
    scheduler.batch_generator = None
    scheduler.backend = backend
    scheduler.close_serving = lambda: None
    def add_request(req):
        # The upstream Scheduler token-count bookkeeping, without its queue cap.
        req.prompt_token_ids = list(req.prompt)
        req.num_prompt_tokens = len(req.prompt_token_ids)
        scheduler.waiting.append(req)
        scheduler.requests[req.request_id] = req
    scheduler.add_request = add_request
    backend.scheduler = scheduler
    backend.telemetry = Projection()
    backend.telemetry.lifecycle('READY')
    backend._model = object()
    backend.load = lambda: None
    backend._retire = lambda rec: None
    backend._settle = lambda rec, trace: None
    return backend, scheduler


@pytest.fixture
def http(monkeypatch):
    backend, scheduler = model_free_backend(monkeypatch)
    try:
        app = create_app(profile='mtp-serving-v1', runtime_config=backend.runtime_config,
                         backend=backend)
        with TestClient(app, base_url='http://127.0.0.1:8000') as client:
            yield client, backend, scheduler, backend.telemetry
    finally:
        backend.scheduler = None
        backend._model = None
        backend.close()
        scheduler.checkpoints.clear()


def failure(projection):
    failures = projection.snapshot()['failures']
    assert len(failures) == 1, failures  # no second delivery fault record
    return failures[0]


def sse_events(text):
    events = []
    for line in text.splitlines():
        if line.startswith('event: '):
            events.append((line.removeprefix('event: '), None))
        elif line.startswith('data: '):
            payload = line.removeprefix('data: ')
            if events and events[-1][1] is None:
                events[-1] = (events[-1][0], payload)
            else:
                events.append((None, payload))
    return events


def test_incident_messages_refusal_is_actionable_4xx_with_bounded_evidence(http, images, monkeypatch):
    """Aggregate-patch profiles still deliver actionable 4xx refusals with bounded evidence."""
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-original-woa-v1')
    client, backend, scheduler, projection = http
    body = messages_body(images)
    response = client.post('/v1/messages', json=body)
    assert response.status_code == 400, response.text
    error = response.json()['error']
    assert error['code'] == PATCH_BUDGET
    assert error['type'] == 'invalid_request_error'
    assert error['retryable'] is False
    assert 'start a new conversation with a text handoff' in error['remediation']
    capacity = error['capacity']
    assert capacity['image_count'] == COUNT
    assert capacity['total_patches'] == TOTAL_PATCHES
    assert capacity['fresh_patches'] == TOTAL_PATCHES
    assert capacity['patch_budget'] == mm.MAX_REQUEST_PATCHES
    assert capacity['covered_images'] == 0
    # No restoration happened: the restored frontier is absent, never zero.
    assert capacity['restored_frontier'] is None
    assert 'candidate_frontier' not in capacity
    assert error['cache_outcome'] == 'no_candidate'

    record = failure(projection)
    assert record['stage'] == 'fresh_vision_workload'
    assert record['stage'] in FAILURE_STAGES
    assert record['category'] == 'capacity_rejection'
    assert record['rejection_code'] == PATCH_BUDGET
    assert record['cache_outcome'] == 'no_candidate'
    assert record['capacity']['restored_frontier'] is None
    assert not record['native_started'] and not record['secondary']
    assert record['source']['module'] == 'ds41f_mlx.runtime.multimodal'
    assert record['source']['function'] == 'validate_workload'
    # Bounded only: no prompt marker, image bytes or bodies in the record.
    assert 'incident-marker' not in json.dumps(projection.snapshot())
    assert set(record['capacity']) <= set(NUMERIC_FIELDS)
    assert all(value is None or isinstance(value, (int, float, bool))
               for value in record['capacity'].values())
    assert record['cache_outcome'] in CACHE_OUTCOMES


def required_frontier(backend, body):
    """Wire-age historical coverage the Scheduler will require for this body."""
    prepared = prepare_request('chat_completions', json.dumps(body).encode(),
        tokenizer=load_v41_tokenizer(Path(sys.prefix)/'share/ds41f-mtp/recipe'),
        checkpoint=backend.checkpoint, ordinary=True)
    try:
        return max((s.start + s.length for s, historical in
                    zip(prepared.multimodal.spans, prepared.image_is_historical) if historical),
                   default=0)
    finally:
        prepared.multimodal.release_sources()


def test_chat_completions_without_restoration_is_a_coverage_refusal(http, images):
    client, backend, _, projection = http
    body = chat_body(images)
    expected_frontier = required_frontier(backend, body)
    response = client.post('/v1/chat/completions', json=body)
    assert response.status_code == 400, response.text
    error = response.json()['error']
    assert error['code'] == COVERAGE  # not the patch budget: same input class, different reason
    assert error['retryable'] is False
    assert 'reduce the images in the conversation history' in error['remediation']
    assert error['capacity']['image_count'] == COUNT
    assert error['capacity']['total_patches'] == TOTAL_PATCHES
    assert error['capacity']['restored_frontier'] is None
    assert error['capacity']['required_image_frontier'] == expected_frontier
    record = failure(projection)
    assert record['stage'] == 'historical_image_coverage'
    assert record['rejection_code'] == COVERAGE
    assert record['cache_outcome'] == 'no_candidate'
    assert record['capacity']['restored_frontier'] is None


def test_streaming_messages_emits_error_event_instead_of_silent_close(http, images, monkeypatch):
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-original-woa-v1')
    client, _, _, projection = http
    response = client.post('/v1/messages', json=messages_body(images, stream=True))
    assert response.status_code == 200 and response.headers['content-type'].startswith('text/event-stream')
    events = sse_events(response.text)
    assert [name for name, _ in events] == ['error'], events
    error = json.loads(events[0][1])
    assert error['type'] == 'error' and error['error']['code'] == PATCH_BUDGET
    assert error['error']['retryable'] is False
    assert error['error']['capacity']['fresh_patches'] == TOTAL_PATCHES
    # No success terminator or partial content was delivered before the refusal.
    assert 'message_stop' not in response.text and 'content_block' not in response.text
    assert failure(projection)['stage'] == 'fresh_vision_workload'


def test_streaming_chat_completions_emits_error_frame(http, images):
    client, _, _, projection = http
    response = client.post('/v1/chat/completions', json=chat_body(images, stream=True))
    assert response.status_code == 200 and response.headers['content-type'].startswith('text/event-stream')
    events = sse_events(response.text)
    assert events and events[-1][0] is None
    error = json.loads(events[-1][1])['error']
    assert error['code'] == COVERAGE and error['retryable'] is False
    assert '[DONE]' not in response.text
    assert failure(projection)['rejection_code'] == COVERAGE


def test_production_session_survives_a_pre_native_capacity_refusal(http, images):
    """Decision: a refusal before native work is not lost canonical state."""
    client, backend, scheduler, projection = http
    session = client.post('/v1/sessions', json={}).json()['id']
    body = session_body(images)
    headers = {'X-DS41F-Expected-Request-Count': '0',
               'X-DS41F-Application-Request-ID': str(uuid4())}
    response = client.post(f'/v1/sessions/{session}/chat/completions', json=body,
                           headers=headers)
    assert response.status_code == 200, response.text
    events = sse_events(response.text)
    assert [name for name, _ in events] == [None]
    assert json.loads(events[0][1])['error']['code'] == COVERAGE
    state = client.get(f'/v1/sessions/{session}').json()
    assert state['state'] == 'empty'          # not 'unrecoverable'
    assert state['canonical_frontier'] == 0 and state['request_count'] == 0
    assert state['last_error'] == COVERAGE
    assert state['active_request_id'] is None
    assert failure(projection)['category'] == 'capacity_rejection'
    # The intact session still admits a reduced first turn; no state was lost.
    reduced = session_body(images[:1])
    prepared = prepare_request('chat_completions', json.dumps(reduced).encode(),
        tokenizer=load_v41_tokenizer(Path(sys.prefix)/'share/ds41f-mtp/recipe'),
        checkpoint=backend.checkpoint, ordinary=True)
    rec = backend.production_sessions.validate(session, prepared, reduced, expected=0)
    assert rec.request_count == 0


def test_full_reuse_charges_no_fresh_vision_work(monkeypatch):
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-1017-pre-woa-fp8-v1')
    inp = history()
    C = 1 + (COUNT-1)*POSITIONS
    assert inp.spans[-1].start == C
    authority = pc.PairedCheckpointAuthority('identity', MX)
    saved = authority.capture(*pair(C)[:2], inp.token_ids[:C], inp.identities())
    authority.publish(saved)
    scheduler, request = scheduler_request(inp, authority)
    request.required_image_frontier = C
    starts, errors = [], []
    def start(rec, prepared, tokenizer, trace, **kwargs):
        starts.append(len(rec.canonical))
        scheduler.batch_generator = object()
        rec.owner = NS(uid=17, _bg=scheduler.batch_generator)
    scheduler.backend = NS(_start=start, request_max_tokens=lambda p: 16)
    scheduler._retire = lambda req, *, error: errors.append(error)
    scheduled, _ = scheduler._schedule_waiting()
    assert scheduled == [request] and starts == [C] and not errors
    assert request.cached_tokens == C
    assert request.trace['cache_outcome'] == 'restored'
    assert request.trace['candidate_frontier'] == C
    assert not inp._sources
    authority.clear()


def test_boundary_at_limit_minus_one_and_plus_one():
    from ds41f_mlx.runtime.multimodal import ImageSpan, MultimodalInput
    limit = mm.MAX_REQUEST_PATCHES
    def workload(patches):
        span = ImageSpan(1, 4, 'a'*64, (patches, 1), (0, 1, 2, 3), 4096)
        return MultimodalInput((7, 1, 8), (span,), {}, NS())
    workload(limit - 1).validate_workload(0)
    workload(limit).validate_workload(0)          # equals the budget: admissible
    with pytest.raises(CapacityRejection) as raised:
        workload(limit + 1).validate_workload(0)
    rejection = raised.value
    assert rejection.code == PATCH_BUDGET
    assert rejection.diagnostic['fresh_patches'] == limit + 1
    assert rejection.diagnostic['patch_budget'] == limit
    assert rejection.diagnostic['fresh_frontier'] == 0
    assert 'restored_frontier' not in rejection.diagnostic  # only the scheduler knows
    with pytest.raises(CapacityRejection) as missing:
        workload(limit + 1).validate_workload(None)  # no restoration obtained
    assert missing.value.diagnostic['fresh_patches'] == limit + 1


def test_cache_outcomes_are_distinguished(monkeypatch):
    def trace():
        return {}
    authority = pc.PairedCheckpointAuthority('identity', MX)
    prompt = list(range(1024))
    cold = trace()
    assert authority.acquire(prompt, timings=cold) is None
    assert cold['cache_outcome'] == 'no_candidate'
    assert 'candidate_frontier' not in cold
    saved = authority.capture(*pair(193)[:2], prompt[:193], ())
    authority.publish(saved)
    # Target/index hint without its paired payload: candidate, no payload.
    payloads = dict(authority._payloads)
    authority._payloads.clear()
    missing = trace()
    assert authority.acquire(prompt, timings=missing) is None
    assert missing['cache_outcome'] == 'payload_unavailable'
    assert missing['candidate_frontier'] == 193
    authority._payloads.update(payloads)
    # A candidate that cannot be leased.
    authority.publish(saved)
    original = authority.paged.acquire_cached_block
    monkeypatch.setattr(authority.paged, 'acquire_cached_block', lambda *a: None)
    leased = trace()
    assert authority.acquire(prompt, timings=leased) is None
    assert leased['cache_outcome'] == 'lease_unavailable'
    monkeypatch.setattr(authority.paged, 'acquire_cached_block', original)
    # Payload present and leased, but restoration fails.
    with monkeypatch.context() as broken_restore:
        broken_restore.setattr(pc.PairedCheckpoint, 'restore',
                               lambda *a, **k: (_ for _ in ()).throw(ValueError('layout')))
        broken = trace()
        assert authority.acquire(prompt, timings=broken) is None
        assert broken['cache_outcome'] == 'restore_failed'
        assert broken['candidate_frontier'] == 193
    # A candidate refused by the admission callback before restoration.
    authority.publish(saved)
    def refuse(checkpoint):
        raise CapacityRejection(COVERAGE, 'historical image pair unavailable; image replay/re-encode forbidden')
    refused = trace()
    with pytest.raises(CapacityRejection):
        authority.acquire(prompt, timings=refused, admit=refuse)
    assert refused['cache_outcome'] == 'refused'
    assert refused['candidate_frontier'] == 193
    authority.clear()


def test_hint_identity_change_compaction_and_eviction_never_become_a_hit(images):
    """The three candidate histories in the incident record stay real misses."""
    inp = history()
    C = 1 + (COUNT-1)*POSITIONS
    for case in ('identity', 'compacted', 'offloaded', 'evicted'):
        authority = pc.PairedCheckpointAuthority('identity', MX)
        prompt = list(inp.token_ids)
        images_id = inp.identities()
        authority.publish(authority.capture(*pair(C)[:2], prompt[:C], images_id))
        if case == 'identity':
            changed = [dict(images_id[0], sha256='b'*64)] + images_id[1:]
            assert authority.acquire(prompt, images=changed) is None
        elif case == 'compacted':
            assert authority.acquire(prompt[1:], images=()) is None
        elif case == 'offloaded':
            # A text handoff replacing the leading token shifts every span.
            assert authority.acquire([5]+prompt[1:], images=images_id) is None
        else:
            key = next(iter(authority._payloads))
            authority.paged.evict(key)
            assert authority.acquire(prompt, images=images_id) is None
        authority.clear()
    inp.release_sources()


def test_coverage_refusal_classifies_the_admission_stage(monkeypatch):
    """A candidate that does not cover historical images is a coverage refusal."""
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-1017-pre-woa-fp8-v1')
    inp = history()
    required = 1 + (COUNT-1)*POSITIONS
    shorter = 1 + (COUNT-2)*POSITIONS
    authority = pc.PairedCheckpointAuthority('identity', MX)
    authority.publish(authority.capture(*pair(shorter)[:2], inp.token_ids[:shorter], inp.identities()))
    projection = Projection()
    projection.begin('coverage-id')
    scheduler, request = scheduler_request(inp, authority)
    request.prepared.protocol = 'chat_completions'
    request.required_image_frontier = required
    request.trace['diagnostic_id'] = 'coverage-id'
    errors = []
    scheduler.backend = NS(_start=forbidden, request_max_tokens=lambda p: 16,
                           telemetry=projection, fatal_error=None)
    scheduler._retire = lambda req, *, error: errors.append(error)
    scheduler._schedule_waiting()
    assert len(errors) == 1 and isinstance(errors[0], CapacityRejection)
    rejection = errors[0]
    assert rejection.code == COVERAGE
    assert rejection.diagnostic['candidate_frontier'] == shorter
    assert rejection.diagnostic['restored_frontier'] is None
    assert rejection.cache_outcome == 'refused'
    assert not request.native_started
    assert not inp._sources
    authority.clear()


def test_capability_metadata_publishes_the_fresh_workload_budget(tmp_path, monkeypatch):
    from ds41f_mlx.serving.capacity import vision_capacity
    (tmp_path/'config.json').write_text(json.dumps({'max_position_embeddings': 2_097_152,
        'vision_config': {'model_type': 'deepseek_v41_vision', 'num_hidden_layers': 32,
                          'hidden_size': 1024, 'num_attention_heads': 16,
                          'intermediate_size': 2816, 'patch_size': 14,
                          'rope_theta': 10000, 'downsample_ratio': 3,
                          'max_image_tokens': 1024}}))
    capability = vision_capacity(tmp_path)
    assert capability['fresh_workload_budget'] == {'patches': None, 'pixels': None}
    assert capability['max_request_patches'] is None
    assert capability['vision_embedding_mode'] == 'chunked'
    assert capability['historical_images_require_paired_cache'] is True
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-original-woa-v1')
    legacy = vision_capacity(tmp_path)
    assert legacy['fresh_workload_budget']['patches'] == mm.MAX_REQUEST_PATCHES
    assert legacy['max_request_patches'] == mm.MAX_REQUEST_PATCHES
    assert legacy['vision_embedding_mode'] == 'eager'


def test_admitted_chunked_profile_executes_cold_and_partial_high_patch_messages(monkeypatch):
    """On Flash-1017/1214 (chunked Vision), cold and partial >36,864-patch Messages succeed."""
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-1017-pre-woa-fp8-v1')
    # Case 1: Cold miss with 12 large images (57,408 patches > 36,864).
    inp = history(count=12)
    assert sum(s.grid[0] * s.grid[1] for s in inp.spans) == 12 * PATCHES > mm.MAX_REQUEST_PATCHES
    authority = pc.PairedCheckpointAuthority('identity', MX)
    scheduler, request = scheduler_request(inp, authority)
    request.prepared.protocol = 'messages'
    request.required_image_frontier = inp.spans[-2].start + inp.spans[-2].length
    starts, errors = [], []
    def start(rec, prepared, tokenizer, trace, **kwargs):
        starts.append(len(rec.canonical))
        scheduler.batch_generator = object()
        rec.owner = NS(uid=17, _bg=scheduler.batch_generator)
    scheduler.backend = NS(_start=start, request_max_tokens=lambda p: 16)
    scheduler._retire = lambda req, *, error: errors.append(error)
    scheduled, _ = scheduler._schedule_waiting()
    assert scheduled == [request] and starts == [0] and not errors
    assert request.cached_tokens == 0 and not inp._sources

    # Case 2: Partial hit covering 6 of 11 historical images (C < required_image_frontier).
    inp2 = history(count=12)
    partial_C = inp2.spans[6].start
    saved = authority.capture(*pair(partial_C)[:2], inp2.token_ids[:partial_C], inp2.identities())
    authority.publish(saved)
    scheduler2, request2 = scheduler_request(inp2, authority)
    request2.prepared.protocol = 'messages'
    request2.required_image_frontier = inp2.spans[-2].start + inp2.spans[-2].length
    assert partial_C < request2.required_image_frontier
    starts2, errors2 = [], []
    def start2(rec, prepared, tokenizer, trace, **kwargs):
        starts2.append(len(rec.canonical))
        scheduler2.batch_generator = object()
        rec.owner = NS(uid=18, _bg=scheduler2.batch_generator)
    scheduler2.backend = NS(_start=start2, request_max_tokens=lambda p: 16)
    scheduler2._retire = lambda req, *, error: errors2.append(error)
    scheduled2, _ = scheduler2._schedule_waiting()
    assert scheduled2 == [request2] and starts2 == [partial_C] and not errors2
    assert request2.cached_tokens == partial_C
    assert request2.trace['cache_outcome'] == 'restored'
    assert not inp2._sources
    authority.clear()
