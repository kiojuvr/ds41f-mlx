"""Gate W2: real HTTP ingress/Recipe/Vision preparation, no numerical backend."""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from types import SimpleNamespace as NS

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from ds41f_mlx.serving.capacity import ORDINARY_BODY_BYTES
from ds41f_mlx.serving.image_files import (
    FileError, FileLimits, ImageFiles, MAX_OCCURRENCES, UPLOAD_BODY_BYTES,
)


def png(color='red', size=(32, 32)):
    out = BytesIO()
    Image.new('RGB', size, color).save(out, format='PNG')
    return out.getvalue()


def form(data=None, mime='image/png', seconds='604800', anchor='created_at', filename='original.png'):
    return dict(files={'file': (filename, png() if data is None else data, mime)},
                data={'expires_after[anchor]': anchor, 'expires_after[seconds]': seconds})


def ref(key):
    return dict(type='image', source=dict(type='file', file_id=key))


def inline(data):
    return dict(type='image', source=dict(type='base64', media_type='image/png',
                                        data=base64.b64encode(data).decode()))


def body(content):
    return dict(model='deepseek-flash', max_tokens=64, thinking={'type': 'disabled'},
                messages=[dict(role='user', content=content + [dict(type='text', text='describe this image')])])


@pytest.fixture
def http(monkeypatch):
    from ds41f_mlx.mtp_identity import config
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app
    previous = dict(os.environ)
    backend = ProductionMTPBackend(runtime_config=config(profile='mtp-serving-v1'))
    backend.dependency_identity = 'controlled-model-free'
    backend.scheduler = NS(requests={}, close_serving=lambda: None,
                            release_session=lambda session_id: None)
    prepared = []

    async def respond(request, **kwargs):
        prepared.append(request)
        return JSONResponse({'prepared': True})

    monkeypatch.setattr(backend, 'ordinary_response', respond)
    try:
        app = create_app(backend=backend, runtime_config=backend.runtime_config)
        with TestClient(app, base_url='http://127.0.0.1:8000') as client:
            yield client, app.state.image_files, prepared
    finally:
        backend.scheduler = None
        backend.close()
        os.environ.clear()
        os.environ.update(previous)


def upload(client, **kwargs):
    result = client.post('/v1/files', **form(**kwargs))
    assert result.status_code == 200, result.text
    return result.json()


def test_contract_and_deletion(http):
    client, store, prepared = http
    receipt = upload(client)
    assert set(receipt) == {'id', 'type', 'mime_type', 'size_bytes', 'created_at', 'filename'}
    assert receipt | {'id': 'opaque', 'created_at': 'time'} == dict(id='opaque', type='file',
        mime_type='image/png', size_bytes=len(png()), created_at='time', filename='original.png')
    assert receipt['created_at'].endswith('Z')
    snapshot = store.snapshot(receipt['id'])
    assert snapshot.data == png() and snapshot.mime == 'image/png'
    assert client.delete('/v1/files/' + receipt['id']).json() == dict(id=receipt['id'], type='file_deleted')
    assert snapshot.data == png()  # immutable acquired snapshot outlives deletion
    assert client.delete('/v1/files/' + receipt['id']).status_code == 404
    assert not prepared


@pytest.mark.parametrize('kwargs', [dict(data=b'invalid'), dict(mime='image/jpeg'),
    dict(mime='image/gif'), dict(anchor='last_active_at'), dict(seconds='3599'),
    dict(seconds='2592001'), dict(seconds='1.5'), dict(seconds='3600.0'), dict(filename='')])
def test_invalid_upload_no_publication(http, kwargs):
    client, store, _ = http
    assert client.post('/v1/files', **form(**kwargs)).status_code == 400
    assert not store._files


@pytest.mark.parametrize('fmt,mime', [('PNG', 'image/png'), ('JPEG', 'image/jpeg'), ('WEBP', 'image/webp')])
def test_qualified_binary_formats_preserved(http, fmt, mime):
    client, store, _ = http
    output = BytesIO()
    Image.new('RGB', (32, 32), 'blue').save(output, format=fmt)
    data = output.getvalue()
    receipt = upload(client, data=data, mime=mime)
    assert receipt['mime_type'] == mime and receipt['size_bytes'] == len(data)
    assert store.snapshot(receipt['id']).data == data


def test_small_wire_references_can_resolve_beyond_json_wire_limit(http):
    client, _, prepared = http
    output = BytesIO()
    Image.new('RGB', (2048, 2048), 'red').save(output, format='PNG', compress_level=0)
    data = output.getvalue()
    assert 3 * len(base64.b64encode(data)) > ORDINARY_BODY_BYTES
    key = upload(client, data=data)['id']
    response = client.post('/v1/messages', json=body([ref(key)] * 3))
    assert response.status_code == 200, response.text
    assert list(prepared[-1].multimodal._sources.values()) == [data] * 3


def test_inline_image_body_between_old_and_new_limit_is_admitted(http):
    client, _, prepared = http
    output = BytesIO()
    Image.new('RGB', (2048, 2048), 'red').save(output, format='PNG', compress_level=0)
    data = output.getvalue()
    wire = json.dumps(body([inline(data)])).encode()
    assert 16 * 1024 * 1024 < len(wire) < ORDINARY_BODY_BYTES
    response = client.post('/v1/messages', content=wire,
                           headers={'content-type': 'application/json'})
    assert response.status_code == 200, response.text
    assert list(prepared[-1].multimodal._sources.values()) == [data]


def test_resolved_byte_budget_before_recipe(http, monkeypatch):
    import ds41f_mlx.serving.image_files as files
    client, _, prepared = http
    key = upload(client)['id']
    monkeypatch.setattr(files, 'MAX_REQUEST_IMAGE_BYTES', len(png()) * 2)
    r = client.post('/v1/messages', json=body([ref(key)] * 3))
    assert r.status_code == 400 and 'aggregate' in r.text
    assert not prepared


def test_bounds_and_malformed_partial(http):
    client, store, _ = http
    assert client.post('/v1/files', files={'file': ('x.png', png(), 'image/png')}).status_code == 400
    f = form()
    f['data']['purpose'] = 'user_data'
    assert client.post('/v1/files', **f).status_code == 400
    assert client.post('/v1/files', content=b'--broken\r\n',
                       headers={'content-type': 'multipart/form-data; boundary=broken'}).status_code == 400
    assert client.post('/v1/files', content=b'x' * (UPLOAD_BODY_BYTES + 1),
                       headers={'content-type': 'multipart/form-data; boundary=x'}).status_code == 413
    assert not store._files
    store.limits = FileLimits(file_bytes=len(png()) - 1)
    assert client.post('/v1/files', **form()).status_code == 413
    store.limits = FileLimits(count=1)
    receipt = upload(client)
    assert client.post('/v1/files', **form()).status_code == 429
    client.delete('/v1/files/' + receipt['id'])
    store.limits = FileLimits(storage_bytes=len(png()) - 1)
    assert client.post('/v1/files', **form()).status_code == 429
    assert not store._files


def test_more_than_128_files_under_retained_memory_budget(http):
    client, store, prepared = http
    receipts = [upload(client) for _ in range(129)]
    assert store.limits.count is None
    assert len(store._files) == len({r['id'] for r in receipts}) == 129
    assert store.retained_bytes(store._files) < store.limits.storage_bytes
    first, last = receipts[0]['id'], receipts[-1]['id']
    assert client.post('/v1/messages', json=body([ref(first), ref(last), ref(first)])).status_code == 200
    identities = prepared[-1].multimodal.identities()
    assert len(identities) == 3 and len({i['sha256'] for i in identities}) == 1
    snapshot = store.snapshot(first)
    for receipt in receipts:
        assert client.delete('/v1/files/' + receipt['id']).status_code == 200
    assert not store._files and snapshot.data == png()


def test_retained_allocation_quota_is_atomic_and_reclaimable(http):
    client, store, prepared = http
    store.limits = FileLimits(storage_bytes=16 * 1024)
    accepted = []
    for _ in range(128):  # finite test; tiny images exhaust metadata budget first
        previous = store._files
        response = client.post('/v1/files', **form())
        if response.status_code == 429:
            assert response.json()['error']['code'] == 'file_storage_quota'
            assert store._files is previous  # no publication, including resize
            break
        assert response.status_code == 200, response.text
        accepted.append(response.json()['id'])
        assert store.retained_bytes(store._files) <= store.limits.storage_bytes
    else:
        pytest.fail('retained allocation budget did not reject')
    assert accepted and sum(len(f.data) for f in store._files.values()) < store.limits.storage_bytes
    snapshots = [store.snapshot(key) for key in accepted]
    for key in accepted:
        assert client.delete('/v1/files/' + key).status_code == 200
    key = upload(client)['id']
    store.clock = lambda: 10**12
    store.sweep()
    assert not store._files
    with pytest.raises(FileError):
        store.snapshot(key)
    assert all(s.data == png() for s in snapshots)
    assert not prepared


@pytest.mark.parametrize('cleanup', ['delete', 'expiry', 'clear'])
def test_store_releases_entries_but_not_acquired_snapshots(http, cleanup):
    import gc
    import weakref
    client, store, _ = http
    key = upload(client)['id']
    snapshot = store.snapshot(key)
    weak = weakref.ref(snapshot)
    if cleanup == 'delete':
        client.delete('/v1/files/' + key)
    elif cleanup == 'expiry':
        store.clock = lambda: 10**12
        store.sweep()
    else:
        store.clear()
    assert not store._files and snapshot.data == png()
    del snapshot
    gc.collect()
    assert weak() is None


def test_count_is_optional_operator_policy_not_128_ceiling():
    assert FileLimits(count=129).count == 129
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            FileLimits(count=value)


def test_inline_file_and_replacement_identity_and_origins(http):
    client, store, prepared = http
    a, b = upload(client), upload(client)
    assert a['id'] != b['id']
    for content in ([inline(png())], [ref(a['id'])], [ref(b['id'])]):
        assert client.post('/v1/messages', json=body(content)).status_code == 200
    baseline = prepared[0]
    for p in prepared[1:]:
        assert p.token_ids == baseline.token_ids
        assert p.multimodal.identities() == baseline.multimodal.identities()
        assert p.image_is_historical == baseline.image_is_historical == (False,)
        assert p.multimodal._sources == baseline.multimodal._sources
    # Repeated historical occurrences stay separate and ordered. Two encoded
    # bytes variants, then repeat the first; no provider ID enters identity.
    c = upload(client, data=png('blue'))
    history = body([ref(a['id']), ref(c['id']), ref(a['id'])])
    history['messages'] += [dict(role='assistant', content='observed'), dict(role='user', content='continue')]
    assert client.post('/v1/messages', json=history).status_code == 200
    p = prepared[-1]
    assert p.image_is_historical == (True, True, True)
    ids = p.multimodal.identities()
    assert ids[0]['sha256'] == ids[2]['sha256'] != ids[1]['sha256']
    assert [i['start'] for i in ids] == sorted(i['start'] for i in ids)


@pytest.mark.parametrize('size', [(32,32), (1600,200), (200,1600), (4096,1), (1,128), (1,512)])
def test_nested_exact_tool_id_and_equivalent_order(http, size):
    client, _, prepared = http
    data = png(size=size)
    key = upload(client, data=data)['id']
    call = 'opaque:original-call-123'
    def request(image):
        b = body([])
        b['tools'] = [dict(name='read_image', input_schema={'type': 'object'})]
        b['messages'] += [dict(role='assistant', content=[dict(type='tool_use', id=call, name='read_image', input={})]),
            dict(role='user', content=[dict(type='tool_result', tool_use_id=call,
                content=[dict(type='text', text='result'), image]), dict(type='text', text='describe')])]
        return b
    for image in [inline(data), ref(key)]:
        r = client.post('/v1/messages', json=request(image))
        assert r.status_code == 200, r.text
    a, b = prepared
    assert a.token_ids == b.token_ids
    assert a.multimodal.identities() == b.multimodal.identities()
    assert b.image_is_historical == (False,)
    assistant = next(m for m in b.conversation_request.conversation.messages if m.role == 'assistant')
    assert assistant.tool_calls[0].id == call


def test_stale_scope_expiry_delete_before_execution(http):
    client, store, prepared = http
    foreign = ImageFiles()
    # An actual ID uploaded in another deployment instance is unavailable here.
    foreign_key = upload(client)['id']
    foreign._files[foreign_key] = store._files.pop(foreign_key)
    keys = [foreign_key, 'unknown', '../weights']
    deleted = upload(client)['id']
    client.delete('/v1/files/' + deleted)
    keys.append(deleted)
    expired = upload(client)['id']
    store.clock = lambda: 10**12
    keys.append(expired)
    for key in keys:
        r = client.post('/v1/messages', json=body([ref(key)]))
        assert r.status_code == 404, r.text
        assert r.json()['error']['code'] == 'file_not_found'
        assert 'file not found or expired' in r.json()['error']['message']
    assert not store._files and not prepared


def test_one_rejection_names_every_unresolved_file_id(http):
    client, _, prepared = http
    live = upload(client)['id']
    missing = [upload(client)['id'], upload(client)['id']]
    for key in missing:
        client.delete('/v1/files/' + key)
    r = client.post('/v1/messages', json=body(
        [ref(missing[0]), ref(live), ref(missing[1]), ref(missing[0])]))
    assert r.status_code == 404 and not prepared, r.text
    error = r.json()['error']
    assert error['type'] == 'invalid_request_error'
    assert error['code'] == 'file_not_found' and error['param'] is None
    # Every distinct unresolved id appears exactly once and a resolvable id never
    # appears; the official Harness client invalidates exactly the ids the
    # provider detail names and permits one stale-id retry per request.
    assert error['message'] == f'file not found or expired: {missing[0]}, {missing[1]}'
    assert live not in error['message']


def test_reuploaded_bytes_recover_a_multi_id_stale_request(http):
    client, _, prepared = http
    original = [upload(client)['id'], upload(client)['id']]
    for key in original:
        client.delete('/v1/files/' + key)
    stale = client.post('/v1/messages', json=body([ref(key) for key in original]))
    assert stale.status_code == 404 and not prepared
    replacement = [upload(client)['id'], upload(client)['id']]
    recovered = client.post('/v1/messages', json=body([ref(key) for key in replacement]))
    assert recovered.status_code == 200, recovered.text
    assert len(prepared) == 1


def test_unresolved_id_reporting_stays_bounded(http):
    client, _, prepared = http
    long_id = 'x' * 4096
    r = client.post('/v1/messages', json=body([ref(long_id)]))
    assert r.status_code == 404 and not prepared
    named = r.json()['error']['message'].removeprefix('file not found or expired: ')
    # Opaque server ids are 37 characters; a longer received value is truncated
    # so a malformed body cannot scale the error document with its own ids.
    assert named == 'x' * 96 + '…'


def test_cache_control_breakpoints_are_admitted_for_file_images(http):
    client, _, prepared = http
    image = ref(upload(client)['id'])
    image['cache_control'] = {'type': 'ephemeral', 'ttl': '1h'}
    request = body([image])
    request['messages'][0]['content'][-1]['cache_control'] = {'type': 'ephemeral'}
    response = client.post('/v1/messages', json=request)
    assert response.status_code == 200, response.text
    assert prepared


def test_invalid_cache_control_shape_on_file_image_is_rejected(http):
    client, _, prepared = http
    image = ref(upload(client)['id'])
    image['cache_control'] = {'type': 'persistent'}
    assert client.post('/v1/messages', json=body([image])).status_code == 400
    assert not prepared


@pytest.mark.parametrize('location', ['assistant', 'system', 'source_extra', 'block_extra', 'nested_result'])
def test_invalid_locations_and_fields(http, location):
    client, _, prepared = http
    image = ref(upload(client)['id'])
    b = body([image])
    if location == 'assistant':
        b['messages'][0]['role'] = 'assistant'
    elif location == 'system':
        b['system'] = [image]
        b['messages'][0]['content'] = 'hi'
    elif location == 'source_extra':
        image['source']['url'] = '/tmp/image.png'
    elif location == 'block_extra':
        image['cache_control'] = {}
    else:
        b['messages'][0]['content'] = [dict(type='tool_result', tool_use_id='x', content=[
            dict(type='tool_result', tool_use_id='y', content=[image])])]
    r = client.post('/v1/messages', json=b)
    assert r.status_code == 400, r.text
    assert not prepared


def test_resolution_budget_and_unrelated_extensions(http, monkeypatch):
    client, store, prepared = http
    key = upload(client)['id']
    assert client.post('/v1/messages', json=body([ref(key)] * (MAX_OCCURRENCES + 1))).status_code == 400
    assert MAX_OCCURRENCES == 600
    # Admitted Flash-1017/1214 uses sequential pixel decode + chunked per-segment
    # Vision embeddings, so 600 tiny occurrences and 5 large fresh images are
    # admitted within byte/occurrence/context bounds.
    assert client.post('/v1/messages', json=body([ref(key)] * MAX_OCCURRENCES)).status_code == 200
    out = BytesIO()
    Image.new('RGB', (2048, 2048)).save(out, format='PNG')
    large = upload(client, data=out.getvalue())['id']
    assert client.post('/v1/messages', json=body([ref(large)] * 5)).status_code == 200
    for item in prepared:
        item.multimodal.release_sources()
    prepared.clear()
    # Original Flash retains the aggregate fresh pixel and patch limits.
    with monkeypatch.context() as legacy:
        legacy.setattr('ds41f_mlx.execution_identity.numerical_profile',
                       lambda: 'flash-original-woa-v1')
        assert client.post('/v1/messages', json=body([ref(key)] * MAX_OCCURRENCES)).status_code == 400
        assert client.post('/v1/messages', json=body([ref(large)] * 5)).status_code == 400
    for extension in ({'dsh_session_log': {}}, {'unknown': True}):
        assert client.post('/v1/messages', json=body([ref(key)]) | extension).status_code == 400
    assert not prepared
    assert client.get('/v1/files').status_code == 200
    assert client.get('/v1/files/' + key).status_code == 404


def test_concurrent_snapshot_and_delete(http):
    client, store, _ = http
    key = upload(client)['id']
    with ThreadPoolExecutor(2) as pool:
        snapshot = pool.submit(store.snapshot, key).result()
        pool.submit(store.delete, key).result()
    assert snapshot.data == png()
    with pytest.raises(FileError):
        store.snapshot(key)


@pytest.mark.parametrize('path,content_type,limit', [
    ('/v1/messages', b'application/json', ORDINARY_BODY_BYTES),
    ('/v1/files', b'multipart/form-data; boundary=x', UPLOAD_BODY_BYTES),
])
def test_chunked_ingress_stops_at_bound_and_releases_lease(http, path, content_type, limit):
    client, store, prepared = http
    scope = dict(type='http', asgi={'version': '3.0'}, http_version='1.1', method='POST',
                 scheme='http', path=path, raw_path=path.encode(), root_path='',
                 query_string=b'', headers=[(b'host', b'127.0.0.1:8000'),
                     (b'content-type', content_type), (b'transfer-encoding', b'chunked')],
                 client=('127.0.0.1', 1), server=('127.0.0.1', 8000))
    sent, received = [], 0
    async def run():
        async def receive():
            nonlocal received
            received += 65536
            assert received <= limit + 65536  # do not drain an unlimited stream
            return {'type': 'http.request', 'body': b'x' * 65536, 'more_body': True}
        async def send(event):
            sent.append(event)
        await client.app(scope, receive, send)
    client.portal.call(run)
    assert sent[0]['status'] == 413 and received == limit + 65536
    assert not store._files and not prepared
    upload(client)  # oversized-body unwinding released the preparation lease


def test_disconnect_partial_upload_releases_lease(http):
    from starlette.requests import ClientDisconnect
    client, store, _ = http
    request = client.build_request('POST', '/v1/files', **form())
    wire = request.read()
    events = iter([{'type': 'http.request', 'body': wire[:len(wire)//2], 'more_body': True},
                   {'type': 'http.disconnect'}])
    scope = dict(type='http', asgi={'version': '3.0'}, http_version='1.1', method='POST',
                 scheme='http', path='/v1/files', raw_path=b'/v1/files', root_path='',
                 query_string=b'', headers=request.headers.raw, client=('127.0.0.1', 1),
                 server=('127.0.0.1', 8000))
    async def run():
        async def receive():
            return next(events)
        async def send(event):
            pass
        with pytest.raises(ClientDisconnect):
            await client.app(scope, receive, send)
    client.portal.call(run)
    assert not store._files
    upload(client)  # lease was released; no partial object ever published


@pytest.mark.parametrize('missing_source', [False, True])
def test_historical_file_miss_requires_current_sources(http, missing_source):
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.paired_checkpoint import PairedCheckpointAuthority
    from test_metadata_first_vision import scheduler_request
    from test_production_mtp import MX
    client, _, prepared = http
    key = upload(client)['id']
    b = body([ref(key)])
    b['messages'] += [dict(role='assistant', content='seen'), dict(role='user', content='continue')]
    assert client.post('/v1/messages', json=b).status_code == 200
    p = prepared[-1]
    queued = []
    backend = NS(fatal_error=None, load=lambda: None,
                 scheduler=NS(add_request=queued.append), request_max_tokens=lambda p: 64)
    ProductionMTPBackend._enqueue(backend, p, None, 'file-history')
    authority = PairedCheckpointAuthority('identity', MX)
    scheduler, request = scheduler_request(p.multimodal, authority)
    request.prepared = p
    request.required_image_frontier = queued[0].required_image_frontier
    errors = []
    starts = []
    sentinel = RuntimeError('stop after observing ordinary cold-path admission')
    def observed_start(*args, **kwargs):
        starts.append(args)
        raise sentinel  # No native execution in this transport/admission test.
    scheduler.backend = NS(_start=observed_start)
    scheduler._retire = lambda req, *, error: errors.append(error)
    if missing_source:
        p.multimodal.release_sources()
    scheduled, _ = scheduler._schedule_waiting()
    assert not scheduled and len(errors) == 1
    if missing_source:
        assert not starts and not request.native_started
        assert errors[0] is not sentinel
    else:
        assert len(starts) == 1 and request.native_started
        assert request.cached_tokens == 0 and errors == [sentinel]
    assert not authority._payloads
    authority.clear()


def test_delete_during_http_resolution_preserves_acquired_bytes(http, monkeypatch):
    client, store, prepared = http
    key = upload(client)['id']
    snapshot = store.snapshot
    def resolve_then_delete(file_id):
        image = snapshot(file_id)
        # A concurrent owner removes storage after resolution has acquired bytes.
        monkeypatch.setattr(store, 'snapshot', snapshot)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(store.delete, file_id).result()
        return image
    monkeypatch.setattr(store, 'snapshot', resolve_then_delete)
    assert client.post('/v1/messages', json=body([ref(key)])).status_code == 200
    assert list(prepared[-1].multimodal._sources.values()) == [png()]
    monkeypatch.setattr(store, 'snapshot', snapshot)
    assert client.post('/v1/messages', json=body([ref(key)])).status_code == 404


def test_busy_upload_waits_then_times_out_and_raw_messages_body_fence(http):
    client, store, prepared = http
    # Exercise the actual bounded preparation/upload lease.
    boundary = client.app.middleware_stack
    while not hasattr(boundary, 'preparation_lock'):
        boundary = boundary.app
    assert boundary.preparation_lock is not None
    previous_timeout = boundary.body_timeout
    boundary.body_timeout = 0.05
    try:
        client.portal.call(boundary.preparation_lock.acquire)
        try:
            response = client.post('/v1/files', **form())
            assert response.status_code == 503
            assert response.json()['error']['code'] == 'upload_busy'
        finally:
            client.portal.call(boundary.preparation_lock.release)
    finally:
        boundary.body_timeout = previous_timeout
    assert client.post('/v1/messages', content=b' ' * (ORDINARY_BODY_BYTES + 1),
                       headers={'content-type': 'application/json'}).status_code == 413
    assert not store._files and not prepared
