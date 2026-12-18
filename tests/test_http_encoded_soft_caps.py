"""Finite audit of unchanged production-size ingress and occurrence guards."""
import asyncio
import base64
import json
import struct
import zlib

import pytest

from test_image_files import http, upload, body, ref, inline, png
from ds41f_mlx.serving.capacity import ORDINARY_BODY_BYTES
from ds41f_mlx.serving.ordinary_admission import admit_structure


def sized_png(size):
    """Valid small-pixel PNG with an opaque ancillary chunk; no pixel bomb."""
    original = png()
    payload = b'x' * (size - len(original) - 12)
    kind = b'npAD'
    chunk = struct.pack('>I', len(payload)) + kind + payload
    chunk += struct.pack('>I', zlib.crc32(kind + payload))
    return original[:-12] + chunk + original[-12:]


@pytest.mark.parametrize('path', ['/v1/messages', '/v1/chat/completions'])
def test_real_body_boundary(http, path):
    client, _, prepared = http
    wire = json.dumps(body([])).encode()
    below = wire + b' ' * (ORDINARY_BODY_BYTES - len(wire))
    assert client.post(path, content=below, headers={'content-type': 'application/json'}).status_code == 200
    assert len(prepared) == 1
    above = below + b' '
    assert client.post(path, content=above, headers={'content-type': 'application/json'}).status_code == 413
    with pytest.raises(ValueError, match='body limit'):
        admit_structure(above)
    assert len(prepared) == 1


@pytest.mark.parametrize('wire', [b'{', b'{"model":"a","model":"b"}', b'[]', b'{"x":NaN}', b'{"x":1e999}'])
def test_strict_json_rejections(http, wire):
    client, _, prepared = http
    for path in ['/v1/messages', '/v1/chat/completions']:
        assert client.post(path, content=wire, headers={'content-type': 'application/json'}).status_code == 400
    assert not prepared


@pytest.mark.parametrize('mixed', [False, True])
def test_actual_encoded_boundary_before_next_base64(http, monkeypatch, mixed):
    import ds41f_mlx.serving.image_files as files
    client, store, prepared = http
    data = sized_png(2 * 1024 * 1024)
    key = upload(client, data=data)['id']
    calls = []
    original = base64.b64encode

    def counted(value):
        calls.append(len(value))
        return original(value)

    content = ([inline(data)] + [ref(key) for _ in range(32)] if mixed
               else [ref(key) for _ in range(33)])
    monkeypatch.setattr(files.base64, 'b64encode', counted)
    response = client.post('/v1/messages', json=body(content))
    assert response.status_code == 400 and 'aggregate encoded' in response.text
    assert len(calls) == (31 if mixed else 32)
    assert not prepared  # No model preparation or Scheduler publication.
    assert store.snapshot(key).data == data
    assert client.post('/v1/messages', json=body([ref(key)])).status_code == 200
    assert len(prepared) == 1  # Rejection released the preparation lease.


def test_messages_beta_query_marker_is_admitted(http):
    """The Anthropic SDK's beta namespace marks /v1/messages with ?beta=true."""
    client, _, prepared = http
    assert client.post('/v1/messages?beta=true', json=body([])).status_code == 200
    assert len(prepared) == 1


@pytest.mark.parametrize('path', ['/v1/chat/completions'])
def test_beta_query_marker_is_not_admitted_on_other_messages_peer(http, path):
    client, _, prepared = http
    response = client.post(path + '?beta=true', json=body([]))
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'unsupported_query'
    assert not prepared


@pytest.mark.parametrize('path', ['/health', '/v1/models'])
def test_beta_query_marker_is_not_admitted_on_get(http, path):
    client, _, prepared = http
    response = client.get(path + '?beta=true')
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'unsupported_query'
    assert not prepared


@pytest.mark.parametrize('query', ['beta=false', 'beta=1', 'beta=true ', 'beta', 'x=1',
                                   'beta=true&x=1', 'x=1&beta=true', 'beta=true&beta=true'])
def test_unsupported_messages_query_forms_still_denied(http, query):
    client, _, prepared = http
    response = client.post('/v1/messages?' + query, json=body([]))
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'unsupported_query'
    assert not prepared


def test_inline_harness_sized_body_within_new_fence(http):
    client, _, prepared = http
    image = inline(sized_png(1024 * 1024))
    wire = json.dumps(body([image] * 13)).encode()
    represented = 13 * len(image['source']['data'])
    assert len(wire) < ORDINARY_BODY_BYTES
    assert represented < 20 * 1024 * 1024
    assert client.post('/v1/messages', content=wire,
                       headers={'content-type': 'application/json'}).status_code == 200
    assert len(prepared) == 1


@pytest.mark.parametrize('error', [RuntimeError, asyncio.CancelledError])
def test_source_owner_clears_on_encoder_baseexception(http, monkeypatch, error):
    import gc
    import weakref
    from types import SimpleNamespace
    import ds41f_mlx.runtime.multimodal as mm
    client, _, prepared = http
    assert client.post('/v1/messages', json=body([inline(png())])).status_code == 200
    request = prepared.pop()
    image = request.multimodal
    identities = image.identities()
    assert image._sources
    def fail(*args):
        raise error('controlled encoder exit; no model execution')
    monkeypatch.setattr(mm, '_encode_span', fail)
    with pytest.raises(error):
        image.encode_new(SimpleNamespace(), span_encoder=object())
    assert not image._sources and image.identities() == identities
    request_ref, image_ref = weakref.ref(request), weakref.ref(image)
    del request, image
    gc.collect()
    assert request_ref() is None and image_ref() is None


@pytest.mark.parametrize('mode', ['timeout', 'cancel', 'disconnect'])
def test_ingress_cleanup(mode):
    from ds41f_mlx.serving.mtp_public import LocalBoundary
    from starlette.requests import Request, ClientDisconnect

    async def app(scope, receive, send):
        await Request(scope, receive).body()

    async def run():
        boundary = LocalBoundary(app, authority='localhost', ordinary=True, body_timeout=0.02)
        scope = dict(type='http', method='POST', path='/v1/messages', query_string=b'',
                     headers=[(b'host', b'localhost'), (b'content-type', b'application/json')])
        sent = []
        async def send(event):
            sent.append(event)
        async def receive():
            if mode == 'disconnect':
                return {'type': 'http.disconnect'}
            await asyncio.sleep(10)
        task = asyncio.create_task(boundary(scope, receive, send))
        if mode == 'cancel':
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif mode == 'disconnect':
            with pytest.raises(ClientDisconnect):
                await task
        else:
            await task
            assert sent[0]['status'] == 408
        assert not boundary.preparing and not boundary.preparation_lock.locked()
    asyncio.run(run())


def test_three_concurrent_uploads_wait_for_preparation_slot():
    """DSH 0.3 uploads up to three images at once; none may get upload_busy."""
    from ds41f_mlx.serving.mtp_public import LocalBoundary

    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        order = []

        async def app(scope, receive, send):
            order.append(scope['path'])
            if scope['path'] == '/v1/messages':
                started.set()
                await release.wait()
            while True:
                event = await receive()
                if not event.get('more_body', False):
                    break
            await send({'type': 'http.response.start', 'status': 200,
                        'headers': [(b'content-type', b'application/json')]})
            await send({'type': 'http.response.body', 'body': b'{}'})

        boundary = LocalBoundary(app, authority='localhost', ordinary=True, body_timeout=1)

        def request(path, content_type, payload):
            async def receive():
                return {'type': 'http.request', 'body': payload, 'more_body': False}
            scope = {
                'type': 'http', 'method': 'POST', 'path': path, 'query_string': b'',
                'headers': [(b'host', b'localhost'), (b'content-type', content_type),
                            (b'content-length', str(len(payload)).encode())],
            }
            sent = []

            async def send(event):
                sent.append(event)

            return scope, receive, send, sent

        message = request('/v1/messages', b'application/json', b'{}')
        upload_payload = (
            b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n'
            b'Content-Type: image/png\r\n\r\n' + b'x' * 32 + b'\r\n--x--\r\n')
        uploads = [request('/v1/files', b'multipart/form-data; boundary=x', upload_payload)
                   for _ in range(3)]

        first = asyncio.create_task(boundary(*message[:3]))
        await started.wait()
        tasks = [asyncio.create_task(boundary(*upload[:3])) for upload in uploads]
        await asyncio.sleep(0.01)
        assert order == ['/v1/messages']
        release.set()
        await asyncio.gather(first, *tasks)
        assert order[0] == '/v1/messages'
        assert order[1:] == ['/v1/files'] * 3
        assert message[3][0]['status'] == 200
        assert all(upload[3][0]['status'] == 200 for upload in uploads)
    asyncio.run(run())


def test_session_delete_needs_no_json_body(http):
    client, _, prepared = http
    sid = client.post('/v1/sessions', json={'id': 'bodyless-delete'}).json()['id']
    path = '/v1/sessions/' + sid
    # Session cleanup is a bodyless DELETE; a JSON Content-Type is not required.
    assert client.delete(path).status_code == 200
    assert client.get(path).status_code == 404
    # A DELETE body remains unsupported under the ingress bound.
    sid = client.post('/v1/sessions', json={'id': 'body-delete'}).json()['id']
    path = '/v1/sessions/' + sid
    rejected = client.request('DELETE', path, content=b'{}', headers={'Content-Type': 'application/json'})
    assert rejected.status_code == 400
    assert rejected.json()['error']['code'] == 'delete_body_unavailable'
    assert client.delete(path).status_code == 200
    assert not prepared
