"""R1: non-2xx responses carry the same content-free id as Projection failures."""
import os
import re
from types import SimpleNamespace as NS

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import pytest

from ds41f_mlx.mtp_identity import config
from ds41f_mlx.observability import Projection
from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
from ds41f_mlx.serving.server import create_app
from test_image_files import body


@pytest.fixture
def runtime_http(monkeypatch):
    previous = dict(os.environ)
    backend = ProductionMTPBackend(runtime_config=config(profile='mtp-serving-v1'))
    backend.dependency_identity = 'controlled-model-free'
    backend.scheduler = NS(requests={}, close_serving=lambda: None, waiting=[], running=[],
                           checkpoints=NS(paged=NS(get_stats=lambda: NS(to_dict=lambda: {}))))
    backend.telemetry = Projection()
    prepared = []

    async def respond(request, **kwargs):
        prepared.append(request)
        return JSONResponse({'prepared': True})

    monkeypatch.setattr(backend, 'ordinary_response', respond)
    try:
        app = create_app(backend=backend, runtime_config=backend.runtime_config)
        with TestClient(app, base_url='http://127.0.0.1:8000') as client:
            yield client, backend, prepared
    finally:
        backend.scheduler = None
        backend.close()
        os.environ.clear()
        os.environ.update(previous)


def request_ids(backend):
    return [failure['request_id'] for failure in backend.telemetry.failures]


def test_non_2xx_preparation_failure_uses_the_projection_request_id(runtime_http):
    client, backend, prepared = runtime_http
    response = client.post('/v1/messages', content=b'{',
                           headers={'content-type': 'application/json'})
    assert response.status_code == 400
    rid = response.headers.get('x-request-id')
    assert re.fullmatch(r'[0-9a-f]{32}', rid or '')
    assert rid in request_ids(backend)
    assert not prepared


def test_boundary_denial_and_missing_route_carry_an_id(runtime_http):
    client, backend, prepared = runtime_http
    for path, headers in [
        ('/v1/messages', {'content-type': 'text/plain'}),
        ('/v1/not-a-route', {'content-type': 'application/json'}),
    ]:
        response = client.post(path, content=b'{}', headers=headers)
        assert response.status_code >= 400
        assert re.fullmatch(r'[0-9a-f]{32}', response.headers.get('x-request-id') or '')
    assert not prepared


def test_success_response_has_no_x_request_id(runtime_http):
    client, backend, prepared = runtime_http
    response = client.post('/v1/messages', json=body([]))
    assert response.status_code == 200
    assert 'x-request-id' not in response.headers
    assert len(prepared) == 1
    assert not request_ids(backend)


@pytest.fixture
def runtime_http_500(monkeypatch):
    previous = dict(os.environ)
    backend = ProductionMTPBackend(runtime_config=config(profile='mtp-serving-v1'))
    backend.dependency_identity = 'controlled-model-free'
    backend.scheduler = NS(requests={}, close_serving=lambda: None)
    backend.telemetry = Projection()
    prepared = []

    async def respond(request, **kwargs):
        prepared.append(request)
        return JSONResponse({'prepared': True})

    monkeypatch.setattr(backend, 'ordinary_response', respond)
    try:
        app = create_app(backend=backend, runtime_config=backend.runtime_config)
        with TestClient(app, base_url='http://127.0.0.1:8000', raise_server_exceptions=False) as client:
            yield client, backend, prepared
    finally:
        backend.scheduler = None
        backend.close()
        os.environ.clear()
        os.environ.update(previous)


def test_unhandled_preparation_500_has_the_projection_request_id(runtime_http_500, monkeypatch):
    client, backend, prepared = runtime_http_500
    import ds41f_mlx.serving.server as server

    def boom(*args, **kwargs):
        raise RuntimeError('injected preparation failure')

    monkeypatch.setattr(server, 'prepare_request', boom)
    response = client.post('/v1/messages', json=body([]))
    assert response.status_code == 500
    rid = response.headers.get('x-request-id')
    assert re.fullmatch(r'[0-9a-f]{32}', rid or '')
    assert rid in request_ids(backend)
    assert not prepared


def test_health_503_has_an_id_even_without_a_projection_failure(runtime_http):
    client, backend, prepared = runtime_http
    backend.fatal_error = 'injected fatal'
    response = client.get('/health')
    assert response.status_code == 503
    assert re.fullmatch(r'[0-9a-f]{32}', response.headers.get('x-request-id') or '')
    assert not prepared
