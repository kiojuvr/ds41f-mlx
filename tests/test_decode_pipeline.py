"""E11 decode pipeline: cadence, counters, lifecycle and backend wiring."""
import pytest

mx = pytest.importorskip('mlx.core')
omlx_language = pytest.importorskip('omlx.patches.deepseek_v41.language')

from ds41f_mlx.serving.decode_pipeline import DecodePipeline


class Recorder:
    def __init__(self, exc=None):
        self.calls = []
        self.exc = exc

    def __call__(self, *values):
        if self.exc is not None:
            raise self.exc
        self.calls.append(values)


class FakeBlock:
    """Minimal stand-in for the installed Block: returns (h, pre) or a bare value."""

    def __init__(self, out=None):
        self.out = out

    def __call__(self, value):
        if self.out == 'tuple':
            return (value, None)
        if self.out == 'bare':
            return value
        if self.out == 'none':
            return None
        raise AssertionError('unset output mode')


@pytest.fixture
def language(monkeypatch):
    """Swap the real class for the duration of a test; restored on uninstall."""
    monkeypatch.setattr(omlx_language, 'Block', FakeBlock)
    return omlx_language


@pytest.fixture(autouse=True)
def clean_active():
    yield
    # A failing assertion must not leave the process-wide patch installed.
    import ds41f_mlx.serving.decode_pipeline as module
    active = module._ACTIVE
    if active is not None:
        active.uninstall()


@pytest.mark.parametrize('interval', [0, -1, 1.5, '8', True, None])
def test_interval_must_be_a_positive_int(interval):
    with pytest.raises(ValueError):
        DecodePipeline(interval)


def test_installs_every_nth_block_and_filters_none(monkeypatch, language):
    recorder = Recorder()
    monkeypatch.setattr(mx, 'async_eval', recorder)
    pipeline = DecodePipeline(interval=3)
    pipeline.install()
    block = FakeBlock(out='tuple')
    values = [object() for _ in range(7)]
    assert [block(value) for value in values] == [(value, None) for value in values]
    # Three calls per boundary: 3 and 6; the tuple's None is filtered.
    assert recorder.calls == [(values[2],), (values[5],)]
    assert pipeline.blocks == 7
    assert pipeline.attempts == 2
    assert pipeline.failures == 0
    threads = pipeline.to_json()['threads']
    assert len(threads) == 1 and sum(threads.values()) == 7
    pipeline.uninstall()
    assert not pipeline.installed


def test_bare_and_none_outputs(monkeypatch, language):
    recorder = Recorder()
    monkeypatch.setattr(mx, 'async_eval', recorder)
    pipeline = DecodePipeline(interval=1).install()
    bare = FakeBlock(out='bare')
    nothing = FakeBlock(out='none')
    marker = object()
    assert bare(marker) is marker
    assert nothing(marker) is None
    # A bare array is evaluated; a None result produces no attempt.
    assert recorder.calls == [(marker,)]
    assert pipeline.blocks == 2 and pipeline.attempts == 1
    pipeline.uninstall()


def test_failure_is_counted_and_never_raised(monkeypatch, language):
    recorder = Recorder(exc=RuntimeError('injected async failure'))
    monkeypatch.setattr(mx, 'async_eval', recorder)
    pipeline = DecodePipeline(interval=2).install()
    block = FakeBlock(out='tuple')
    marker = object()
    assert block(marker) == (marker, None)   # no eval on the first block
    assert block(marker) == (marker, None)   # eval attempted, failure swallowed
    assert block(marker) == (marker, None)   # no eval on the third block
    assert pipeline.failures == 1
    assert pipeline.attempts == 1
    assert pipeline.first_error == 'RuntimeError: injected async failure'
    pipeline.uninstall()


def test_second_install_is_refused_and_uninstall_is_idempotent(language):
    first = DecodePipeline(interval=4).install()
    with pytest.raises(RuntimeError, match='already installed'):
        DecodePipeline(interval=4).install()
    first.uninstall()
    first.uninstall()   # no-op
    assert not first.installed
    replacement = DecodePipeline(interval=8).install()
    assert replacement.installed
    replacement.uninstall()


def test_backend_installs_at_load_and_removes_at_close(monkeypatch, language, tmp_path):
    import json
    from ds41f_mlx.serving.internal_mtp import InternalMTPQualificationBackend
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend

    loaded = []
    monkeypatch.setattr(InternalMTPQualificationBackend, 'load',
                        lambda self: loaded.append(self))
    monkeypatch.setattr(InternalMTPQualificationBackend, 'close',
                        lambda self: loaded.append('close'))
    (tmp_path / 'config.json').write_text(json.dumps({'max_position_embeddings': 1048576}))
    pipeline = DecodePipeline(interval=8)
    backend = object.__new__(ProductionMTPBackend)
    backend.checkpoint = tmp_path
    backend.decode_pipeline = pipeline
    ProductionMTPBackend.load(backend)
    assert pipeline.installed and loaded == [backend]
    ProductionMTPBackend.load(backend)   # every request calls load(); install only once
    assert pipeline.installed and loaded == [backend, backend]
    ProductionMTPBackend.close(backend)
    assert not pipeline.installed and loaded == [backend, backend, 'close']
    ProductionMTPBackend.close(backend)  # serve.py closes after shutdown_serving
    assert loaded == [backend, backend, 'close', 'close']


def test_launcher_enables_the_pipeline_by_default():
    from ds41f_mlx import serve

    enabled = serve.launch_decode_pipeline(False)
    assert isinstance(enabled, DecodePipeline)
    assert enabled.interval == serve.DECODE_PIPELINE_INTERVAL == 8
    assert not enabled.installed
    assert serve.launch_decode_pipeline(True) is None


def test_health_exposes_pipeline_activation_without_a_model():
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from ds41f_mlx.mtp_identity import config
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app

    cfg = config(profile='mtp-serving-v1')
    pipeline = DecodePipeline(interval=8)
    backend = ProductionMTPBackend(runtime_config=cfg, decode_pipeline=pipeline)
    backend.dependency_identity = 'controlled-model-free'
    backend.glm_profile = 'native'
    backend.scheduler = SimpleNamespace(
        requests={}, waiting={}, running={},
        close_serving=lambda: None,
        checkpoints=SimpleNamespace(
            paged=SimpleNamespace(get_stats=lambda: SimpleNamespace(to_dict=lambda: {}))))
    app = create_app(backend=backend, runtime_config=backend.runtime_config)
    with TestClient(app, base_url='http://127.0.0.1:8000') as client:
        health = client.get('/health').json()
    assert health['status'] == 'alive'
    assert health['decode_pipeline'] == dict(
        interval=8, installed=False, blocks=0, attempts=0, failures=0,
        first_error=None, threads={})


def test_backend_rejects_a_foreign_pipeline_object():
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend

    backend = object.__new__(ProductionMTPBackend)
    with pytest.raises(TypeError, match='DecodePipeline'):
        ProductionMTPBackend.__init__(backend, decode_pipeline=object())
