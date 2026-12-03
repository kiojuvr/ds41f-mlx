"""Checkpoint capacity metadata survives loss of live checkpoint file access.

Admission verifies ``config.json`` once; a loaded Runtime must keep serving even
if macOS TCC later revokes the process's access to the external checkpoint (the
observed failure turned every health check and request into a 500).
"""
import json
from pathlib import Path

import pytest

from ds41f_mlx.serving import capacity


@pytest.fixture(autouse=True)
def isolated_capacity_cache():
    capacity.clear_checkpoint_config_cache()
    yield
    capacity.clear_checkpoint_config_cache()


def write_config(checkpoint: Path, context: int) -> Path:
    (checkpoint / 'config.json').write_text(
        json.dumps({'max_position_embeddings': context}))
    return checkpoint


def test_capacity_uses_cached_document_when_read_is_denied(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ds41f_mlx import execution_identity

    monkeypatch.setattr(execution_identity, '_admitted_variant',
                        SimpleNamespace(numerics='flash-1017-pre-woa-fp8-v1'))
    checkpoint = write_config(tmp_path, capacity.TEXT_QUALIFIED_ENVELOPE)
    assert capacity.context_envelope(checkpoint) == capacity.TEXT_QUALIFIED_ENVELOPE

    original = Path.read_text

    def denied(self, *args, **kwargs):
        if self == checkpoint / 'config.json':
            raise PermissionError(1, 'Operation not permitted', str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', denied)
    assert capacity.context_envelope(checkpoint) == capacity.TEXT_QUALIFIED_ENVELOPE
    assert capacity.context_envelope(
        checkpoint, multimodal=True, ordinary=True) == capacity.TEXT_QUALIFIED_ENVELOPE
    capability = capacity.vision_capacity(checkpoint)
    assert capability['implemented_total_tokens'] == capacity.TEXT_QUALIFIED_ENVELOPE


def test_capacity_uses_cached_document_when_stat_is_denied(tmp_path, monkeypatch):
    checkpoint = write_config(tmp_path, 65_536)
    assert capacity.context_envelope(checkpoint) == 65_536

    original = Path.stat

    def denied(self, *args, **kwargs):
        if self == checkpoint / 'config.json':
            raise PermissionError(1, 'Operation not permitted', str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', denied)
    assert capacity.context_envelope(checkpoint) == 65_536


def test_changed_config_is_reloaded_by_identity(tmp_path):
    checkpoint = write_config(tmp_path, capacity.TEXT_QUALIFIED_ENVELOPE)
    assert capacity.context_envelope(checkpoint) == capacity.TEXT_QUALIFIED_ENVELOPE
    write_config(checkpoint, 32_768)
    assert capacity.context_envelope(checkpoint) == 32_768


def test_uncached_missing_config_still_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        capacity.context_envelope(tmp_path)


def test_backend_load_freezes_the_capacity_document(tmp_path, monkeypatch):
    from ds41f_mlx.serving import internal_mtp
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend

    checkpoint = write_config(tmp_path, capacity.TEXT_QUALIFIED_ENVELOPE)
    backend = object.__new__(ProductionMTPBackend)
    backend.checkpoint = checkpoint
    backend.decode_pipeline = None
    monkeypatch.setattr(
        internal_mtp.InternalMTPQualificationBackend, 'load', lambda self: None)
    backend.load()
    write_config(checkpoint, 32_768)
    assert backend.context_tokens == capacity.TEXT_QUALIFIED_ENVELOPE


def test_health_and_models_survive_denied_checkpoint_reads(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from ds41f_mlx import execution_identity
    from ds41f_mlx.mtp_identity import config
    from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
    from ds41f_mlx.serving.server import create_app

    monkeypatch.setattr(execution_identity, '_admitted_variant',
                        SimpleNamespace(numerics='flash-1017-pre-woa-fp8-v1'))
    checkpoint = write_config(tmp_path, capacity.TEXT_QUALIFIED_ENVELOPE)
    backend = ProductionMTPBackend(checkpoint=checkpoint)
    backend.dependency_identity = 'controlled-model-free'
    backend.glm_profile = 'native'
    try:
        assert backend.context_tokens == capacity.TEXT_QUALIFIED_ENVELOPE
        original = Path.read_text

        def denied(self, *args, **kwargs):
            if self == checkpoint / 'config.json':
                raise PermissionError(1, 'Operation not permitted', str(self))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, 'read_text', denied)
        app = create_app(backend=backend,
                         runtime_config=config(profile='mtp-serving-v1'))
        with TestClient(app, base_url='http://127.0.0.1:8000') as client:
            health = client.get('/health')
            assert health.status_code == 200
            admission = health.json()['capabilities']['vision_admission']
            assert admission['implemented_total_tokens'] == capacity.TEXT_QUALIFIED_ENVELOPE
            models = client.get('/v1/models')
            assert models.status_code == 200
            assert models.json()['data'][0]['context_length'] == capacity.TEXT_QUALIFIED_ENVELOPE
    finally:
        backend.close()


def test_frozen_document_ignores_later_changes_and_filesystem(tmp_path, monkeypatch):
    checkpoint = write_config(tmp_path, capacity.TEXT_QUALIFIED_ENVELOPE)
    frozen = capacity.freeze_checkpoint_config(checkpoint)
    assert frozen['max_position_embeddings'] == capacity.TEXT_QUALIFIED_ENVELOPE
    write_config(checkpoint, 32_768)

    original_stat = Path.stat
    original_read = Path.read_text

    def no_stat(self, *args, **kwargs):
        if self == checkpoint / 'config.json':
            raise AssertionError('frozen config must not be stat-ed')
        return original_stat(self, *args, **kwargs)

    def no_read(self, *args, **kwargs):
        if self == checkpoint / 'config.json':
            raise AssertionError('frozen config must not be read')
        return original_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', no_stat)
    monkeypatch.setattr(Path, 'read_text', no_read)
    assert capacity.context_envelope(checkpoint) == capacity.TEXT_QUALIFIED_ENVELOPE
