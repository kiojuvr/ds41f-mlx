"""Item 3 candidate: chunked image-embedding consumption must stay image-atomic.

Model-free: a deterministic fake Vision encoder stands in for the real ViT. The
producer encodes one complete image when the first suffix segment needs it, merges
only the positional slice that segment consumes, and releases the row after the
segment that ends the span. No image is split at the encoder or encoded twice.
"""
from hashlib import sha256
from types import SimpleNamespace as NS

import mlx.core as mx
import pytest

from ds41f_mlx.model_execution.config import ModelConfig
from ds41f_mlx.prefill_fp8_mlx.p6_append import P6AppendPlanner
from ds41f_mlx.runtime import multimodal as mm
from ds41f_mlx.runtime.multimodal import ImageSpan, MultimodalInput, prepare_multimodal
from ds41f_mlx.serving.internal_mtp import InternalMTPQualificationBackend
from ds41f_mlx.serving.production_mtp import ProductionMTPBackend
from test_metadata_first_vision import source

DIM = 4
FAKE_MODEL = NS(config=NS(image_token_id=1))


@pytest.fixture(autouse=True)
def fake_span_encoder(monkeypatch):
    # Tests use arbitrary byte payloads; real image decoding/geometry is covered
    # elsewhere. The encoder contract is (patches, height, width, kinds) -> rows.
    def encode_span(data, span, config, encoder):
        return encoder(None, span.grid[0], span.grid[1], span.kinds)
    monkeypatch.setattr(mm, '_encode_span', encode_span)


def encoder_factory(calls):
    def encode(pixels, height, width, kinds):
        calls.append((tuple(kinds), height, width))
        base = kinds[0] * 10
        return mx.array([[base + position * 10 + i for i in range(DIM)]
                         for position in range(len(kinds))],
                        dtype=mx.float32)
    return encode


def apply_segment(provider, h, start, end):
    # The real consumer hands merge() a segment tensor, not a slice view.
    segment = mx.zeros((1, end-start, DIM), dtype=mx.float32)
    provider.merge(segment, start)
    h[:, start:end] = segment


def fake_input(spec, *, token_count=30):
    """spec: {start: (length, kinds_offset)} with arbitrary payload bytes."""
    spans, sources = [], {}
    for start, (length, offset) in sorted(spec.items()):
        data = (b'image-%d' % start) * 8
        kinds = tuple(range(offset, offset + length))
        sources[start] = data
        spans.append(ImageSpan(start, length, sha256(data).hexdigest(), (length, 1),
                               kinds, length * 7))
    return MultimodalInput(tuple([7] + [1] * token_count), tuple(spans), sources, NS())


def test_straddling_image_is_encoded_once_and_released_after_its_segment():
    inp = fake_input({2: (6, 0), 8: (6, 10), 20: (4, 20)})
    calls = []
    provider = inp.encode_stream(FAKE_MODEL, 0, span_encoder=encoder_factory(calls))
    h = mx.zeros((1, 30, DIM), dtype=mx.float32)
    for start, end in ((0, 10), (10, 20), (20, 30)):
        apply_segment(provider, h, start, end)
        provider.release_before(end)
    assert [len(kinds) for kinds, _, _ in calls] == [6, 6, 4]  # whole images, one call each
    assert provider.encoded == 3 and provider.peak_live_rows == 2
    assert provider.live_rows == 0 and provider.live_bytes == 0
    assert not inp._sources
    # Absolute rows: second image starts at 8 with base 100; a crossing span
    # keeps its whole row while both segments only take their positional slice.
    assert float(h[0, 8, 0]) == 100.0 and float(h[0, 13, 0]) == 150.0
    assert float(h[0, 2, 0]) == 0.0 and float(h[0, 20, 0]) == 200.0
    provider.close()
    with pytest.raises(ValueError, match='closed'):
        provider.merge(mx.zeros((1, 4, DIM)), 0)


def test_chunked_merge_equals_eager_rows_for_crossing_spans():
    spec = {1: (5, 0), 6: (9, 5), 16: (3, 14), 19: (4, 17)}
    eager_inp = fake_input(spec)
    eager_calls = []
    eager = eager_inp.encode_new(FAKE_MODEL, 0, span_encoder=encoder_factory(eager_calls))
    h_eager = eager.merge(mx.zeros((1, 30, DIM), dtype=mx.float32), 0)
    stream = fake_input(spec).encode_stream(FAKE_MODEL, 0, span_encoder=encoder_factory([]))
    h_stream = mx.zeros((1, 30, DIM), dtype=mx.float32)
    for start, end in ((0, 3), (3, 7), (7, 15), (15, 21), (21, 30)):
        apply_segment(stream, h_stream, start, end)
        stream.release_before(end)
    assert mx.array_equal(h_eager, h_stream)
    assert stream.encoded == len(spec)
    assert stream.peak_live_rows <= 2  # a crossing span plus the next one
    assert stream.live_rows == 0
    stream.close()


def test_real_prepared_request_matches_planner_segments_and_stays_atomic():
    config = ModelConfig(vision_n_layers=1, max_seq_len=1_048_576)
    images = [source(size=(640, 480 + i)) for i in range(5)]
    ids = [7] + [config.image_token_id] * len(images) + [8, 9]
    inp = prepare_multimodal(ids, images, config, ordinary=True,
                             historical=(True,) * 4 + (False,))
    C = len(inp.token_ids) - 2
    plan = P6AppendPlanner().plan(C=0, T=C)
    assert len(plan.segments) >= 1
    eager_calls, stream_calls = [], []
    eager = inp.encode_new(FAKE_MODEL, 0, span_encoder=encoder_factory(eager_calls))
    h_eager = eager.merge(mx.zeros((1, C, DIM), dtype=mx.float32), 0)
    stream_inp = prepare_multimodal(ids, images, config, ordinary=True,
                                    historical=(True,) * 4 + (False,))
    stream = stream_inp.encode_stream(FAKE_MODEL, 0, span_encoder=encoder_factory(stream_calls))
    h_stream = mx.zeros((1, C, DIM), dtype=mx.float32)
    for segment in plan.segments:
        apply_segment(stream, h_stream, segment.start, segment.end)
        stream.release_before(segment.end)
    assert mx.array_equal(h_eager, h_stream)
    assert sorted(len(k) for k, _, _ in stream_calls) == sorted(s.length for s in inp.spans)
    assert stream.encoded == len(inp.spans) and stream.live_rows == 0
    stream.close()


def test_changed_source_fails_closed_and_cancellation_drops_rows():
    span = ImageSpan(3, 4, sha256(b'good').hexdigest(), (4, 1), (0, 1, 2, 3), 28)
    inp = MultimodalInput((7, 1, 1), (span,), {3: b'good'}, NS())
    calls = []
    provider = inp.encode_stream(FAKE_MODEL, 0, span_encoder=encoder_factory(calls))
    inp._sources[3] = b'evil'  # same length, different bytes
    with pytest.raises(ValueError, match='source unavailable or changed'):
        provider.merge(mx.zeros((1, 4, DIM)), 3)
    assert provider.encoded == 0 and not calls
    provider.close()
    assert not inp._sources and provider.live_rows == 0


def test_production_defaults_to_chunked_vision_and_expanded_feature_cache():
    from ds41f_mlx.runtime.multimodal import (
        DEFAULT_VISION_FEATURE_CACHE_BYTES,
        DEFAULT_VISION_FEATURE_CACHE_ENTRIES,
        VisionFeatureCache,
    )
    assert InternalMTPQualificationBackend.vision_embedding_mode == 'eager'
    assert ProductionMTPBackend.vision_embedding_mode == 'chunked'
    cache = VisionFeatureCache()
    assert DEFAULT_VISION_FEATURE_CACHE_ENTRIES == 128
    assert DEFAULT_VISION_FEATURE_CACHE_BYTES == 1024 * 1024 * 1024
    assert cache.max_entries == 128
    assert cache.max_bytes == 1024 * 1024 * 1024


def test_stream_drops_covered_sources_and_skips_covered_spans():
    inp = fake_input({2: (6, 0), 10: (6, 10), 20: (4, 20)})
    calls = []
    # Frontier at 10 covers the first image completely; its source bytes drop immediately.
    provider = inp.encode_stream(FAKE_MODEL, 10, span_encoder=encoder_factory(calls))
    assert 2 not in inp._sources
    assert set(inp._sources) == {10, 20}
    h = mx.zeros((1, 30, DIM), dtype=mx.float32)
    for start, end in ((10, 20), (20, 30)):
        apply_segment(provider, h, start, end)
        provider.release_before(end)
    assert [len(kinds) for kinds, _, _ in calls] == [6, 4]
    assert provider.encoded == 2 and provider.peak_live_rows == 1
    assert provider.live_rows == 0 and not inp._sources
    assert float(h[0, 2, 0]) == 0.0 and float(h[0, 10, 0]) == 100.0 and float(h[0, 20, 0]) == 200.0
    provider.close()


def test_stream_reuses_vision_feature_cache_on_cold_miss():
    from ds41f_mlx.runtime.multimodal import VisionFeatureCache
    spec = {1: (5, 0), 8: (7, 5), 18: (4, 12)}
    cache = VisionFeatureCache()
    calls = []
    first = fake_input(spec).encode_stream(FAKE_MODEL, 0, span_encoder=encoder_factory(calls), feature_cache=cache)
    h1 = mx.zeros((1, 30, DIM), dtype=mx.float32)
    for start, end in ((0, 10), (10, 20), (20, 30)):
        apply_segment(first, h1, start, end)
        first.release_before(end)
    first.close()
    assert len(calls) == 3 and first.cache_hits == 0 and len(cache) == 3

    calls.clear()
    second = fake_input(spec).encode_stream(FAKE_MODEL, 0, span_encoder=encoder_factory(calls), feature_cache=cache)
    h2 = mx.zeros((1, 30, DIM), dtype=mx.float32)
    for start, end in ((0, 10), (10, 20), (20, 30)):
        apply_segment(second, h2, start, end)
        second.release_before(end)
    second.close()
    assert calls == [] and second.cache_hits == 3 and second.encoded == 3
    assert mx.array_equal(h1, h2)


def test_cold_high_patch_workload_streams_within_segment_bound():
    config = ModelConfig(vision_n_layers=1, max_seq_len=1_048_576)
    count = 12  # 12 * 4,784 = 57,408 patches > 36,864 legacy ceiling
    images = [source(size=(1280, 720), color=(i * 17 % 255, 60, 100)) for i in range(count)]
    # Spread images across 16K P6 carry segments so chunked residency stays bounded per segment.
    ids = [7]
    for _ in range(count):
        ids.append(config.image_token_id)
        ids.extend([9] * 16000)
    ids.extend([8, 9])
    inp = prepare_multimodal(ids, images, config, ordinary=True)
    assert inp.sequential_patch_validation is True
    assert sum(s.grid[0] * s.grid[1] for s in inp.spans) > mm.MAX_REQUEST_PATCHES
    inp.validate_workload(0)
    C = len(inp.token_ids) - 2
    plan = P6AppendPlanner().plan(C=0, T=C)
    assert len(plan.segments) >= count
    calls = []
    stream = inp.encode_stream(FAKE_MODEL, 0, span_encoder=encoder_factory(calls))
    for segment in plan.segments:
        seg = mx.zeros((1, segment.count, DIM), dtype=mx.float32)
        stream.merge(seg, segment.start)
        stream.release_before(segment.end)
    assert len(calls) == count and stream.encoded == count
    assert stream.peak_live_rows <= 2
    assert stream.live_rows == 0 and not inp._sources
    stream.close()
