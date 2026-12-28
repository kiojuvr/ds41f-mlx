"""Request-owned image inputs; no generation or cache authority.

Only inline encoded images are accepted: no implicit filesystem/network access.
Committed images are identified by encoded-byte digest + expanded span, never
re-encoded on continuation/restore. Their executable representation is the KV.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import base64
import re
from threading import RLock
import warnings
from time import perf_counter
from typing import Any

from ds41f_mlx.capacity_rejection import (
    COVERAGE, PATCH_BUDGET, PIXEL_BUDGET, CapacityRejection,
)

MAX_IMAGES = 4
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 2048 * 2048
MAX_IMAGE_TOKENS = 1014  # Retired nonordinary/OFF qualification; not an MTP limit.
MAX_MULTIMODAL_CONTEXT = 8192  # Legacy standard-OFF only.
# Harness rc.2 occurrence envelope; not a model execution guarantee.
MAX_REQUEST_IMAGES = 600
# Encoded bytes bound queued source residency. Pixels/patches bound fresh work.
# Ordinary wire history can defer early work charges, never prove a cache hit:
# the validated physical paired frontier decides actual fresh work before start.
# These are not Harness request byte budgets.
MAX_REQUEST_IMAGE_BYTES = 64 * 1024 * 1024
MAX_REQUEST_PIXELS = 16 * 1024 * 1024
MAX_REQUEST_PATCHES = 36_864
DEFAULT_VISION_FEATURE_CACHE_ENTRIES = 128
DEFAULT_VISION_FEATURE_CACHE_BYTES = 1024 * 1024 * 1024  # 1 GiB


@dataclass(frozen=True)
class ImageSpan:
    start: int
    length: int
    digest: str
    grid: tuple[int, int]
    kinds: tuple[int, ...]
    source_pixels: int

    def identity(self) -> dict:
        return dict(start=self.start, length=self.length, sha256=self.digest,
                    grid=list(self.grid))


@dataclass(frozen=True)
class MultimodalInput:
    token_ids: tuple[int, ...]
    spans: tuple[ImageSpan, ...]
    # Only encoded immutable bytes wait in the request queue. This request-owned
    # transport storage is discarded after encoding/admission failure; identities
    # and geometry remain available to publication and reconstruction.
    _sources: dict[int, bytes] = field(repr=False, compare=False)
    _config: Any = field(repr=False, compare=False)
    # Internal admitted-profile selection, never a wire age/cache-hit exemption.
    sequential_pixel_validation: bool = False
    sequential_patch_validation: bool = False

    def release_sources(self) -> None:
        self._sources.clear()

    def identities(self) -> list[dict]:
        return [s.identity() for s in self.spans]

    def workload_diagnostic(self, frontier: int | None = None) -> dict:
        """Bounded fresh-workload facts at one frontier; never request content.

        ``None`` means no restoration was obtained: every image is charged. The
        restored frontier is the caller's observation and is never inferred here.
        """
        effective = 0 if frontier is None else frontier
        fresh = [s for s in self.spans if s.start >= effective]
        return dict(image_count=len(self.spans),
                    covered_images=sum(1 for s in self.spans if s.start < effective),
                    total_patches=sum(s.grid[0] * s.grid[1] for s in self.spans),
                    fresh_patches=sum(s.grid[0] * s.grid[1] for s in fresh),
                    fresh_pixels=sum(s.source_pixels for s in fresh),
                    fresh_frontier=effective,
                    patch_budget=None if self.sequential_patch_validation else MAX_REQUEST_PATCHES,
                    pixel_budget=None if self.sequential_pixel_validation else MAX_REQUEST_PIXELS)

    def validate_prefix(self, frontier: int, committed: list[dict]) -> None:
        old = [s.identity() for s in self.spans if s.start < frontier]
        if any(s.start < frontier < s.start + s.length for s in self.spans):
            raise CapacityRejection(COVERAGE, 'committed frontier intersects an image span',
                                    diagnostic=self.workload_diagnostic(frontier))
        if old != committed:
            raise CapacityRejection(COVERAGE, 'continuation changed committed image identity',
                                    diagnostic=self.workload_diagnostic(frontier))

    def validate_workload(self, frontier: int | None = 0) -> None:
        """Physical fresh workload, only after the caller validates paired restore.

        ``frontier=None`` is the no-restoration admission: no image is covered,
        so previously submitted occurrences are charged at a zero frontier.
        """
        effective = 0 if frontier is None else frontier
        diagnostic = self.workload_diagnostic(frontier)
        if effective < 0 or any(s.start < effective < s.start + s.length for s in self.spans):
            raise CapacityRejection(COVERAGE, 'committed frontier intersects an image span',
                                    diagnostic=diagnostic)
        fresh = [s for s in self.spans if s.start >= effective]
        if not self.sequential_pixel_validation and sum(s.source_pixels for s in fresh) > MAX_REQUEST_PIXELS:
            raise CapacityRejection(PIXEL_BUDGET,
                                    'aggregate decoded pixel budget exceeded (fresh Vision workload)',
                                    diagnostic=diagnostic)
        if not self.sequential_patch_validation and sum(s.grid[0] * s.grid[1] for s in fresh) > MAX_REQUEST_PATCHES:
            raise CapacityRejection(PATCH_BUDGET,
                                    'aggregate image patch budget exceeded (fresh Vision workload)',
                                    diagnostic=diagnostic)

    def validate_sources(self, frontier: int = 0) -> None:
        """Recheck all fresh immutable sources before any native work starts."""
        for span in self.spans:
            if span.start >= frontier:
                data = self._sources.get(span.start)
                if data is None or sha256(data).hexdigest() != span.digest:
                    raise ValueError('new image source unavailable or changed')

    def encode_new(
        self,
        model: Any,
        frontier: int = 0,
        *,
        span_encoder=None,
        feature_cache: 'VisionFeatureCache | None' = None,
    ) -> 'ImageEmbeddings':
        """Consume request sources once, preparing only spans beyond the frontier."""
        # The caller owns the admitted paired/idle frontier. Never turn a
        # partially covered image into a cache hit or an implicit replay.
        start = perf_counter()
        rows = []
        try:
            self.validate_workload(frontier)
            # OFF owns its resource capability; ordinary MTP supplies its admitted
            # pinned Model embedding adapter. Neither authority admits the other.
            if span_encoder is None:
                from ds41f_mlx.runtime.resource_admission import resources_for
                resources_for(model.language_model).validate_binding(model.language_model)
            for span in self.spans:
                if span.start < frontier:
                    self._sources.pop(span.start, None)
                    continue
                data = self._sources.pop(span.start, None)
                try:
                    if data is None or sha256(data).hexdigest() != span.digest:
                        raise ValueError('new image source unavailable or changed')
                    value = None if feature_cache is None else feature_cache.get(span)
                    if value is None:
                        encoder = model.encode_image_span if span_encoder is None else span_encoder
                        value = _encode_span(data, span, self._config, encoder)
                        if feature_cache is not None:
                            feature_cache.put(span, value)
                    rows.append((span.start, value))
                finally:
                    data = value = None
            return ImageEmbeddings(tuple(rows), model.config.image_token_id, perf_counter() - start)
        finally:
            self.release_sources()
            rows.clear()

    def encode_stream(
        self,
        model: Any,
        frontier: int = 0,
        *,
        span_encoder=None,
        feature_cache: 'VisionFeatureCache | None' = None,
    ) -> 'StreamingImageEmbeddings':
        """Consume fresh sources lazily, one complete image at a time.

        A suffix-segment consumer merges the rows it needs and releases them after
        the segment. Each image is encoded whole when its first segment runs:
        tokens are merged by absolute position, so a span that crosses a segment
        boundary is never split at the encoder and no image is encoded twice.
        """
        self.validate_workload(frontier)
        if span_encoder is None:
            from ds41f_mlx.runtime.resource_admission import resources_for
            resources_for(model.language_model).validate_binding(model.language_model)
        encoder = model.encode_image_span if span_encoder is None else span_encoder
        return StreamingImageEmbeddings(
            self, frontier, self._config, encoder, feature_cache=feature_cache
        )


def _encode_span(data: bytes, span: ImageSpan, config: Any, encoder) -> Any:
    """Worker-local patch lifetime, ending only after MLX consumes the graph."""
    import mlx.core as mx
    from PIL import Image
    from ds41f_mlx.model_execution.processing import image_patch_array
    patches = pixels = value = None
    try:
        # Admission already verified/decoded this exact immutable byte sequence.
        # Use the original checkpoint processor, not a metadata-only substitute.
        with Image.open(BytesIO(data)) as image:
            patches, h, w, kinds = image_patch_array(image, config)
        if (h, w) != span.grid or tuple(kinds) != span.kinds:
            raise ValueError('image preparation differs from admitted geometry')
        pixels = mx.array(patches).astype(mx.bfloat16)
        value = encoder(pixels, h, w, span.kinds)
        mx.eval(value)
        return value
    finally:
        # Also drop large inputs from exception tracebacks; no request, span or
        # passive prefill certificate owns normalized CPU patches.
        data = patches = pixels = value = None


@dataclass(frozen=True)
class ImageEmbeddings:
    """Short-lived sparse image rows, indexed in absolute token coordinates."""
    rows: tuple[tuple[int, Any], ...]
    image_token_id: int
    seconds: float = 0.0

    def merge(self, h: Any, start: int) -> Any:
        end = start + h.shape[1]
        for origin, values in self.rows:
            left, right = max(start, origin), min(end, origin + values.shape[0])
            if left < right:
                h[:, left-start:right-start] = values[left-origin:right-origin].astype(h.dtype)
        return h


class VisionFeatureCache:
    """Bounded content-addressed LRU cache for evaluated Vision encoder features.

    Keyed strictly by ``(span.digest, span.grid, span.kinds)`` (SHA-256 of immutable
    encoded image bytes + admitted geometry). Avoids re-decoding and re-running the
    Vision encoder on edited/resumed prompts that reuse identical images.
    """

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_VISION_FEATURE_CACHE_ENTRIES,
        max_bytes: int = DEFAULT_VISION_FEATURE_CACHE_BYTES,
    ):
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError('VisionFeatureCache limits must be positive')
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._lock = RLock()
        self._entries: OrderedDict[tuple[str, tuple[int, int], tuple[int, ...]], tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(span: ImageSpan) -> tuple[str, tuple[int, int], tuple[int, ...]]:
        return (span.digest, tuple(span.grid), tuple(span.kinds))

    def get(self, span: ImageSpan) -> Any | None:
        key = self._key(span)
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return item[0]

    def put(self, span: ImageSpan, value: Any) -> bool:
        nbytes = int(getattr(value, 'nbytes', 0))
        if nbytes <= 0 or nbytes > self.max_bytes:
            return False
        key = self._key(span)
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            while self._entries and (
                len(self._entries) >= self.max_entries or self._bytes + nbytes > self.max_bytes
            ):
                _, (_, ev_bytes) = self._entries.popitem(last=False)
                self._bytes -= ev_bytes
            self._entries[key] = (value, nbytes)
            self._bytes += nbytes
            return True

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0


class StreamingImageEmbeddings:
    """Fresh image rows encoded per consumed suffix segment, never in bulk.

    The producer owns the request's immutable sources after construction. A
    consumer calls ``merge(h, start)`` for each segment; only spans overlapping
    that segment are encoded, whole. ``release_before(position)`` drops rows whose
    span has been fully consumed, so residency is bounded by the images that
    overlap the segment being executed plus any span still needed by the next
    segment. Counters are evidence for the capacity measurement; they never
    admit or reject a request.
    """

    def __init__(
        self,
        inp: 'MultimodalInput',
        frontier: int,
        config: Any,
        encoder: Any,
        *,
        feature_cache: VisionFeatureCache | None = None,
    ):
        for span in inp.spans:
            if span.start < frontier:
                inp._sources.pop(span.start, None)
        self._spans = tuple(s for s in inp.spans if s.start >= frontier)
        self._sources = inp._sources
        self._config = config
        self._encoder = encoder
        self._feature_cache = feature_cache
        self.image_token_id = getattr(config, 'image_token_id', None)
        self._rows: dict[int, Any] = {}
        self._encoded: set[int] = set()
        self.encoded = 0
        self.cache_hits = 0
        self.seconds = 0.0
        self.live_rows = 0
        self.live_bytes = 0
        self.peak_live_rows = 0
        self.peak_live_bytes = 0
        self.closed = False

    def _encode(self, span: ImageSpan) -> Any:
        data = self._sources.pop(span.start, None)
        if data is None or sha256(data).hexdigest() != span.digest:
            raise ValueError('new image source unavailable or changed')
        cached = None if self._feature_cache is None else self._feature_cache.get(span)
        if cached is not None:
            value = cached
            self.cache_hits += 1
            data = None
        else:
            try:
                start = perf_counter()
                value = _encode_span(data, span, self._config, self._encoder)
                self.seconds += perf_counter() - start
            finally:
                data = None
            if self._feature_cache is not None:
                self._feature_cache.put(span, value)
        self._rows[span.start] = value
        self._encoded.add(span.start)
        self.encoded += 1
        self.live_rows += 1
        self.live_bytes += int(value.nbytes)
        self.peak_live_rows = max(self.peak_live_rows, self.live_rows)
        self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes)
        return value

    def merge(self, h: Any, start: int) -> Any:
        if self.closed:
            raise ValueError('streaming image embeddings are closed')
        end = start + h.shape[1]
        for span in self._spans:
            if span.start >= end:
                break
            if span.start + span.length <= start:
                continue
            values = self._rows.get(span.start)
            if values is None:
                values = self._encode(span)
            left, right = max(start, span.start), min(end, span.start + span.length)
            if left < right:
                h[:, left-start:right-start] = values[left-span.start:right-span.start].astype(h.dtype)
        return h

    def release_before(self, position: int) -> None:
        """Drop rows fully consumed by a segment ending at ``position``."""
        for span in self._spans:
            if span.start + span.length > position:
                break
            value = self._rows.pop(span.start, None)
            if value is not None:
                self.live_rows -= 1
                self.live_bytes -= int(value.nbytes)
        if self.live_rows == 0:
            self.live_bytes = 0

    def close(self) -> None:
        self._rows.clear()
        self._sources.clear()
        self.live_rows = self.live_bytes = 0
        self.closed = True


def image_bytes(source: Any) -> bytes:
    if getattr(source, 'detail', 'high') not in ('high', 'auto'):
        raise ValueError('low-detail image resizing is not qualified; use high/auto')
    if source.kind == 'bytes':
        data = source.data
    elif source.kind == 'data_url':
        url = source.data_url
        if not isinstance(url, str) or len(url) > MAX_IMAGE_BYTES * 4 // 3 + 1024:
            raise ValueError('invalid or oversized image data URL')
        header, sep, payload = url.partition(',')
        if not sep or not re.fullmatch(r'data:image/(png|jpeg|webp);base64', header):
            raise ValueError('only base64 PNG/JPEG/WebP inline images are supported')
        try:
            data = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise ValueError('invalid image base64') from exc
    else:
        raise ValueError('external image URLs/files are unsupported; supply inline image data')
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ValueError('empty or oversized image bytes')
    return data


class ImageConstraintError(ValueError):
    """Valid image outside the qualified Vision resource envelope."""


def validate_encoded_image(data: bytes, media_type: str | None = None, *, remaining_pixels: int | None = None) -> dict:
    """CPU validation shared by manual and acquired images; never transforms bytes.

    Expanded positions and full-conversation capacity remain prepare/admission
    authority. Verify the complete file, not merely its header dimensions.
    """
    from PIL import Image
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ImageConstraintError('empty or oversized image bytes')
    magic = ('image/png' if data.startswith(b'\x89PNG\r\n\x1a\n') else
             'image/jpeg' if data.startswith(b'\xff\xd8\xff') else
             'image/webp' if data.startswith(b'RIFF') and data[8:12] == b'WEBP' else None)
    if magic is None or media_type is not None and media_type.split(';', 1)[0].strip().lower() != magic:
        raise ValueError('image MIME/magic mismatch or unsupported format')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(BytesIO(data)) as image:
            if image.format not in ('PNG', 'JPEG', 'WEBP'):
                raise ValueError('unsupported image format')
            if getattr(image, 'n_frames', 1) != 1:
                raise ImageConstraintError('animated image outside the qualified single-frame Vision envelope')
            if not 0 < image.width * image.height <= MAX_PIXELS:
                raise ImageConstraintError(f'image pixel limit {MAX_PIXELS} exceeded ({image.width}x{image.height})')
            if remaining_pixels is not None and image.width * image.height > remaining_pixels:
                raise ImageConstraintError('aggregate decoded pixel budget exceeded')
            metadata = dict(content_type=magic, width=image.width, height=image.height,
                            sha256=sha256(data).hexdigest())
            image.verify()
        # verify() alone does not force JPEG/WebP pixel decoding.
        with Image.open(BytesIO(data)) as image:
            image.load()
    return metadata


def prepare_multimodal(token_ids: list[int], sources: list[Any], config: Any, *, ordinary: bool = False,
                       historical: tuple[bool, ...] = ()) -> MultimodalInput:
    """Fully validate sources and plan geometry, without normalized patch arrays."""
    from ds41f_mlx.model_execution.processing import plan_image_grid, image_token_kinds
    if not config.vision_enabled:
        raise ValueError('checkpoint has no vision encoder')
    if not sources or (not ordinary and len(sources) > MAX_IMAGES):
        raise ValueError(f'inline image count must be 1..{MAX_IMAGES}' if not ordinary else 'inline images required')
    if ordinary and len(sources) > MAX_REQUEST_IMAGES:
        raise ValueError('image occurrence budget exceeded (600)')
    if token_ids.count(config.image_token_id) != len(sources):
        raise ValueError('image placeholder/source count mismatch')
    expanded, spans, encoded = [], [], {}
    total_bytes = fresh_pixels = total_patches = expansion = 0
    sequential_pixels = False
    sequential_patches = False
    if ordinary:
        from ds41f_mlx.mtp_identity import image_capability
        cap = image_capability()
        sequential_pixels = cap.sequential_pixels
        sequential_patches = cap.sequential_patches
    if historical and (not ordinary or len(historical) != len(sources)):
        raise ValueError('invalid historical image origins')
    origins = iter(historical or (False,) * len(sources))
    # Bound expansion before allocation; output reservation is checked by serving.
    context = config.max_seq_len if ordinary else MAX_MULTIMODAL_CONTEXT
    image_token_limit = config.vision_max_n_token if ordinary else MAX_IMAGE_TOKENS
    if len(token_ids) > context:
        raise ValueError('expanded multimodal context exceeds context envelope')
    sources = iter(sources)
    for token in token_ids:
        if token != config.image_token_id:
            expanded.append(token)
            continue
        data = image_bytes(next(sources))
        is_historical = next(origins)
        total_bytes += len(data)
        if total_bytes > MAX_REQUEST_IMAGE_BYTES:
            raise ValueError('aggregate encoded image byte budget exceeded')
        try:
            # Fully validate/decode one source at a time, even on a later hit;
            # only encoded bytes/metadata survive. Ordinary Flash-1017 source
            # pixels are not cumulative residency: per-image decode protection
            # stays intact. Patch/output residency admission still uses the
            # verified paired frontier, never wire age as proof of a cache hit.
            metadata = validate_encoded_image(data, remaining_pixels=(
                None if sequential_pixels or is_historical else MAX_REQUEST_PIXELS-fresh_pixels))
            if not is_historical:
                fresh_pixels += metadata['width'] * metadata['height']
            nh, nw, height, width = plan_image_grid(metadata['width'], metadata['height'], config)
            h, w = height // config.vision_patch_size, width // config.vision_patch_size
            kinds = image_token_kinds(nh, nw)
            if len(kinds) > image_token_limit:
                raise ValueError('expanded image exceeds processor token envelope' if ordinary
                                 else 'expanded image exceeds qualified token envelope')
            # Deferral is not a cache hit. Scheduler still validates complete
            # physical paired coverage and the actual fresh workload.
            # On sequential-patch profiles (chunked per-segment embeddings),
            # ViT runs strictly one image at a time and P6 drops consumed rows
            # after each segment, so per-image/byte/occurrence/context guards
            # bound residency without a cumulative fresh-patch ceiling.
            if not sequential_patches:
                total_patches += 0 if is_historical else h * w
                if total_patches > MAX_REQUEST_PATCHES:
                    raise ValueError('aggregate image patch budget exceeded')
            # Include all as-yet unexpanded tokens in the lower bound.
            expansion += len(kinds) - 1
            if len(token_ids) + expansion > context:
                raise ValueError('expanded multimodal context exceeds context envelope')
        except Exception as exc:
            raise ValueError(f'invalid image: {exc}') from exc
        encoded[len(expanded)] = data
        spans.append(ImageSpan(len(expanded), len(kinds), metadata['sha256'],
                               (h, w), tuple(kinds), metadata['width'] * metadata['height']))
        expanded.extend([token] * len(kinds))
    if len(expanded) > context:
        raise ValueError('expanded multimodal context exceeds qualified envelope')
    if expanded[-1] == config.image_token_id:
        raise ValueError('held-out terminal must be a text token')
    return MultimodalInput(tuple(expanded), tuple(spans), encoded, config,
                           sequential_pixel_validation=sequential_pixels,
                           sequential_patch_validation=sequential_patches)
