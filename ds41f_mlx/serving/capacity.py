"""Authoritative production context and ordinary output capability policy.

No tokenizer here: decisions use the actual recipe/multimodal-expanded token IDs.
These are admission/termination ceilings, not physical-memory reservations.
Singleton qualification and standard-off output policy remain separate.
"""
import json
import threading
from pathlib import Path

TEXT_QUALIFIED_ENVELOPE = 1_048_576
ORDINARY_OUTPUT_CEILING = 393_216

_CONFIG_LOCK = threading.RLock()
# Runtime admission verifies this document and requires checkpoint assets to stay
# static while serving. Keep the parsed document per checkpoint path so a loaded
# Runtime does not reopen it on every health/request call.
_CHECKPOINT_CONFIGS: dict[Path, tuple[tuple[int, ...], dict]] = {}
# A loaded Production backend freezes its admitted document: after that point a
# capacity decision never touches the checkpoint filesystem again.
_FROZEN_CONFIGS: set[Path] = set()


def _config_identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def checkpoint_config(checkpoint: Path) -> dict:
    """Parsed ``config.json`` with a last-known-good process cache.

    A changed file is re-read by identity (device/inode/size/mtime/ctime), so a
    replaced checkpoint document is still visible. If a file that was read once
    becomes unreadable or unstattable, the last successfully parsed document is
    used: macOS TCC can revoke a loaded Runtime's access to the external
    checkpoint after the launching app restarts, and a process-lifetime capability
    must not turn every health check and request into a 500. A process that has
    never read the document still fails closed.
    """
    key = Path(checkpoint)
    path = key / 'config.json'
    with _CONFIG_LOCK:
        cached = _CHECKPOINT_CONFIGS.get(key)
        if key in _FROZEN_CONFIGS and cached is not None:
            return cached[1]
    try:
        identity = _config_identity(path)
    except OSError:
        if cached is not None:
            return cached[1]
        raise
    if cached is not None and cached[0] == identity:
        return cached[1]
    try:
        document = json.loads(path.read_text())
    except OSError:
        if cached is not None:
            return cached[1]
        raise
    with _CONFIG_LOCK:
        _CHECKPOINT_CONFIGS[key] = (identity, document)
    return document


def freeze_checkpoint_config(checkpoint: Path) -> dict:
    """Admit the capacity document for the rest of the loaded process.

    Called before the model load. The admitted checkpoint and installed payload
    must stay static while serving, so no later health check or request needs to
    stat or reopen ``config.json``; a TCC/removable-volume revocation therefore
    cannot turn a loaded Runtime into a 500. A process that cannot read the
    document here still fails closed.
    """
    key = Path(checkpoint)
    document = checkpoint_config(key)
    with _CONFIG_LOCK:
        _FROZEN_CONFIGS.add(key)
    return document


def clear_checkpoint_config_cache() -> None:
    """Test/tool hook; serving treats the admitted document as static."""
    with _CONFIG_LOCK:
        _CHECKPOINT_CONFIGS.clear()
        _FROZEN_CONFIGS.clear()


def validate_ordinary_output(maximum):
    if type(maximum) is not int or not 1 <= maximum <= ORDINARY_OUTPUT_CEILING:
        raise ValueError(f'max_tokens must be integer 1..{ORDINARY_OUTPUT_CEILING} (output capability ceiling)')


def validate_ordinary_capacity(prompt, maximum, envelope):
    validate_ordinary_output(maximum)
    if prompt + maximum > envelope:
        raise ValueError(f'prompt + requested output exceeds {envelope:,} total context tokens')
# Bounded JSON ingress headroom for ordinary long text plus generic schemas.
# 32 MiB covers Harness 0.3's default 20 MiB base64 inline-image budget plus
# the text/tool JSON of a qualified context. This byte/resource policy is not a
# token estimate; actual recipe IDs decide.
ORDINARY_BODY_BYTES = 32 * TEXT_QUALIFIED_ENVELOPE


def context_envelope(checkpoint: Path, *, multimodal: bool = False, ordinary: bool = False):
    from ds41f_mlx.runtime.multimodal import MAX_MULTIMODAL_CONTEXT
    config = checkpoint_config(checkpoint)
    model_context = int(config.get('text_config', config)['max_position_embeddings'])
    if multimodal and ordinary:
        return model_context
    qualified = MAX_MULTIMODAL_CONTEXT if multimodal else TEXT_QUALIFIED_ENVELOPE
    return min(model_context, qualified)


def vision_capacity(checkpoint: Path):
    """Ordinary implementation capability; not full-model acceptance evidence."""
    from ds41f_mlx.runtime.multimodal import (
        MAX_IMAGE_BYTES, MAX_PIXELS, MAX_REQUEST_IMAGES,
        MAX_REQUEST_IMAGE_BYTES, MAX_REQUEST_PIXELS, MAX_REQUEST_PATCHES,
    )
    from ds41f_mlx.model_execution.config import ModelConfig
    model_config = ModelConfig.from_dict(checkpoint_config(checkpoint))
    from ds41f_mlx.mtp_identity import historical_patch_discount_profile, image_capability
    capability = image_capability()
    sequential_pixels = capability.sequential_pixels
    sequential_patches = capability.sequential_patches
    return dict(implemented_total_tokens=context_envelope(checkpoint, multimodal=True, ordinary=True),
                output_reservation_required=True, max_images=MAX_REQUEST_IMAGES,
                max_image_bytes=MAX_IMAGE_BYTES, max_image_pixels=MAX_PIXELS,
                max_image_tokens=model_config.vision_max_n_token,
                max_request_image_bytes=MAX_REQUEST_IMAGE_BYTES,
                max_request_pixels=None if sequential_pixels else MAX_REQUEST_PIXELS,
                source_pixel_validation='sequential_per_image' if sequential_pixels else 'aggregate_fresh',
                max_request_patches=None if sequential_patches else MAX_REQUEST_PATCHES,
                patch_workload_validation='chunked_per_segment' if sequential_patches else 'aggregate_fresh',
                vision_embedding_mode='chunked' if sequential_patches else 'eager',
                # An image-count limit cannot bound patch work; publish the
                # fresh-workload budget the refusal codes refer to explicitly.
                fresh_workload_budget=dict(
                    patches=None if sequential_patches else MAX_REQUEST_PATCHES,
                    pixels=None if sequential_pixels else MAX_REQUEST_PIXELS),
                pixel_patch_budget_scope=(
                    'chunked_per_segment_per_image' if (sequential_pixels and sequential_patches)
                    else 'fresh_patches_with_complete_pair' if sequential_pixels
                    else 'fresh_pixels_and_patches_with_complete_pair'),
                historical_discount_qualified=capability.historical_patch_discount,
                historical_patch_discount=dict(numerical_profile=historical_patch_discount_profile(),
                    supported_pair_layout_required=True,
                    complete_historical_coverage_required=True),
                historical_images_require_paired_cache=True,
                expanded_capacity_model_execution='unverified')


def resolve_capacity(prepared, *, checkpoint: Path, automatic: bool = False, ordinary: bool = False):
    envelope = context_envelope(checkpoint, multimodal=prepared.multimodal is not None, ordinary=ordinary)
    prompt = len(prepared.token_ids)
    remaining = envelope - prompt
    requested = prepared.inference_options.max_tokens
    if automatic:
        maximum = min(remaining, ORDINARY_OUTPUT_CEILING) if ordinary else remaining
    elif ordinary:
        # Protocol policy resolves semantics; capacity only enforces the result.
        from .ordinary_admission import resolve_output_budget
        maximum = resolve_output_budget(prepared)
    else:
        maximum = 128 if requested is None else int(requested)  # Non-ordinary behavior.
    if ordinary:
        validate_ordinary_capacity(prompt, maximum, envelope)
    if maximum < 1 or maximum > remaining:
        raise ValueError('context capacity exhausted: actual recipe prompt plus output reservation exceeds qualified total envelope')
    budget = {'envelope_kind': 'multimodal' if prepared.multimodal is not None else 'text',
              'qualified_total_tokens': envelope, 'prompt_tokens': prompt,
              'remaining_tokens': remaining, 'max_tokens': maximum,
              'output_mode': 'auto' if automatic else 'custom',
              'model_output_ceiling': ORDINARY_OUTPUT_CEILING if ordinary else None, 'binding': False}
    if ordinary and prepared.multimodal is not None:
        # Do not label an implemented checkpoint range as model-qualified.
        budget.pop('qualified_total_tokens')
        budget.update(implemented_total_tokens=envelope, expanded_capacity_model_execution='unverified')
    prepared.capacity = budget
    prepared.resolved_max_tokens = maximum
    return budget
