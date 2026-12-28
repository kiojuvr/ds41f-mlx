"""Expanded ordinary admission only; no full-checkpoint execution claim."""
import json
from types import SimpleNamespace as NS

import pytest

from ds41f_mlx.runtime import multimodal as mm
from ds41f_mlx.serving.capacity import resolve_capacity, context_envelope, vision_capacity
from test_metadata_first_vision import prepare, source, forbidden
from ds41f_mlx.model_execution import processing


def test_expansion_and_off_contract(monkeypatch):
    monkeypatch.setattr(processing, 'image_patch_array', forbidden)
    sources = [source()] * 6
    inp = prepare(sources, ordinary=True, prefix=8200)
    assert len(inp.spans) == 6 and len(inp.token_ids) > 8192
    with pytest.raises(ValueError, match='count'):
        prepare(sources)
    with pytest.raises(ValueError, match='context'):
        prepare([source()], prefix=8200)
    with pytest.raises(ValueError, match='intersects'):
        inp.validate_prefix(inp.spans[4].start + 1, inp.identities()[:4])
    changed = inp.identities()[:4]
    changed[2]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='identity'):
        inp.validate_prefix(inp.spans[4].start, changed)


@pytest.mark.parametrize('budget,limit,reason', [
    ('MAX_REQUEST_IMAGE_BYTES', 1, 'byte budget'),
    ('MAX_REQUEST_PATCHES', 1, 'patch budget'),
])
def test_aggregate_preparation_rejection(monkeypatch, budget, limit, reason):
    if budget == 'MAX_REQUEST_PATCHES':
        monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                            lambda: 'flash-original-woa-v1')
    monkeypatch.setattr(mm, budget, limit)
    monkeypatch.setattr(processing, 'image_patch_array', forbidden)
    with pytest.raises(ValueError, match=reason):
        prepare([source(), source()], ordinary=True)


def test_actual_aggregate_pixel_and_patch_budgets(monkeypatch):
    monkeypatch.setattr(processing, 'image_patch_array', forbidden)
    # Cumulative source pixels and patches are not concurrent residency under
    # sequential per-image decode + chunked per-segment Vision embeddings.
    inp = prepare([source(size=(2048, 2048))] * 4 + [source(size=(512, 512))], ordinary=True)
    assert sum(s.source_pixels for s in inp.spans) > mm.MAX_REQUEST_PIXELS
    assert sum(s.grid[0]*s.grid[1] for s in inp.spans) <= mm.MAX_REQUEST_PATCHES
    assert inp.sequential_pixel_validation and inp.sequential_patch_validation
    inp.validate_workload(0)
    inp.release_sources()
    five_large = prepare([source(size=(2048, 2048))] * 5, ordinary=True)
    assert sum(s.grid[0]*s.grid[1] for s in five_large.spans) > mm.MAX_REQUEST_PATCHES
    five_large.validate_workload(0)
    five_large.release_sources()
    thirty_small = prepare([source(size=(1, 1))] * 30, ordinary=True)
    assert sum(s.grid[0]*s.grid[1] for s in thirty_small.spans) > mm.MAX_REQUEST_PATCHES
    thirty_small.validate_workload(0)
    thirty_small.release_sources()
    # Original Flash retains the aggregate pixel and patch ceilings.
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-original-woa-v1')
    with pytest.raises(ValueError, match='aggregate decoded pixel budget'):
        prepare([source(size=(2048, 2048))] * 5, ordinary=True)
    with pytest.raises(ValueError, match='aggregate image patch budget'):
        prepare([source(size=(1, 1))] * 30, ordinary=True)


def test_preparation_checkpoint_bound_before_patches(monkeypatch):
    from ds41f_mlx.model_execution.config import ModelConfig
    monkeypatch.setattr(processing, 'image_patch_array', forbidden)
    config = ModelConfig(vision_n_layers=1, max_seq_len=100)
    with pytest.raises(ValueError, match='context envelope'):
        mm.prepare_multimodal([7, config.image_token_id, 8, 9], [source()], config, ordinary=True)


def test_actual_expansion_output_checkpoint_and_text_limits(tmp_path):
    inp = prepare([source()] * 6, ordinary=True, prefix=8200)
    prompt = len(inp.token_ids)
    (tmp_path/'config.json').write_text(json.dumps({'max_position_embeddings': prompt+32}))
    request = NS(token_ids=inp.token_ids, multimodal=inp, inference_options=NS(max_tokens=32))
    request.conversation_request = NS(resolve_max_tokens=lambda *_: request.inference_options.max_tokens)
    budget = resolve_capacity(request, checkpoint=tmp_path, ordinary=True)
    assert budget['implemented_total_tokens'] == prompt+32
    assert 'qualified_total_tokens' not in budget
    assert budget['expanded_capacity_model_execution'] == 'unverified'
    request.inference_options.max_tokens = 33
    with pytest.raises(ValueError, match='requested output exceeds'):
        resolve_capacity(request, checkpoint=tmp_path, ordinary=True)
    assert resolve_capacity(request, checkpoint=tmp_path, ordinary=True, automatic=True)['max_tokens'] == 32
    (tmp_path/'config.json').write_text(json.dumps({'max_position_embeddings': prompt-1}))
    with pytest.raises(ValueError):
        resolve_capacity(request, checkpoint=tmp_path, ordinary=True, automatic=True)
    (tmp_path/'config.json').write_text(json.dumps({'max_position_embeddings': 2_097_152}))
    assert context_envelope(tmp_path) == 1_048_576
    assert context_envelope(tmp_path, multimodal=True) == 8192
    assert context_envelope(tmp_path, multimodal=True, ordinary=True) == 2_097_152
    capability = vision_capacity(tmp_path)
    assert capability['max_images'] == 600
    assert capability['pixel_patch_budget_scope'] == 'chunked_per_segment_per_image'
    assert capability['max_request_pixels'] is None
    assert capability['source_pixel_validation'] == 'sequential_per_image'
    assert capability['max_request_patches'] is None
    assert capability['patch_workload_validation'] == 'chunked_per_segment'
    assert capability['vision_embedding_mode'] == 'chunked'
    assert capability['fresh_workload_budget'] == {'patches': None, 'pixels': None}
    assert capability['historical_discount_qualified'] is True
    assert capability['historical_patch_discount']['supported_pair_layout_required'] is True
    assert capability['historical_patch_discount']['complete_historical_coverage_required'] is True
    assert 'max_projected_pair_bytes' not in capability['historical_patch_discount']
    assert capability['expanded_capacity_model_execution'] == 'unverified'


def test_image_capability_is_registered_per_variant():
    from ds41f_mlx.mtp_identity import VARIANTS, image_capability
    for variant in VARIANTS.values():
        assert image_capability(variant.numerics) is variant.vision
    flash = image_capability(VARIANTS['flash'].numerics)
    assert (flash.sequential_pixels is False and flash.historical_patch_discount is False
            and flash.sequential_patches is False)
    ten17 = image_capability(VARIANTS['flash-1017'].numerics)
    assert (ten17.sequential_pixels is True and ten17.historical_patch_discount is True
            and ten17.sequential_patches is True)
    twelve14 = image_capability(VARIANTS['flash-1214'].numerics)
    assert (twelve14.sequential_pixels is True and twelve14.historical_patch_discount is True
            and twelve14.sequential_patches is True)
    # A profile that no variant registers must not inherit another's policy.
    with pytest.raises(ValueError, match='unadmitted numerical profile'):
        image_capability('future-profile')


def test_flash_variant_keeps_aggregate_pixel_validation(monkeypatch):
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-original-woa-v1')
    monkeypatch.setattr(processing, 'image_patch_array', forbidden)
    with pytest.raises(ValueError, match='aggregate decoded pixel budget'):
        prepare([source(size=(2048, 2048))] * 4 + [source(size=(512, 512))], ordinary=True)


def test_flash_variant_advertises_aggregate_capacity(monkeypatch, tmp_path):
    monkeypatch.setattr('ds41f_mlx.execution_identity.numerical_profile',
                        lambda: 'flash-original-woa-v1')
    (tmp_path/'config.json').write_text(json.dumps({'max_position_embeddings': 1_048_576}))
    capability = vision_capacity(tmp_path)
    assert capability['max_request_pixels'] == mm.MAX_REQUEST_PIXELS
    assert capability['source_pixel_validation'] == 'aggregate_fresh'
    assert capability['max_request_patches'] == mm.MAX_REQUEST_PATCHES
    assert capability['patch_workload_validation'] == 'aggregate_fresh'
    assert capability['vision_embedding_mode'] == 'eager'
    assert capability['fresh_workload_budget'] == {
        'patches': mm.MAX_REQUEST_PATCHES,
        'pixels': mm.MAX_REQUEST_PIXELS,
    }
    assert capability['pixel_patch_budget_scope'] == 'fresh_pixels_and_patches_with_complete_pair'
    assert capability['historical_discount_qualified'] is False
