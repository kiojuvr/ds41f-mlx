"""Tests for exact SWA/CED cone Prefix Resume, Cancel-Park, and VisionFeatureCache."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from ds41f_mlx.runtime.multimodal import ImageSpan, VisionFeatureCache
from ds41f_mlx.serving.prefix_resume import (
    CED_EXACT_TRAP_ROWS,
    DonorCompressedGuard,
    ENCODER_CONE,
    GRANULE,
    LEVEL_CONE,
    LEVEL_STRICT,
    MIN_REPLAY,
    cancel_park_checkpoint,
    find_best_prefix_resume,
    plan_invariants_hold,
    plan_prefix_resume,
    prepare_resume_state,
)


def test_cone_geometry_constants():
    assert ENCODER_CONE == 2540
    assert CED_EXACT_TRAP_ROWS == 2541
    assert MIN_REPLAY == 5100


def test_plan_prefix_resume_cone_and_strict_invariants():
    # 32K donor prompt, edited at token 26,000 -> ~23.3K saved, ~8.7K replayed (or ~5.1K if edited at 30K!)
    donor = list(range(32768))
    prompt = donor[:30000] + [999999] * 2768
    p_cone = plan_prefix_resume(prompt, donor, level=LEVEL_CONE, chunk_size=8192)
    assert p_cone.found
    assert p_cone.level == LEVEL_CONE
    assert p_cone.keep_len == (30000 // GRANULE) * GRANULE  # 29952
    assert p_cone.replay_start + ENCODER_CONE <= p_cone.keep_len
    assert p_cone.prompt_len - p_cone.replay_start >= MIN_REPLAY
    assert p_cone.replay_start >= 24000
    assert p_cone.saved_rows == p_cone.replay_start
    assert plan_invariants_hold(p_cone, prompt_len=len(prompt), donor_len=len(donor), lcp=30000, chunk_size=8192)

    p_strict = plan_prefix_resume(prompt, donor, level=LEVEL_STRICT, chunk_size=8192)
    assert p_strict.found
    assert p_strict.level == LEVEL_STRICT
    assert p_strict.replay_start % 8192 == 0
    assert p_strict.first_chunk == 8192
    assert plan_invariants_hold(p_strict, prompt_len=len(prompt), donor_len=len(donor), lcp=30000, chunk_size=8192)
    # Cone level saves strictly more rows than strict chunk-aligned level
    assert p_cone.replay_start > p_strict.replay_start


def test_plan_prefix_resume_rejects_short_lcp_and_image_boundaries():
    donor = list(range(20000))
    # Too short LCP (< ENCODER_CONE + GRANULE) -> no plan
    short_prompt = donor[:2000] + [777] * 18000
    assert not plan_prefix_resume(short_prompt, donor, level=LEVEL_CONE, chunk_size=4096).found

    # Prompt diverges at 16,000, with an image spanning [15900, 16100) crossing keep_len!
    prompt = donor[:16000] + [888] * 6000
    img = [{"start": 15900, "length": 200, "sha256": "abc", "grid": [4, 4]}]
    p_img = plan_prefix_resume(prompt, donor, level=LEVEL_CONE, chunk_size=4096, images=img, donor_images=img)
    if p_img.found:
        assert not (15900 < p_img.keep_len < 16100)
        assert not (15900 < p_img.replay_start < 16100)

    # Mismatched image sha256 inside prefix must reject reuse!
    img_a = [{"start": 1000, "length": 100, "sha256": "aaa", "grid": [2, 2]}]
    img_b = [{"start": 1000, "length": 100, "sha256": "bbb", "grid": [2, 2]}]
    assert not plan_prefix_resume(prompt, donor, level=LEVEL_CONE, chunk_size=4096, images=img_a, donor_images=img_b).found


def test_find_best_prefix_resume_and_donor_compressed_guard():
    # Pure numpy fake mx backend to verify DonorCompressedGuard & prepare_resume_state without Metal!
    class _FakeMX:
        int32 = np.int32

        @staticmethod
        def array(x, dtype=None):
            return np.array(x, dtype=dtype)

        @staticmethod
        def zeros(shape, dtype=None):
            return np.zeros(shape, dtype=dtype)

        @staticmethod
        def concatenate(arrs, axis=0):
            return np.concatenate(arrs, axis=axis)

    class _FakeLayerCache:
        def __init__(self, ratio):
            self.compress_ratio = ratio
            self.cache = [None] * 7
            self.meta_state = ("deepseek_v41", "3", str(ratio))
            self.left_padding = None
            self.lengths = None
            self._ds41_buffers = {2: "stale", 3: "stale", "index_certs": "stale"}

        @classmethod
        def from_state(cls, state, meta_state):
            obj = cls(int(meta_state[2]))
            obj.cache = list(state)
            obj.meta_state = meta_state
            return obj

    class _FakeRing:
        def __init__(self, max_size):
            self.max_size = max_size
            self.offset = 0
            self.keys = None

    donor_tokens = tuple(range(16384))
    target = []
    for layer_idx in range(40):
        ratio = 2 if layer_idx in (2, 8, 14) else (1 if layer_idx == 20 else 0)
        c = _FakeLayerCache(ratio)
        c.cache[0] = np.array([16384], dtype=np.int32)
        c.cache[1] = np.ones((1, 128, 32), dtype=np.uint8)
        if ratio > 0:
            n = 16384 // ratio
            c.cache[2] = np.arange(n * 4, dtype=np.uint8).reshape(1, n, 4) % 251
            c.cache[3] = (np.arange(n * 4, dtype=np.uint8).reshape(1, n, 4) + 7) % 251
        if ratio == 2:
            c.cache[4] = np.zeros((1, 0, 8), dtype=np.float32)
            c.cache[5] = np.zeros((1, 0, 1), dtype=np.float32)
        if layer_idx in (1, 14):
            c.cache[6] = np.array([[16381, 16382, 16383]], dtype=np.int32)
        target.append(c)
    rings = [_FakeRing(128) for _ in range(3)]
    donor_ckpt = SimpleNamespace(tokens=donor_tokens, target=tuple(target), rings=tuple(rings), images=())
    authority = SimpleNamespace(_payloads={"donor0": donor_ckpt})

    prompt = list(donor_tokens[:14000]) + [55555] * 2500
    plan, donor = find_best_prefix_resume(authority, prompt, level=LEVEL_CONE, chunk_size=4096)
    assert plan.found and donor is donor_ckpt

    child_target, child_rings, guard = prepare_resume_state(donor_ckpt, plan, _FakeMX)
    assert len(child_target) == 40
    assert len(child_rings) == 3
    assert int(child_target[0].cache[0][0]) == plan.replay_start
    # Engram history at layer 1 must match donor tokens immediately preceding replay_start!
    expected_hist = list(donor_tokens[plan.replay_start - 3 : plan.replay_start])
    assert child_target[1].cache[6][0].tolist() == expected_hist
    # Simulate replay chunk clobbering slots < keep_len and extending past keep_len
    keep_l2 = plan.keep_len // 2
    orig_kv = np.array(target[2].cache[2][:, :keep_l2])
    tail_kv = np.full((1, 50, 4), 199, dtype=np.uint8)
    child_target[2].cache[2] = np.concatenate([np.zeros((1, keep_l2, 4), dtype=np.uint8), tail_kv], axis=1)
    child_target[2].cache[3] = np.concatenate([np.zeros((1, keep_l2, 4), dtype=np.uint8), tail_kv], axis=1)
    guard.restore_protected(child_target)
    assert np.array_equal(child_target[2].cache[2][:, :keep_l2], orig_kv)
    assert np.array_equal(child_target[2].cache[2][:, keep_l2:], tail_kv)
    assert "index_certs" not in child_target[2]._ds41_buffers


def test_cancel_park_and_vision_feature_cache():
    published = []
    ckpts = SimpleNamespace(publish=lambda c: published.append(c))
    req_ok = SimpleNamespace(prompt_checkpoint="CKPT_OBJ", execution=SimpleNamespace(poisoned=False))
    req_bad = SimpleNamespace(prompt_checkpoint="CKPT_OBJ", execution=SimpleNamespace(poisoned=True))
    assert cancel_park_checkpoint(ckpts, req_ok) is True
    assert published == ["CKPT_OBJ"]
    assert cancel_park_checkpoint(ckpts, req_bad) is False
    assert len(published) == 1

    # VisionFeatureCache LRU & byte budget enforcement
    cache = VisionFeatureCache(max_entries=2, max_bytes=1024)
    s1 = ImageSpan(start=0, length=4, digest=sha256(b"img1").hexdigest(), grid=(2, 2), kinds=(0, 0, 0, 0), source_pixels=64)
    s2 = ImageSpan(start=10, length=4, digest=sha256(b"img2").hexdigest(), grid=(2, 2), kinds=(0, 0, 0, 0), source_pixels=64)
    s3 = ImageSpan(start=20, length=4, digest=sha256(b"img3").hexdigest(), grid=(2, 2), kinds=(0, 0, 0, 0), source_pixels=64)
    a1 = np.zeros((4, 64), dtype=np.uint16)  # 512 bytes
    a2 = np.ones((4, 64), dtype=np.uint16)   # 512 bytes
    a3 = np.full((4, 64), 2, dtype=np.uint16)  # 512 bytes

    assert cache.get(s1) is None
    assert cache.put(s1, a1)
    assert cache.put(s2, a2)
    assert len(cache) == 2 and cache.current_bytes == 1024
    assert cache.get(s1) is a1  # touch s1 so s2 becomes LRU
    assert cache.put(s3, a3)    # evicts s2!
    assert cache.get(s2) is None
    assert cache.get(s1) is a1
    assert cache.get(s3) is a3
    assert cache.hits == 3 and cache.misses == 2
