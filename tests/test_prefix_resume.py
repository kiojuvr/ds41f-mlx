"""Tests for exact SWA/CED cone Prefix Resume, Cancel-Park, and VisionFeatureCache."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from ds41f_mlx.prefill_fp8_mlx.p6_append import P6AppendPlanner
from ds41f_mlx.runtime.multimodal import ImageSpan, VisionFeatureCache
from ds41f_mlx.serving.paired_checkpoint import PrefixProvenance
from ds41f_mlx.serving.prefix_resume import (
    CED_EXACT_TRAP_ROWS,
    DEFAULT_CHUNK_SIZE,
    DonorCompressedGuard,
    ENCODER_CONE,
    GRANULE,
    LEVEL_CONE,
    LEVEL_OFF,
    LEVEL_STRICT,
    MIN_CONE_FIRST_CHUNK,
    MIN_REPLAY,
    advance_provenance_for_plan,
    cancel_park_checkpoint,
    configured_prefix_resume_level,
    find_best_prefix_resume,
    freeze_provenance,
    plan_invariants_hold,
    plan_prefix_resume,
    prepare_resume_state,
    provenance_for_cold,
    provenance_for_exact_restore,
    provenance_for_resume,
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


def test_configured_prefix_resume_level_and_p_prefill_bounds():
    assert DEFAULT_CHUNK_SIZE == 8192
    assert MIN_CONE_FIRST_CHUNK == 2048
    assert configured_prefix_resume_level("") == LEVEL_STRICT
    assert configured_prefix_resume_level("strict") == LEVEL_STRICT
    assert configured_prefix_resume_level("cone") == LEVEL_CONE
    assert configured_prefix_resume_level("off") == LEVEL_OFF
    assert configured_prefix_resume_level("0") == LEVEL_OFF
    assert configured_prefix_resume_level("bogus") == LEVEL_OFF

    # chunk_size < ENCODER_CONE + GRANULE must be rejected cleanly
    donor = list(range(20000))
    prompt = donor[:15000] + [111] * 5000
    assert not plan_prefix_resume(prompt, donor, level=LEVEL_CONE, chunk_size=2048).found
    assert not plan_prefix_resume(prompt, donor, level=LEVEL_STRICT, chunk_size=2048).found

    # P_prefill = len(prompt) - 2 invariant: keep_len never exceeds P - 2
    p_exact_36k = list(range(36864))
    p_edit = p_exact_36k[:36863] + [999999]
    pl = plan_prefix_resume(p_edit, p_exact_36k, level=LEVEL_CONE, chunk_size=8192)
    assert pl.found
    assert pl.keep_len <= len(p_edit) - 2
    assert (len(p_edit) - 2) - pl.replay_start >= MIN_REPLAY
    assert pl.first_chunk >= MIN_CONE_FIRST_CHUNK


def test_prefix_provenance_transitions_and_fail_closed_gates():
    planner = P6AppendPlanner()

    # 1. Cold 36K prompt: P=36864, P_prefill=36862, tap_start=36734
    prov = provenance_for_cold()
    prov = advance_provenance_for_plan(prov, planner.plan(C=0, T=36734), prompt_prefill_end=36862)
    assert prov.strict_end == 32768
    assert prov.strict_frozen is True
    assert prov.relaxed_end == 36734
    # Tap tail [36734, 36862) (128 rows < 2048) never advances strict_end or relaxed_end
    prov = advance_provenance_for_plan(prov, planner.plan(C=36734, T=36862), prompt_prefill_end=36862)
    assert prov.strict_end == 32768 and prov.relaxed_end == 36734
    p_prompt = freeze_provenance(prov, kind="prompt_end")
    p_finish = freeze_provenance(prov, kind="finish_end")
    assert p_prompt.kind == "prompt_end" and p_finish.kind == "finish_end"
    assert p_finish.strict_end == 32768 and p_finish.relaxed_end == 36734

    # 2. Both prompt_end and finish_end qualify as LEVEL_STRICT donors for 36K edited prompt
    donor36 = list(range(36864))
    edited36 = donor36[:34000] + [777] * 2864
    for dp in (p_prompt, p_finish):
        pl = plan_prefix_resume(edited36, donor36, level=LEVEL_STRICT, chunk_size=8192, donor_provenance=dp)
        assert pl.found and pl.level == LEVEL_STRICT
        assert pl.replay_start == 24576 and pl.keep_len == 32768 and pl.first_chunk == 8192
        assert pl.saved_rows == 24576

    # 3. Fail-closed default PrefixProvenance() (strict_end=0, relaxed_end=0) rejects reuse
    unknown = PrefixProvenance()
    assert not plan_prefix_resume(edited36, donor36, level=LEVEL_STRICT, donor_provenance=unknown).found
    assert not plan_prefix_resume(edited36, donor36, level=LEVEL_CONE, donor_provenance=unknown).found

    # 4. Chained LEVEL_STRICT resume extends strict_end on a longer 44K follow-up prompt
    edited44 = donor36[:34000] + [888] * 11056  # P=45056, P_prefill=45054, tap=44926
    pl44 = plan_prefix_resume(edited44, donor36, level=LEVEL_STRICT, donor_provenance=p_finish)
    assert pl44.found and pl44.replay_start == 24576 and pl44.keep_len == 32768
    rprov = provenance_for_resume(p_finish, pl44)
    assert rprov.strict_end == 32768 and rprov.strict_frozen is False
    rprov = advance_provenance_for_plan(rprov, planner.plan(C=24576, T=32768), prompt_prefill_end=45054)
    rprov = advance_provenance_for_plan(rprov, planner.plan(C=32768, T=44926), prompt_prefill_end=45054)
    assert rprov.strict_end == 40960 and rprov.relaxed_end == 43008 and rprov.strict_frozen is True

    # 5. LEVEL_CONE resume freezes strict_end = 0 (never falsely qualifies future LEVEL_STRICT)
    pl_cone = plan_prefix_resume(edited36, donor36, level=LEVEL_CONE, donor_provenance=p_finish)
    assert pl_cone.found and pl_cone.level == LEVEL_CONE
    cprov = provenance_for_resume(p_finish, pl_cone)
    assert cprov.strict_end == 0 and cprov.strict_frozen is True and cprov.relaxed_end == pl_cone.keep_len

    # 6. Mixed-provenance negative control: 24K cold -> exact hit continuation +12K across tap-tail gap
    prov24 = advance_provenance_for_plan(provenance_for_cold(), planner.plan(C=0, T=24446), prompt_prefill_end=24574)
    assert prov24.strict_end == 16384 and prov24.relaxed_end == 24446 and prov24.strict_frozen is True
    p24_done = freeze_provenance(prov24, kind="prompt_end")
    cont_prov = provenance_for_exact_restore(p24_done, frontier=24574)
    cont_prov = advance_provenance_for_plan(cont_prov, planner.plan(C=24574, T=36734), prompt_prefill_end=36862)
    # Gap [24446, 24574) prevents strict_end AND relaxed_end from crossing the tap-tail boundary!
    assert cont_prov.strict_end == 16384
    assert cont_prov.relaxed_end == 24446
    # Therefore LEVEL_STRICT cannot jump to s=24576 across the discontinuity (falls back to s=8192!)
    pl_mixed = plan_prefix_resume(edited36, donor36, level=LEVEL_STRICT, donor_provenance=cont_prov)
    assert pl_mixed.found and pl_mixed.replay_start == 8192 and pl_mixed.keep_len == 16384


def test_prepare_resume_state_real_mlx_compressed_engram_and_guard_lifecycle():
    mx = pytest.importorskip("mlx.core")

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

    donor_tokens = tuple(range(36864))
    target = []
    for layer_idx in range(40):
        ratio = 2 if layer_idx in (2, 8, 14) else (1 if layer_idx == 20 else 0)
        c = _FakeLayerCache(ratio)
        c.cache[0] = mx.array([36864], dtype=mx.int32)
        c.cache[1] = mx.ones((1, 128, 32), dtype=mx.uint8)
        if ratio > 0:
            n = 36864 // ratio
            c.cache[2] = mx.zeros((1, n, 4), dtype=mx.uint8)
            c.cache[3] = mx.ones((1, n, 4), dtype=mx.uint8)
        if ratio == 2:
            c.cache[4] = mx.zeros((1, 0, 8), dtype=mx.float32)
            c.cache[5] = mx.zeros((1, 0, 1), dtype=mx.float32)
        # Deliberately put a numpy int64 array on layer 0 slot 6 (reproduces Bug #4!)
        c.cache[6] = np.array([[10, 11]], dtype=np.int64) if layer_idx == 0 else np.zeros((1, 0), dtype=np.int64)
        target.append(c)
    rings = [_FakeRing(128) for _ in range(3)]
    prov = PrefixProvenance(kind="prompt_end", strict_end=32768, strict_chunk=8192, strict_frozen=True, relaxed_end=36734)
    # Place an image ending at 24575 to verify image masking (-1) in Engram history
    donor_ckpt = SimpleNamespace(
        tokens=donor_tokens,
        target=tuple(target),
        rings=tuple(rings),
        images=({"start": 24570, "length": 5, "sha256": "img", "grid": [2, 2]},),
        provenance=prov,
    )
    prompt = list(donor_tokens[:34000]) + [55555] * 2864
    plan = plan_prefix_resume(prompt, donor_tokens, level=LEVEL_STRICT, donor_provenance=prov, images=donor_ckpt.images, donor_images=donor_ckpt.images)
    assert plan.found and plan.replay_start == 24576

    token_map = np.arange(100000, dtype=np.int64) + 500000
    fake_hasher = SimpleNamespace(config=SimpleNamespace(engram_max_ngram_size=3), token_map=token_map)
    child_target, child_rings, guard = prepare_resume_state(donor_ckpt, plan, mx, hasher=fake_hasher, attach_guard=True)

    # Layer 0 has compressed Engram IDs as mx.int64 with position 24574 masked to -1 (image [24570, 24575))
    assert child_target[0].cache[6].dtype == mx.int64
    assert child_target[0].cache[6].tolist() == [[-1, 524575]]
    # Layers 1..39 have empty (1, 0) mx.int64 slot 6
    assert child_target[1].cache[6].dtype == mx.int64 and child_target[1].cache[6].shape == (1, 0)
    assert child_target[14].cache[6].dtype == mx.int64 and child_target[14].cache[6].shape == (1, 0)
    # Write-time redirect guards attached on {2, 8, 14, 20} and detached cleanly
    for idx in (2, 8, 14, 20):
        g = getattr(child_target[idx], "_ds41_resume_guard", None)
        assert g is not None and g[0] == 32768 and g[1] == (32768 // (2 if idx != 20 else 1))
    guard.detach(child_target)
    for c in child_target:
        assert not hasattr(c, "_ds41_resume_guard")


def test_production_scheduler_prefix_resume_admission_boundaries(monkeypatch):
    """Verify ProductionScheduler activates Prefix Resume ONLY on stateless text misses."""
    from collections import deque
    from ds41f_mlx.serving.internal_mtp import QualificationSession
    from ds41f_mlx.serving.production_mtp import ProductionScheduler

    def _make_sched(acquire_resume_fn):
        sched = object.__new__(ProductionScheduler)
        sched.running = {}
        sched.waiting = deque()
        sched.requests = {}
        sched.request_id_to_uid = {}
        sched.uid_to_request_id = {}
        sched.session_leases = {}
        sched.batch_generator = None
        sched.total_prompt_tokens = 0
        sched._pending_cache_clear = False
        sched.checkpoints = SimpleNamespace(
            acquire=lambda *a, **k: None,
            acquire_retained=lambda *a, **k: None,
            acquire_prefix_resume=acquire_resume_fn,
            last_restored_provenance=None,
        )
        started = []

        def fake_start(rec, prepared, tok, trace, **kw):
            started.append((rec, dict(trace)))
            raise RuntimeError("stop-after-admission")

        sched.backend = SimpleNamespace(
            _model=SimpleNamespace(language_model=SimpleNamespace(_hasher=None)),
            _start=fake_start,
            _retire=lambda rec: None,
            fatal_error=None,
            telemetry=None,
        )
        sched._retire = lambda req, error=None, cancelled=False: None
        return sched, started

    def _make_req(*, logical=None, multimodal=None):
        tokens = list(range(36864))
        return SimpleNamespace(
            request_id="req1",
            prompt_token_ids=tokens,
            image_identities=(),
            required_image_frontier=0,
            logical_session=logical,
            prepared=SimpleNamespace(token_ids=tokens, multimodal=multimodal, protocol="chat_completions"),
            recipe_tokenizer=None,
            execution=QualificationSession("req1"),
            trace={},
            native_started=False,
            cached_tokens=0,
            remaining_tokens=(),
            prompt_checkpoint=None,
        )

    plan = plan_prefix_resume(
        list(range(34000)) + [999] * 2864,
        list(range(36864)),
        level=LEVEL_STRICT,
        donor_provenance=PrefixProvenance(kind="finish_end", strict_end=32768, strict_chunk=8192, strict_frozen=True, relaxed_end=36734),
    )
    donor = SimpleNamespace(provenance=PrefixProvenance(kind="finish_end", strict_end=32768, strict_chunk=8192, strict_frozen=True, relaxed_end=36734))

    # 1. Stateless text miss -> Prefix Resume activates, cached_tokens remains 0, trace populated
    calls = []
    monkeypatch.setenv("DS41F_PREFIX_RESUME", "strict")
    sched, started = _make_sched(lambda *a, **k: (calls.append(k), (plan, donor, ["C"], ["R"], "G"))[1])
    sched.waiting.append(_make_req())
    sched._schedule_waiting()
    assert len(calls) == 1 and calls[0]["level"] == LEVEL_STRICT
    assert len(started) == 1
    rec, tr = started[0]
    assert tr["cached_tokens"] == 0
    assert tr["prefix_resume_level"] == LEVEL_STRICT
    assert tr["prefix_resume_replay_start"] == 24576
    assert tr["prefix_resume_saved_rows"] == 24576
    assert tr["prefix_resume_donor_kind"] == "finish_end"
    assert len(rec.canonical) == 24576 and rec.resume_plan is plan and rec.resume_guard == "G"

    # 2. DS41F_PREFIX_RESUME=off -> skipped
    calls.clear()
    monkeypatch.setenv("DS41F_PREFIX_RESUME", "off")
    sched, started = _make_sched(lambda *a, **k: calls.append(k))
    sched.waiting.append(_make_req())
    sched._schedule_waiting()
    assert len(calls) == 0 and "prefix_resume_level" not in started[0][1]

    # 3. logical_session (ProductionSessions) -> NEVER invoked even when enabled
    calls.clear()
    monkeypatch.setenv("DS41F_PREFIX_RESUME", "strict")
    sched, started = _make_sched(lambda *a, **k: calls.append(k))
    sched.waiting.append(_make_req(logical=SimpleNamespace(session_id="s1", canonical=())))
    sched._schedule_waiting()
    assert len(calls) == 0

    # 4. Vision multimodal request -> NEVER invoked even when enabled
    calls.clear()
    mm = SimpleNamespace(
        spans=(),
        validate_prefix=lambda *a: None,
        validate_workload=lambda *a: None,
        validate_sources=lambda *a: None,
        release_sources=lambda: None,
    )
    sched, started = _make_sched(lambda *a, **k: calls.append(k))
    sched.waiting.append(_make_req(multimodal=mm))
    sched._schedule_waiting()
    assert len(calls) == 0
