"""W1-3 unit tests: Superseded-First, Branch-Point Protection, and !hit Eviction."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ds41f_mlx.serving.paired_checkpoint import PairedCheckpointAuthority


class _FakeCache:
    compress_ratio = 0
    meta_state = ('deepseek_v41', '3', '0')

    def __init__(self, frontier: int):
        self.cache = [np.array([frontier])] + [np.full((1, 2, 3), i) for i in range(1, 7)]
        self.left_padding = None
        self.lengths = None

    def size(self):
        return int(self.cache[0][0])

    @classmethod
    def from_state(cls, state, meta):
        obj = cls(0)
        obj.cache = list(state)
        return obj


class _FakeRing:
    def __init__(self, capacity: int = 128):
        self.max_size = capacity
        self.offset = 0
        self.keys = None


def _make_pair(tokens: list[int]):
    C = len(tokens)
    target = [_FakeCache(C) for _ in range(40)]
    rings = []
    for _ in range(3):
        r = _FakeRing(128)
        r.offset = C
        r.keys = np.zeros((1, 1, min(C, 128), 1), dtype=np.int64)
        rings.append(r)
    return target, rings, tokens


_MX = SimpleNamespace(eval=lambda *arrays: None)


def _publish(auth: PairedCheckpointAuthority, tokens: list[int], *, images=()):
    cp = auth.capture(*_make_pair(tokens), images=images)
    auth.publish(cp)
    return cp


def test_w1_3_superseded_linear_turns_evicted_before_other_active_conversation():
    pytest.importorskip("omlx")
    auth = PairedCheckpointAuthority("ident-lin", _MX, retained_checkpoints=3, context_tokens=2048)

    # Active Conversation B (resumed once -> hit_count == 1)
    conv_b = [9000 + i for i in range(100)]
    _publish(auth, conv_b)
    assert auth.acquire(conv_b + [1, 2]) is not None

    # Linear Conversation A turns: T1 (len 100) -> T2 (len 140)
    conv_a = [1000 + i for i in range(260)]
    _publish(auth, conv_a[:100])
    _publish(auth, conv_a[:140])
    assert len(auth._payloads) == 3

    # Turn T3 (len 180) arrives: T1 (len 100) is superseded by T2/T3, so T1 goes first; Conv B survives!
    _publish(auth, conv_a[:180])
    assert auth.eviction_stats["superseded"] == 1
    assert auth.acquire(conv_b + [3, 4]) is not None
    assert auth.acquire(conv_a[:180] + [5, 6])[2] == conv_a[:180]

    # Turn T4 (len 220) arrives: T2 (len 140) is superseded -> evicted next; Conv B STILL survives!
    _publish(auth, conv_a[:220])
    assert auth.eviction_stats["superseded"] == 2
    assert auth.acquire(conv_b + [7, 8]) is not None
    assert auth.acquire(conv_a[:220] + [9, 10])[2] == conv_a[:220]
    assert len(auth._payloads) == 3


def test_w1_3_one_off_unhit_prompts_cannot_evict_resumed_active_sessions():
    pytest.importorskip("omlx")
    auth = PairedCheckpointAuthority(
        "ident-unhit", _MX, retained_checkpoints=4, context_tokens=2048, tail_index_limit=4
    )

    # Two active sessions A and B, each resumed at least once (hit_count >= 1)
    sess_a = [1000 + i for i in range(120)]
    sess_b = [2000 + i for i in range(120)]
    _publish(auth, sess_a)
    _publish(auth, sess_b)
    assert auth.acquire(sess_a + [1, 2]) is not None
    assert auth.acquire(sess_b + [1, 2]) is not None

    # Flood with 20 distinct one-off utility/summary prompts (never resumed -> hit_count == 0)
    for k in range(20):
        util_prompt = [50000 + k * 200 + i for i in range(60)]
        _publish(auth, util_prompt)

    # Both active sessions MUST still be warm in cache!
    assert auth.eviction_stats["unhit"] == 18
    assert auth.eviction_stats["lru"] == 0
    assert auth.acquire(sess_a + [3, 4])[2] == sess_a
    assert auth.acquire(sess_b + [3, 4])[2] == sess_b
    assert len(auth._payloads) == 4


def test_w1_3_branch_point_protected_from_superseded_eviction():
    pytest.importorskip("omlx")
    auth = PairedCheckpointAuthority("ident-branch", _MX, retained_checkpoints=4, context_tokens=2048)

    # Shared system prompt S (len 100), resumed by two diverging branches
    shared = [100 + i for i in range(100)]
    _publish(auth, shared)

    # Branch 1 extends S with [1000..1039] and hits S
    branch_1 = shared + [1000 + i for i in range(40)]
    assert auth.acquire(branch_1 + [1, 2])[2] == shared
    _publish(auth, branch_1)

    # Branch 2 extends S with [2000..2039] and ALSO hits S (diverging continuation!)
    branch_2 = shared + [2000 + i for i in range(40)]
    assert auth.acquire(branch_2 + [1, 2])[2] == shared
    _publish(auth, branch_2)

    # Unrelated one-off prompt U (never hit) fills slot 4
    one_off = [8000 + i for i in range(50)]
    _publish(auth, one_off)
    assert len(auth._payloads) == 4

    # New unrelated prompt arrives: S is a shared branch point (hit=2), so it MUST NOT
    # be evicted as superseded; one of the unhit entries is evicted instead!
    extra = [9000 + i for i in range(50)]
    _publish(auth, extra)

    assert auth.eviction_stats["superseded"] == 0
    assert auth.eviction_stats["unhit"] == 1
    # S is still directly retrievable for a third branch!
    branch_3 = shared + [3000 + i for i in range(10)]
    assert auth.acquire(branch_3)[2] == shared


def test_w1_3_pinned_superseded_block_never_evicted_and_image_mismatch_not_superseded():
    pytest.importorskip("omlx")
    auth = PairedCheckpointAuthority("ident-pin-img", _MX, retained_checkpoints=2, context_tokens=2048)

    # 1. Pinned block cannot be evicted even when superseded by incoming checkpoint
    base = [10 + i for i in range(100)]
    _publish(auth, base)
    lease = auth.retain(base)
    other = [5000 + i for i in range(100)]
    _publish(auth, other)

    longer = base + [900 + i for i in range(40)]
    _publish(auth, longer)
    # Pinned `base` MUST survive; `other` was evicted instead
    assert auth.acquire_retained(lease, base + [1, 2])[2] == base
    assert auth.acquire(other + [1, 2]) is None
    auth.release(lease)
    auth.clear()

    # Metadata maps cleared cleanly
    assert not auth._payloads
    assert not auth._hit_counts
    assert not auth._first_continuations
    assert not auth._branched_keys

    # 2. Image identity mismatch: same tokens with different image sha256 is NOT an extension!
    img_a = [dict(start=10, length=20, sha256="apple", grid=[2, 2])]
    img_b = [dict(start=10, length=20, sha256="banana", grid=[2, 2])]
    _publish(auth, base, images=img_a)
    assert auth.acquire(base + [1, 2], images=img_a) is not None  # hit=1
    _publish(auth, other)  # hit=0
    # Incoming has same token prefix as `base` but DIFFERENT image sha256 -> must NOT supersede `base`!
    _publish(auth, longer, images=img_b)
    assert auth.eviction_stats["superseded"] == 0
    assert auth.acquire(base + [3, 4], images=img_a)[2] == base
    assert set(auth._hit_counts).issubset(set(auth._payloads))
    assert set(auth._first_continuations).issubset(set(auth._payloads))
    assert auth._branched_keys.issubset(set(auth._payloads))


def test_w1_3_prompt_end_and_hit_multi_turn_root_survive_stale_unhit_eviction():
    """Regression test for live benchmark patterns:
    1) A `prime` request publishing (`prompt_end`, `finish_end`) at full capacity must
       evict older stale unhit entries rather than its own `prompt_end` checkpoint.
    2) A recently-hit multi-turn root (e.g., 128K cold seed hit by warm_r1) must not
       be evicted ahead of older unhit entries when r1 publishes its follow-up checkpoints.
    """
    pytest.importorskip("omlx")
    from ds41f_mlx.serving.paired_checkpoint import PrefixProvenance

    auth = PairedCheckpointAuthority(
        "ident-bench-reg", _MX, retained_checkpoints=4, context_tokens=2048, tail_index_limit=4
    )
    stale_1 = [7000 + i for i in range(60)]
    stale_2 = [8000 + i for i in range(60)]
    _publish(auth, stale_1)
    _publish(auth, stale_2)

    # 1. Prime publishes prompt_end (len 80) then finish_end (len 96) at capacity
    prime_prompt = [3000 + i for i in range(80)]
    prime_final = prime_prompt + [4000 + i for i in range(16)]
    auth.publish(auth.capture(*_make_pair(prime_prompt), provenance=PrefixProvenance(kind="prompt_end")))
    auth.publish(auth.capture(*_make_pair(prime_final), provenance=PrefixProvenance(kind="finish_end")))
    # Both prime_prompt and prime_final must still be warm (stale entries evicted instead!)
    assert auth.acquire(prime_prompt + [1, 2])[2] == prime_prompt

    # 2. Seed root (128K-like) gets hit by r1, which publishes r1_prompt + r1_final
    seed = [5000 + i for i in range(100)]
    auth.publish(auth.capture(*_make_pair(seed), provenance=PrefixProvenance(kind="finish_end")))
    assert auth.acquire(seed + [10, 11, 12])[2] == seed  # hit_count == 1
    r1_prompt = seed + [10, 11, 12]
    r1_final = r1_prompt + [20, 21, 22, 23]
    auth.publish(auth.capture(*_make_pair(r1_prompt), provenance=PrefixProvenance(kind="prompt_end")))
    auth.publish(auth.capture(*_make_pair(r1_final), provenance=PrefixProvenance(kind="finish_end")))

    # Seed MUST still be retrievable for warm_r2 and warm_r3!
    assert auth.acquire(seed + [99, 98, 97])[2] == seed
