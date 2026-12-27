"""Immutable paired state authority, indexed/evicted by pinned oMLX PagedCache.

There is no independent lookup, LRU, or conversation rewind here. Within the
qualified context envelope every extendable checkpoint is an upstream root tail.
The payload is memory-only: losing either owner is a miss, never unprimed MTP.
"""
from collections import OrderedDict
from dataclasses import dataclass
from copy import deepcopy
from typing import Any
from time import perf_counter

from ds41f_mlx.capacity_rejection import (
    LEASE_UNAVAILABLE, NO_CANDIDATE, PAYLOAD_UNAVAILABLE, REFUSED, RESTORED,
    RESTORE_FAILED, RETAINED_LEASE_UNAVAILABLE, RETAINED_PAYLOAD_UNAVAILABLE,
    RETAINED_RESTORE_FAILED,
)
from .capacity import TEXT_QUALIFIED_ENVELOPE


def _copy(value, mx):
    if value is None:
        return None
    copier = getattr(value, 'copy', None)
    # Pinned MLX arrays are functional values (setitem replaces the array
    # graph); mx.array is the upstream snapshot primitive on MLX 0.32.2.
    return copier() if copier is not None else mx.array(value)


def _copy_if_mutable(value):
    if value is None:
        return None
    copier = getattr(value, 'copy', None)
    return copier() if copier is not None else value


def pair_bytes(checkpoint):
    return sum(v.nbytes for layer in checkpoint.target
               for v in (*layer.cache, layer.left_padding, layer.lengths) if v is not None) + sum(
                   r.keys.nbytes for r in checkpoint.rings if r.keys is not None)


def projected_pair_bytes(checkpoint, end):
    """Validate the supported layout and project logical bytes, not allocations.

    Uses actual packed row strides, not tokens-as-memory or image equivalents.
    Absent shared slots stay absent. Source compressor tails must have typed
    arrays (even at zero length). No memory admission ceiling is implied.
    """
    total = 0
    for layer in checkpoint.target:
        ratio = layer.compress_ratio
        if ratio not in (0, 1, 2) or len(checkpoint.tokens) < 128:
            raise ValueError('unqualified paired compression layout')
        for i, value in enumerate(layer.cache):
            if value is None:
                if i in (4, 5) and ratio > 1 and layer.cache[2] is not None:
                    raise ValueError('unqualified compressor tail layout')
                continue
            if i in (1, 2, 3, 4, 5):
                if value.ndim != 3 or value.shape[0] != 1:
                    raise ValueError('unqualified paired array layout')
                # Pinned window/rings are 128 rows. Compressed slots are
                # cumulative; allow a full extra row for block rounding.
                if i in (2, 3) and value.shape[1] == 0:
                    # Pinned shared layers carry typed empty placeholders; with
                    # C >= 128 every cumulative source is already nonempty.
                    rows = 0
                else:
                    rows = (128 if i == 1 else (end // ratio + 1 if i in (2, 3) and ratio else ratio))
                row_bytes = value.shape[2] * value.itemsize
                total += max(value.nbytes, rows * row_bytes)
            else:
                total += value.nbytes
        total += sum(v.nbytes for v in (layer.left_padding, layer.lengths) if v is not None)
    for ring in checkpoint.rings:
        if ring.keys is None or ring.keys.shape[2] != 128:
            raise ValueError('unqualified DSpark ring layout')
        total += ring.keys.nbytes
    return total


def _arrays(target, rings):
    return [v for layer in target for v in layer.cache if v is not None] + [r.keys for r in rings if r.keys is not None]


def validate_pair(target, rings, tokens):
    C = len(tokens)
    if not 0 < C <= TEXT_QUALIFIED_ENVELOPE - 3 or len(target) != 40 or len(rings) != 3:
        raise ValueError('incomplete paired checkpoint')
    for layer in target:
        if len(layer.cache) != 7 or layer.size() != C or layer.cache[0] is None or layer.cache[1] is None:
            raise ValueError('target checkpoint frontier/slots mismatch')
        if getattr(layer, '_p6_append_failed', False) or getattr(layer, '_p6_append_pending', False):
            raise ValueError('uncommitted target checkpoint')
        ratio = layer.compress_ratio
        if ratio is None or ratio < 0:
            raise ValueError('unknown target checkpoint layout')
        if ratio and C >= ratio and any(layer.cache[i] is None for i in (2, 3)):
            raise ValueError('missing compressed target checkpoint state')
        if ratio > 1 and C % ratio and any(layer.cache[i] is None for i in (4, 5)):
            raise ValueError('missing compressor tail')
        if any(v.shape[0] != 1 for v in layer.cache if v is not None):
            raise ValueError('paired checkpoint is singleton only')
    for ring in rings:
        if ring.max_size != 128 or ring.offset != C or ring.keys is None or ring.keys.shape[0] != 1 or ring.keys.shape[2] != min(C, 128):
            raise ValueError('incomplete DSpark physical ring')


def clone_pair(target, rings, mx):
    # Array-value snapshots, not pack/unpack, storage reconstruction, or model
    # forwards. Independent array/cache handles on capture AND acquisition;
    # immutable MLX backing may be shared until a functional update. No active
    # mutable cache container or ring object is shared with retained state.
    new_target = []
    for layer in target:
        cache_type = getattr(layer, 'cache_type', type(layer))
        item = cache_type.from_state([_copy(v, mx) for v in layer.cache], layer.meta_state)
        item.left_padding = _copy(getattr(layer, 'left_padding', None), mx)
        item.lengths = _copy(getattr(layer, 'lengths', None), mx)
        new_target.append(item)
    new_rings = []
    for ring in rings:
        cache_type = getattr(ring, 'cache_type', type(ring))
        item = cache_type(ring.max_size)
        item.offset, item.keys = ring.offset, _copy(ring.keys, mx)
        new_rings.append(item)
    mx.eval(*_arrays(new_target, new_rings))
    return new_target, new_rings


@dataclass(frozen=True)
class TargetSnapshot:
    cache_type: type
    cache: tuple[Any, ...]
    meta_state: tuple
    compress_ratio: int
    left_padding: Any
    lengths: Any

    def size(self):
        return int(self.cache[0].item())


@dataclass(frozen=True)
class RingSnapshot:
    cache_type: type
    max_size: int
    offset: int
    keys: Any


def image_keys(identities):
    return tuple((s['start'], s['length'], s['sha256'], tuple(s['grid'])) for s in identities) or None


def image_ranges(identities):
    # Upstream needs every exact prefix tuple. Share immutable leaf keys rather
    # than rebuilding their grids/digests for every prefix; hash bytes unchanged.
    keys = image_keys(identities) or ()
    return [(s['start'], keys[:i+1]) for i, s in enumerate(identities)]


def _checkpoint_extends(shorter, longer) -> bool:
    """True iff `longer` strictly extends `shorter` in both tokens and images."""
    short_len = len(shorter.tokens)
    if len(longer.tokens) <= short_len:
        return False
    if longer.tokens[:short_len] != shorter.tokens:
        return False
    if not shorter.images:
        return not any(s['start'] < short_len for s in longer.images)
    longer_prefix_imgs = tuple(s for s in longer.images if s['start'] < short_len)
    return longer_prefix_imgs == shorter.images


def _checkpoints_diverge(a, b) -> bool:
    """True iff neither checkpoint equals or extends the other."""
    if len(a.tokens) == len(b.tokens):
        return a.tokens != b.tokens or a.images != b.images
    shorter, longer = (a, b) if len(a.tokens) < len(b.tokens) else (b, a)
    return not _checkpoint_extends(shorter, longer)


@dataclass(frozen=True)
class PrefixProvenance:
    """Chunk/tile provenance of a PairedCheckpoint's compressed KV prefix."""

    kind: str = 'unknown'       # 'prompt_end' | 'finish_end' | 'unknown'
    strict_end: int = 0         # [0, strict_end) written by contiguous strict_chunk cold tiles
    strict_chunk: int = 8192    # P6_ENCODER_TILE (8192)
    strict_frozen: bool = False # True once a non-8192 chunk, tap tail, or decode step runs
    relaxed_end: int = 0        # [0, relaxed_end) written in M >= 2048 prefill class


@dataclass(frozen=True)
class PairedCheckpoint:
    identity: str
    tokens: tuple[int, ...]
    target: tuple[Any, ...]
    rings: tuple[Any, ...]
    images: tuple = ()
    provenance: PrefixProvenance = PrefixProvenance()

    @classmethod
    def capture(cls, identity, target, rings, tokens, mx, images=(), *, transfer=False, provenance=None):
        prov = provenance if isinstance(provenance, PrefixProvenance) else PrefixProvenance()
        tokens = tuple(map(int, tokens))
        validate_pair(target, rings, tokens)
        if any(s['start'] < len(tokens) < s['start'] + s['length'] for s in images):
            raise ValueError('paired frontier intersects image span')
        images = tuple(deepcopy(s) for s in images if s['start'] < len(tokens))
        if transfer:
            # Ownership transfer for an already-quiesced, soon-to-be-retired pair:
            # immutable MLX array handles move directly into frozen snapshots without
            # constructing temporary cache containers, and source containers are
            # detached immediately so aliasing is structurally impossible.
            mx.eval(*_arrays(target, rings))
            target_snaps = tuple(
                TargetSnapshot(
                    type(c),
                    tuple(_copy_if_mutable(v) for v in c.cache),
                    tuple(c.meta_state),
                    c.compress_ratio,
                    _copy_if_mutable(getattr(c, 'left_padding', None)),
                    _copy_if_mutable(getattr(c, 'lengths', None)),
                )
                for c in target
            )
            ring_snaps = tuple(
                RingSnapshot(type(c), c.max_size, c.offset, _copy_if_mutable(c.keys))
                for c in rings
            )
            for c in target:
                if isinstance(c.cache, list):
                    for idx in range(len(c.cache)):
                        c.cache[idx] = None
            for c in rings:
                c.keys = None
            return cls(identity, tokens, target_snaps, ring_snaps, images, prov)
        target, rings = clone_pair(target, rings, mx)
        validate_pair(target, rings, tokens)
        return cls(identity, tokens,
                   tuple(TargetSnapshot(type(c), tuple(c.cache), tuple(c.meta_state), c.compress_ratio,
                                        c.left_padding, c.lengths) for c in target),
                   tuple(RingSnapshot(type(c), c.max_size, c.offset, c.keys) for c in rings), images, prov)

    def restore(self, identity, prompt, mx, images=()):
        old = tuple(s for s in images if s['start'] < len(self.tokens))
        if old != self.images:
            raise ValueError('paired image identity mismatch')
        if self.identity != identity or tuple(prompt[:len(self.tokens)]) != self.tokens:
            raise ValueError('paired checkpoint identity mismatch')
        validate_pair(self.target, self.rings, self.tokens)
        target, rings = clone_pair(self.target, self.rings, mx)
        validate_pair(target, rings, self.tokens)
        return target, rings, list(self.tokens)


class PairedCheckpointAuthority:
    def __init__(self, identity, mx, *, retained_checkpoints=4, context_tokens=TEXT_QUALIFIED_ENVELOPE,
                 tail_index_limit=None):
        from omlx.cache.paged_cache import PagedCacheManager
        if not 3 <= context_tokens <= TEXT_QUALIFIED_ENVELOPE:
            raise ValueError('invalid paired context envelope')
        self.identity, self.mx = identity, mx
        self.context_tokens = context_tokens
        self._retained_checkpoints = int(retained_checkpoints)
        self._tail_index_limit = None if tail_index_limit is None else max(1, int(tail_index_limit))
        # Complete pairs are indivisible root tails, not token-grid KV blocks.
        # The null block consumes one slot. Live/restored handles are outside
        # this reusable-state capacity.
        self.paged = PagedCacheManager(block_size=context_tokens, max_blocks=retained_checkpoints+1,
                                      initial_blocks=retained_checkpoints+1, model_name=identity)
        self._payloads = {}
        self._hit_counts = {}
        self._first_continuations = {}
        self._branched_keys = set()
        self.eviction_stats = {'orphan': 0, 'superseded': 0, 'unhit': 0, 'lru': 0}
        self.last_restored_provenance = None
        self.paged.on_block_hash_dropped = self._drop_payload
        self.paged.on_hash_map_cleared = self._clear_payloads

    def _clear_payloads(self):
        self._payloads.clear()
        self._hit_counts.clear()
        self._first_continuations.clear()
        self._branched_keys.clear()

    def _drop_payload(self, key):
        checkpoint = self._payloads.pop(key, None)
        self._hit_counts.pop(key, None)
        self._first_continuations.pop(key, None)
        self._branched_keys.discard(key)
        if checkpoint is not None:
            self.paged.stats.total_tokens_cached -= len(checkpoint.tokens)

    def _note_hit(self, key, checkpoint, prompt=None):
        self._hit_counts[key] = self._hit_counts.get(key, 0) + 1
        if prompt is not None and len(prompt) > len(checkpoint.tokens):
            next_tok = int(prompt[len(checkpoint.tokens)])
            first = self._first_continuations.get(key)
            if first is None:
                self._first_continuations[key] = next_tok
            elif first != next_tok:
                self._branched_keys.add(key)

    def _select_eviction_victim(self, candidates, incoming):
        """Choose one eviction victim from upstream's unpinned LRU candidates.

        Priority (oldest upstream LRU first within each tier):
          0. Orphan block missing payload
          1. Superseded unhit non-prompt-end, non-branch checkpoint (strictly
             extended by another retained checkpoint or `incoming`, `hit_count == 0`,
             and `provenance.kind != 'prompt_end'` so a same-request `finish_end`
             publication never evicts its own `prompt_end` checkpoint)
          2. Never-hit (`hit_count == 0`) non-branch checkpoint (protects active
             and recently-hit sessions like multi-turn roots from stale/one-off
             prompts, while preserving oldest-LRU order so brand-new primes survive)
          3. Superseded previously-hit non-prompt-end, non-branch checkpoint
             (reached only when every unhit entry is already gone; evicts oldest
             linear ancestors before active tips or branch points)
          4. Fallback: oldest non-branch upstream LRU, else `candidates[0]`
        """
        if not candidates:
            return None
        all_checkpoints = list(self._payloads.values())
        all_checkpoints.append(incoming)

        for cand in candidates:
            if cand.block_hash not in self._payloads:
                self.eviction_stats['orphan'] += 1
                return cand

        superseded_unhit = None
        superseded_hit = None
        for cand in candidates:
            key = cand.block_hash
            cp = self._payloads[key]
            extenders = [
                other for other in all_checkpoints
                if other is not cp and _checkpoint_extends(cp, other)
            ]
            if not extenders:
                continue
            if key not in self._branched_keys:
                first_cont = self._first_continuations.get(key)
                if first_cont is not None and any(
                    ext.tokens[len(cp.tokens)] != first_cont for ext in extenders
                ):
                    self._branched_keys.add(key)
                elif len(extenders) >= 2:
                    for i in range(len(extenders)):
                        for j in range(i + 1, len(extenders)):
                            if _checkpoints_diverge(extenders[i], extenders[j]):
                                self._branched_keys.add(key)
                                break
                        if key in self._branched_keys:
                            break
            if key in self._branched_keys:
                continue
            if cp.provenance.kind == 'prompt_end':
                continue
            turn_extenders = [
                ext for ext in extenders if ext.provenance.kind != 'prompt_end'
            ]
            if self._hit_counts.get(key, 0) == 0 or len(turn_extenders) >= 2:
                if superseded_unhit is None:
                    superseded_unhit = cand
            elif superseded_hit is None:
                superseded_hit = cand

        if superseded_unhit is not None:
            self.eviction_stats['superseded'] += 1
            return superseded_unhit

        for cand in candidates:
            key = cand.block_hash
            if self._hit_counts.get(key, 0) == 0 and key not in self._branched_keys:
                self.eviction_stats['unhit'] += 1
                return cand

        if superseded_hit is not None:
            self.eviction_stats['superseded'] += 1
            return superseded_hit

        for cand in candidates:
            if cand.block_hash not in self._branched_keys:
                self.eviction_stats['lru'] += 1
                return cand

        self.eviction_stats['lru'] += 1
        return candidates[0]

    def capture(self, target, rings, tokens, images=(), *, transfer=False, provenance=None):
        if len(tokens) + 3 > self.context_tokens:
            raise ValueError('checkpoint cannot be extended within context envelope')
        return PairedCheckpoint.capture(
            self.identity, target, rings, tokens, self.mx, images, transfer=transfer, provenance=provenance
        )

    def publish(self, checkpoint):
        if checkpoint.identity != self.identity or len(checkpoint.tokens) + 3 > self.context_tokens:
            raise ValueError('foreign or unextendable checkpoint publication')
        validate_pair(checkpoint.target, checkpoint.rings, checkpoint.tokens)
        tokens = list(checkpoint.tokens)
        if self.paged.find_cached_block(tokens, extra_keys=image_keys(checkpoint.images)) is not None:
            return
        if not self.paged.get_stats().free_blocks:
            # Select over upstream's unpinned LRU candidate list only; active
            # acquisition and session-pin leases remain sole upstream authority.
            candidates = self.paged.get_evictable_blocks(max(1, len(self._payloads) + 1))
            victim = self._select_eviction_victim(candidates, checkpoint)
            if victim is not None:
                self.paged.evict_block_permanently(victim.block_id)
        block = self.paged.allocate_block()
        if block is None:
            return
        try:
            self.paged.register_block_hash(block, tokens, extra_keys=image_keys(checkpoint.images))
            block.token_count = len(tokens)
            self._payloads[block.block_hash] = checkpoint
            self.paged.stats.total_tokens_cached += len(tokens)
            # Upstream PagedCacheManager._TAIL_INDEX_PER_PARENT defaults to 8
            # and does not prune evicted hashes from `_tail_index[None]`, which
            # allows dead one-off hashes to push live retained sessions out of
            # the hint table. When `tail_index_limit` is configured (as in
            # ProductionScheduler), keep `_tail_index[None]` bounded to live
            # payloads up to `tail_index_limit` while preserving unmodified
            # upstream FIFO behavior when `tail_index_limit is None`.
            tail_index = getattr(self.paged, '_tail_index', None)
            lock = getattr(self.paged, '_lock', None)
            prior_root = None
            tail_limit = self._tail_index_limit
            if tail_index is not None and lock is not None and tail_limit is not None:
                with lock:
                    existing = tail_index.get(None)
                    if existing:
                        prior_root = [
                            (h, length)
                            for h, length in existing.items()
                            if h in self._payloads
                        ]
            self.paged.register_tail_block(None, block.block_hash, len(tokens))
            if tail_index is not None and lock is not None and tail_limit is not None:
                with lock:
                    root = tail_index.setdefault(None, OrderedDict())
                    rebuilt = OrderedDict()
                    if prior_root is not None:
                        for h, length in prior_root:
                            if h != block.block_hash and h in self._payloads:
                                rebuilt[h] = length
                    for h, length in root.items():
                        if h in self._payloads:
                            rebuilt.pop(h, None)
                            rebuilt[h] = length
                    while len(rebuilt) > tail_limit:
                        rebuilt.popitem(last=False)
                    tail_index[None] = rebuilt
        finally:
            self.paged.release_for_eviction([block.block_id])

    def acquire(self, prompt, *, timings=None, observe=None, images=(), admit=None):
        # Leave a genuine suffix append before P5's terminal holdout. In
        # particular, NEVER turn an exact N hit into N-1 by recurrent trimming.
        self.last_restored_provenance = None
        lookup_t0 = perf_counter()
        restore_s = 0.
        outcome, candidate = NO_CANDIDATE, None
        if timings is not None:
            timings.update(cache_lookup_s=0., paired_restore_s=0.)
        eligible = list(prompt[:-2])
        while eligible:
            blocks, C = self.paged.get_computed_blocks(eligible, extra_key_ranges=image_ranges(images))
            if not blocks:
                break
            # A candidate frontier is not a restored frontier. Record it before
            # any admission callback so a refusal states what was available.
            outcome = PAYLOAD_UNAVAILABLE
            candidate = C
            if timings is not None:
                timings['candidate_frontier'] = C
            block = blocks[-1]
            key = block.block_hash
            checkpoint = self._payloads.get(key)
            leased = self.paged.acquire_cached_block(block.block_id, key)
            if leased is None:
                outcome = LEASE_UNAVAILABLE
                break
            try:
                if checkpoint is not None and len(checkpoint.tokens) == C:
                    if admit is not None:
                        try:
                            admit(checkpoint)
                        except BaseException:
                            if timings is not None:
                                timings['cache_outcome'] = REFUSED
                            raise
                    try:
                        if observe is not None:
                            try:
                                observe('RESTORING')
                            except Exception:
                                pass
                        restore_t0 = perf_counter()
                        try:
                            target, rings, tokens = checkpoint.restore(self.identity, prompt, self.mx, images)
                        finally:
                            restore_s += perf_counter()-restore_t0
                            if observe is not None:
                                try:
                                    observe('CACHE_LOOKUP')
                                except Exception:
                                    pass
                            if timings is not None:
                                timings.update(paired_restore_s=restore_s,
                                               cache_lookup_s=perf_counter()-lookup_t0-restore_s)
                        if timings is not None:
                            timings['cache_outcome'] = RESTORED
                        self._note_hit(key, checkpoint, prompt)
                        self.last_restored_provenance = checkpoint.provenance
                        return target, rings, tokens
                    except (ValueError, TypeError, AttributeError, IndexError):
                        outcome = RESTORE_FAILED
            finally:
                self.paged.release_for_eviction([block.block_id])
            # Missing/invalid pair cannot restore target alone. Invalidate the
            # indexed candidate, then let upstream select a shorter root tail.
            self.paged.evict(key)
        if timings is not None:
            timings['cache_outcome'] = outcome
            timings.update(paired_restore_s=restore_s,
                           cache_lookup_s=perf_counter()-lookup_t0-restore_s)
        return None

    def acquire_retained(self, lease, prompt, *, timings=None, observe=None, images=(), admit=None):
        """Restore a known refcounted pair, not a lossy prefix-index hint.

        Upstream's bounded root-tail hint table may forget a still-live pinned
        block. Its hash/refcount lease remains the sole physical authority.
        """
        def note(outcome):
            if timings is not None:
                timings['cache_outcome'] = outcome
        self.last_restored_provenance = None
        t0 = perf_counter()
        if lease is None:
            note(RETAINED_LEASE_UNAVAILABLE)
            raise RuntimeError('canonical session pair is not retained; no replay')
        block_id, key = lease
        checkpoint = self._payloads.get(key)
        block = self.paged.acquire_cached_block(block_id, key)
        if block is None:
            note(RETAINED_LEASE_UNAVAILABLE)
            raise RuntimeError('canonical session pair lease lost; no replay')
        try:
            if checkpoint is None:
                note(RETAINED_PAYLOAD_UNAVAILABLE)
                raise RuntimeError('canonical paired payload missing; no replay')
            if timings is not None:
                timings['candidate_frontier'] = len(checkpoint.tokens)
            if admit is not None:
                try:
                    admit(checkpoint)
                except BaseException:
                    note(REFUSED)
                    raise
            if observe is not None:
                observe('RESTORING')
            restore_t0 = perf_counter()
            try:
                result = checkpoint.restore(self.identity, prompt, self.mx, images)
            except BaseException:
                note(RETAINED_RESTORE_FAILED)
                raise
            note(RESTORED)
            self._note_hit(key, checkpoint, prompt)
            self.last_restored_provenance = checkpoint.provenance
            if timings is not None:
                timings.update(cache_lookup_s=restore_t0-t0, paired_restore_s=perf_counter()-restore_t0)
            return result
        finally:
            self.paged.release_for_eviction([block_id])
            if observe is not None:
                observe('CACHE_LOOKUP')

    def retain(self, tokens, images=()):
        """Opaque upstream refcount lease; no second physical cache owner."""
        block = self.paged.find_cached_block(list(tokens), extra_keys=image_keys(images))
        if block is None or block.block_hash not in self._payloads:
            raise RuntimeError('canonical session pair was not published; no replay')
        checkpoint = self._payloads[block.block_hash]
        if checkpoint.tokens != tuple(tokens):
            raise RuntimeError('session pair token identity mismatch')
        leased = self.paged.acquire_cached_block(block.block_id, block.block_hash)
        if leased is None:
            raise RuntimeError('canonical pair lease unavailable; no replay')
        return block.block_id, block.block_hash

    def release(self, lease):
        block_id, key = lease
        block = self.paged.allocated_blocks.get(block_id)
        if block is not None and block.block_hash == key:
            self.paged.release_for_eviction([block_id])

    def acquire_prefix_resume(self, prompt, *, level=1, chunk_size=8192, images=(), hasher=None):
        """Lease the best provenance-qualified Prefix Resume donor and build child caches.

        Never mutates or evicts the donor checkpoint; releases the upstream block lease
        immediately after taking functional copies of protected compressed slots.
        """
        from .prefix_resume import find_best_prefix_resume, prepare_resume_state

        plan, donor = find_best_prefix_resume(
            self, prompt, images=images, level=level, chunk_size=chunk_size
        )
        if not plan.found or donor is None:
            return None
        block = self.paged.find_cached_block(list(donor.tokens), extra_keys=image_keys(donor.images))
        if block is None or block.block_hash not in self._payloads:
            return None
        leased = self.paged.acquire_cached_block(block.block_id, block.block_hash)
        if leased is None:
            return None
        try:
            child_target, child_rings, guard = prepare_resume_state(
                donor, plan, self.mx, hasher=hasher, attach_guard=True
            )
            self._note_hit(block.block_hash, donor, prompt)
            return plan, donor, child_target, child_rings, guard
        finally:
            self.paged.release_for_eviction([block.block_id])

    def clear(self):
        self.last_restored_provenance = None
        self.paged.clear()
