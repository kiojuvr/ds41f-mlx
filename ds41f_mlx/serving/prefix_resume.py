"""Exact SWA/CED cone Prefix Resume and Cancel-Park primitives for DeepSeek-V4.1-Flash.

Ported from ds41-fast's exact cone geometry (``ds41_prefix_resume.hpp``) and adapted
to ds41f-mlx's immutable ``PairedCheckpointAuthority`` and functional MLX caches:

* SWA window of row ``r`` is ``[r - 127, r]`` (``SWA_WINDOW = 128`` inclusive).
* With zeroed/empty SWA rings at ``replay_start = s``, the layer-``l`` input of
  row ``r`` is exact iff ``r >= s + 127 * l``.
* Compressed KV + index keys are written at encoder source layers ``{2, 8, 14, 20}``,
  so entries for positions ``>= s + 127 * 20 = s + 2540`` are exact; keeping ``s``
  and ``keep_len = w`` multiples of ``GRANULE = 128`` preserves both ratio=2 pairs
  and 64-entry CSA2 pages whole.
* The CED decoder trapezoid requires exact layer-20 inputs for the trailing
  ``CED_EXACT_TRAP_ROWS = 128 + 127 * 19 = 2541`` rows (conservative ``TRAP_ROWS = 2560``),
  giving ``MIN_REPLAY = 2540 + 2560 = 5100`` tokens.
* During replay of ``[s, w)``, donor compressed KV + index entries ``[0, w // ratio)``
  are protected from overwrite; writes for ``>= w`` are exact and append normally.
* Trailing ``128`` rows of the replay (``MIN_REPLAY = 5100 >> 128``) re-seed all 3
  DSpark physical rings to exact target truth so ``PairedCheckpointAuthority``
  invariants (``validate_pair``) remain 100% intact.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

SWA_WINDOW = 128
NUM_LAYERS = 40
NUM_ENCODER_LAYERS = 20
KV_SOURCE_LAYERS = (2, 8, 14, 20)
GRANULE = 128
ENCODER_CONE = (SWA_WINDOW - 1) * NUM_ENCODER_LAYERS  # 2540
CED_EXACT_TRAP_ROWS = SWA_WINDOW + (SWA_WINDOW - 1) * (NUM_LAYERS - 1 - 20)  # 2541
TRAP_ROWS = 2560
EXACT_MIN_REPLAY = ENCODER_CONE + CED_EXACT_TRAP_ROWS  # 5081
MIN_REPLAY = ENCODER_CONE + TRAP_ROWS  # 5100

LEVEL_OFF = 0
LEVEL_STRICT = 1
LEVEL_CONE = 2


def floor_to(value: int, granule: int) -> int:
    if granule <= 0 or value <= 0:
        return 0
    return (value // granule) * granule


def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and int(a[i]) == int(b[i]):
        i += 1
    return i


def _intersects_image(pos: int, images: Sequence[Mapping[str, Any]]) -> bool:
    return any(int(im["start"]) < pos < int(im["start"]) + int(im["length"]) for im in images)


def _images_prefix(images: Sequence[Mapping[str, Any]], limit: int) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "start": int(im["start"]),
            "length": int(im["length"]),
            "sha256": str(im["sha256"]),
            "grid": list(im["grid"]),
        }
        for im in images
        if int(im["start"]) < limit
    )


@dataclass(frozen=True)
class PrefixResumePlan:
    found: bool = False
    level: int = LEVEL_OFF
    replay_start: int = 0
    keep_len: int = 0
    prompt_len: int = 0
    lcp: int = 0
    first_chunk: int = 0
    donor_len: int = 0
    donor_key: Any = None

    @property
    def replay_rows(self) -> int:
        return (self.prompt_len - self.replay_start) if self.found else 0

    @property
    def saved_rows(self) -> int:
        return self.replay_start if self.found else 0


def plan_invariants_hold(
    plan: PrefixResumePlan,
    *,
    prompt_len: int,
    donor_len: int,
    lcp: int,
    chunk_size: int,
    images: Sequence[Mapping[str, Any]] = (),
    donor_images: Sequence[Mapping[str, Any]] = (),
) -> bool:
    if not plan.found:
        return True
    s, w, m1 = plan.replay_start, plan.keep_len, plan.first_chunk
    b1 = s + m1
    if not (
        s >= GRANULE
        and s % GRANULE == 0
        and w % GRANULE == 0
        and s + ENCODER_CONE <= w
        and w <= lcp
        and w <= donor_len
        and lcp <= prompt_len
        and prompt_len - s >= MIN_REPLAY
        and m1 > 0
        and m1 <= chunk_size
        and w <= b1
        and chunk_size % 2 == 0
        and (b1 == prompt_len or b1 % chunk_size == 0)
    ):
        return False
    if _intersects_image(s, images) or _intersects_image(w, images):
        return False
    if _intersects_image(w, donor_images):
        return False
    if _images_prefix(images, w) != _images_prefix(donor_images, w):
        return False
    return True


def plan_prefix_resume(
    prompt_tokens: Sequence[int],
    donor_tokens: Sequence[int],
    *,
    level: int = LEVEL_CONE,
    chunk_size: int = 2048,
    images: Sequence[Mapping[str, Any]] = (),
    donor_images: Sequence[Mapping[str, Any]] = (),
    donor_key: Any = None,
) -> PrefixResumePlan:
    """Compute an exact SWA/CED cone Prefix Resume plan from a donor prefix.

    Level 1 (``LEVEL_STRICT``): ``replay_start`` is a multiple of ``chunk_size``.
    Level 2 (``LEVEL_CONE``): minimal ``~5.1K`` replay aligned to ``GRANULE = 128``
    whose first replay chunk terminates on a cold ``chunk_size`` boundary (or ``P``).
    """
    prompt_len = len(prompt_tokens)
    donor_len = len(donor_tokens)
    lcp = common_prefix_len(prompt_tokens, donor_tokens)
    empty = PrefixResumePlan(
        found=False,
        level=LEVEL_OFF,
        prompt_len=prompt_len,
        lcp=lcp,
        donor_len=donor_len,
        donor_key=donor_key,
    )
    if (
        level not in (LEVEL_STRICT, LEVEL_CONE)
        or chunk_size < GRANULE
        or chunk_size % GRANULE != 0
        or prompt_len < MIN_REPLAY + GRANULE
        or lcp < ENCODER_CONE + GRANULE
    ):
        return empty

    def _valid_image_cut(s: int, w: int) -> bool:
        if _intersects_image(s, images) or _intersects_image(w, images) or _intersects_image(w, donor_images):
            return False
        return _images_prefix(images, w) == _images_prefix(donor_images, w)

    # Strict level: s = k * chunk_size, first_chunk = chunk_size (covers w <= (k+1)*chunk_size)
    strict_plan = empty
    if chunk_size >= TRAP_ROWS + GRANULE:
        dw = floor_to(min(lcp, donor_len), GRANULE)
        cone_g = ((ENCODER_CONE + GRANULE - 1) // GRANULE) * GRANULE  # 2560
        if dw >= cone_g and prompt_len - TRAP_ROWS >= 2 * chunk_size:
            k_max = min(
                (dw - cone_g) // chunk_size,
                (prompt_len - TRAP_ROWS) // chunk_size - 1,
                (donor_len // chunk_size) - 1,
            )
            for k in range(k_max, 0, -1):
                s = k * chunk_size
                w = min(dw, (k + 1) * chunk_size)
                cand = PrefixResumePlan(
                    found=True,
                    level=LEVEL_STRICT,
                    replay_start=s,
                    keep_len=w,
                    prompt_len=prompt_len,
                    lcp=lcp,
                    first_chunk=chunk_size,
                    donor_len=donor_len,
                    donor_key=donor_key,
                )
                if plan_invariants_hold(
                    cand,
                    prompt_len=prompt_len,
                    donor_len=donor_len,
                    lcp=lcp,
                    chunk_size=chunk_size,
                    images=images,
                    donor_images=donor_images,
                ):
                    strict_plan = cand
                    break

    if level == LEVEL_STRICT:
        return strict_plan

    # Cone-minimal level (Level 2): search highest valid replay_start s aligned to GRANULE
    w0 = floor_to(min(lcp, donor_len), GRANULE)
    s_start = floor_to(min(w0 - ENCODER_CONE, prompt_len - MIN_REPLAY), GRANULE)
    cone_plan = empty
    for s in range(s_start, GRANULE - 1, -GRANULE):
        next_boundary = ((s // chunk_size) + 1) * chunk_size
        b1 = min(next_boundary, prompt_len)
        m1 = b1 - s
        # When chunk_size < ENCODER_CONE (e.g. 2048), allow multi-chunk kept prefix up to w0
        # while ending chunk 1 on a cold chunk_size boundary; if chunk_size >= ENCODER_CONE + GRANULE
        # clamp w to b1 (matching ds41-fast single-chunk kept window).
        if chunk_size >= ENCODER_CONE + GRANULE:
            w = min(w0, floor_to(b1, GRANULE))
        else:
            w = w0
            b1 = min(max(b1, w), prompt_len)
            m1 = min(chunk_size, b1 - s)
        if s + ENCODER_CONE > w or m1 <= 0:
            continue
        if not _valid_image_cut(s, w):
            continue
        # Ensure first chunk terminates on chunk_size boundary or P
        b1_eff = min(((s // chunk_size) + 1) * chunk_size, prompt_len)
        m1_eff = b1_eff - s
        if m1_eff <= 0 or m1_eff > chunk_size:
            continue
        if chunk_size >= ENCODER_CONE + GRANULE and w > b1_eff:
            continue
        cand = PrefixResumePlan(
            found=True,
            level=LEVEL_CONE,
            replay_start=s,
            keep_len=w,
            prompt_len=prompt_len,
            lcp=lcp,
            first_chunk=m1_eff,
            donor_len=donor_len,
            donor_key=donor_key,
        )
        if plan_invariants_hold(
            cand,
            prompt_len=prompt_len,
            donor_len=donor_len,
            lcp=lcp,
            chunk_size=chunk_size,
            images=images,
            donor_images=donor_images,
        ):
            cone_plan = cand
            break

    if not cone_plan.found:
        return strict_plan
    if not strict_plan.found:
        return cone_plan
    return strict_plan if strict_plan.replay_start > cone_plan.replay_start else cone_plan


def find_best_prefix_resume(
    authority: Any,
    prompt_tokens: Sequence[int],
    *,
    images: Sequence[Mapping[str, Any]] = (),
    level: int = LEVEL_CONE,
    chunk_size: int = 2048,
) -> tuple[PrefixResumePlan, Any]:
    """Read-only search over ``PairedCheckpointAuthority`` donors for minimum replay rows.

    Never mutates or evicts donor checkpoints. Returns ``(best_plan, donor_checkpoint)``.
    """
    payloads = getattr(authority, "_payloads", None)
    if not payloads:
        return PrefixResumePlan(prompt_len=len(prompt_tokens)), None
    best_plan = PrefixResumePlan(prompt_len=len(prompt_tokens))
    best_donor = None
    for key, checkpoint in list(payloads.items()):
        plan = plan_prefix_resume(
            prompt_tokens,
            checkpoint.tokens,
            level=level,
            chunk_size=chunk_size,
            images=images,
            donor_images=getattr(checkpoint, "images", ()),
            donor_key=key,
        )
        if plan.found and (not best_plan.found or plan.replay_start > best_plan.replay_start):
            best_plan = plan
            best_donor = checkpoint
    return best_plan, best_donor


class DonorCompressedGuard:
    """Preserves donor compressed KV + index entries ``[0, keep_len // ratio)`` during replay.

    After each replay chunk spanning ``[chunk_start, chunk_end)`` where ``chunk_start < keep_len``,
    call ``restore_protected(target_caches, chunk_end)`` so entries below ``keep_len // ratio``
    remain bit-identical to the donor while exact entries ``>= keep_len // ratio`` are kept.
    """

    def __init__(self, donor_target: Sequence[Any], keep_len: int, mx: Any):
        self.keep_len = int(keep_len)
        self.mx = mx
        self._protected: dict[int, tuple[int, Any, Any]] = {}
        for layer_idx, layer in enumerate(donor_target):
            ratio = int(getattr(layer, "compress_ratio", 0) or 0)
            if ratio <= 0:
                continue
            keep_entries = self.keep_len // ratio
            kv = layer.cache[2]
            ik = layer.cache[3]
            if kv is not None and ik is not None and keep_entries > 0:
                self._protected[layer_idx] = (
                    ratio,
                    mx.array(kv[:, :keep_entries]),
                    mx.array(ik[:, :keep_entries]),
                )

    def restore_protected(self, target_caches: Sequence[Any]) -> None:
        mx = self.mx
        for layer_idx, (ratio, d_kv, d_ik) in self._protected.items():
            cache = target_caches[layer_idx]
            keep_entries = self.keep_len // ratio
            cur_kv = cache.cache[2]
            cur_ik = cache.cache[3]
            if cur_kv is None or cur_kv.shape[1] <= keep_entries:
                cache.cache[2] = d_kv
            else:
                cache.cache[2] = mx.concatenate([d_kv, cur_kv[:, keep_entries:]], axis=1)
            if cur_ik is None or cur_ik.shape[1] <= keep_entries:
                cache.cache[3] = d_ik
            else:
                cache.cache[3] = mx.concatenate([d_ik, cur_ik[:, keep_entries:]], axis=1)
            # Invalidate any stale growth buffer registry on slot 2/3 after functional splice
            buffers = getattr(cache, "_ds41_buffers", None)
            if isinstance(buffers, dict):
                buffers.pop(2, None)
                buffers.pop(3, None)
                buffers.pop("index_certs", None)


def prepare_resume_state(
    donor_checkpoint: Any,
    plan: PrefixResumePlan,
    mx: Any,
) -> tuple[list[Any], list[Any], DonorCompressedGuard]:
    """Build fresh child target caches + empty DSpark rings armed at ``plan.replay_start``.

    Donor checkpoint arrays are copied functionally so the parked donor is never mutated.
    """
    if not plan.found:
        raise ValueError("Cannot prepare resume state from an unfound PrefixResumePlan")
    s = plan.replay_start
    w = plan.keep_len
    guard = DonorCompressedGuard(donor_checkpoint.target, w, mx)
    child_target: list[Any] = []
    for layer_idx, src in enumerate(donor_checkpoint.target):
        ratio = int(getattr(src, "compress_ratio", 0) or 0)
        cache_type = getattr(src, "cache_type", type(src))
        new_slots = [None] * 7
        new_slots[0] = mx.array([s], dtype=mx.int32)
        # Reset SWA window (rebuilt cleanly over [s, s + 127] before encoder cone exits at w)
        if src.cache[1] is not None:
            new_slots[1] = mx.zeros((1, 0, *src.cache[1].shape[2:]), dtype=src.cache[1].dtype)
        # Preserve donor compressed KV + index K over [0, w // ratio)
        if layer_idx in guard._protected:
            _, d_kv, d_ik = guard._protected[layer_idx]
            new_slots[2] = d_kv
            new_slots[3] = d_ik
        # Reset compressor partial tails (s is even => ratio=2 pairs are whole!)
        if src.cache[4] is not None:
            new_slots[4] = mx.zeros((1, 0, *src.cache[4].shape[2:]), dtype=src.cache[4].dtype)
        if src.cache[5] is not None:
            new_slots[5] = mx.zeros((1, 0, *src.cache[5].shape[2:]), dtype=src.cache[5].dtype)
        # Preserve exact Engram token lookback history immediately preceding replay_start s!
        if src.cache[6] is not None:
            hist_len = int(src.cache[6].shape[1]) if src.cache[6].ndim > 1 else 0
            if hist_len > 0 and s >= hist_len:
                hist_toks = [int(t) for t in donor_checkpoint.tokens[s - hist_len : s]]
                new_slots[6] = mx.array([hist_toks], dtype=src.cache[6].dtype)
            else:
                new_slots[6] = mx.array(src.cache[6])
        item = cache_type.from_state(new_slots, tuple(src.meta_state))
        item.left_padding = None
        item.lengths = None
        child_target.append(item)

    # Fresh empty DSpark rings (refilled completely over trailing 128 rows of replay >= 5100!)
    child_rings: list[Any] = []
    for ring in donor_checkpoint.rings:
        ring_type = getattr(ring, "cache_type", type(ring))
        child_rings.append(ring_type(ring.max_size))
    return child_target, child_rings, guard


def cancel_park_checkpoint(checkpoints: Any, request: Any) -> bool:
    """Publish an already-validated prompt checkpoint when a request cancels mid-flight.

    Preserves ``PairedCheckpointAuthority`` strict invariants: only publishes an already
    captured, immutable, validated ``request.prompt_checkpoint`` when the execution record
    is not poisoned. Never publishes partial/unsealed state.
    """
    ckpt = getattr(request, "prompt_checkpoint", None)
    rec = getattr(request, "execution", None)
    if ckpt is None or checkpoints is None or (rec is not None and getattr(rec, "poisoned", False)):
        return False
    checkpoints.publish(ckpt)
    return True
