"""Exact SWA/CED cone Prefix Resume and Cancel-Park primitives for DeepSeek-V4.1-Flash.

Ported from ds41-fast's exact cone geometry (``ds41_prefix_resume.hpp``) and adapted
to ds41f-mlx's immutable ``PairedCheckpointAuthority``, P6 8192-tile prefill provenance,
and functional MLX caches:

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
* During replay of ``[s, w)``, write-time redirect guards (``_ds41_resume_guard``)
  preserve donor compressed KV + index entries ``[0, w // ratio)`` before any
  downstream layer reads ``shared["kv"]`` / ``shared["index_k"]``.
* Trailing ``128`` rows of the replay (``MIN_REPLAY = 5100 >> 128``) re-seed all 3
  DSpark physical rings to exact target truth so ``PairedCheckpointAuthority``
  invariants (``validate_pair``) remain 100% intact.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Mapping, Sequence

import numpy as np

from .paired_checkpoint import PrefixProvenance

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

DEFAULT_CHUNK_SIZE = 8192
MIN_CONE_FIRST_CHUNK = 2048
ENV_PREFIX_RESUME = "DS41F_PREFIX_RESUME"

LEVEL_OFF = 0
LEVEL_STRICT = 1
LEVEL_CONE = 2


def configured_prefix_resume_level(env_value: str | None = None) -> int:
    """Resolve Prefix Resume level from DS41F_PREFIX_RESUME (default: LEVEL_STRICT)."""
    raw = os.environ.get(ENV_PREFIX_RESUME) if env_value is None else env_value
    if raw is None or not str(raw).strip():
        return LEVEL_STRICT
    val = str(raw).strip().lower()
    if val in ("strict", "1"):
        return LEVEL_STRICT
    if val in ("cone", "2"):
        return LEVEL_CONE
    if val in ("off", "0", "false", "none"):
        return LEVEL_OFF
    return LEVEL_OFF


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


def provenance_for_cold(chunk_size: int = DEFAULT_CHUNK_SIZE) -> PrefixProvenance:
    return PrefixProvenance(
        kind="unknown",
        strict_end=0,
        strict_chunk=int(chunk_size),
        strict_frozen=False,
        relaxed_end=0,
    )


def provenance_for_exact_restore(
    donor_prov: PrefixProvenance | None,
    frontier: int,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> PrefixProvenance:
    if donor_prov is None:
        return PrefixProvenance(
            kind="unknown",
            strict_end=0,
            strict_chunk=int(chunk_size),
            strict_frozen=True,
            relaxed_end=0,
        )
    c_sz = int(donor_prov.strict_chunk or chunk_size)
    c_front = int(frontier)
    s_end = min(int(donor_prov.strict_end), floor_to(c_front, c_sz))
    r_end = min(int(donor_prov.relaxed_end), c_front)
    can_continue_strict = (
        c_front % c_sz == 0
        and int(donor_prov.strict_end) >= c_front
        and not donor_prov.strict_frozen
    )
    return PrefixProvenance(
        kind="unknown",
        strict_end=s_end,
        strict_chunk=c_sz,
        strict_frozen=not can_continue_strict,
        relaxed_end=r_end,
    )


def provenance_for_resume(
    donor_prov: PrefixProvenance | None,
    plan: "PrefixResumePlan",
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> PrefixProvenance:
    if donor_prov is None or not plan.found:
        return PrefixProvenance(
            kind="unknown",
            strict_end=0,
            strict_chunk=int(chunk_size),
            strict_frozen=True,
            relaxed_end=0,
        )
    c_sz = int(donor_prov.strict_chunk or chunk_size)
    if plan.level == LEVEL_STRICT and c_sz == int(chunk_size):
        s_end = min(int(donor_prov.strict_end), floor_to(plan.keep_len, c_sz))
        frozen = False
    else:
        s_end = 0
        frozen = True
    r_end = min(int(donor_prov.relaxed_end), plan.keep_len)
    return PrefixProvenance(
        kind="unknown",
        strict_end=s_end,
        strict_chunk=c_sz,
        strict_frozen=frozen,
        relaxed_end=r_end,
    )


def advance_provenance_for_plan(
    prov: PrefixProvenance,
    p6_plan: Any,
    *,
    prompt_prefill_end: int,
) -> PrefixProvenance:
    """Advance strict_end / relaxed_end by observing every Layer-0 encoder tile of a P6 plan."""
    strict_end = int(prov.strict_end)
    strict_chunk = int(prov.strict_chunk or DEFAULT_CHUNK_SIZE)
    strict_frozen = bool(prov.strict_frozen)
    relaxed_end = int(prov.relaxed_end)
    p_end = int(prompt_prefill_end)

    for seg in getattr(p6_plan, "segments", ()):
        tiles: list[tuple[int, int]] = []
        for cmd in getattr(seg, "commands", ()):
            kind = str(getattr(cmd.kind, "value", cmd.kind)).lower()
            if getattr(cmd, "layer", None) == 0 and kind == "encode_rows":
                tiles.append((int(seg.start) + int(cmd.offset), int(cmd.rows)))
        if not tiles and getattr(seg, "count", 0) > 0:
            tiles.append((int(seg.start), int(seg.count)))
        for t0, m in tiles:
            t1 = t0 + m
            if (
                not strict_frozen
                and m == strict_chunk
                and t0 % strict_chunk == 0
                and t0 <= strict_end
                and t1 + TRAP_ROWS <= p_end
            ):
                if t1 > strict_end:
                    strict_end = t1
            elif t1 > strict_end:
                strict_frozen = True
            if m >= MIN_CONE_FIRST_CHUNK and t0 <= relaxed_end:
                if t1 > relaxed_end:
                    relaxed_end = t1
    return PrefixProvenance(
        kind=prov.kind,
        strict_end=strict_end,
        strict_chunk=strict_chunk,
        strict_frozen=strict_frozen,
        relaxed_end=relaxed_end,
    )


def freeze_provenance(prov: PrefixProvenance | None, *, kind: str) -> PrefixProvenance:
    if prov is None:
        return PrefixProvenance(
            kind=str(kind),
            strict_end=0,
            strict_chunk=DEFAULT_CHUNK_SIZE,
            strict_frozen=True,
            relaxed_end=0,
        )
    return PrefixProvenance(
        kind=str(kind),
        strict_end=int(prov.strict_end),
        strict_chunk=int(prov.strict_chunk or DEFAULT_CHUNK_SIZE),
        strict_frozen=True,
        relaxed_end=int(prov.relaxed_end),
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
    donor_provenance: PrefixProvenance | None = None,
) -> bool:
    if not plan.found:
        return True
    s, w, m1 = plan.replay_start, plan.keep_len, plan.first_chunk
    b1 = s + m1
    p_prefill = prompt_len - 2
    if not (
        p_prefill >= MIN_REPLAY + GRANULE
        and chunk_size >= ENCODER_CONE + GRANULE
        and chunk_size % GRANULE == 0
        and s >= GRANULE
        and s % GRANULE == 0
        and w % GRANULE == 0
        and s + ENCODER_CONE <= w
        and w <= lcp
        and w <= donor_len
        and w <= p_prefill
        and lcp <= prompt_len
        and p_prefill - s >= MIN_REPLAY
        and m1 > 0
        and m1 <= chunk_size
        and w <= b1
        and b1 <= p_prefill
        and (b1 == p_prefill or b1 % chunk_size == 0)
    ):
        return False
    if plan.level == LEVEL_STRICT:
        if s % chunk_size != 0 or m1 != chunk_size or b1 + TRAP_ROWS > p_prefill:
            return False
        if donor_provenance is not None:
            if donor_provenance.strict_chunk != chunk_size:
                return False
            if w > donor_provenance.strict_end or b1 > donor_provenance.strict_end:
                return False
    elif plan.level == LEVEL_CONE:
        if m1 < MIN_CONE_FIRST_CHUNK:
            return False
        if donor_provenance is not None and w > donor_provenance.relaxed_end:
            return False
    else:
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
    level: int = LEVEL_STRICT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    images: Sequence[Mapping[str, Any]] = (),
    donor_images: Sequence[Mapping[str, Any]] = (),
    donor_key: Any = None,
    donor_provenance: PrefixProvenance | None = None,
) -> PrefixResumePlan:
    """Compute an exact SWA/CED cone Prefix Resume plan from a donor prefix.

    Level 1 (``LEVEL_STRICT``): ``replay_start`` is a multiple of ``chunk_size`` (8192),
    ``first_chunk == chunk_size``, and donor provenance proves ``[0, b1)`` was written by
    contiguous 8192 cold tiles -> 0-bit exact to cold prefill.
    Level 2 (``LEVEL_CONE``): minimal ``~5.1K`` replay aligned to ``GRANULE = 128`` with
    ``first_chunk >= 2048`` landing on a cold ``chunk_size`` boundary (or ``P - 2``).
    """
    prompt_len = len(prompt_tokens)
    p_prefill = prompt_len - 2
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
        or chunk_size < ENCODER_CONE + GRANULE
        or chunk_size % GRANULE != 0
        or p_prefill < MIN_REPLAY + GRANULE
        or lcp < ENCODER_CONE + GRANULE
    ):
        return empty

    def _valid_image_cut(s: int, w: int) -> bool:
        if _intersects_image(s, images) or _intersects_image(w, images) or _intersects_image(w, donor_images):
            return False
        return _images_prefix(images, w) == _images_prefix(donor_images, w)

    # Strict level: s = k * chunk_size, first_chunk = chunk_size, b1 = (k + 1) * chunk_size
    strict_plan = empty
    strict_ok = donor_provenance is None or donor_provenance.strict_chunk == chunk_size
    if strict_ok and chunk_size >= TRAP_ROWS + GRANULE:
        strict_limit = donor_len if donor_provenance is None else min(donor_len, int(donor_provenance.strict_end))
        dw = floor_to(min(lcp, strict_limit, p_prefill), GRANULE)
        cone_g = ((ENCODER_CONE + GRANULE - 1) // GRANULE) * GRANULE  # 2560
        if dw >= cone_g and p_prefill - TRAP_ROWS >= 2 * chunk_size and strict_limit >= 2 * chunk_size:
            k_max = min(
                (dw - cone_g) // chunk_size,
                (p_prefill - TRAP_ROWS) // chunk_size - 1,
                (strict_limit // chunk_size) - 1,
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
                    donor_provenance=donor_provenance,
                ):
                    strict_plan = cand
                    break

    if level == LEVEL_STRICT:
        return strict_plan

    # Cone-minimal level (Level 2): search highest valid replay_start s aligned to GRANULE
    cone_limit = donor_len if donor_provenance is None else min(donor_len, int(donor_provenance.relaxed_end))
    w0 = floor_to(min(lcp, cone_limit, p_prefill), GRANULE)
    s_start = floor_to(min(w0 - ENCODER_CONE, p_prefill - MIN_REPLAY), GRANULE)
    cone_plan = empty
    for s in range(s_start, GRANULE - 1, -GRANULE):
        b1 = min(((s // chunk_size) + 1) * chunk_size, p_prefill)
        m1 = b1 - s
        if m1 < MIN_CONE_FIRST_CHUNK or m1 > chunk_size:
            continue
        w = min(w0, floor_to(b1, GRANULE))
        if s + ENCODER_CONE > w:
            continue
        if not _valid_image_cut(s, w):
            continue
        cand = PrefixResumePlan(
            found=True,
            level=LEVEL_CONE,
            replay_start=s,
            keep_len=w,
            prompt_len=prompt_len,
            lcp=lcp,
            first_chunk=m1,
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
            donor_provenance=donor_provenance,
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
    level: int = LEVEL_STRICT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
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
            donor_provenance=getattr(checkpoint, "provenance", None),
        )
        if plan.found and (not best_plan.found or plan.replay_start > best_plan.replay_start):
            best_plan = plan
            best_donor = checkpoint
    return best_plan, best_donor


class DonorCompressedGuard:
    """Preserves donor compressed KV + index entries ``[0, keep_len // ratio)`` during replay.

    Attach via ``attach(target_caches)`` before prefill so write-time redirect hooks in
    ``language.py`` (Overlay #28) and ``omlx_suffix_math.py`` splice ``[d_kv, tail]`` /
    ``[d_ik, tail]`` before downstream readers observe ``shared["kv"]`` / ``shared["index_k"]``.
    Always call ``detach(target_caches)`` once ``replay_end >= keep_len`` and in ``finally``.
    """

    def __init__(self, donor_target: Sequence[Any], keep_len: int, mx: Any):
        self.keep_len = int(keep_len)
        self.mx = mx
        self._protected: dict[int, tuple[int, Any, Any]] = {}
        to_eval = []
        for layer_idx, layer in enumerate(donor_target):
            ratio = int(getattr(layer, "compress_ratio", 0) or 0)
            if ratio <= 0:
                continue
            keep_entries = self.keep_len // ratio
            kv = layer.cache[2]
            ik = layer.cache[3]
            if kv is not None and ik is not None and keep_entries > 0:
                d_kv = mx.array(kv[:, :keep_entries])
                d_ik = mx.array(ik[:, :keep_entries])
                self._protected[layer_idx] = (ratio, d_kv, d_ik)
                to_eval.extend((d_kv, d_ik))
        if to_eval and callable(getattr(mx, "eval", None)):
            mx.eval(*to_eval)

    def attach(self, target_caches: Sequence[Any]) -> None:
        for layer_idx, (ratio, d_kv, d_ik) in self._protected.items():
            cache = target_caches[layer_idx]
            keep_entries = self.keep_len // ratio
            setattr(cache, "_ds41_resume_guard", (self.keep_len, keep_entries, d_kv, d_ik))
            buffers = getattr(cache, "_ds41_buffers", None)
            if isinstance(buffers, dict):
                buffers.pop(2, None)
                buffers.pop(3, None)
                buffers.pop("index_certs", None)

    def detach(self, target_caches: Sequence[Any] | None) -> None:
        if not target_caches:
            return
        for cache in target_caches:
            if hasattr(cache, "_ds41_resume_guard"):
                try:
                    delattr(cache, "_ds41_resume_guard")
                except Exception:
                    setattr(cache, "_ds41_resume_guard", None)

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
            buffers = getattr(cache, "_ds41_buffers", None)
            if isinstance(buffers, dict):
                buffers.pop(2, None)
                buffers.pop(3, None)
                buffers.pop("index_certs", None)


def prepare_resume_state(
    donor_checkpoint: Any,
    plan: PrefixResumePlan,
    mx: Any,
    *,
    hasher: Any = None,
    attach_guard: bool = True,
) -> tuple[list[Any], list[Any], DonorCompressedGuard]:
    """Build fresh child target caches + empty DSpark rings armed at ``plan.replay_start``.

    Donor checkpoint arrays are copied functionally so the parked donor is never mutated.
    When ``hasher`` (``lm._hasher``) is provided, layer 0 slot 6 is seeded with exact
    compressed Engram token IDs (masking any image positions to ``-1``) as ``mx.int64``,
    and layers 1..39 receive empty ``(1, 0)`` ``mx.int64`` history tensors.
    """
    if not plan.found:
        raise ValueError("Cannot prepare resume state from an unfound PrefixResumePlan")
    s = plan.replay_start
    w = plan.keep_len
    guard = DonorCompressedGuard(donor_checkpoint.target, w, mx)
    dtype_i64 = getattr(mx, "int64", getattr(mx, "int32", None))
    donor_images = getattr(donor_checkpoint, "images", ())
    child_target: list[Any] = []
    for layer_idx, src in enumerate(donor_checkpoint.target):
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
        # Preserve exact Engram token lookback history immediately preceding replay_start s
        if hasher is not None:
            if layer_idx == 0:
                depth = int(hasher.config.engram_max_ngram_size) - 1
                raw_hist = np.asarray(
                    [int(t) for t in donor_checkpoint.tokens[s - depth : s]],
                    dtype=np.int64,
                )[None]
                comp_hist = np.array(hasher.token_map[raw_hist], dtype=np.int64, copy=True)
                for im in donor_images:
                    im_s, im_e = int(im["start"]), int(im["start"]) + int(im["length"])
                    for j in range(depth):
                        if im_s <= s - depth + j < im_e:
                            comp_hist[0, j] = -1
                new_slots[6] = mx.array(comp_hist, dtype=dtype_i64)
            else:
                new_slots[6] = mx.zeros((1, 0), dtype=dtype_i64)
        elif src.cache[6] is not None:
            hist_len = int(src.cache[6].shape[1]) if getattr(src.cache[6], "ndim", 0) > 1 else 0
            if hist_len > 0 and s >= hist_len:
                hist_toks = [int(t) for t in donor_checkpoint.tokens[s - hist_len : s]]
                new_slots[6] = mx.array([hist_toks], dtype=dtype_i64)
            else:
                new_slots[6] = mx.zeros((1, 0), dtype=dtype_i64)
        item = cache_type.from_state(new_slots, tuple(src.meta_state))
        item.left_padding = None
        item.lengths = None
        child_target.append(item)

    if attach_guard:
        guard.attach(child_target)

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
