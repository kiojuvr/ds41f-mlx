# SPDX-License-Identifier: MIT
# Adapted mathematical portions: Copyright (c) 2023 DeepSeek.
# See OMLX_MATH_LICENSE.
"""Command-local suffix math; no oMLX scheduler or ordinary Block fallback.

Topology: antirez/ds4@0aaea5a238fb41a35106a551e73c8409dfb751ac.
Math: oMLX b390b31 + jundot/omlx@36493634 (CED decomposition).
All projections, norms, HC, packing, sparse attention and MoE use loaded
modules/official operations. Source production and query ranking are separate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import importlib
from functools import wraps


class SuffixMathError(RuntimeError):
    """Loaded semantics cannot be expressed by this reviewed adapter."""


def _fail_closed(operation):
    @wraps(operation)
    def checked(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except (AttributeError, KeyError, TypeError, IndexError) as exc:
            raise SuffixMathError(f"{operation.__name__}: unsupported loaded semantics") from exc
    return checked


@dataclass
class OmlxV41SuffixMath:
    language_model: Any
    full_source_generation_count: int = 0
    query_old_lengths: list[tuple[int, int, int]] = field(default_factory=list)
    _pooled_bf16_cache: tuple[Any, Any] | None = field(default=None, repr=False)

    def _ops(self, layer):
        # Unknown layers must opt in with explicit fake hooks, never __call__.
        if type(layer).__module__ not in ("ds41f_mlx.model_execution.language", "omlx.patches.deepseek_v41.language"):
            raise SuffixMathError(f"unsupported suffix layer semantics: {type(layer).__module__}")
        try:
            return importlib.import_module(type(layer).__module__), importlib.import_module("mlx.core")
        except ImportError as exc:
            raise SuffixMathError("attributed oMLX/MLX operations unavailable") from exc

    @_fail_closed
    def prepare_local_window(self, *, layer_id, h_rows, pre_rows, cache, absolute_start, rows):
        layer = self.language_model.layers[layer_id]
        attn = getattr(layer, "attn", None)
        if hasattr(attn, "prepare_decoder_local_window_math"):
            attn.prepare_decoder_local_window_math(h_rows, pre_rows, cache, absolute_start, rows)
            return
        lang, mx = self._ops(layer)
        c = self.language_model._config
        x = lang.hc_pre_norm(h_rows, pre_rows, layer.attn_norm.weight, layer.attn_norm.eps)
        _, kv_input = attn._input_projections(x)
        pos = (range(absolute_start, absolute_start + rows)
               if hasattr(lang, "_rope_table") else mx.arange(absolute_start, absolute_start + rows))
        new = lang.pack_activation(lang.rope(attn.kv_norm(kv_input), pos, c, bool(c.compress_ratios[layer_id])))
        # Rebuild, not append: previous-sweep rows are not contiguous with this cone.
        cache[1] = new[:, -c.window_size:]

    @_fail_closed
    def publish_full_source(self, *, layer_id, h_full, pre_full, cache, shared, absolute_start, rows):
        layer = self.language_model.layers[layer_id]
        attn = getattr(layer, "attn", None)
        if hasattr(attn, "publish_full_encoder_source_math"):
            attn.publish_full_encoder_source_math(h_full, pre_full, cache, shared, absolute_start, rows)
            self.full_source_generation_count += 1
            return
        lang, mx = self._ops(layer)
        c = self.language_model._config
        ratio = c.compress_ratios[layer_id]
        if layer_id not in c.kv_source_layers or not ratio:
            raise SuffixMathError("full source prepare requires a compressed KV source")
        x = lang.hc_pre_norm(h_full, pre_full, layer.attn_norm.weight, layer.attn_norm.eps)
        latent = attn.compressor(x, cache, absolute_start)
        # ratio=1 compressor leaves pending slots 4/5 untouched, exactly as upstream.
        guard = getattr(cache, "_ds41_resume_guard", None)
        pos_start = absolute_start // ratio
        pos_end = (absolute_start + rows) // ratio
        if guard is not None and pos_start < guard[1]:
            _, keep_ent, d_kv, d_ik = guard
            if latent is not None and pos_end > keep_ent:
                pos = (
                    range(pos_start * ratio, pos_end * ratio, ratio)
                    if hasattr(lang, "_rope_table")
                    else mx.arange(pos_start, pos_end) * ratio
                )
                skip = max(0, keep_ent - pos_start)
                compressed = lang.pack_activation(lang.rope(latent, pos, c, True), bits=4, group_size=16, e4m3_scale=True)
                shared["kv"] = cache[2] = mx.concatenate([d_kv, compressed[:, skip:]], 1)
                indexer = attn.indexer
                key = lang.pack_activation(lang.rope(indexer.k_norm(indexer.wk(latent)), pos, c, True), bits=4)
                shared["index_k"] = cache[3] = mx.concatenate([d_ik, key[:, skip:]], 1)
            else:
                shared["kv"] = cache[2] = d_kv
                shared["index_k"] = cache[3] = d_ik
            buffers = getattr(cache, "_ds41_buffers", None)
            if isinstance(buffers, dict):
                buffers.pop(2, None)
                buffers.pop(3, None)
                buffers.pop("index_certs", None)
        else:
            previous = cache[2]
            if previous is None:
                previous = lang.pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
            previous = previous[:, :pos_start]
            if latent is not None:
                pos = (
                    range(pos_start * ratio, pos_end * ratio, ratio)
                    if hasattr(lang, "_rope_table")
                    else mx.arange(pos_start, pos_end) * ratio
                )
                compressed = lang.pack_activation(lang.rope(latent, pos, c, True), bits=4, group_size=16, e4m3_scale=True)
                previous = mx.concatenate([previous, compressed], 1)
            shared["kv"] = cache[2] = previous
            indexer = attn.indexer
            previous = cache[3]
            if previous is None:
                previous = lang.pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
            previous = previous[:, :pos_start]
            if latent is not None:
                key = lang.pack_activation(lang.rope(indexer.k_norm(indexer.wk(latent)), pos, c, True), bits=4)
                previous = mx.concatenate([previous, key], 1)
            shared["index_k"] = cache[3] = previous
        # No q_norm, index queries, top-k, candidates or full-prompt idx here.
        self.full_source_generation_count += 1

    @_fail_closed
    def execute_suffix_query(self, *, layer_id, h_chunk, pre_chunk, cache, shared, absolute_start, image_mask):
        layer = self.language_model.layers[layer_id]
        if hasattr(layer, "execute_suffix_query_math"):
            return layer.execute_suffix_query_math(h_chunk, pre_chunk, cache, shared, absolute_start, image_mask)
        lang, mx = self._ops(layer)
        c = self.language_model._config
        try:
            ap, ao, ac = lang.hc_mixes(h_chunk, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, c)
            x = lang.hc_pre_norm(h_chunk, pre_chunk, layer.attn_norm.weight, layer.attn_norm.eps)
            out = self._attention(layer.attn, x, cache, shared, absolute_start, layer_id, lang, mx)
            h = lang.hc_post(out, h_chunk, ao, ac)
            fp, fo, fc = lang.hc_mixes(h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, c)
            h = lang.hc_post(layer.ffn(lang.hc_pre_norm(h, ap, layer.ffn_norm.weight, layer.ffn_norm.eps), image_mask), h, fo, fc)
            return h, fp
        except (AttributeError, KeyError, TypeError) as exc:
            raise SuffixMathError("loaded layer does not express reviewed suffix semantics") from exc

    def _index_query(self, indexer, x, qr, shared, start, ratio, layer, lang, mx):
        # Query half of reviewed Indexer.__call__; deliberately no wk/cache writes.
        c = self.language_model._config
        key = shared.get("index_k")
        if key is None:
            raise SuffixMathError("suffix index query requires published/private index K")
        end = start + x.shape[1]
        q = indexer.wq_b(qr).reshape(1, x.shape[1], c.index_n_heads, c.index_head_dim)
        if hasattr(lang, "rope_activation"):
            q = lang.rope(q, range(start, end), c, True, quantize="fp4")
        else:
            q = lang.quantize_activation(lang.rope(q, mx.arange(start, end), c, True), bits=4)
        weights = indexer.weights_proj(x).astype(mx.float32) * (c.index_head_dim**-0.5 * c.index_n_heads**-0.5)
        if not (0 <= c.candidate_source_layer < layer):
            idx, blocks = lang.packed_index_topk(q, key, weights, start, ratio, c.index_topk, block_count=c.candidate_topk_blocks if layer == c.candidate_source_layer else 0, block_size=c.candidate_block_size)
            if layer == c.candidate_source_layer:
                shared["candidates"] = blocks
            return idx
        blocks = shared["candidates"]
        candidates = blocks[..., None] * c.candidate_block_size + mx.arange(c.candidate_block_size)
        candidates = mx.where(blocks[..., None] >= 0, candidates, -1).reshape(1, x.shape[1], blocks.shape[-1] * c.candidate_block_size)
        scores = lang.packed_index_scores(q, key, weights, start, ratio, candidates)
        count = min(c.index_topk, scores.shape[-1])
        if hasattr(lang, "index_select"):
            return lang.index_select(scores, count, candidates)
        order = mx.argsort(-scores, axis=-1)[..., :count].astype(mx.int32)
        valid = mx.take_along_axis(scores, order, axis=-1) > -float("inf")
        idx = mx.take_along_axis(candidates, order, -1)
        return mx.sort(mx.where(valid, idx, -1), axis=-1)

    def _attention(self, attn, x, cache, shared, start, layer, lang, mx):
        c = self.language_model._config
        ratio, length = c.compress_ratios[layer], x.shape[1]
        positions = mx.arange(start, start + length)
        pos_rope = range(start, start + length) if hasattr(lang, "_rope_table") else positions
        query, kv_input = attn._input_projections(x)
        qr = attn.q_norm(query)
        q_raw = attn.wq_b(qr).reshape(1, length, c.n_heads, c.head_dim)
        new = lang.pack_activation(lang.rope(attn.kv_norm(kv_input), pos_rope, c, bool(ratio)))
        old = cache[1]
        old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
        self.query_old_lengths.append((layer, start, old_len))
        kv = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
        cache[1] = kv[:, -c.window_size:]
        pooled = mx.zeros((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
        ci = mx.zeros((1, length, 0), mx.int32)
        if ratio:
            if shared.get("kv") is None:
                raise SuffixMathError("suffix query requires published/private compressed KV")
            if layer in c.index_source_layers:
                shared["idx"] = self._index_query(attn.indexer, x, qr, shared, start, ratio, layer, lang, mx)
            if shared.get("idx") is None:
                raise SuffixMathError("suffix query requires row-span idx")
            ci, pooled = shared["idx"], shared["kv"]
        # Fused 2-stage 4x4-MMA prefill attention with shared pooled_bf16 decode across
        # the 20 decoder-cone layers (0-bit exact to explicit packed_sparse_attention).
        # Mathematically identical whenever old_len >= min(start, window_size - 1)
        # (including P6 cone first-chunk old_len == 127 and subsequent old_len == 128)
        # because Stage 1/2 compute local_offset = NW - qL = old_len and guard r >= 0.
        use_two_stage_fused = (
            length > 16
            and c.n_heads == 64
            and c.head_dim == 512
            and c.o_groups == 8
            and old_len >= min(start, c.window_size - 1)
            and hasattr(lang, "prefill_two_stage_attention_fused")
            and hasattr(lang, "decode_pooled_kv_bf16")
            and hasattr(lang, "_rope_cos_sin")
            and hasattr(lang, "_pre_woa_fp8_enabled")
            and getattr(mx, "bfloat16", None) is not None
            and q_raw.dtype == mx.bfloat16
            and kv.dtype == mx.uint8
            and pooled.dtype == mx.uint8
            and getattr(mx, "default_device", None) is not None
            and mx.default_device() == mx.gpu
        )
        weight = attn.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
        if use_two_stage_fused:
            cos, sin = lang._rope_cos_sin(pos_rope, c, bool(ratio))
            pool_bf = None
            if ratio and pooled.shape[1] > 0:
                cached_pool = self._pooled_bf16_cache
                if cached_pool is not None and cached_pool[0] is pooled:
                    pool_bf = cached_pool[1]
                else:
                    pool_bf = lang.decode_pooled_kv_bf16(pooled)
                    self._pooled_bf16_cache = (pooled, pool_bf)
            grouped_gm = lang.prefill_two_stage_attention_fused(
                q_raw,
                kv,
                pooled,
                ci,
                attn.attn_sink,
                c.head_dim**-0.5,
                start=start,
                ratio=ratio,
                window_size=c.window_size,
                cos=cos,
                sin=sin,
                quant_pre_woa=lang._pre_woa_fp8_enabled(),
                pooled_bf16=pool_bf,
            )
            y_gm = mx.matmul(grouped_gm, weight.swapaxes(-1, -2))
            if (
                hasattr(lang, "quantize_fp8_from_groups")
                and hasattr(attn.wo_b, "project_quantized")
                and getattr(attn.wo_b, "quantize_input", False)
                and y_gm.dtype == mx.bfloat16
                and c.o_lora_rank % 32 == 0
            ):
                return attn.wo_b.project_quantized(lang.quantize_fp8_from_groups(y_gm))
            return attn.wo_b(y_gm.transpose(0, 2, 1, 3).flatten(-2))
        q = lang.rope(q_raw, pos_rope, c, bool(ratio))
        if start == 0:
            local = mx.maximum(positions[:, None] - c.window_size + 1, 0) + mx.arange(min(length, c.window_size))
        else:
            local = positions[:, None] - c.window_size + 1 + mx.arange(c.window_size)
        valid = (local >= max(0, start - old_len)) & (local <= positions[:, None])
        idx = mx.where(valid, local - (start - old_len), -1)[None]
        out = lang.packed_sparse_attention(q, kv, pooled, idx, ci, attn.attn_sink, c.head_dim**-0.5)
        if hasattr(lang, "rope_activation") and hasattr(lang, "_pre_woa_fp8_enabled"):
            grouped_gm = lang.rope(
                out,
                pos_rope,
                c,
                bool(ratio),
                inverse=True,
                quantize=lang._pre_woa_fp8_enabled(),
                out_groups=c.o_groups,
            )
            return attn.wo_b(
                mx.matmul(grouped_gm, weight.swapaxes(-1, -2))
                .transpose(0, 2, 1, 3)
                .flatten(-2)
            )
        out = lang.rope(out, positions, c, bool(ratio), inverse=True)
        from ds41f_mlx.model_execution.activation import pre_woa
        grouped = pre_woa(out.reshape(1, length, c.o_groups, -1))
        return attn.wo_b(mx.einsum("bsgd,grd->bsgr", grouped, weight).flatten(-2))
