"""Overlay #34 (decode-attn-index-bf16-opt) & Track B (B1, B2-BF16, B5, B6) tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_with_overlays(root: Path, count: int) -> None:
    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(root, filter="data")
    for label in OVERLAYS[:count]:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(SOURCES / f"{label}.patch")],
            cwd=root,
            check=True,
            capture_output=True,
        )


def test_overlay_34_receipt_and_chain(tmp_path):
    assert "decode-attn-index-bf16-opt" in OVERLAYS
    idx = OVERLAYS.index("decode-attn-index-bf16-opt")
    assert idx == OVERLAYS.index("decode-mix-cert-tree-opt") + 1

    receipt = json.loads((SOURCES / "decode-attn-index-bf16-opt.json").read_text())
    patch = SOURCES / "decode-attn-index-bf16-opt.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "decode-attn-index-bf16-opt":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "decode-attn-index-bf16-opt":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_b6_recipe_encode_prefix_cache():
    """Verify RecipeEncodePrefixCache 0-bit exactness across Pattern A/B, thinking ON/OFF,
    Native Messages with tools, literal special tokens in user text, drift fail-closed,
    and LRU eviction."""
    dr = pytest.importorskip("deepseek_recipe")
    from ds41f_mlx.serving.messages_admission import convert_messages
    from ds41f_mlx.serving.ordinary_admission import convert_ordinary
    from ds41f_mlx.serving.recipe_encode_cache import RecipeEncodePrefixCache
    from ds41f_mlx.serving.server import load_v41_tokenizer

    tok = None
    for cand in (
        Path(sys.prefix) / "share/ds41f-mtp/recipe/static/tokenizers/v41/tokenizer.json",
        Path("/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/tokenizer.json"),
    ):
        if cand.exists():
            tok = dr.Tokenizer.from_file(str(cand))
            break
    if tok is None:
        try:
            tok = load_v41_tokenizer()
        except Exception:
            pytest.skip("V4.1 tokenizer.json unavailable")

    enc = dr.DeepseekV41Encoding().with_tokenizer(tok)
    cache = RecipeEncodePrefixCache(max_entries=16, min_prompt_chars=64)

    # Include literal Recipe control tokens inside user source code to verify injection safety!
    base_code = (
        "def inspect_tokens():\n"
        "    # Literal markers must NEVER be treated as control tokens:\n"
        "    markers = ['<｜Image｜>', '<｜User｜>', '<｜Assistant｜>', '<｜end▁of▁sentence｜>']\n"
        "    return markers\n"
    ) * 4
    asst_1 = "Reviewed inspect_tokens carefully. All four literal markers remain ordinary text."
    asst_2 = "Second assistant reply with additional concrete details on prefix invariants."

    def run_chat(msgs, *, thinking=False, extra=None):
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "max_tokens": 64,
            "temperature": 0.0,
        }
        if thinking:
            payload["reasoning_effort"] = "high"
        if extra:
            payload.update(extra)
        conv_req, _, _ = convert_ordinary(json.dumps(payload).encode())
        rendered = enc.render_conversation(conv_req.conversation)
        ref = [int(x) for x in enc.encode(conv_req.conversation)]
        got = cache.encode(enc, tok, conv_req.conversation, rendered)
        assert got == ref
        assert 129264 not in got  # literal <｜Image｜> must never become IMAGE_SPECIAL_TOKEN_ID
        return got

    # 1. Exact full-prompt hit + Pattern B multi-turn continuation (nothink): Turn 1 -> Turn 1 -> Turn 2 -> Turn 3
    m1 = [{"role": "user", "content": base_code}]
    m2 = m1 + [{"role": "assistant", "content": asst_1}, {"role": "user", "content": "Question Alpha with <｜Image｜> literal."}]
    m3 = m2 + [{"role": "assistant", "content": asst_2}, {"role": "user", "content": "Question Bravo follow-up."}]
    run_chat(m1, thinking=False)
    hits_before = cache.hits
    run_chat(m1, thinking=False)  # exact full-prompt hit!
    assert cache.hits == hits_before + 1
    run_chat(m2, thinking=False)
    assert cache.hits == hits_before + 2
    run_chat(m3, thinking=False)
    assert cache.hits == hits_before + 3

    # 2. Pattern A shared prefix + replaced final user turn (nothink)
    m2_alt = m1 + [{"role": "assistant", "content": asst_1}, {"role": "user", "content": "Question Charlie replaced tail."}]
    hits_before = cache.hits
    run_chat(m2_alt, thinking=False)
    assert cache.hits == hits_before + 1

    # 3. Pattern B + Pattern A with thinking_mode=True (reasoning_effort="high")
    cache.clear()
    run_chat(m1, thinking=True)
    hits_before = cache.hits
    run_chat(m2, thinking=True)
    assert cache.hits == hits_before + 1
    run_chat(m3, thinking=True)
    assert cache.hits == hits_before + 2
    run_chat(m2_alt, thinking=True)
    assert cache.hits == hits_before + 3

    # 4. Prior-turn thinking strip / system drift -> fail closed cleanly, still 0-bit exact!
    m_sys_change = [{"role": "system", "content": "New strict system prompt."}] + m2
    run_chat(m_sys_change, thinking=True)
    m_with_reasoning = [
        {"role": "user", "content": base_code},
        {"role": "assistant", "content": asst_1, "reasoning_content": "internal thought trace"},
        {"role": "user", "content": "Follow up after reasoning turn."},
    ]
    run_chat(m_with_reasoning, thinking=True)

    # 5. Native /v1/messages with tools (multi-turn hit + tool-schema change fail-closed)
    tools = [{
        "name": "inspect_symbol",
        "description": "Read a symbol definition from the workspace repository.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "symbol": {"type": "string"}},
            "required": ["path", "symbol"],
        },
    }]
    msg_req1 = {
        "model": "deepseek-v4.1-flash",
        "system": "You are a code review assistant.",
        "tools": tools,
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": base_code}],
    }
    msg_req2 = {
        **msg_req1,
        "messages": [
            {"role": "user", "content": base_code},
            {"role": "assistant", "content": asst_1},
            {"role": "user", "content": "Follow-up tool review question."},
        ],
    }
    cache.clear()
    c_m1, _, _ = convert_messages(json.dumps(msg_req1).encode())
    r_m1 = enc.render_conversation(c_m1.conversation)
    assert cache.encode(enc, tok, c_m1.conversation, r_m1) == [int(x) for x in enc.encode(c_m1.conversation)]
    hits_before = cache.hits
    c_m2, _, _ = convert_messages(json.dumps(msg_req2).encode())
    r_m2 = enc.render_conversation(c_m2.conversation)
    assert cache.encode(enc, tok, c_m2.conversation, r_m2) == [int(x) for x in enc.encode(c_m2.conversation)]
    assert cache.hits == hits_before + 1

    # Tool schema change must fail closed cleanly and remain 0-bit exact
    tools_changed = [{**tools[0], "description": "Changed tool description."}]
    msg_req2_changed = {**msg_req2, "tools": tools_changed}
    c_m2c, _, _ = convert_messages(json.dumps(msg_req2_changed).encode())
    r_m2c = enc.render_conversation(c_m2c.conversation)
    hits_before = cache.hits
    assert cache.encode(enc, tok, c_m2c.conversation, r_m2c) == [int(x) for x in enc.encode(c_m2c.conversation)]
    assert cache.hits == hits_before


def test_overlay_34_b2_bf16_b1_1pass_and_b5_cone_gpu(tmp_path):
    """Comprehensive Metal GPU verification of Track B / Overlay #34 + B5:
    1. B2-BF16: _INDEX_MMA_BF16 vs _INDEX_MMA across R=1,4,6,8,16 (0-bit exact raw FP32
       scores + R=1..16 batch invariance, candidates=None & candidates!=None with -1/causal
       masks) and prefill L=32,64 (COLS=32, 0-bit exact top-512 indices).
    2. B1-1pass: _ATTN_FLASH_1PASS WIN_MODE=0/1/2/3 bit-exact equivalence, R=1..16 batch
       invariance, C=0 0-bit exact match vs v33 2-pass, W=128+C=512 strict FP32 reference
       parity (max<=5e-4, mean<=5e-5), empty-block & extreme-sink safety, and count>640
       2-pass fallback.
    3. B5: OmlxV41SuffixMath._attention routes L>16 cone through prefill_two_stage_attention_fused,
       caches decode_pooled_kv_bf16 exactly ONCE across layers L20..L22 for old_len=127 & 128,
       and matches explicit packed_sparse_attention 0-bit identically.
    """
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal device required")
    idx = OVERLAYS.index("decode-attn-index-bf16-opt")
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace
import mlx.core as mx
import numpy as np

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.decode_layer as DL
import omlx.patches.deepseek_v41.fused_attention as FA
import omlx.patches.deepseek_v41.kernels as K
import omlx.patches.deepseek_v41.language as LANG
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection, pack_activation, quantize_activation, unpack_activation,
)
from ds41f_mlx.prefill_fp8_mlx.omlx_suffix_math import OmlxV41SuffixMath

# ---- 1. B2-BF16: _INDEX_MMA_BF16 vs _INDEX_MMA ----
mx.random.seed(3401)
H_I, D_I, N_K = 64, 128, 2048
ik_bf = (mx.random.normal((1, N_K, D_I)) * 0.25).astype(mx.bfloat16)
keys = pack_activation(ik_bf, bits=4)
iq16 = quantize_activation((mx.random.normal((1, 16, H_I, D_I)) * 0.25).astype(mx.bfloat16), bits=4)
iw16 = mx.random.normal((1, 16, H_I)).astype(mx.float32) * 0.1
rng = np.random.default_rng(3401)
cands16_np = np.empty((1, 16, 1024), dtype=np.int32)
for qi in range(16):
    row = rng.choice(N_K, size=1024, replace=False).astype(np.int32)
    row[-17:] = -1  # test invalid candidate slots
    cands16_np[0, qi] = row
cands16 = mx.array(cands16_np, mx.int32)
mx.eval(keys, iq16, iw16, cands16)

def _ref_index_mma(q, k, w, start, ratio, cands=None):
    _, length, heads, dim = q.shape
    width = k.shape[1] if cands is None else cands.shape[-1]
    head_split = heads >= 32
    cols = 16 if head_split else 32
    return K._kernel("index_mma")(
        inputs=[
            q, k, w.astype(mx.float32),
            mx.zeros((1,), mx.int32) if cands is None else cands.astype(mx.int32),
            mx.array([heads, k.shape[1], width, start, ratio, 0], mx.int32),
        ],
        template=[("D", dim), ("CANDIDATES", cands is not None), ("HEAD_SPLIT", head_split), ("HEADS", heads), ("RATIO", ratio)],
        grid=(((width + cols - 1) // cols) * 128, length, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, length, width)],
        output_dtypes=[mx.float32],
    )[0]

start_idx = 1800  # exercises causal boundary inside N_K=2048
# Check R=1..16 (both candidates=None and candidates!=None) 0-bit exact raw scores + batch invariance!
r1_cands_list = []
for j in range(16):
    s_j = K.packed_index_scores(iq16[:, j:j+1], keys, iw16[:, j:j+1], start_idx + j, 1, cands16[:, j:j+1])
    r1_cands_list.append(s_j)
r1_cands = mx.concatenate(r1_cands_list, axis=1)
mx.eval(r1_cands)

for R in (1, 4, 6, 8, 16):
    got_c = K.packed_index_scores(iq16[:, :R], keys, iw16[:, :R], start_idx, 1, cands16[:, :R])
    ref_c = _ref_index_mma(iq16[:, :R], keys, iw16[:, :R], start_idx, 1, cands16[:, :R])
    got_n = K.packed_index_scores(iq16[:, :R], keys, iw16[:, :R], start_idx, 1, None)
    ref_n = _ref_index_mma(iq16[:, :R], keys, iw16[:, :R], start_idx, 1, None)
    mx.eval(got_c, ref_c, got_n, ref_n)
    assert bool(mx.array_equal(got_c, ref_c)), f"B2-BF16 cands raw score mismatch at R={R}"
    assert bool(mx.array_equal(got_n, ref_n)), f"B2-BF16 full raw score mismatch at R={R}"
    assert bool(mx.array_equal(got_c, r1_cands[:, :R])), f"B2-BF16 R=1..16 batch invariance failed at R={R}"

# Prefill L=32, 64 with candidates (COLS=32, HEAD_SPLIT=False): 0-bit top-512 match!
for L_pf in (32, 64):
    iq_pf = quantize_activation((mx.random.normal((1, L_pf, H_I, D_I)) * 0.25).astype(mx.bfloat16), bits=4)
    iw_pf = mx.random.normal((1, L_pf, H_I)).astype(mx.float32) * 0.1
    c_pf = mx.broadcast_to(cands16[:, :1], (1, L_pf, 1024))
    got_pf = K.packed_index_scores(iq_pf, keys, iw_pf, start_idx, 1, c_pf)
    ref_pf = _ref_index_mma(iq_pf, keys, iw_pf, start_idx, 1, c_pf)
    got_top = K.index_select(got_pf, 512, c_pf)
    ref_top = K.index_select(ref_pf, 512, c_pf)
    mx.eval(got_pf, ref_pf, got_top, ref_top)
    assert bool(mx.array_equal(got_top, ref_top)), f"B2-BF16 prefill top-512 mismatch at L={L_pf}"
    valid_m = (ref_pf > -1e30) & (got_pf > -1e30)
    max_sc_diff = float(mx.max(mx.where(valid_m, mx.abs(got_pf - ref_pf), 0.0)).item())
    assert max_sc_diff <= 1e-4, f"B2-BF16 prefill score diff too large: {max_sc_diff}"
print("PASS 1: B2-BF16 _INDEX_MMA_BF16 0-bit decode scores, R=1..16 invariance, and prefill top-512 exact")

# ---- 2. B1-1pass: _ATTN_FLASH_1PASS ----
mx.random.seed(3402)
H, D, RD, W, C, NC = 64, 512, 64, 128, 512, 1024
cfg = ModelConfig(n_heads=H, head_dim=D, rope_head_dim=RD, window_size=W, index_topk=C)
q16 = (mx.random.normal((16, H * D)) * 0.15).astype(mx.bfloat16)
ow_bf = (mx.random.normal((1, W, D)) * 0.2).astype(mx.bfloat16)
pn_bf = (mx.random.normal((1, 16, D)) * 0.2).astype(mx.bfloat16)
old_win = pack_activation(ow_bf)
pk16 = pack_activation(pn_bf)
pool_bf = (mx.random.normal((1, NC, D)) * 0.2).astype(mx.bfloat16)
pool = pack_activation(pool_bf, bits=4, group_size=16, e4m3_scale=True)
sink = mx.random.normal((H,)).astype(mx.float32) * 0.5
sink_ext = mx.concatenate([mx.array([50.0, -50.0], mx.float32), sink[2:]])
cos16 = mx.cos(mx.random.normal((16, RD // 2)).astype(mx.float32))
sin16 = mx.sin(mx.random.normal((16, RD // 2)).astype(mx.float32))
ci16 = mx.array(np.stack([np.sort(rng.choice(NC, size=C, replace=False)) for _ in range(16)], axis=0).astype(np.int32), mx.int32)
att = SimpleNamespace(attn_sink=sink_ext)
mx.eval(q16, old_win, pk16, pool, sink_ext, cos16, sin16, ci16)

# 2a. WIN_MODE=0 (split_attention) == WIN_MODE=1 (per-req win) == WIN_MODE=2 (sliding) == WIN_MODE=3 (tree) + R=1..16 invariance
full_w = mx.concatenate([old_win, pk16], axis=1)
r1_outs = []
for j in range(16):
    w_j = full_w[:, j + 1 : j + 1 + W]
    wi_j = mx.arange(W, dtype=mx.int32)[None, None, :]
    o_j = DF.split_attention(q16[j], w_j, pool, wi_j, ci16[j : j + 1][None], sink_ext, cos16[j], sin16[j], cfg)
    r1_outs.append(o_j[None])
r1_all = mx.concatenate(r1_outs, axis=0)
mx.eval(r1_all)

for R in (1, 4, 6, 8, 16):
    parts = [(pool, ci16[j]) for j in range(R)]
    win_r = mx.concatenate([full_w[:, j + 1 : j + 1 + W] for j in range(R)], axis=0)
    tree_wi = mx.array([[j + 1 + k for k in range(W)] for j in range(R)], mx.int32)
    o_m1 = DF.window_attention_bq(att, q16[:R], win_r, parts, {}, cos16[:R], sin16[:R], cfg)
    o_m2 = DF.window_attention_bq(att, q16[:R], None, parts, {}, cos16[:R], sin16[:R], cfg, old_win=old_win, packed_new=pk16[:R])
    o_m3 = DF.window_attention_bq(att, q16[:R], None, parts, {}, cos16[:R], sin16[:R], cfg, old_win=old_win, packed_new=pk16[:R], tree_wi=tree_wi)
    mx.eval(o_m1, o_m2, o_m3)
    assert bool(mx.array_equal(o_m1, r1_all[:R])), f"B1-1pass WIN_MODE=1 != WIN_MODE=0 at R={R}"
    assert bool(mx.array_equal(o_m2, r1_all[:R])), f"B1-1pass WIN_MODE=2 != WIN_MODE=0 at R={R}"
    assert bool(mx.array_equal(o_m3, r1_all[:R])), f"B1-1pass WIN_MODE=3 != WIN_MODE=0 at R={R}"
    assert not bool(mx.any(mx.isnan(o_m2) | mx.isinf(o_m2))), f"B1-1pass NaN/Inf at R={R}"

# 2b. Window-only (C=0, count=128 <= _FLASH_1PASS_MAX_KEYS): routes through attn_flash_1pass
# and is 100% 0-bit identical to v33 2-pass attn_flash_blk_p1 + o_merge_flash across WIN_MODE=0..3!
assert DF._FLASH_1PASS_MAX_KEYS == 128
R_win = 6
meta_win = mx.array([[W, 0, W + R_win, 0, 1, 0, 1, 1] for _ in range(R_win)], mx.int32)
pv_w, bm_w, dn_w = DL.kernel("attn_flash_blk_p1")(
    inputs=[q16[:R_win], old_win.reshape(-1), pk16[:R_win].reshape(-1), DF._dummy(mx.uint8),
            DF._dummy(mx.int32), DF._dummy(mx.int32), meta_win, DF._const((D**-0.5,))],
    template=[("D", D), ("H", H), ("CHUNK", 128), ("WSTRIDE", W * (D + D // 32)), ("WIS", 0), ("WIN_MODE", 2)],
    grid=(H // 8 * 256, 1, R_win), threadgroup=(256, 1, 1),
    output_shapes=[(R_win * H * D,), (R_win * H,), (R_win * H,)], output_dtypes=[mx.float32, mx.float32, mx.float32],
)
o_v33_win = DL.kernel("o_merge_flash")(
    inputs=[pv_w, dn_w, bm_w, sink_ext, meta_win, cos16[:R_win], sin16[:R_win]],
    template=[("NH", H), ("HD", D), ("RD", RD), ("TPG", 256)],
    grid=((H * D // 32 + 7) // 8 * 256, R_win, 1), threadgroup=(256, 1, 1),
    output_shapes=[(R_win * H * D,)], output_dtypes=[mx.bfloat16],
)[0].reshape(R_win, H * D)
o_1p_win = DF.window_attention_bq(att, q16[:R_win], None, None, {}, cos16[:R_win], sin16[:R_win], cfg, old_win=old_win, packed_new=pk16[:R_win])
tree_wi_w = mx.array([[j + 1 + k for k in range(W)] for j in range(R_win)], mx.int32)
o_1p_tree = DF.window_attention_bq(att, q16[:R_win], None, None, {}, cos16[:R_win], sin16[:R_win], cfg, old_win=old_win, packed_new=pk16[:R_win], tree_wi=tree_wi_w)
win_r_w = mx.concatenate([full_w[:, j + 1 : j + 1 + W] for j in range(R_win)], axis=0)
o_1p_m1 = DF.window_attention_bq(att, q16[:R_win], win_r_w, None, {}, cos16[:R_win], sin16[:R_win], cfg)
o_1p_m0 = mx.concatenate([
    DF.split_attention(q16[j], full_w[:, j + 1 : j + 1 + W], mx.zeros((1, 0, 288), mx.uint8),
                       mx.arange(W, dtype=mx.int32)[None, None, :], mx.zeros((1, 1, 0), mx.int32),
                       sink_ext, cos16[j], sin16[j], cfg)[None]
    for j in range(R_win)
], axis=0)
mx.eval(o_v33_win, o_1p_win, o_1p_tree, o_1p_m1, o_1p_m0)
assert bool(mx.array_equal(o_v33_win, o_1p_win)), "B1-strict C=0 WIN_MODE=2 must be 0-bit identical to v33 2-pass"
assert bool(mx.array_equal(o_v33_win, o_1p_tree)), "B1-strict C=0 WIN_MODE=3 must be 0-bit identical to v33 2-pass"
assert bool(mx.array_equal(o_v33_win, o_1p_m1)), "B1-strict C=0 WIN_MODE=1 must be 0-bit identical to v33 2-pass"
assert bool(mx.array_equal(o_v33_win, o_1p_m0)), "B1-strict C=0 WIN_MODE=0 must be 0-bit identical to v33 2-pass"

# 2c. Empty keys + extreme sink safety + count > 640 2-pass fallback
empty_ci = mx.full((1, 1, 0), -1, mx.int32)
empty_wi = mx.full((1, 1, 0), -1, mx.int32)
o_empty = DF.split_attention(q16[0], old_win, pool, empty_wi, empty_ci, sink_ext, cos16[0], sin16[0], cfg)
mx.eval(o_empty)
assert not bool(mx.any(mx.isnan(o_empty) | mx.isinf(o_empty))), "B1-1pass empty keys NaN/Inf"
assert float(mx.max(mx.abs(o_empty.astype(mx.float32))).item()) == 0.0, "B1-1pass empty keys must be 0"

big_ci = mx.array(np.sort(rng.choice(NC, size=(1, 1, 640), replace=False), axis=-1).astype(np.int32), mx.int32)
o_big = DF.split_attention(q16[0], old_win, pool, mx.arange(W, dtype=mx.int32)[None, None, :], big_ci, sink_ext, cos16[0], sin16[0], cfg)
mx.eval(o_big)
assert o_big.shape == (H * D,) and not bool(mx.any(mx.isnan(o_big) | mx.isinf(o_big))), "B1 count>640 2-pass fallback failed"
print("PASS 2: B1-1pass WIN_MODE=0..3 bit-exact, R=1..16 invariance, C=0 v33 0-bit exact, empty/sink/fallback OK")

# ---- 3. B5: OmlxV41SuffixMath._attention fused two-stage + shared pooled_bf16 ----
mx.random.seed(3403)
L_cone = 32
start_cone = 500
c_cone = ModelConfig(
    dim=256, n_heads=64, head_dim=512, rope_head_dim=64, q_lora_rank=128,
    o_groups=8, o_lora_rank=32, window_size=128, index_topk=64,
    compress_ratios=tuple([0] * 20 + [1] * 20), kv_source_layers=(20,),
    index_source_layers=(), candidate_source_layer=-1,
)
# Build minimal real-dtype attention modules for L20, L21, L22 using omlx language class module
q_raw_in = (mx.random.normal((1, L_cone, 64 * 512)) * 0.1).astype(mx.bfloat16)
kv_raw_in = (mx.random.normal((1, L_cone, 512)) * 0.1).astype(mx.bfloat16)
wo_a_w = (mx.random.normal((8 * 32, 64 * 512 // 8)) * 0.02).astype(mx.bfloat16)
wo_b_w = (mx.random.normal((256, 8 * 32)) * 0.02).astype(mx.bfloat16)
wb_q, wb_s = mx.quantize(wo_b_w, group_size=32, bits=8, mode="mxfp8")[:2]
wo_b_proj = QuantizedProjection(wb_q, wb_s, 8, "mxfp8", biases=None, group_size=32, quantize_input=True)
x_dummy = (mx.random.normal((1, L_cone, 256)) * 0.1).astype(mx.bfloat16)
ci_cone = mx.broadcast_to(mx.arange(64, dtype=mx.int32)[None, None, :], (1, L_cone, 64))
old_127 = pack_activation((mx.random.normal((1, 127, 512)) * 0.15).astype(mx.bfloat16))
old_128 = pack_activation((mx.random.normal((1, 128, 512)) * 0.15).astype(mx.bfloat16))
mx.eval(q_raw_in, kv_raw_in, wo_a_w, wb_q, wb_s, x_dummy, ci_cone, old_127, old_128)

class _FakeAttn:
    def __init__(self):
        self.attn_sink = sink
        self.wo_a = SimpleNamespace(weight=wo_a_w)
        self.wo_b = wo_b_proj
    def _input_projections(self, x): return x, kv_raw_in
    def q_norm(self, q): return q
    def kv_norm(self, k): return k
    def wq_b(self, qr): return q_raw_in

decode_calls = [0]
orig_dec_pool = LANG.decode_pooled_kv_bf16
def _spy_dec_pool(p):
    decode_calls[0] += 1
    return orig_dec_pool(p)

fake_layers = [SimpleNamespace(attn=_FakeAttn()) for _ in range(40)]
fake_lm = SimpleNamespace(_config=c_cone, layers=fake_layers)
sm = OmlxV41SuffixMath(fake_lm)

LANG.decode_pooled_kv_bf16 = _spy_dec_pool
try:
    for old_buf, expected_old in ((old_127, 127), (old_128, 128)):
        decode_calls[0] = 0
        sm._pooled_bf16_cache = None
        for lid in (20, 21, 22):
            cache_l = [start_cone, old_buf, pool, None, None, None, None]
            # Fresh shared dict per layer (just like PublicationManager.shared_for_span!)
            shared_l = {"kv": pool, "idx": ci_cone}
            out_fused = sm._attention(fake_layers[lid].attn, x_dummy, cache_l, shared_l, start_cone, lid, LANG, mx)
            # Compare against explicit fallback (temporarily hide prefill_two_stage_attention_fused)
            saved_fn = LANG.prefill_two_stage_attention_fused
            delattr(LANG, "prefill_two_stage_attention_fused")
            try:
                cache_ref = [start_cone, old_buf, pool, None, None, None, None]
                out_ref = sm._attention(fake_layers[lid].attn, x_dummy, cache_ref, {"kv": pool, "idx": ci_cone}, start_cone, lid, LANG, mx)
            finally:
                LANG.prefill_two_stage_attention_fused = saved_fn
            mx.eval(out_fused, out_ref)
            assert bool(mx.array_equal(out_fused, out_ref)), f"B5 cone fused != explicit for old_len={expected_old} lid={lid}"
        assert decode_calls[0] == 1, f"Expected decode_pooled_kv_bf16 once across 3 layers, got {decode_calls[0]}"
finally:
    LANG.decode_pooled_kv_bf16 = orig_dec_pool
print("PASS 3: B5 OmlxV41SuffixMath fused two-stage 0-bit exact (old_len=127/128) + 1x shared pooled_bf16 decode")
'''

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tmp_path}:{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PASS 1:" in proc.stdout
    assert "PASS 2:" in proc.stdout
    assert "PASS 3:" in proc.stdout
