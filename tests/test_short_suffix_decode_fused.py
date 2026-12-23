"""Overlay #32 (short-suffix-decode-fused) receipt, 0-bit parity, and guard tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

mx = pytest.importorskip("mlx.core")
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


def test_overlay_32_receipt_and_chain(tmp_path):
    assert "short-suffix-decode-fused" in OVERLAYS
    idx = OVERLAYS.index("short-suffix-decode-fused")
    assert idx == OVERLAYS.index("moe-bf16-c6-mma") + 1

    receipt = json.loads((SOURCES / "short-suffix-decode-fused.json").read_text())
    patch = SOURCES / "short-suffix-decode-fused.patch"
    assert _sha256(patch) == receipt["patch_sha256"]

    with tarfile.open(SOURCES / "omlx-source.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f"{label}.patch"
        if label == "short-suffix-decode-fused":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["before"], rel
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == "short-suffix-decode-fused":
            for rel, entry in receipt["files"].items():
                assert _sha256(tmp_path / rel) == entry["after"], rel


def test_short_suffix_decode_fused_0bit_parity_and_guards(tmp_path):
    """Verify 100% 0-bit parity of warm short-suffix fused decode (2 <= L <= 24,
    start >= window_size, including 2-chunk L=17, 19, 24, even/odd start parity,
    Engram layers, DSpark target capture, all 7 cache slots, follow-up R=1 decode,
    and return_argmax_only) plus strict negative guards."""
    if not mx.metal.is_available():
        pytest.skip("Metal device required")
    idx = OVERLAYS.index("short-suffix-decode-fused")
    _extract_with_overlays(tmp_path, idx + 1)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
import mlx.core as mx

import ds41f_mlx.execution_identity as ei
ei.numerical_profile = lambda: "flash-1017-pre-woa-fp8-v1"

overlay_root = sys.argv[1]
import omlx.patches.deepseek_v41.decode_fused as DF
import omlx.patches.deepseek_v41.engram as EG_MOD
import omlx.patches.deepseek_v41.language as L
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation

for mod in (DF, EG_MOD, L):
    assert overlay_root in mod.__file__, mod.__file__

c_base = ModelConfig(
    vocab_size=4096, dim=1024, moe_inter_dim=256, n_layers=6, n_heads=16,
    q_lora_rank=256, head_dim=512, rope_head_dim=64, o_groups=8, o_lora_rank=64,
    index_n_heads=16, index_head_dim=128, index_topk=64,
    n_routed_experts=8, n_activated_experts=2, window_size=128,
    hc_mult=4, hc_sinkhorn_iters=3,
    candidate_source_layer=3, candidate_block_size=8, candidate_topk_blocks=64,
    kv_source_layers=(1, 3), index_source_layers=(1, 3, 5),
    compress_ratios=(0, 2, 2, 1, 1, 1, 0, 0, 0),
    engram_layer_ids=(1, 4), engram_max_ngram_size=3, engram_n_heads=4,
    engram_head_dim=16, engram_vocab_size=100, engram_compressed_vocab_size=32,
    engram_pad_id=0, engram_num_embeddings=(880, 960),
    preserve_mtp=True, n_mtp_layers=3, dspark_block_size=5,
    dspark_target_layer_ids=(2, 3, 4, 5), dspark_markov_rank=64, dspark_noise_token_id=1,
    dtype="bf16",
)
tok_map = [i % 32 for i in range(4096)]
primes_seen, ts = set(), []
for _ in c_base.engram_layer_ids:
    s = 0
    for _ in range(c_base.engram_max_ngram_size - 1):
        cur = c_base.engram_vocab_size - 1
        for _ in range(c_base.engram_n_heads):
            cur += 1
            while not EG_MOD._prime(cur) or cur in primes_seen:
                cur += 1
            primes_seen.add(cur)
            s += cur
    ts.append(s)
c_base.engram_num_embeddings = tuple(ts)

def qproj_mxfp8(out_d, in_d, scale=0.05):
    w = (mx.random.normal((out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    mx.eval(wq, sc)
    return QuantizedProjection(wq, sc, 8, "mxfp8", quantize_input=True)

def qproj_mxfp4_3d(ne, out_d, in_d, scale=0.05):
    w = (mx.random.normal((ne, out_d, in_d)) * scale).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
    mx.eval(wq, sc)
    return QuantizedProjection(wq, sc, 4, "mxfp4", quantize_input=True)

mx.random.seed(20261232)
lm = L.LanguageModel(c_base)
lm.set_dtype(mx.bfloat16)
lm.set_token_map(tok_map)
lm.embed.weight = (mx.random.normal((c_base.vocab_size, c_base.dim)) * 0.1).astype(mx.bfloat16)
lm.head.weight = (mx.random.normal((c_base.vocab_size, c_base.dim)) * 0.05).astype(mx.bfloat16)
for blk in lm.layers:
    for kind in ("attn", "ffn"):
        blk[f"hc_{kind}_fn"] = (mx.random.normal((24, 4 * c_base.dim)) * 0.02).astype(mx.float32)
        blk[f"hc_{kind}_base"] = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
        blk[f"hc_{kind}_scale"] = mx.full((3,), 0.5, mx.float32)
    blk.attn.attn_sink = (mx.random.normal((c_base.n_heads,)) * 0.2).astype(mx.float32)
    blk.attn.wq_a = qproj_mxfp8(c_base.q_lora_rank, c_base.dim)
    blk.attn.wkv = qproj_mxfp8(c_base.head_dim, c_base.dim)
    blk.attn.wq_b = qproj_mxfp8(c_base.n_heads * c_base.head_dim, c_base.q_lora_rank)
    blk.attn.wo_b = qproj_mxfp8(c_base.dim, c_base.o_groups * c_base.o_lora_rank)
    woa_raw = (mx.random.normal((c_base.o_groups * c_base.o_lora_rank, c_base.n_heads * c_base.head_dim // c_base.o_groups)) * 0.05).astype(mx.bfloat16)
    wqa, sca = mx.quantize(woa_raw, group_size=32, bits=8, mode="mxfp8")[:2]
    blk.attn.wo_a.weight = mx.dequantize(wqa, sca, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    if hasattr(blk.attn, "compressor"):
        blk.attn.compressor.wkv.weight = (mx.random.normal((c_base.head_dim, c_base.dim)) * 0.05).astype(mx.bfloat16)
        blk.attn.compressor.norm.weight = (1.0 + mx.random.normal((c_base.head_dim,)) * 0.05).astype(mx.bfloat16)
        if blk.attn.compressor.ratio > 1:
            blk.attn.compressor.wgate.weight = (mx.random.normal((c_base.head_dim, c_base.dim)) * 0.05).astype(mx.bfloat16)
    if hasattr(blk.attn, "indexer"):
        blk.attn.indexer.wq_b = qproj_mxfp8(c_base.index_n_heads * c_base.index_head_dim, c_base.q_lora_rank)
        blk.attn.indexer.weights_proj.weight = (mx.random.normal((c_base.index_n_heads, c_base.dim)) * 0.05).astype(mx.bfloat16)
        if hasattr(blk.attn.indexer, "wk"):
            blk.attn.indexer.wk.weight = (mx.random.normal((c_base.index_head_dim, c_base.head_dim)) * 0.05).astype(mx.bfloat16)
            blk.attn.indexer.k_norm.weight = (1.0 + mx.random.normal((c_base.index_head_dim,)) * 0.05).astype(mx.bfloat16)
    if "engram" in blk:
        blk.engram.embed.weight = (mx.random.normal(blk.engram.embed.weight.shape) * 0.05).astype(mx.bfloat16)
        blk.engram.wkv = qproj_mxfp8(c_base.dim * (c_base.hc_mult + 1), blk.engram.wkv.weight.shape[1])
    blk.ffn.gate.weight = (mx.random.normal((c_base.n_routed_experts, c_base.dim)) * 0.05).astype(mx.bfloat16)
    blk.ffn.gate.bias = (mx.random.normal((c_base.n_routed_experts,)) * 0.05).astype(mx.float32)
    for n, od, id_ in (("w1", c_base.moe_inter_dim, c_base.dim),
                       ("w3", c_base.moe_inter_dim, c_base.dim),
                       ("w2", c_base.dim, c_base.moe_inter_dim)):
        setattr(blk.ffn.experts, n, qproj_mxfp4_3d(c_base.n_routed_experts, od, id_))
        setattr(blk.ffn.shared_experts, n, qproj_mxfp8(od, id_))
lm.configure_mtp(True, 5)
mx.eval(lm.parameters())
assert all(DF.supported(blk, c_base) for blk in lm.layers)

def seed_cache(start, seed_id):
    caches = lm.make_cache()
    mx.random.seed(seed_id)
    w_len = min(start, c_base.window_size)
    for lid, item in enumerate(caches):
        item[0] = mx.array([start], mx.int32)
        item[1] = pack_activation((mx.random.normal((1, w_len, c_base.head_dim)) * 0.2).astype(mx.bfloat16))
        ratio = item.compress_ratio
        if ratio:
            n_comp = start // ratio
            item[2] = pack_activation((mx.random.normal((1, n_comp, c_base.head_dim)) * 0.2).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation((mx.random.normal((1, n_comp, c_base.index_head_dim)) * 0.2).astype(mx.bfloat16), bits=4)
            rem = start % ratio
            item[4] = (mx.random.normal((1, rem, c_base.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, c_base.head_dim), mx.float32)
            item[5] = (mx.random.normal((1, rem, c_base.head_dim)) * 0.2).astype(mx.float32) if rem else mx.zeros((1, 0, c_base.head_dim), mx.float32)
        else:
            item[2] = pack_activation(mx.zeros((1, 0, c_base.head_dim), mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
            item[3] = pack_activation(mx.zeros((1, 0, c_base.index_head_dim), mx.bfloat16), bits=4)
            item[4] = mx.zeros((1, 0, c_base.head_dim), mx.bfloat16)
            item[5] = mx.zeros((1, 0, c_base.head_dim), mx.bfloat16)
        item[6] = mx.array([[3 + (seed_id % 5), 7 + (seed_id % 7)]], mx.int64) if lid == 0 else mx.zeros((1, 0), mx.int64)
        item.advance(start)
        mx.eval(*item.cache)
    return caches

# Track decode_block_verify invocations
verify_calls = {"count": 0}
orig_verify = DF.decode_block_verify
def counted_verify(*args, **kwargs):
    verify_calls["count"] += 1
    return orig_verify(*args, **kwargs)
DF.decode_block_verify = counted_verify

# 1. Positive parity tests across even/odd starts and L=2, 4, 8, 16, 17, 19, 24
for start_pos, seed_id in ((256, 101), (257, 202)):
    for seq_len in (2, 4, 8, 16, 17, 19, 24):
        toks = mx.array([[(10 + i * 7 + start_pos) % c_base.vocab_size for i in range(seq_len)]], mx.int32)
        next_tok = mx.array([[(99 + seq_len) % c_base.vocab_size]], mx.int32)

        # Reference: sequential R=1 decode steps
        c_ref = seed_cache(start_pos, seed_id)
        ref_logits_list, ref_cap_list = [], []
        for j in range(seq_len):
            lg, cap = lm._forward(toks[:, j : j + 1], cache=c_ref, return_dspark_hidden=True)
            mx.eval(lg, cap)
            ref_logits_list.append(lg)
            ref_cap_list.append(cap)
        ref_logits = mx.concatenate(ref_logits_list, axis=1)
        ref_cap = mx.concatenate(ref_cap_list, axis=1)

        # Fused short-suffix call
        c_new = seed_cache(start_pos, seed_id)
        verify_calls["count"] = 0
        new_logits, new_cap = lm._forward(toks, cache=c_new, return_dspark_hidden=True)
        mx.eval(new_logits, new_cap)
        # For L=17, chunk 0 (16 rows) calls decode_block_verify on 6 layers; chunk 1 (1 row) calls decode_block.
        # For L=19, 24, both chunks call decode_block_verify (12 calls).
        expected_vcalls = 6 if (seq_len <= 16 or seq_len == 17) else 12
        assert verify_calls["count"] == expected_vcalls, (
            f"start={start_pos} L={seq_len}: expected {expected_vcalls} verify calls, got {verify_calls['count']}"
        )
        assert bool(mx.array_equal(new_logits, ref_logits).item()), f"logits BIT DIFF start={start_pos} L={seq_len}"
        assert bool(mx.array_equal(new_cap, ref_cap).item()), f"dspark cap BIT DIFF start={start_pos} L={seq_len}"
        for lid in range(len(lm.layers)):
            assert c_new[lid].offset == c_ref[lid].offset
            for slot in range(7):
                assert bool(mx.array_equal(c_new[lid][slot], c_ref[lid][slot]).item()), (
                    f"cache[{lid}][{slot}] BIT DIFF start={start_pos} L={seq_len}"
                )
        ref_next = lm._forward(next_tok, cache=c_ref)
        new_next = lm._forward(next_tok, cache=c_new)
        mx.eval(ref_next, new_next)
        assert bool(mx.array_equal(new_next, ref_next).item()), f"follow-up decode BIT DIFF start={start_pos} L={seq_len}"

        # Also check return_argmax_only on L=8 and L=19
        if seq_len in (8, 19) and start_pos == 257:
            c_arg = seed_cache(start_pos, seed_id)
            arg_out = lm._forward(toks, cache=c_arg, return_argmax_only=True)
            mx.eval(arg_out)
            ref_arg = mx.argmax(ref_logits, axis=-1).astype(mx.int32)
            assert bool(mx.array_equal(arg_out, ref_arg).item()), f"argmax BIT DIFF L={seq_len}"

print("PASS 1: short-suffix fused 0-bit parity (even/odd starts, L=2..24, 1-chunk & 2-chunk, DSpark cap, caches, follow-up)")

# 2. Negative guard tests: verify decode_block_verify is NOT invoked
def assert_unfused(label, fn):
    verify_calls["count"] = 0
    out = fn()
    mx.eval(out)
    assert verify_calls["count"] == 0, f"Guard failed for {label}: got {verify_calls['count']} verify calls"

# 2a. Cold start (start = 0 < window_size)
c_cold = lm.make_cache()
assert_unfused("cold_start_0", lambda: lm._forward(mx.array([[5, 6, 7, 8, 9, 10, 11, 12]], mx.int32), cache=c_cold))

# 2b. Partial window (start = 64 < window_size = 128)
c_part = seed_cache(64, 303)
assert_unfused("partial_window_64", lambda: lm._forward(mx.array([[5, 6, 7, 8, 9, 10, 11, 12]], mx.int32), cache=c_part))

# 2c. L = 25 (> 24)
c_25 = seed_cache(256, 404)
tok25 = mx.array([[i % c_base.vocab_size for i in range(25)]], mx.int32)
assert_unfused("len_25", lambda: lm._forward(tok25, cache=c_25))

# 2d. _ds41_resume_guard present on cache layer
c_guard = seed_cache(256, 505)
c_guard[1]._ds41_resume_guard = (256, 128, c_guard[1][2], c_guard[1][3])
assert_unfused("resume_guard", lambda: lm._forward(mx.array([[5, 6, 7, 8, 9, 10, 11, 12]], mx.int32), cache=c_guard))

# 2e. Non-MMA mode (_omlx_verify_exact_all_mma = False)
lm.configure_mtp(False, 0)
c_nomma = seed_cache(256, 606)
assert_unfused("non_mma", lambda: lm._forward(mx.array([[5, 6, 7, 8, 9, 10, 11, 12]], mx.int32), cache=c_nomma))

print("OVERLAY_32_ALL_PARITY_AND_GUARDS_OK")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tmp_path}:{repo_root}"
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OVERLAY_32_ALL_PARITY_AND_GUARDS_OK" in proc.stdout
