"""Phase 3B/4 (holistic-dspark-decode) overlay integrity, Metal kernel parity, and draft-loop tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

mx = pytest.importorskip('mlx.core')
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES, apply_mtp_patches


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_all_overlays(root: Path) -> None:
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(root, filter='data')
    apply_mtp_patches(root)


def test_holistic_dspark_decode_overlay_receipt_and_chain(tmp_path):
    assert 'holistic-dspark-decode' in OVERLAYS
    idx = OVERLAYS.index('holistic-dspark-decode')
    assert idx == OVERLAYS.index('prefill-fused') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=tmp_path, check=True, capture_output=True,
        )
    receipt = json.loads((SOURCES / 'holistic-dspark-decode.json').read_text())
    assert _sha256(SOURCES / 'holistic-dspark-decode.patch') == receipt['patch_sha256']
    for rel, entry in receipt['files'].items():
        assert _sha256(tmp_path / rel) == entry['after'], rel


def test_holistic_dspark_decode_metal_parity_and_draft_loop(tmp_path):
    """End-to-end Metal verification of DSpark fusion, MarkovHead kernels, draft loop, and decode_fused cleanups."""
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace
import mlx.core as mx
import numpy as np

import ds41f_mlx.execution_identity as ei
ei._admitted_variant = SimpleNamespace(numerics="flash-1017-pre-woa-fp8-v1")

try:
    from omlx.custom_kernels.glm_moe_dsa import fast as _glm_fast
except Exception:
    _glm_fast = None

overlay_root = sys.argv[1]
sys.path.insert(0, overlay_root)
for _k in list(sys.modules):
    if _k.startswith("omlx.patches"):
        del sys.modules[_k]
import omlx
omlx.__path__.insert(0, overlay_root + "/omlx")

from omlx.patches.deepseek_v41 import (
    decode_fused as DF,
    decode_moe as DM,
    dspark as DS,
    head as HEAD,
    language as LANG,
    mtp as MTP,
)
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.quantization import QuantizedProjection
from omlx.patches.mlx_lm_mtp import batch_generator as BG
from omlx.patches.mlx_lm_mtp.deepseek_v4_dspark import DSparkContextCache

assert overlay_root in HEAD.__file__
assert overlay_root in DS.__file__
assert overlay_root in DF.__file__
assert overlay_root in BG.__file__

# 1. MarkovHead markov_project_logits & markov_argmax parity
mx.random.seed(11)
N, K = 16384, 256
w = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.1
x = mx.random.normal((1, K)).astype(mx.bfloat16) * 0.5
bias = mx.random.normal((N,)).astype(mx.float32) * 0.5
mx.eval(w, x, bias)

ref_logits = HEAD.project_logits(x, w) + bias[None, :]
new_logits = HEAD.markov_project_logits(x, w, bias=bias)
new_nobias = HEAD.markov_project_logits(x, w)
ref_nobias = HEAD.project_logits(x, w)
new_tok = HEAD.markov_argmax(x, w, bias)
ref_tok = mx.argmax(ref_logits, axis=-1).astype(mx.uint32)
mx.eval(ref_logits, new_logits, new_nobias, ref_nobias, new_tok, ref_tok)

assert float(mx.max(mx.abs(ref_logits - new_logits)).item()) < 1e-4
assert float(mx.max(mx.abs(ref_nobias - new_nobias)).item()) < 1e-4
assert bool(mx.array_equal(ref_tok, new_tok).item()), f"argmax mismatch: {ref_tok} vs {new_tok}"
print("PASS: MarkovHead project_logits + markov_argmax")

# 2. decode_fused._index_select bit-exactness vs argsort+sort
scores = mx.random.normal((1, 6, 512)).astype(mx.float32)
scores = mx.where(scores < -1.5, -float("inf"), scores)
candidates = mx.broadcast_to(mx.arange(512, dtype=mx.int32)[None, None, :] * 2, (1, 6, 512))
mx.eval(scores, candidates)
got_idx = DF._index_select(scores, 64, candidates)
order = mx.argsort(-scores, axis=-1)[..., :64].astype(mx.int32)
valid = mx.take_along_axis(scores, order, axis=-1) > -float("inf")
exp_idx = mx.sort(mx.where(valid, mx.take_along_axis(candidates, order, -1), -1), axis=-1)
mx.eval(got_idx, exp_idx)
assert bool(mx.array_equal(got_idx, exp_idx).item()), "decode_fused._index_select mismatch"
print("PASS: decode_fused._index_select bit-exact")

# 3. decode_fused._rows bit-exactness for MXFP8 QuantizedProjection (R=2..8)
w_raw = mx.random.normal((512, 1024)).astype(mx.bfloat16) * 0.05
wq, ws = mx.quantize(w_raw, group_size=32, bits=8, mode="mxfp8")[:2]
qp = QuantizedProjection(wq, ws, 8, "mxfp8", group_size=32, quantize_input=True)
v = mx.random.normal((1, 6, 1024)).astype(mx.bfloat16)
mx.eval(wq, ws, v)
got_rows = DF._rows(qp, v)
exp_rows = mx.concatenate([qp(v[:, j : j + 1]) for j in range(6)], 1)
mx.eval(got_rows, exp_rows)
assert bool(mx.array_equal(got_rows, exp_rows).item()), "decode_fused._rows MXFP8 mismatch"
print("PASS: decode_fused._rows MXFP8 bit-exact")

# 4. DSparkBlock fused vs unfused parity (realistic Flash-1017 geometry, scaled experts for speed)
cfg = ModelConfig(
    dim=1024, n_heads=8, head_dim=256, q_lora_rank=256, o_groups=4, o_lora_rank=64,
    hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20, norm_eps=1e-6,
    rope_head_dim=64, rope_theta=10000.0, compress_rope_theta=1000000.0,
    original_seq_len=4096, beta_fast=32, beta_slow=1, rope_factor=40.0,
    window_size=64, n_layers=4, n_mtp_layers=1, dspark_block_size=5,
    dspark_target_layer_ids=(1, 2, 3), dspark_markov_rank=64, dspark_noise_token_id=0,
    vocab_size=4096, moe_inter_dim=256, n_routed_experts=16, n_activated_experts=3,
    route_scale=2.5, swiglu_limit=7.0, score_func="sqrtsoftplus", norm_topk_prob=True,
    gate_temp=1.0, engram_layer_ids=(), engram_num_embeddings=(),
    kv_source_layers=(), index_source_layers=(), candidate_source_layer=-1,
    compress_ratios=(0,) * 5, preserve_mtp=True,
)
blk = DS.DSparkBlock(cfg, 0)
def make_qfp8(lin):
    w0 = mx.random.normal(lin.weight.shape).astype(mx.bfloat16) * 0.02
    q0, s0 = mx.quantize(w0, group_size=32, bits=8, mode="mxfp8")[:2]
    return QuantizedProjection(q0, s0, 8, "mxfp8", group_size=32, quantize_input=True)
for n in ("wq_a", "wkv", "wq_b", "wo_b"):
    setattr(blk.attn, n, make_qfp8(getattr(blk.attn, n)))
woa_w = mx.random.normal(blk.attn.wo_a.weight.shape).astype(mx.bfloat16) * 0.02
wq0, ws0 = mx.quantize(woa_w, group_size=32, bits=8, mode="mxfp8")[:2]
blk.attn.wo_a.weight = mx.dequantize(wq0, ws0, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
blk.attn.attn_sink = mx.random.normal(blk.attn.attn_sink.shape).astype(mx.float32) * 0.1
blk.ffn.gate.weight = mx.random.normal(blk.ffn.gate.weight.shape).astype(mx.bfloat16) * 0.05
blk.ffn.gate.bias = mx.random.normal(blk.ffn.gate.bias.shape).astype(mx.float32) * 0.25
for n, shp in [("w1", (16, 256, 1024)), ("w3", (16, 256, 1024)), ("w2", (16, 1024, 256))]:
    w0 = mx.random.normal(shp).astype(mx.bfloat16) * 0.02
    q0, s0 = mx.quantize(w0, group_size=32, bits=4, mode="mxfp4")[:2]
    setattr(blk.ffn.experts, n, QuantizedProjection(q0, s0, 4, "mxfp4", group_size=32, quantize_input=True))
for n in ("w1", "w2", "w3"):
    setattr(blk.ffn.shared_experts, n, make_qfp8(getattr(blk.ffn.shared_experts, n)))
blk["hc_attn_fn"] = mx.random.normal(blk["hc_attn_fn"].shape).astype(mx.float32) * 0.02
blk["hc_ffn_fn"] = mx.random.normal(blk["hc_ffn_fn"].shape).astype(mx.float32) * 0.02

cache = DSparkContextCache(64)
cache.append(mx.random.normal((1, 1, 32, 256)).astype(mx.bfloat16) * 0.1, start_offset=0)
h = mx.random.normal((1, 5, 4, 1024)).astype(mx.bfloat16) * 0.2
pre = mx.broadcast_to((mx.arange(4) == 0).astype(mx.float32), (1, 5, 4))
mx.eval(blk.parameters(), cache.keys, h, pre)

assert DF.supported(blk, blk._config)
hf, pf = DS.decode_dspark_block(blk, h, pre, cache, blk._config)
# Compute reference via unfused path directly
ap, ao, ac = LANG.hc_mixes(h, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base, blk._config)
h1 = LANG.hc_post(blk.attn(blk.attn_norm(LANG.hc_pre(h, pre)), cache), h, ao, ac)
fp, fo, fc = LANG.hc_mixes(h1, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk._config)
hr = LANG.hc_post(blk.ffn(blk.ffn_norm(LANG.hc_pre(h1, ap)), None), h1, fo, fc)
mx.eval(hf, pf, hr, fp)
exact_pct = float(mx.mean(hf == hr).item()) * 100.0
max_abs = float(mx.max(mx.abs(hf.astype(mx.float32) - hr.astype(mx.float32))).item())
assert exact_pct > 95.0 and max_abs < 0.05, f"DSparkBlock mismatch: exact={exact_pct:.2f}% max={max_abs}"
print(f"PASS: decode_dspark_block parity (exact={exact_pct:.2f}%, max_abs={max_abs:.4f})")

# 5. _dspark_next_drafts: greedy uses markov_argmax & stochastic uses sample_with_logprobs ONCE per token!
from ds41f_mlx.sampling import make_sampler

class FakeHost:
    def __init__(self):
        self.args = SimpleNamespace(dspark_block_size=5)
        self._omlx_dspark_decode_enabled = True
        self._omlx_dspark_confidence_threshold = 0.45
        self._omlx_dspark_confidence_min_depth = 1
        self.argmax_calls = 0
        self.markov_calls = 0
        self.embed = mx.random.normal((64, 16)).astype(mx.bfloat16)
        self.head_w = mx.random.normal((64, 16)).astype(mx.bfloat16)
        self.base_logits = mx.random.normal((1, 5, 64)).astype(mx.float32)
        self.hidden = mx.random.normal((1, 5, 32)).astype(mx.bfloat16)
        mx.eval(self.embed, self.head_w, self.base_logits, self.hidden)

    def dspark_forward(self, hidden_rows, anchor, cache, *, draft_length=None):
        return self.base_logits[:, :draft_length, :], self.hidden[:, :draft_length, :]

    def dspark_markov(self, token_ids, bias=None):
        self.markov_calls += 1
        emb = self.embed[token_ids]
        out = emb.astype(mx.float32) @ self.head_w.astype(mx.float32).T
        if bias is not None:
            out = out + bias.reshape(1, -1)
        return out, emb

    def dspark_markov_argmax(self, token_ids, bias):
        self.argmax_calls += 1
        emb = self.embed[token_ids]
        out = emb.astype(mx.float32) @ self.head_w.astype(mx.float32).T + bias.reshape(1, -1)
        return mx.argmax(out, axis=-1).astype(mx.uint32), emb

    def dspark_confidence(self, h, markov_embs):
        return mx.zeros((1, h.shape[1]), dtype=mx.float32) + 1.0

# 5a. Greedy fast path
host_g = FakeHost()
st_g = BG._MtpState(depth=5, mtp_cache=[], hist_offset=10)
gb_g = SimpleNamespace(model=host_g, samplers=[make_sampler(temp=0.0)], fallback_sampler=None, logits_processors=[[]])
BG._dspark_next_drafts(gb_g, st_g, mx.zeros((1, 1, 32)), mx.array([3], dtype=mx.uint32), None, depth=5)
mx.eval(st_g.drafts, st_g.draft_cut_k)
assert host_g.argmax_calls == 5 and host_g.markov_calls == 0
assert st_g.draft_lps == [] and st_g.draft_accept_lps == []
assert int(st_g.draft_cut_k.item()) == 5

# 5b. Stochastic path calls sample_with_logprobs ONCE per token (5 calls, NOT 10 top_p sorts)
host_s = FakeHost()
samp = make_sampler(temp=1.0, top_p=0.95)
swlp_calls = []
orig_swlp = samp.sample_with_logprobs
def counting_swlp(lp, **kw):
    swlp_calls.append(1)
    return orig_swlp(lp, **kw)
samp.sample_with_logprobs = counting_swlp
st_s = BG._MtpState(depth=5, mtp_cache=[], hist_offset=10)
gb_s = SimpleNamespace(model=host_s, samplers=[samp], fallback_sampler=None, logits_processors=[[]])
BG._dspark_next_drafts(gb_s, st_s, mx.zeros((1, 1, 32)), mx.array([3], dtype=mx.uint32), None, depth=5)
mx.eval(st_s.drafts, st_s.draft_cut_k, *st_s.draft_accept_lps)
assert host_s.argmax_calls == 0 and host_s.markov_calls == 5
assert len(swlp_calls) == 5 and len(st_s.draft_accept_lps) == 5
print("PASS: _dspark_next_drafts greedy argmax & stochastic single-sort")
'''
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    proc = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f'STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    assert 'PASS: _dspark_next_drafts greedy argmax & stochastic single-sort' in proc.stdout
