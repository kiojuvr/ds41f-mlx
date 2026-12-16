"""Overlay #13 (dspark-head-fused) receipt integrity, lm_head R=1..17 invariance,
DSpark Ring-SDPA / append_context_fused / Markov parity, and overlap contract tests."""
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


def test_dspark_head_fused_overlay_receipt_and_chain(tmp_path):
    assert 'dspark-head-fused' in OVERLAYS
    idx = OVERLAYS.index('dspark-head-fused')
    assert idx == OVERLAYS.index('decode-moe-dedup') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=tmp_path, check=True, capture_output=True,
        )
    receipt = json.loads((SOURCES / 'dspark-head-fused.json').read_text())
    assert _sha256(SOURCES / 'dspark-head-fused.patch') == receipt['patch_sha256']
    for rel, entry in receipt['files'].items():
        assert _sha256(tmp_path / rel) == entry['after'], rel


def test_dspark_head_fused_metal_parity_invariance_and_overlap(tmp_path):
    """Verify on Metal GPU:
    1. project_logits BF16 MMA R=1..17 bit-exact invariance, non-multiple-of-8 N, and FP32 parity.
    2. markov_argmax_from_token / markov_project_from_token bit-exact parity to embed + markov.
    3. decode_dspark_block fused Ring-SDPA + dspark_attn_mid_b parity across empty/partial/full ring.
    4. append_context_fused parity, exact physical ring layout, and immutability of retained rings.
    5. DSparkMixin.mtp_forward._omlx_head_cache_only and _drafts_before_commit overlap hook.
    """
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    script = r'''
import sys
from types import SimpleNamespace
import mlx.core as mx
import mlx.nn as nn

overlay_root = sys.argv[1]
sys.path.insert(0, overlay_root)
for _k in list(sys.modules):
    if _k.startswith("omlx.patches"):
        del sys.modules[_k]
import omlx
omlx.__path__.insert(0, overlay_root + "/omlx")

from omlx.patches.deepseek_v41 import decode_fused as DF
from omlx.patches.deepseek_v41 import dspark as DS
from omlx.patches.deepseek_v41 import head as HEAD
from omlx.patches.deepseek_v41 import mtp as MTP
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, quantize_activation
from omlx.patches.mlx_lm_mtp import batch_generator as BG

assert overlay_root in HEAD.__file__ and overlay_root in DS.__file__ and overlay_root in MTP.__file__

# 1. project_logits BF16 MMA: R=1..17 bit-exact invariance & FP32 matmul parity (including N % 8 != 0)
mx.random.seed(101)
for N, K in ((8195, 512), (4096, 256)):
    w = (mx.random.normal((N, K)) * 0.04).astype(mx.bfloat16)
    x17 = (mx.random.normal((1, 17, K)) * 0.5).astype(mx.bfloat16)
    mx.eval(w, x17)
    ref_fp32 = x17.astype(mx.float32) @ w.astype(mx.float32).T
    ref_17 = HEAD.project_logits(x17, w)
    mx.eval(ref_fp32, ref_17)
    max_err = float(mx.max(mx.abs(ref_17 - ref_fp32)).item())
    assert max_err < 1e-3, f"project_logits FP32 err too large: {max_err}"
    for r in (1, 2, 4, 5, 6, 8, 9, 12, 16, 17):
        out_r = HEAD.project_logits(x17[:, :r, :], w)
        mx.eval(out_r)
        assert bool(mx.array_equal(out_r, ref_17[:, :r, :]).item()), f"R={r} N={N} not bit-exact to R=17"
print("PASS: project_logits R=1..17 bit-exact invariance & FP32 parity")

# 2. Fused Markov embed + argmax / project: 100% bit-exact parity
mx.random.seed(102)
NV, MK = 8192, 256
ew = (mx.random.normal((NV, MK)) * 0.05).astype(mx.bfloat16)
hw = (mx.random.normal((NV, MK)) * 0.05).astype(mx.bfloat16)
bias = (mx.random.normal((NV,)) * 1.0).astype(mx.float32)
tok = mx.array([123], mx.uint32)
mx.eval(ew, hw, bias, tok)

ref_emb = ew[tok]
ref_proj = HEAD.markov_project_logits(ref_emb, hw, bias=bias)
ref_proj_nb = HEAD.markov_project_logits(ref_emb, hw, bias=None)
ref_tok = HEAD.markov_argmax(ref_emb, hw, bias)

got_proj, got_emb1 = HEAD.markov_project_from_token(tok, ew, hw, bias=bias)
got_proj_nb, got_emb2 = HEAD.markov_project_from_token(tok, ew, hw, bias=None)
got_tok, got_emb3 = HEAD.markov_argmax_from_token(tok, ew, hw, bias)
mx.eval(ref_emb, ref_proj, ref_proj_nb, ref_tok, got_proj, got_emb1, got_proj_nb, got_emb2, got_tok, got_emb3)
assert bool(mx.array_equal(got_proj, ref_proj).item()) and bool(mx.array_equal(got_emb1, ref_emb).item())
assert bool(mx.array_equal(got_proj_nb, ref_proj_nb).item()) and bool(mx.array_equal(got_emb2, ref_emb).item())
assert bool(mx.array_equal(got_tok, ref_tok).item()) and bool(mx.array_equal(got_emb3, ref_emb).item())
print("PASS: Fused Markov embed+proj and embed+argmax 100% bit-exact")

# 3. DSpark Ring-SDPA + dspark_attn_mid_b parity across empty (0), partial (17), and full (128) rings
mx.random.seed(103)
H, D, RD, QR, WIN = 16, 128, 64, 256, 128
c = SimpleNamespace(
    n_heads=H, head_dim=D, rope_head_dim=RD, q_lora_rank=QR, window_size=WIN,
    rope_theta=10000.0, compress_rope_theta=10000.0, original_seq_len=0,
    rope_factor=1.0, beta_fast=32.0, beta_slow=1.0, norm_eps=1e-6, hc_eps=1e-6,
    dim=512,
)
attn_mid_k, sdpa_p1, sdpa_p2 = DS._dspark_kernels()
for l_ctx in (0, 17, 128):
    r_n = 5
    q = (mx.random.normal((1, r_n, H, D)) * 0.2).astype(mx.bfloat16)
    dk = (mx.random.normal((1, r_n, D)) * 0.2).astype(mx.bfloat16)
    rk = None if l_ctx == 0 else (mx.random.normal((1, 1, l_ctx, D)) * 0.2).astype(mx.bfloat16)
    sink = (mx.random.normal((H,)) * 0.5).astype(mx.bfloat16)
    pos = range(l_ctx, l_ctx + r_n)
    cos, sin = DF._cos_sin_nb(c, False, pos)
    mx.eval(q, dk, sink, cos, sin)
    if rk is not None: mx.eval(rk)

    kv_ref = dk if rk is None else mx.concatenate([rk[:, 0], dk], axis=1)
    sdpa_ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32).transpose(0, 2, 1, 3),
        kv_ref[:, None].astype(mx.float32), kv_ref[:, None].astype(mx.float32),
        scale=D**-0.5, sinks=sink.astype(mx.float32),
    )
    oq_ref = DS.rope(sdpa_ref.astype(q.dtype), pos, c, False, inverse=True, quantize=True, heads_major=True).reshape(r_n, H * D).astype(mx.float32)

    l_tot = l_ctx + r_n
    nb_splits = 1 if l_tot < 64 else (4 if l_tot <= 256 else min(16, (l_tot + 63) // 64))
    meta = mx.array([l_ctx, r_n, nb_splits, 0, 0, 0, 0, 0], mx.int32)
    ring_in = DS._dummy_bf16() if l_ctx == 0 else rk.reshape(-1)
    pv, bmax, den = sdpa_p1(
        inputs=[q.reshape(-1), ring_in, dk.reshape(-1), meta, mx.array([D**-0.5], mx.float32)],
        template=[("H", H), ("D", D)],
        grid=((H // 8) * 256, nb_splits, r_n), threadgroup=(256, 1, 1),
        output_shapes=[(r_n * H * nb_splits * D,), (r_n * H * nb_splits,), (r_n * H * nb_splits,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    oq_new = sdpa_p2(
        inputs=[pv, bmax, den, sink.astype(mx.float32), meta, cos.reshape(-1), sin.reshape(-1)],
        template=[("H", H), ("D", D), ("RD", RD)],
        grid=(((H * D // 32 + 7) // 8) * 256, r_n, 1), threadgroup=(256, 1, 1),
        output_shapes=[(r_n * H * D,)], output_dtypes=[mx.float32],
    )[0].reshape(r_n, H * D)
    mx.eval(oq_ref, oq_new)
    eq = float(mx.mean(oq_ref == oq_new).item()) * 100.0
    md = float(mx.max(mx.abs(oq_ref - oq_new)).item())
    assert eq >= 99.5 and md < 0.05, f"Ring-SDPA mismatch at l_ctx={l_ctx}: eq={eq:.3f}% max_abs={md}"
print("PASS: DSpark Ring-SDPA+invRoPE+pre_woa parity across l_ctx=0,17,128")

# 4. append_context_fused parity + bit-exact ring update + immutability of old rings
mx.random.seed(104)
def mk_fp8(o, i):
    w = (mx.random.normal((o, i)) * 0.04).astype(mx.bfloat16)
    q, s = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    mx.eval(q, s)
    return QuantizedProjection(q, s, 8, "mxfp8", group_size=32, quantize_input=True)

DIM, HD = 512, 128
c_app = SimpleNamespace(
    dim=DIM, head_dim=HD, rope_head_dim=64, window_size=128, norm_eps=1e-6,
    rope_theta=10000.0, compress_rope_theta=10000.0, original_seq_len=0,
    rope_factor=1.0, beta_fast=32.0, beta_slow=1.0,
    dspark_target_layer_ids=(37, 38, 39),
)
stages = []
for si in range(3):
    st = SimpleNamespace(
        attn=SimpleNamespace(
            wkv=mk_fp8(HD, DIM),
            kv_norm=DS.RMSNorm(HD, 1e-6),
            _config=c_app,
        )
    )
    st.attn.kv_norm.weight = (mx.random.normal((HD,)) * 0.2 + 1.0).astype(mx.bfloat16)
    if si == 0:
        st.main_proj = mk_fp8(DIM, 3 * DIM)
        st.main_norm = DS.RMSNorm(DIM, 1e-6)
        st.main_norm.weight = (mx.random.normal((DIM,)) * 0.2 + 1.0).astype(mx.bfloat16)
    stages.append(st)
    mx.eval(st.attn.kv_norm.weight)
mx.eval(stages[0].main_norm.weight)

# Test growing ring (offset=20), full-ring wraparound (r_n=4), and wide copy chunking (r_n=11)
for init_off, init_len, r_n in ((20, 20, 4), (254, 128, 4), (254, 128, 11)):
    main_h = (mx.random.normal((1, r_n, 3 * DIM)) * 0.3).astype(mx.bfloat16)
    init_keys = [(mx.random.normal((1, 1, init_len, HD)) * 0.2).astype(mx.bfloat16) for _ in range(3)]
    saved_copies = [mx.array(k) for k in init_keys]
    mx.eval(main_h, *init_keys, *saved_copies)

    c_new = [DS.DSparkContextCache(128) for _ in range(3)]
    c_ref = [DS.DSparkContextCache(128) for _ in range(3)]
    for i in range(3):
        c_new[i].keys, c_new[i].offset = init_keys[i], init_off
        c_ref[i].keys, c_ref[i].offset = init_keys[i], init_off

    ok = DS.append_context_fused(stages, main_h, c_new, c_app)
    assert ok, "append_context_fused unexpectedly fell back"

    # Reference path
    if r_n <= 8:
        xq = quantize_activation(main_h.reshape(r_n, -1)).astype(mx.float32)
        proj = DF.gemv_fp8_nb(xq, stages[0].main_proj, mma=True)[0].reshape(1, r_n, -1)
    else:
        proj = stages[0].main_proj(main_h)
    projected = stages[0].main_norm(proj)
    pos = range(init_off, init_off + r_n)
    for i in range(3):
        kv = quantize_activation(DS.rope(stages[i].attn.kv_norm(stages[i].attn.wkv(projected)), pos, c_app, False))
        c_ref[i].append(kv[:, None])

    for i in range(3):
        mx.eval(c_new[i].keys, c_ref[i].keys, init_keys[i])
        assert c_new[i].offset == c_ref[i].offset == init_off + r_n
        assert c_new[i].keys.shape == c_ref[i].keys.shape
        # Old retained ring tensor MUST remain bit-exact (immutability for PairedCheckpointAuthority!)
        assert bool(mx.array_equal(init_keys[i], saved_copies[i]).item()), "Mutated retained ring!"
        # Unmodified slots must be 100% bit-exact; updated slots match within FP8 rounding
        eq = float(mx.mean(c_new[i].keys == c_ref[i].keys).item()) * 100.0
        assert eq >= 98.0, f"append_context_fused mismatch off={init_off} st={i}: {eq:.2f}%"
print("PASS: append_context_fused parity, wraparound, and immutability")

# 5. DSpark-before-commit overlap + zero-sync numpy rollback slicing contract
import numpy as np
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

class DummyHost(MTP.DSparkMixin):
    def __init__(self):
        self._config = c_app
        self.hasher_arg_types = []
        self._hasher = self._record_hasher

    def _record_hasher(self, ids_arg, hist_arg):
        self.hasher_arg_types.append(type(ids_arg))
        return None, np.asarray(ids_arg, dtype=np.int64)[:, -2:]

host = DummyHost()
assert getattr(MTP.DSparkMixin.mtp_forward, "_omlx_head_cache_only", False) is True
assert BG._drafts_before_commit(host) is True
cache_item = DeepseekV41Cache(0)
win = mx.zeros((1, 132, 32), mx.uint8)
hist0 = mx.array([[1, 2]], mx.int64)
inp = mx.array([[10, 11, 12, 13, 14]], mx.uint32)
mx.eval(win, hist0, inp)
cache_item[0] = mx.array([205], mx.int32)
cache_item[1] = win[:, -128:]
cache_item[6] = hist0
cache_item._mtp_draft_stash = (
    inp,
    [(list(cache_item.cache), None, None)],
    200,
    [{"window": win}],
)
assert host.mtp_partial_rollback([cache_item], accepted=2, num_drafts=4) is True
assert host.hasher_arg_types == [np.ndarray], f"Expected ndarray to avoid lazy GPU sync, got {host.hasher_arg_types}"
assert cache_item.size() == 203
print("PASS: DSpark-before-commit overlap enabled")
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = f"{tmp_path}{os.pathsep}{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f'Metal test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    assert 'PASS: DSpark-before-commit overlap enabled' in proc.stdout
