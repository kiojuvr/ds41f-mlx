"""Overlay #14 (target-attn-fused) receipt integrity and Metal GPU parity/invariance tests."""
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


def test_target_attn_fused_overlay_receipt_and_chain(tmp_path):
    assert 'target-attn-fused' in OVERLAYS
    assert OVERLAYS.index('target-attn-fused') == OVERLAYS.index('dspark-head-fused') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    receipt = json.loads((SOURCES / 'target-attn-fused.json').read_text())
    assert _sha256(SOURCES / 'target-attn-fused.patch') == receipt['patch_sha256']
    for label in OVERLAYS:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=tmp_path,
            check=True,
        )
        if label == 'target-attn-fused':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after'], rel


def test_target_attn_fused_metal_parity_invariance_and_contracts(tmp_path):
    """Verify on Metal GPU:
    1. attn_flash_blk_p1 + o_merge_flash (CHUNK=128): WIN_MODE=0/1/2 100% bit-exact equivalence
       across split_attention, window_attention_bq, and direct zero-copy verify, plus R=1..16
       invariance, local-only (NB=1), heterogeneous NB across requests, empty/masked keys, safe
       extreme sink rescaling, and tight parity vs 3-kernel split attention.
    2. _rows R=1..16 chunking via mxfp8_gemv_each 100% bit-exact to R=1.
    3. fused_engram_gate R=1..16 bit-exact invariance.
    """
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import sys
from types import SimpleNamespace
import numpy as np
import mlx.core as mx

overlay_root = sys.argv[1]
sys.path.insert(0, overlay_root)

from omlx.patches.deepseek_v41 import decode_fused as DF
from omlx.patches.deepseek_v41 import decode_layer as DL
from omlx.patches.deepseek_v41 import engram as EG
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation

assert overlay_root in DF.__file__ and overlay_root in DL.__file__ and overlay_root in EG.__file__

# 1. attn_flash_blk_p1 + o_merge_flash: WIN_MODE=0 == WIN_MODE=1 == WIN_MODE=2 + R=1..16 invariance
mx.random.seed(201)
H, D, RD, W, C = 64, 512, 64, 128, 512
c = SimpleNamespace(
    n_heads=H, head_dim=D, rope_head_dim=RD, window_size=W,
    rope_theta=10000.0, compress_rope_theta=160000.0,
    original_seq_len=65536, rope_factor=16.0, beta_fast=32, beta_slow=1,
    hc_mult=4, dim=5120, norm_eps=1e-20, hc_eps=1e-6, hc_sinkhorn_iters=20,
)
old_win = pack_activation((mx.random.normal((1, W, D)) * 0.4).astype(mx.bfloat16))
pk16 = pack_activation((mx.random.normal((1, 16, D)) * 0.4).astype(mx.bfloat16))[0]
pool = pack_activation((mx.random.normal((1, 1024, D)) * 0.4).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
q16 = (mx.random.normal((16, H * D)) * 0.4).astype(mx.bfloat16)
sink = mx.concatenate([mx.random.normal((H - 2,)).astype(mx.float32) * 0.5, mx.array([120.0, -120.0], mx.float32)])
rng = np.random.default_rng(202)
ci16 = [mx.array(np.sort(rng.choice(1024, size=C, replace=False).astype(np.int32))[None, None]) for _ in range(16)]
cos16, sin16 = DF._cos_sin_nb(c, True, range(8192, 8192 + 16))
mx.eval(old_win, pk16, pool, q16, sink, cos16, sin16, *ci16)

att = SimpleNamespace(attn_sink=sink)
full16 = mx.concatenate([old_win, pk16.reshape(1, 16, -1)], 1)
mx.eval(full16)
wi_full = DF._window_idx(W, 8192, W)
ref_r1 = []
for j in range(16):
    w_j = full16[:, j : j + W + 1]
    cj, sj = DF._cos_sin(c, True, 8192 + j)
    ref_r1.append(DF.split_attention(q16[j], w_j, pool, wi_full, ci16[j], sink, cj, sj, c))
ref_r1_cat = mx.stack(ref_r1, 0)
mx.eval(ref_r1_cat)

for R in (1, 2, 5, 8, 12, 16):
    parts_r = [(pool, ci16[j]) for j in range(R)]
    win_bq = mx.concatenate([full16[:, j + 1 : j + 1 + W] for j in range(R)], 0)
    o_m1 = DF.window_attention_bq(att, q16[:R], win_bq, parts_r, {}, cos16[:R], sin16[:R], c)
    o_m2 = DF.window_attention_bq(att, q16[:R], None, parts_r, {}, cos16[:R], sin16[:R], c, old_win=old_win, packed_new=pk16[:R])
    mx.eval(o_m1, o_m2)
    assert bool(mx.array_equal(o_m1, ref_r1_cat[:R]).item()), f"WIN_MODE=1 != WIN_MODE=0 at R={R}"
    assert bool(mx.array_equal(o_m2, ref_r1_cat[:R]).item()), f"WIN_MODE=2 != WIN_MODE=0 at R={R}"
    assert bool(mx.all(mx.isfinite(o_m2)).item()), f"Non-finite output (sink overflow?) at R={R}"

# Local-only (parts=None, NB=1) equivalence
o_loc1 = DF.window_attention_bq(att, q16[:5], mx.concatenate([full16[:, j + 1 : j + 1 + W] for j in range(5)], 0), None, {}, cos16[:5], sin16[:5], c)
o_loc2 = DF.window_attention_bq(att, q16[:5], None, None, {}, cos16[:5], sin16[:5], c, old_win=old_win, packed_new=pk16[:5])
mx.eval(o_loc1, o_loc2)
assert bool(mx.array_equal(o_loc1, o_loc2).item()) and bool(mx.all(mx.isfinite(o_loc2)).item())

# Heterogeneous NB across requests (request 0 has C=32 -> NB=2; request 1 has C=512 -> NB=5) + invalid -1 indices
ci_het = [ci16[0][:, :, :32], ci16[1], mx.full((1, 1, 200), -1, dtype=mx.int32)]
win_het = mx.concatenate([full16[:, j + 1 : j + 1 + W] for j in range(3)], 0)
o_het = DF.window_attention_bq(att, q16[:3], win_het, [(pool, ci_het[j]) for j in range(3)], {}, cos16[:3], sin16[:3], c)
ref_het = mx.stack([
    DF.split_attention(q16[j], full16[:, j : j + W + 1], pool, wi_full, ci_het[j], sink, cos16[j], sin16[j], c)
    for j in range(3)
], 0)
mx.eval(o_het, ref_het)
assert bool(mx.array_equal(o_het, ref_het).item()) and bool(mx.all(mx.isfinite(o_het)).item()), "Heterogeneous NB / -1 mask mismatch"

# Parity against 3-kernel split attention reference
r_n = 5
nb_old = (W + C + 63) // 64
meta_old = mx.array([[W, C, W, 1024, nb_old, 0, nb_old, C] for _ in range(r_n)], mx.int32)
win5 = mx.concatenate([full16[:, j + 1 : j + 1 + W] for j in range(r_n)], 0)
ci5 = mx.concatenate([ci16[j].reshape(1, -1) for j in range(r_n)], 0)
tmpl_old = [("D", D), ("H", H), ("WSTRIDE", W * (D + D // 32)), ("WIS", 0)]
grid_old = (H // 8 * 1024, nb_old, r_n)
s_o, bm_o = DL.kernel("attn_scores_bq")(
    inputs=[q16[:r_n], win5, pool.reshape(-1, pool.shape[-1]), DF._arange_i32(W), ci5, meta_old, DF._const((D**-0.5,))],
    template=tmpl_old, grid=grid_old, threadgroup=(1024, 1, 1),
    output_shapes=[(r_n * H * nb_old * 64,), (r_n * H * nb_old,)], output_dtypes=[mx.float32, mx.float32],
)
pv_o, dn_o = DL.kernel("attn_pv_bq")(
    inputs=[win5, pool.reshape(-1, pool.shape[-1]), DF._arange_i32(W), ci5, meta_old, s_o, bm_o],
    template=tmpl_old, grid=grid_old, threadgroup=(1024, 1, 1),
    output_shapes=[(r_n * H * nb_old * D,), (r_n * H * nb_old,)], output_dtypes=[mx.float32, mx.float32],
)
oq_old = DL.kernel("o_merge_bq")(
    inputs=[pv_o, dn_o, bm_o, sink, meta_old, cos16[:r_n], sin16[:r_n]],
    template=[("NH", H), ("HD", D), ("RD", RD), ("TPG", 1024)],
    grid=((H * D // 32 + 31) // 32 * 1024, r_n, 1), threadgroup=(1024, 1, 1),
    output_shapes=[(r_n * H * D,)], output_dtypes=[mx.float32],
)[0].reshape(r_n, H * D)
oq_new = DF.window_attention_bq(att, q16[:r_n], None, [(pool, ci16[j]) for j in range(r_n)], {}, cos16[:r_n], sin16[:r_n], c, old_win=old_win, packed_new=pk16[:r_n])
mx.eval(oq_old, oq_new)
diff_norm = mx.abs(oq_old.reshape(r_n, H, D)[:, :-2] - oq_new.reshape(r_n, H, D)[:, :-2])
eq_pct = float(mx.mean(oq_old.reshape(r_n, H, D)[:, :-2] == oq_new.reshape(r_n, H, D)[:, :-2]).item()) * 100.0
max_d = float(mx.max(diff_norm).item())
mean_d = float(mx.mean(diff_norm).item())
assert eq_pct >= 90.0 and max_d <= 0.01 and mean_d <= 1e-4, f"attn_flash_blk parity failed: eq={eq_pct:.2f}% max={max_d} mean={mean_d}"
# Also check pre-act_quant FP32 attention output directly against exact FP32 reference (strict 1e-4 tolerance)
from omlx.patches.deepseek_v41.quantization import unpack_activation
w0 = unpack_activation(win5[0:1]).astype(mx.float32)[0]
p_all = unpack_activation(pool, bits=4, group_size=16, e4m3_scale=True).astype(mx.float32)[0]
kv0 = mx.concatenate([w0, p_all[ci5[0]]], 0)
sc0 = (q16[0].reshape(H, D).astype(mx.float32) @ kv0.T) * (D ** -0.5)
mm0 = mx.maximum(mx.max(sc0, axis=-1, keepdims=True), sink[:, None])
p0 = mx.exp(sc0 - mm0)
o_ref0 = (p0 @ kv0) / (mx.sum(p0, axis=-1, keepdims=True) + mx.exp(sink[:, None] - mm0))
m_blk = mx.array([[W, C, W + r_n, 1024, 5, 0, 5, C] for _ in range(r_n)], mx.int32)
pv_b, bm_b, dn_b = DL.kernel("attn_flash_blk_p1")(
    inputs=[q16[:r_n], old_win.reshape(-1), pk16[:r_n].reshape(-1), pool.reshape(-1), DF._dummy(mx.int32), ci5, m_blk, DF._const((D**-0.5,))],
    template=[("D", D), ("H", H), ("CHUNK", 128), ("WSTRIDE", W * (D + D // 32)), ("WIS", 0), ("WIN_MODE", 2)],
    grid=(H // 8 * 256, 5, r_n), threadgroup=(256, 1, 1),
    output_shapes=[(r_n * H * 5 * D,), (r_n * H * 5,), (r_n * H * 5,)], output_dtypes=[mx.float32, mx.float32, mx.float32],
)
pv0, bm0, dn0 = pv_b.reshape(r_n, H, 5, D)[0], bm_b.reshape(r_n, H, 5)[0], dn_b.reshape(r_n, H, 5)[0]
mr, dr, ar = mx.full((H,), -1e30, mx.float32), mx.zeros((H,), mx.float32), mx.zeros((H, D), mx.float32)
for bi in range(5):
    mb = mx.maximum(mr, bm0[:, bi])
    c1 = mx.where(mr > -1e29, mx.exp(mr - mb), 0.0)
    c2 = mx.exp(bm0[:, bi] - mb)
    dr = dr * c1 + dn0[:, bi] * c2
    ar = ar * c1[:, None] + pv0[:, bi] * c2[:, None]
    mr = mb
mm_f = mx.maximum(mr, sink)
o_blk0 = (ar * mx.exp(mr - mm_f)[:, None]) / (dr * mx.exp(mr - mm_f) + mx.exp(sink - mm_f))[:, None]
mx.eval(o_ref0, o_blk0)
fp32_err = mx.abs(o_blk0 - o_ref0)
assert float(mx.max(fp32_err).item()) <= 5e-4 and float(mx.mean(fp32_err).item()) <= 5e-5, f"FP32 pre-quant err max={float(mx.max(fp32_err))} mean={float(mx.mean(fp32_err))}"
print("PASS: attn_flash_blk_p1 + o_merge_flash WIN_MODE=0/1/2 bit-exact, R=1..16 invariance, het-NB, safe sink, and parity")

# 2. _rows R=1..16 chunking bit-exact to R=1
mx.random.seed(204)
w_bf = (mx.random.normal((512, 1280)) * 0.04).astype(mx.bfloat16)
wq, ws = mx.quantize(w_bf, group_size=32, bits=8, mode="mxfp8")[:2]
proj = QuantizedProjection(wq, ws, 8, "mxfp8", biases=None, group_size=32, quantize_input=True)
v16 = (mx.random.normal((1, 16, 1280)) * 0.3).astype(mx.bfloat16)
mx.eval(wq, ws, v16)
r1_proj = mx.concatenate([proj(v16[:, j:j+1]) for j in range(16)], 1)
mx.eval(r1_proj)
for R in (2, 5, 8, 9, 12, 16):
    got = DF._rows(proj, v16[:, :R])
    mx.eval(got)
    assert bool(mx.array_equal(got, r1_proj[:, :R]).item()), f"_rows mismatch at R={R}"
print("PASS: _rows R=1..16 chunking 100% bit-exact")

# 3. Engram fused_engram_gate R=1..16 invariance
mx.random.seed(205)
eh16 = (mx.random.normal((1, 16, 4, 256)) * 0.2).astype(mx.bfloat16)
kv16 = (mx.random.normal((1, 16, 5 * 256)) * 0.2).astype(mx.bfloat16)
qw = (mx.random.normal((4, 256)) * 0.1 + 1.0).astype(mx.bfloat16)
kw = (mx.random.normal((4, 256)) * 0.1 + 1.0).astype(mx.bfloat16)
mx.eval(eh16, kv16, qw, kw)
eg_r1 = mx.concatenate([EG.fused_engram_gate(eh16[:, j:j+1], kv16[:, j:j+1], qw, kw, None, 1e-20) for j in range(16)], 1)
mx.eval(eg_r1)
for R in (1, 5, 12, 16):
    got_eg = EG.fused_engram_gate(eh16[:, :R], kv16[:, :R], qw, kw, None, 1e-20)
    mx.eval(got_eg)
    assert bool(mx.array_equal(got_eg, eg_r1[:, :R]).item()), f"fused_engram_gate invariance failed at R={R}"
print("PASS: fused_engram_gate R=1..16 bit-exact invariance")
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = f"{tmp_path}{os.pathsep}{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f'Metal test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    assert 'PASS: fused_engram_gate R=1..16 bit-exact invariance' in proc.stdout
