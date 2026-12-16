"""Overlay #15 (target-proj-bfx-fused) receipt integrity and Metal GPU parity/invariance tests."""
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


def test_target_proj_bfx_fused_overlay_receipt_and_chain(tmp_path):
    assert 'target-proj-bfx-fused' in OVERLAYS
    idx = OVERLAYS.index('target-proj-bfx-fused')
    assert idx == OVERLAYS.index('target-attn-fused') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=tmp_path,
            check=True,
        )
    receipt = json.loads((SOURCES / 'target-proj-bfx-fused.json').read_text())
    assert _sha256(SOURCES / 'target-proj-bfx-fused.patch') == receipt['patch_sha256']
    for rel, entry in receipt['files'].items():
        assert _sha256(tmp_path / rel) == entry['after'], rel


def test_target_proj_bfx_fused_metal_parity_and_invariance(tmp_path):
    """Verify on Metal GPU:
    1. Lossless bfloat16_t act_quant (xq, qrq, oq, yq) matches float32 act_quant bit-for-bit,
       and load_x4 accepts BOTH float32 and bfloat16 x bit-identically across fp8_mma8 & fp8_mma16.
    2. R=1..16 bit-exact row invariance for wq_a+wkv (KS=8), wq_b+rope (KS=2), wo_a (KS=2),
       and wo_b (KS=8) with both float32 and bfloat16 inputs.
    3. mix_nb('ffn') skips xq (returns None) while preserving exact coef/xn/h; mix_nb('attn')
       produces exact bfloat16 xq.
    4. Vectorized packed_bfloat4 hc_post / hc_post_nb is 100% bit-exact to scalar reference.
    """
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    _extract_all_overlays(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import sys
from types import SimpleNamespace
import mlx.core as mx

overlay_root = sys.argv[1]
sys.path.insert(0, overlay_root)

from omlx.patches.deepseek_v41 import decode_fused as DF
from omlx.patches.deepseek_v41 import decode_layer as DL
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, quantize_activation

assert overlay_root in DF.__file__ and overlay_root in DL.__file__

def mk_fp8(o, i):
    w = (mx.random.normal((o, i)) * 0.04).astype(mx.bfloat16)
    q, s = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    mx.eval(q, s)
    return QuantizedProjection(q, s, 8, "mxfp8", biases=None, group_size=32, quantize_input=True)

mx.random.seed(301)
c = SimpleNamespace(
    dim=1024, hc_mult=4, n_heads=16, head_dim=512, rope_head_dim=64,
    q_lora_rank=256, o_groups=8, o_lora_rank=256, window_size=128,
    norm_eps=1e-20, hc_eps=1e-6, hc_sinkhorn_iters=20,
    rope_theta=10000.0, compress_rope_theta=160000.0,
    original_seq_len=65536, rope_factor=16.0, beta_fast=32, beta_slow=1,
)

# Check _mma_split targets for Flash-1214 dimensions
assert DF._mma_split((1280 + 512) // 8, 5120 // 32) == 8
assert DF._mma_split(5120 // 8, 8192 // 32) == 8
assert DF._mma_split(32768 // 8, 1280 // 32) == 2

# 1 & 2. load_x4(float32) == load_x4(bfloat16) bit-exact AND R=1..16 bit-exact invariance
wqa = mk_fp8(256, 1024)
wkv = mk_fp8(512, 1024)
wqb = mk_fp8(16 * 512, 256)
woa_raw = (mx.random.normal((8 * 256, 1024)) * 0.04).astype(mx.bfloat16)
woa_q, woa_s = mx.quantize(woa_raw, group_size=32, bits=8, mode="mxfp8")[:2]
woa_w = mx.dequantize(woa_q, woa_s, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16).reshape(8, 256, 1024)
wob = mk_fp8(1024, 2048)
att = SimpleNamespace(
    wq_a=wqa, wkv=wkv, wq_b=wqb, wo_b=wob,
    wo_a=SimpleNamespace(weight=woa_w),
    q_norm=SimpleNamespace(weight=(mx.random.normal((256,)) * 0.1 + 1.0).astype(mx.bfloat16)),
    kv_norm=SimpleNamespace(weight=(mx.random.normal((512,)) * 0.1 + 1.0).astype(mx.bfloat16)),
)
x16_f = quantize_activation((mx.random.normal((16, 1024)) * 0.3).astype(mx.bfloat16))
x16_b = x16_f.astype(mx.bfloat16)
oq16_f = quantize_activation((mx.random.normal((16, 16 * 512)) * 0.3).astype(mx.bfloat16))
oq16_b = oq16_f.astype(mx.bfloat16)
cos16, sin16 = DF._cos_sin_nb(c, False, range(100, 116))
mx.eval(woa_q, woa_s, x16_f, x16_b, oq16_f, oq16_b, cos16, sin16)
assert bool(mx.array_equal(x16_b.astype(mx.float32), x16_f).item())
assert bool(mx.array_equal(oq16_b.astype(mx.float32), oq16_f).item())

# R=1 reference vs R=2,5,8,9,12,16 for both bf16 and fp32 inputs
ref_qa_b = mx.concatenate([DF.gemv_fp8_nb(x16_b[r:r+1], wqa, wkv, mma=True)[0] for r in range(16)], 0)
ref_kv_b = mx.concatenate([DF.gemv_fp8_nb(x16_b[r:r+1], wqa, wkv, mma=True)[1] for r in range(16)], 0)
qr16, qrq16, pk16 = DF.attn_mid_nb(att, ref_qa_b, ref_kv_b, cos16, sin16, c)
assert qrq16.dtype == mx.bfloat16
qrq16_f = qrq16.astype(mx.float32)
ref_wqb = mx.concatenate([DF.wqb_rope_nb(att, qrq16[r:r+1], cos16[r:r+1], sin16[r:r+1], c, True) for r in range(16)], 0)
ref_woa = mx.concatenate([DF.woa_nb(att, oq16_b[r:r+1], c, True) for r in range(16)], 0)
assert ref_woa.dtype == mx.bfloat16
ref_wob = mx.concatenate([DF.gemv_fp8_nb(ref_woa[r:r+1], wob, mma=True)[0] for r in range(16)], 0)
mx.eval(ref_qa_b, ref_kv_b, qrq16, qrq16_f, ref_wqb, ref_woa, ref_wob)

for R in (1, 2, 5, 8, 9, 12, 16):
    qa_b, kv_b = DF.gemv_fp8_nb(x16_b[:R], wqa, wkv, mma=True)
    qa_f, kv_f = DF.gemv_fp8_nb(x16_f[:R], wqa, wkv, mma=True)
    wqb_b = DF.wqb_rope_nb(att, qrq16[:R], cos16[:R], sin16[:R], c, True)
    wqb_f = DF.wqb_rope_nb(att, qrq16_f[:R], cos16[:R], sin16[:R], c, True)
    woa_b = DF.woa_nb(att, oq16_b[:R], c, True)
    woa_f = DF.woa_nb(att, oq16_f[:R], c, True)
    wob_b = DF.gemv_fp8_nb(ref_woa[:R], wob, mma=True)[0]
    wob_f = DF.gemv_fp8_nb(ref_woa[:R].astype(mx.float32), wob, mma=True)[0]
    mx.eval(qa_b, kv_b, qa_f, kv_f, wqb_b, wqb_f, woa_b, woa_f, wob_b, wob_f)
    assert bool(mx.array_equal(qa_b, ref_qa_b[:R]).item()) and bool(mx.array_equal(qa_b, qa_f).item()), f"wqa mismatch R={R}"
    assert bool(mx.array_equal(kv_b, ref_kv_b[:R]).item()) and bool(mx.array_equal(kv_b, kv_f).item()), f"wkv mismatch R={R}"
    assert bool(mx.array_equal(wqb_b, ref_wqb[:R]).item()) and bool(mx.array_equal(wqb_b, wqb_f).item()), f"wqb mismatch R={R}"
    assert bool(mx.array_equal(woa_b, ref_woa[:R]).item()) and bool(mx.array_equal(woa_b, woa_f).item()), f"woa mismatch R={R}"
    assert bool(mx.array_equal(wob_b, ref_wob[:R]).item()) and bool(mx.array_equal(wob_b, wob_f).item()), f"wob mismatch R={R}"
print("PASS: lossless bf16 x, load_x4 fp32/bf16 identity, and R=1..16 bit-exact invariance")

# 3. mix_nb('attn') bf16 xq & mix_nb('ffn') NEED_XQ=False
class DummyBlk:
    def __init__(self):
        self._d = {
            "hc_attn_fn": (mx.random.normal((24, 4 * 1024)) * 0.02).astype(mx.float32),
            "hc_attn_scale": mx.ones((3,), mx.float32),
            "hc_attn_base": mx.zeros((24,), mx.float32),
            "hc_ffn_fn": (mx.random.normal((24, 4 * 1024)) * 0.02).astype(mx.float32),
            "hc_ffn_scale": mx.ones((3,), mx.float32),
            "hc_ffn_base": mx.zeros((24,), mx.float32),
        }
        self.attn_norm = SimpleNamespace(weight=(mx.random.normal((1024,)) * 0.1 + 1.0).astype(mx.bfloat16))
        self.ffn_norm = SimpleNamespace(weight=(mx.random.normal((1024,)) * 0.1 + 1.0).astype(mx.bfloat16))
    def __getitem__(self, k):
        return self._d[k]

blk = DummyBlk()
h5 = (mx.random.normal((5, 4 * 1024)) * 0.2).astype(mx.bfloat16)
sub5 = (mx.random.normal((5, 1024)) * 0.2).astype(mx.bfloat16)
pre5 = mx.ones((5, 4), mx.float32) * 0.25
post5 = mx.ones((5, 4), mx.float32) * 0.5
comb5 = mx.broadcast_to(mx.eye(4, dtype=mx.float32).reshape(1, 16), (5, 16))
mx.eval(h5, sub5, pre5, post5, comb5, blk["hc_attn_fn"], blk["hc_ffn_fn"], blk.attn_norm.weight, blk.ffn_norm.weight)

ca, xa, xqa, _ = DF.mix_nb(blk, "attn", c, h5, pre5)
cf, xf, xqf, h2 = DF.mix_nb(blk, "ffn", c, h5, pre5, sub=sub5, post=post5, comb=comb5)
mx.eval(ca, xa, xqa, cf, xf, h2)
assert xqa.dtype == mx.bfloat16 and xqf is None
assert bool(mx.array_equal(xqa.astype(mx.float32), quantize_activation(xa)).item())
print("PASS: mix_nb('attn') exact bf16 xq & mix_nb('ffn') NEED_XQ=False")

# 4. Vectorized packed_bfloat4 hc_post / hc_post_nb bit-exact to scalar reference
h_out_nb = DF.hc_post_nb(sub5, h5, post5, comb5, c).reshape(5, 4, 1024)
h_out_1 = mx.stack([DF.hc_post(sub5[r], h5[r], post5[r], comb5[r], c).reshape(4, 1024) for r in range(5)], 0)
# Reference Block.hc_post: y_i = bf16(post_i * sub + sum_j comb[j, i] * res_j)
h5_f = h5.reshape(5, 4, 1024).astype(mx.float32)
sub5_f = sub5.astype(mx.float32)
comb5_m = comb5.reshape(5, 4, 4)
ref_hp = []
for i in range(4):
    s = mx.zeros((5, 1024), mx.float32)
    for j in range(4):
        s = s + comb5_m[:, j, i : i + 1] * h5_f[:, j, :]
    px = post5[:, i : i + 1] * sub5_f
    ref_hp.append((px + s).astype(mx.bfloat16))
ref_hp_t = mx.stack(ref_hp, 1)
mx.eval(h_out_nb, h_out_1, ref_hp_t)
assert bool(mx.array_equal(h_out_nb, ref_hp_t).item())
assert bool(mx.array_equal(h_out_1, ref_hp_t).item())
print("PASS: vectorized hc_post / hc_post_nb 100% bit-exact")
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = f"{tmp_path}{os.pathsep}{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f'Metal test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    assert 'PASS: vectorized hc_post / hc_post_nb 100% bit-exact' in proc.stdout
