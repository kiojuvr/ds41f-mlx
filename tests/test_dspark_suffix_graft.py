"""Overlay #18 (dspark-suffix-graft) receipt integrity, ContextCopy.propose_graft contracts, and E2E tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace as NS

import pytest

mx = pytest.importorskip('mlx.core')
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_with_overlays(root: Path, count: int) -> None:
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(root, filter='data')
    for label in OVERLAYS[:count]:
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(SOURCES / f'{label}.patch')],
            cwd=root,
            check=True,
            capture_output=True,
        )


def test_overlay_18_receipt_and_chain(tmp_path):
    assert 'dspark-suffix-graft' in OVERLAYS
    idx = OVERLAYS.index('dspark-suffix-graft')
    assert idx == OVERLAYS.index('dspark-cost-scheduler') + 1

    receipt = json.loads((SOURCES / 'dspark-suffix-graft.json').read_text())
    patch = SOURCES / 'dspark-suffix-graft.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS[: idx + 1]:
        p = SOURCES / f'{label}.patch'
        if label == 'dspark-suffix-graft':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before']
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'dspark-suffix-graft':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after']


def test_propose_graft_contracts_and_small_model_e2e(tmp_path):
    """Verify min_match=7, 2 vs 10 cap, image exclusion, frontier safety, backoff & greedy bit-exactness."""
    _extract_with_overlays(tmp_path, len(OVERLAYS))
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import sys
import mlx.core as mx
import ds41f_mlx.execution_identity as ei
from ds41f_mlx.mtp_identity import VARIANTS
ei._admitted_variant = VARIANTS['flash-original-woa-v1'] if 'flash-original-woa-v1' in VARIANTS else ei._admitted_variant
ei.numerical_profile = lambda: 'flash-original-woa-v1'

import omlx.patches.mlx_lm_mtp.context_copy as cc_mod
import omlx.patches.mlx_lm_mtp.batch_generator as bg
import omlx.patches.mlx_lm_mtp.cache_rollback as cr
assert str(sys.argv[1]) in cc_mod.__file__
assert str(sys.argv[1]) in bg.__file__

# 1. ContextCopy.propose_graft precision & boundary contracts
IMG = 129264
cc = cc_mod.ContextCopy(image_token_id=IMG)
# History: 10-token phrase [10..19] followed by continuation [100..111], then filler [50..60],
# plus a shorter 7-token phrase [20..26] followed by [200..209].
hist = list(range(10, 20)) + list(range(100, 112)) + list(range(50, 60)) + list(range(20, 27)) + list(range(200, 210))
# Sync consumed frontier (append a dummy pending anchor at end)
cc.sync(hist, [999], len(hist))
assert len(cc.ids) == len(hist)

# 1a. 6-token match rejected under strict min_match=7
cc2 = cc_mod.ContextCopy(image_token_id=IMG)
cc2.sync(hist + [14], [15], len(hist) + 1)
# Query tail [..., 14, 15, 16, 17, 18, 19] has 6 tokens matching [14..19] -> must return []
assert cc2.propose_graft(14, [15, 16, 17, 18, 19], room=10) == []

# 1b. 7-token match -> capped at max_short=2 (stays inside R<=8 mma8!)
cc3 = cc_mod.ContextCopy(image_token_id=IMG)
cc3.sync(hist + [20], [21], len(hist) + 1)
# Query tail [20, 21, 22, 23, 24, 25, 26] -> 7-token match -> returns first 2 tokens [200, 201]
res_short = cc3.propose_graft(21, [22, 23, 24, 25, 26], room=10)
assert res_short == [200, 201], res_short

# 1c. >=10-token match -> allows up to max_long=10 (capped by room)
cc4 = cc_mod.ContextCopy(image_token_id=IMG)
cc4.sync(hist + [10, 11, 12, 13], [14], len(hist) + 4)
res_long = cc4.propose_graft(14, [15, 16, 17, 18, 19], room=8)
assert res_long == list(range(100, 108)), res_long

# 1d. image_token_id in continuation truncates before image token; in query breaks match
cc_img = cc_mod.ContextCopy(image_token_id=IMG)
hist_img = list(range(10, 20)) + [301, 302, IMG, 304, 305] + list(range(50, 60))
cc_img.sync(hist_img + [10, 11, 12, 13], [14], len(hist_img) + 4)
assert cc_img.propose_graft(14, [15, 16, 17, 18, 19], room=10) == [301, 302]

# 1e. observe_graft 2-miss -> 8-cycle quiet backoff, then recovers
cc4.observe_graft(0)
assert cc4.propose_graft(14, [15, 16, 17, 18, 19], room=4) == [100, 101, 102, 103]
cc4.observe_graft(0)
for _ in range(8):
    assert cc4.propose_graft(14, [15, 16, 17, 18, 19], room=4) == []
assert cc4.propose_graft(14, [15, 16, 17, 18, 19], room=4) == [100, 101, 102, 103]
cc4.observe_graft(3)
assert cc4.graft_misses == 0

# 2. E2E small_model greedy bit-exactness with suffix_graft=True
from tests.test_compressed_growth import small_model
from mlx_lm.generate import BatchGenerator
from ds41f_mlx.runtime.mtp_lifecycle import DSPARK_CONFIDENCE_COST_CURVE

bg.apply()
cr.apply()
cc_mod.ENABLED = True

prompt = [3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5, 6, 7, 8]

def run(graft):
    model = small_model()
    model.configure_mtp(
        True,
        3,
        confidence_cost_curve=DSPARK_CONFIDENCE_COST_CURVE,
        confidence_min_depth=0,
        suffix_graft=graft,
    )
    gen = BatchGenerator(
        model,
        sampler=lambda lp: mx.argmax(lp, axis=-1),
        max_tokens=28,
        prefill_batch_size=1,
        completion_batch_size=1,
    )
    gen.insert([prompt], max_tokens=[28])
    out = []
    try:
        for _ in range(120):
            _, responses = gen.next()
            for r in responses:
                out.append(int(r.token))
                if r.finish_reason:
                    return out
        raise AssertionError('did not finish')
    finally:
        gen.close()

assert run(False) == run(True)
print('SUFFIX_GRAFT_ALL_PASS')
'''
    env = dict(**{k: v for k, v in __import__('os').environ.items() if k != 'PYTHONPATH'})
    env['PYTHONPATH'] = f'{tmp_path}:{repo_root}'
    proc = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'
    assert 'SUFFIX_GRAFT_ALL_PASS' in proc.stdout
