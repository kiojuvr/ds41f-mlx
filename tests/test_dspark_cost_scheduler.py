"""Overlay #17 (dspark-cost-scheduler) receipt integrity, DP math, and small-model E2E tests."""
from __future__ import annotations

import hashlib
import json
import math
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


def test_overlay_17_receipt_and_chain(tmp_path):
    assert 'dspark-cost-scheduler' in OVERLAYS
    assert OVERLAYS.index('dspark-cost-scheduler') == OVERLAYS.index('prefill-attn-act-fused') + 1

    receipt = json.loads((SOURCES / 'dspark-cost-scheduler.json').read_text())
    patch = SOURCES / 'dspark-cost-scheduler.patch'
    assert _sha256(patch) == receipt['patch_sha256']

    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS:
        p = SOURCES / f'{label}.patch'
        if label == 'dspark-cost-scheduler':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['before']
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(p)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label == 'dspark-cost-scheduler':
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after']


def test_mtp_lifecycle_passes_cost_curve_and_falls_back():
    from ds41f_mlx.runtime import mtp_lifecycle as ml

    seen_new = []

    class NewStubLM:
        _config = NS(dspark_block_size=5, n_mtp_layers=3, dspark_target_layer_ids=(37, 38, 39))

        def configure_mtp(
            self,
            enabled,
            depth,
            *,
            confidence_threshold=None,
            confidence_min_depth=1,
            confidence_cost_curve=None,
        ):
            seen_new.append((enabled, depth, confidence_threshold, confidence_min_depth, confidence_cost_curve))

        def mtp_validate_committed_context(self, cache):
            return True

        def mtp_take_committed_context(self, cache):
            return []

        def mtp_install_committed_context(self, cache, rings):
            pass

    cfg = NS(speculation_enabled=True, preserve_mtp=True, omlx_path=None, stop_token_ids=())
    cache = [NS(size=lambda: 3) for _ in range(40)]
    dspark_ctx = NS(frontier=3, caches=[NS(offset=3) for _ in range(3)])
    sess = ml.OMLXMTPGenerationSession(
        model=NS(language_model=NewStubLM()),
        config=cfg,
        initial_cache=cache,
        initial_token_ids=[1, 2, 3],
        dspark_context=dspark_ctx,
        max_tokens=8,
        batch_generator_factory=lambda *a, **kw: NS(close=lambda: None),
    )
    assert seen_new == [
        (
            True,
            5,
            ml.DSPARK_CONFIDENCE_THRESHOLD,
            ml.DSPARK_CONFIDENCE_MIN_DEPTH,
            ml.DSPARK_CONFIDENCE_COST_CURVE,
        )
    ]
    sess._closed = True


def test_cost_scheduler_dp_decisions_and_small_model_e2e(tmp_path):
    """Verify False-Keep / False-Cut / min_k=0 / scale-invariance / extrapolation & E2E bit-exactness."""
    _extract_with_overlays(tmp_path, len(OVERLAYS))
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import math, sys
from types import SimpleNamespace as NS
import mlx.core as mx
import ds41f_mlx.execution_identity as ei
from ds41f_mlx.mtp_identity import VARIANTS
ei._admitted_variant = VARIANTS['flash-original-woa-v1'] if 'flash-original-woa-v1' in VARIANTS else ei._admitted_variant
ei.numerical_profile = lambda: 'flash-original-woa-v1'

import omlx.patches.deepseek_v41.mtp as mmod
import omlx.patches.mlx_lm_mtp.batch_generator as bg
import omlx.patches.mlx_lm_mtp.cache_rollback as cr
import omlx.patches.mlx_lm_mtp.context_copy as cc
assert str(sys.argv[1]) in mmod.__file__
assert str(sys.argv[1]) in bg.__file__

from ds41f_mlx.runtime.mtp_lifecycle import DSPARK_CONFIDENCE_COST_CURVE
from ds41f_mlx.sampling import make_sampler

def logit_of(p):
    return math.log(p / (1.0 - p))

class FakeHost:
    def __init__(self, probs, *, cost_curve=DSPARK_CONFIDENCE_COST_CURVE, threshold=0.45, min_depth=0):
        self.args = NS(dspark_block_size=len(probs))
        self._omlx_dspark_decode_enabled = True
        self._omlx_dspark_confidence_threshold = threshold
        self._omlx_dspark_confidence_min_depth = min_depth
        self._omlx_dspark_confidence_cost_curve = cost_curve
        self._omlx_dspark_confidence_cost_arr = (
            mx.array(cost_curve, dtype=mx.float32) if cost_curve is not None else None
        )
        self._probs = probs
        self._base_logits = mx.zeros((1, len(probs), 16), dtype=mx.float32)
        self._hidden = mx.zeros((1, len(probs), 8), dtype=mx.bfloat16)

    def dspark_forward(self, hidden_rows, anchor, cache, *, draft_length=None):
        return self._base_logits[:, :draft_length, :], self._hidden[:, :draft_length, :]

    def dspark_markov_argmax(self, token_ids, bias):
        return mx.array([1], dtype=mx.uint32), mx.zeros((1, 4), dtype=mx.bfloat16)

    def dspark_confidence(self, h, markov_embs):
        return mx.array([[logit_of(p) for p in self._probs[: h.shape[1]]]], dtype=mx.float32)

def run_cut(probs, *, cost_curve=DSPARK_CONFIDENCE_COST_CURVE, threshold=0.45, min_depth=0):
    host = FakeHost(probs, cost_curve=cost_curve, threshold=threshold, min_depth=min_depth)
    st = bg._MtpState(depth=len(probs), mtp_cache=[], hist_offset=4)
    gb = NS(model=host, samplers=[make_sampler(temp=0.0)], fallback_sampler=None, logits_processors=[[]])
    bg._dspark_next_drafts(gb, st, mx.zeros((1, 1, 8)), mx.array([2], dtype=mx.uint32), None, depth=len(probs))
    mx.eval(st.drafts, st.draft_cut_k)
    return int(st.draft_cut_k.item())

# 1. False Keep under legacy threshold 0.45 -> cost-aware DP cuts to k=2
fk_probs = [0.60, 0.55, 0.50, 0.48, 0.46]
assert run_cut(fk_probs, cost_curve=None, threshold=0.45, min_depth=1) == 5
assert run_cut(fk_probs, cost_curve=DSPARK_CONFIDENCE_COST_CURVE, threshold=0.45, min_depth=0) == 2

# 2. False Cut under legacy threshold 0.45 -> cost-aware DP extends past the dip
fc_probs = [0.99, 0.99, 0.98, 0.42, 0.95]
assert run_cut(fc_probs, cost_curve=None, threshold=0.45, min_depth=1) == 3
assert run_cut(fc_probs, cost_curve=DSPARK_CONFIDENCE_COST_CURVE, threshold=0.45, min_depth=0) == 5
fc_probs_deep = [0.99, 0.99, 0.43, 0.98, 0.98]
assert run_cut(fc_probs_deep, cost_curve=None, threshold=0.45, min_depth=1) == 2
assert run_cut(fc_probs_deep, cost_curve=DSPARK_CONFIDENCE_COST_CURVE, threshold=0.45, min_depth=0) == 5

# 3. Very low confidence -> k=0 when min_depth=0, k=1 when min_depth=1
low_probs = [0.10, 0.10, 0.10, 0.10, 0.10]
assert run_cut(low_probs, min_depth=0) == 0
assert run_cut(low_probs, min_depth=1) == 1

# 4. Very high confidence -> full k=5
high_probs = [0.95, 0.95, 0.95, 0.95, 0.95]
assert run_cut(high_probs, min_depth=0) == 5

# 5. Positive scale invariance of cost curve
scaled = tuple(v * 2.5 for v in DSPARK_CONFIDENCE_COST_CURVE)
for probs in (fk_probs, fc_probs, low_probs, high_probs):
    assert run_cut(probs, cost_curve=DSPARK_CONFIDENCE_COST_CURVE) == run_cut(probs, cost_curve=scaled)

# 6. Linear extrapolation when depth exceeds short cost curve
assert run_cut([0.95, 0.95, 0.95, 0.95, 0.95], cost_curve=(30.0, 38.0, 43.0)) == 5

# 7. E2E small_model greedy bit-exactness + stochastic stability with cost_curve & min_depth=0
from tests.test_compressed_growth import small_model
from mlx_lm.generate import BatchGenerator

bg.apply()
cr.apply()
cc.ENABLED = False

# Invalid cost curves rejected by configure_mtp
bad_model = small_model()
for bad in ((1.0,), (30.0, 0.0), (30.0, -5.0), (30.0, float('nan')), (30.0, float('inf'))):
    try:
        bad_model.configure_mtp(True, 3, confidence_cost_curve=bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f'expected ValueError for {bad}')

prompt = [3, 4, 5, 6, 7, 8]

def run_greedy(cost_curve, threshold=None, min_depth=0):
    model = small_model()
    model.configure_mtp(
        True,
        3,
        confidence_threshold=threshold,
        confidence_min_depth=min_depth,
        confidence_cost_curve=cost_curve,
    )
    gen = BatchGenerator(
        model,
        sampler=lambda lp: mx.argmax(lp, axis=-1),
        max_tokens=32,
        prefill_batch_size=1,
        completion_batch_size=1,
    )
    gen.insert([prompt], max_tokens=[32])
    out = []
    stats = None
    try:
        for _ in range(120):
            _, responses = gen.next()
            gb = gen._generation_batch
            if gb is not None and getattr(gb, '_omlx_mtp_state', None) is not None:
                stats = gb._omlx_mtp_state.stats
            for r in responses:
                out.append(int(r.token))
                if r.finish_reason:
                    return out, stats
        raise AssertionError('greedy did not finish')
    finally:
        gen.close()

ref_toks, _ = run_greedy(None, threshold=None)
thr_toks, _ = run_greedy(None, threshold=0.45, min_depth=1)
dp0_toks, dp0_stats = run_greedy(DSPARK_CONFIDENCE_COST_CURVE, threshold=0.45, min_depth=0)
dp1_toks, dp1_stats = run_greedy(DSPARK_CONFIDENCE_COST_CURVE, threshold=0.45, min_depth=1)
# Steep cost curve forces k=0 zero_cycles -> verify k=0 path stays 100% bit-exact!
steep_toks, steep_stats = run_greedy((10.0, 1000.0, 2000.0, 3000.0), threshold=None, min_depth=0)

assert dp0_toks == ref_toks == thr_toks == dp1_toks == steep_toks
assert steep_stats.zero_cycles > 0
assert steep_stats.confidence_cuts > 0

# Stochastic with min_depth=0 and cost curve
mx.random.seed(20261216)
model = small_model()
model.configure_mtp(True, 3, confidence_cost_curve=DSPARK_CONFIDENCE_COST_CURVE, confidence_min_depth=0)
gen = BatchGenerator(
    model,
    sampler=make_sampler(temp=0.8, top_p=0.95),
    max_tokens=24,
    prefill_batch_size=1,
    completion_batch_size=1,
)
gen.insert([prompt], max_tokens=[24])
stoch = []
try:
    for _ in range(120):
        _, responses = gen.next()
        for r in responses:
            stoch.append(int(r.token))
            if r.finish_reason:
                break
        if len(stoch) >= 24:
            break
finally:
    gen.close()
assert len(stoch) == 24
print('COST_SCHEDULER_ALL_PASS', dp0_stats.confidence_cuts, steep_stats.zero_cycles)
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
    assert 'COST_SCHEDULER_ALL_PASS' in proc.stdout
