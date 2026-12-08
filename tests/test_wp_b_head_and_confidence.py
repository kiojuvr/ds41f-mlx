"""WP-B1 (head-wide-rows) and WP-B2 (dspark-confidence-cut) overlay & runtime tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace as NS

import pytest

mx = pytest.importorskip('mlx.core')
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES, apply_mtp_patches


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


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def wpb_heads(tmp_path_factory):
    idx_hw = OVERLAYS.index('head-weight-once')
    idx_wide = OVERLAYS.index('head-wide-rows')
    assert idx_wide == idx_hw + 1

    base_root = tmp_path_factory.mktemp('wpb-head-base')
    wide_root = tmp_path_factory.mktemp('wpb-head-wide')
    _extract_with_overlays(base_root, idx_hw + 1)
    _extract_with_overlays(wide_root, idx_wide + 1)

    rel = Path('omlx/patches/deepseek_v41/head.py')
    return dict(
        base=_load_mod('wpb_head_base', base_root / rel),
        wide=_load_mod('wpb_head_wide', wide_root / rel),
        base_path=base_root / rel,
        wide_path=wide_root / rel,
        receipt=json.loads((SOURCES / 'head-wide-rows.json').read_text()),
    )


def test_wpb_overlay_receipts_and_chain(tmp_path):
    assert 'head-wide-rows' in OVERLAYS and 'dspark-confidence-cut' in OVERLAYS
    assert OVERLAYS.index('dspark-confidence-cut') == OVERLAYS.index('head-wide-rows') + 1
    with tarfile.open(SOURCES / 'omlx-source.tar.gz') as archive:
        archive.extractall(tmp_path, filter='data')
    for label in OVERLAYS:
        patch = SOURCES / f'{label}.patch'
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(patch)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        if label in ('head-wide-rows', 'dspark-confidence-cut'):
            receipt = json.loads((SOURCES / f'{label}.json').read_text())
            assert _sha256(patch) == receipt['patch_sha256']
            for rel, entry in receipt['files'].items():
                assert _sha256(tmp_path / rel) == entry['after']


def _kernel_used(module, x, weight) -> bool:
    hits = []

    def factory(*args, **kwargs):
        hits.append(kwargs.get('template'))
        shapes = kwargs.get('output_shapes') or [(*x.shape[:-1], weight.shape[0])]
        dtypes = kwargs.get('output_dtypes') or [mx.float32]
        return [mx.zeros(shape, dtype=dtype) for shape, dtype in zip(shapes, dtypes)]

    orig = module._kernel
    module._kernel = lambda: factory
    try:
        out = module.project_logits(x, weight)
        mx.eval(out)
    finally:
        module._kernel = orig
    return len(hits)


@pytest.mark.parametrize('rows,expected_calls', [
    (0, 0),
    (1, 1),
    (5, 1),
    (6, 1),
    (8, 1),
    (12, 1),
    (13, 2),
    (16, 2),
    (17, 2),
    (18, 0),
    (32, 0),
])
def test_head_wide_rows_dispatch_band(wpb_heads, rows, expected_calls):
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    w = mx.zeros((4096, 5120), dtype=mx.bfloat16)
    x = mx.zeros((1, rows, 5120), dtype=mx.bfloat16)
    assert _kernel_used(wpb_heads['wide'], x, w) == expected_calls


def test_head_wide_rows_bit_exact_1_to_17_rows_2d_and_3d(wpb_heads):
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    mx.random.seed(20261208)
    w = mx.random.normal((4096, 5120)).astype(mx.bfloat16)
    x = mx.random.normal((17, 5120)).astype(mx.bfloat16)
    mx.eval(w, x)

    # Per-row single-query reference from the admitted head-weight-once kernel.
    refs = []
    for r in range(17):
        y1 = wpb_heads['base'].project_logits(x[r : r + 1], w)
        mx.eval(y1)
        refs.append(y1)

    for nq in (1, 2, 5, 6, 8, 12, 13, 16, 17):
        # 2D input
        y2d = wpb_heads['wide'].project_logits(x[:nq], w)
        # 3D input (batch=1, seq=nq, dim=5120)
        y3d = wpb_heads['wide'].project_logits(x[:nq][None, :, :], w)
        mx.eval(y2d, y3d)
        assert y2d.shape == (nq, 4096) and y2d.dtype == mx.float32
        assert y3d.shape == (1, nq, 4096) and y3d.dtype == mx.float32
        assert bool(mx.array_equal(y2d, y3d[0]))
        for r in range(nq):
            assert bool(mx.array_equal(y2d[r : r + 1], refs[r])), f'nq={nq} row={r} diverged from NQ=1'

    # 1..5 must be bit-exact with head-weight-once multi-row calls too.
    for nq in range(1, 6):
        y_base = wpb_heads['base'].project_logits(x[:nq], w)
        y_wide = wpb_heads['wide'].project_logits(x[:nq], w)
        mx.eval(y_base, y_wide)
        assert bool(mx.array_equal(y_base, y_wide))


def test_head_wide_rows_fallback_guards(wpb_heads):
    if not mx.metal.is_available():
        pytest.skip('Metal device required')
    # Non-BF16 weight, odd width, small width, small vocab, CPU all fall back.
    for w_shape, dtype, cpu in [
        ((4096, 5120), mx.float16, False),
        ((4096, 258), mx.bfloat16, False),
        ((4096, 128), mx.bfloat16, False),
        ((1024, 256), mx.bfloat16, False),
        ((4096, 5120), mx.bfloat16, True),
    ]:
        w = mx.zeros(w_shape, dtype=dtype)
        x = mx.zeros((6, w_shape[1]), dtype=mx.bfloat16)
        prev = mx.default_device()
        if cpu:
            mx.set_default_device(mx.cpu)
        try:
            assert _kernel_used(wpb_heads['wide'], x, w) == 0
        finally:
            if cpu:
                mx.set_default_device(prev)


def test_confidence_cut_unit_behavior_and_quiesce_cleanup(tmp_path, monkeypatch):
    """Test overlaid mtp.py + batch_generator.py confidence cut without touching installed site-packages."""
    _extract_with_overlays(tmp_path, len(OVERLAYS))
    mtp_mod_path = tmp_path / 'omlx/patches/deepseek_v41/mtp.py'
    bg_mod_path = tmp_path / 'omlx/patches/mlx_lm_mtp/batch_generator.py'
    mtp_src = mtp_mod_path.read_text()
    bg_src = bg_mod_path.read_text()

    # Structural verification of overlaid symbols.
    assert 'class ConfidenceDepthController(AcceptanceDepthController):' in mtp_src
    assert 'def dspark_confidence(self, hidden, markov_embeddings):' in mtp_src
    assert 'confidence_cuts: int = 0' in bg_src
    assert 'draft_cut_k: Optional[Any] = None' in bg_src
    assert 'mx.async_eval(state.drafts, state.draft_cut_k)' in bg_src

    # Verify ConfidenceDepthController preserves max_depth across rejections.
    ns = {'__name__': 'omlx.patches.deepseek_v41.mtp', '__package__': 'omlx.patches.deepseek_v41'}
    exec(compile(
        '\n'.join(mtp_src.splitlines()[:44]),
        str(mtp_mod_path),
        'exec',
    ), ns)
    acc_ctrl = ns['AcceptanceDepthController'](5)
    acc_ctrl.observe(5, 0, 10.0)
    assert acc_ctrl.cur == 1

    conf_ctrl = ns['ConfidenceDepthController'](5)
    conf_ctrl.observe(5, 0, 10.0)
    assert conf_ctrl.cur == 5
    assert conf_ctrl.should_exit() is False

    # Verify quiesce clears draft_cut_k cleanly.
    from collections import deque
    from test_m29_mtp_lifecycle import FakeCache, FakeLM, FakeRing
    from ds41f_mlx.runtime.mtp_lifecycle import (
        CanonicalTransportHistory,
        canonical_quiesce_native_singleton,
    )

    st = NS(
        mtp_cache=[FakeRing(3) for _ in range(3)],
        queue=deque([(4, None, 'bonus')]),
        hist_offset=3,
        context_copy=object(),
        copy_drafts=False,
        drafts=object(),
        draft_cut_k=mx.array(2, dtype=mx.int32),
    )
    h = CanonicalTransportHistory(prompt_tokens=(1, 2, 3))
    canonical_quiesce_native_singleton(
        language_model=FakeLM(),
        target_cache=[FakeCache(3) for _ in range(40)],
        mtp_state=st,
        history=h,
        mx=NS(),
        queue_pop=lambda q: q.popleft(),
    )
    assert st.draft_cut_k is None
    assert st.drafts is None


def test_mtp_lifecycle_uses_dspark_block_size_over_n_mtp_layers():
    """OMLXMTPGenerationSession configures depth from dspark_block_size (5), not n_mtp_layers (3)."""
    from ds41f_mlx.runtime import mtp_lifecycle as ml

    seen = []

    class StubLM:
        _config = NS(dspark_block_size=5, n_mtp_layers=3, dspark_target_layer_ids=(37, 38, 39))

        def configure_mtp(self, enabled, depth, *, confidence_threshold=None, confidence_min_depth=1):
            seen.append((enabled, depth, confidence_threshold, confidence_min_depth))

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
        model=NS(language_model=StubLM()),
        config=cfg,
        initial_cache=cache,
        initial_token_ids=[1, 2, 3],
        dspark_context=dspark_ctx,
        max_tokens=8,
        batch_generator_factory=lambda *a, **kw: NS(close=lambda: None),
    )
    assert seen == [(True, 5, ml.DSPARK_CONFIDENCE_THRESHOLD, ml.DSPARK_CONFIDENCE_MIN_DEPTH)]
    sess._closed = True


def test_overlaid_dspark_confidence_cut_e2e_small_model(tmp_path):
    """Run overlaid 7-patch oMLX end-to-end on synthetic small_model (greedy + stochastic)."""
    _extract_with_overlays(tmp_path, len(OVERLAYS))
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import os, sys
import mlx.core as mx
import ds41f_mlx.execution_identity as ei
from ds41f_mlx.mtp_identity import VARIANTS
ei._admitted_variant = VARIANTS['flash-original-woa-v1'] if 'flash-original-woa-v1' in VARIANTS else ei._admitted_variant
ei.numerical_profile = lambda: 'flash-original-woa-v1'

import omlx.patches.deepseek_v41.head as hmod
import omlx.patches.deepseek_v41.mtp as mmod
import omlx.patches.mlx_lm_mtp.batch_generator as bg
import omlx.patches.mlx_lm_mtp.cache_rollback as cr
import omlx.patches.mlx_lm_mtp.context_copy as cc
assert str(sys.argv[1]) in hmod.__file__
assert str(sys.argv[1]) in mmod.__file__
assert str(sys.argv[1]) in bg.__file__

from tests.test_compressed_growth import small_model
from mlx_lm.generate import BatchGenerator
from omlx.utils.sampling import make_sampler

bg.apply()
cr.apply()
cc.ENABLED = False

prompt = [3, 4, 5, 6, 7, 8]

def run_greedy(threshold, min_depth=1):
    model = small_model()
    model.configure_mtp(True, 3, confidence_threshold=threshold, confidence_min_depth=min_depth)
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
        for _ in range(100):
            _, responses = gen.next()
            gb = gen._generation_batch
            if gb is not None and getattr(gb, '_omlx_mtp_state', None) is not None:
                stats = gb._omlx_mtp_state.stats
            for r in responses:
                out.append(int(r.token))
                if r.finish_reason:
                    return out, stats
        raise AssertionError('greedy generation did not finish')
    finally:
        gen.close()

base_toks, base_stats = run_greedy(None)
assert base_stats.confidence_cuts == 0
assert base_stats.confidence_saved_rows == 0

# Force aggressive cut (threshold=0.9999 -> cuts down to min_depth=1 on every cycle)
cut_toks, cut_stats = run_greedy(0.9999, min_depth=1)
assert cut_toks == base_toks, f'greedy token mismatch under confidence cut: {cut_toks} != {base_toks}'
assert cut_stats.confidence_cuts > 0
assert cut_stats.confidence_saved_rows > 0

# Threshold 0.0 -> never cuts, keeps full depth=3 via ConfidenceDepthController
full_toks, full_stats = run_greedy(0.0, min_depth=1)
assert full_toks == base_toks
assert full_stats.confidence_cuts == 0

# Stochastic sampling (temp=0.8) with mid threshold exercises Leviathan/Chen with sliced draft_accept_lps
mx.random.seed(20261208)
model = small_model()
model.configure_mtp(True, 3, confidence_threshold=0.5, confidence_min_depth=1)
gen = BatchGenerator(
    model,
    sampler=make_sampler(temp=0.8, top_p=0.95),
    max_tokens=24,
    prefill_batch_size=1,
    completion_batch_size=1,
)
gen.insert([prompt], max_tokens=[24])
stoch_out = []
try:
    for _ in range(100):
        _, responses = gen.next()
        for r in responses:
            stoch_out.append(int(r.token))
            if r.finish_reason:
                break
        if len(stoch_out) >= 24:
            break
finally:
    gen.close()
assert len(stoch_out) == 24
print('E2E_SMALL_MODEL_OK', cut_stats.confidence_cuts, cut_stats.confidence_saved_rows)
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
    assert 'E2E_SMALL_MODEL_OK' in proc.stdout

