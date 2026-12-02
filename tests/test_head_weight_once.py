"""Pin the WP-V1 few-row BF16 head overlay to the installed contract.

The pre-overlay head is taken from the retained oMLX archive; the byte hash is
also the recorded `before` identity, so the four preceding overlays (which do
not touch this file) cannot change the baseline. The candidate applies the new
patch in a scratch tree. No donor installation, model checkpoint or local
source directory is used. The test pins two claims:

  * the applicability predicate and matmul fallback are unchanged (1-5 rows /
    BF16 / width%4 / width>=256 / rows>=4096 / GPU select the Metal kernel);
  * for 1-5 rows the overlaid kernel is bit-identical to the installed per-query
    kernel, because each query keeps the same dot/reduction order and only the
    weight load is shared.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

mx = pytest.importorskip('mlx.core')
from ds41f_mlx.mtp_setup import OVERLAYS, SOURCES

LABEL = 'head-weight-once'


def apply_patch(root, label):
    subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i',
                    str(SOURCES / f'{label}.patch')], cwd=root, check=True)


def load_head(name, root):
    spec = importlib.util.spec_from_file_location(
        f'wpv1_head_{name}', Path(root) / 'omlx/patches/deepseek_v41/head.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def heads(tmp_path_factory):
    assert OVERLAYS[-1] == LABEL, 'head-weight-once must be the last overlay'
    authority = json.loads((SOURCES / f'{LABEL}.json').read_text())
    before = authority['files']['omlx/patches/deepseek_v41/head.py']['before']
    spec = json.loads((SOURCES / 'sources.json').read_text())['sources']['omlx']
    with tarfile.open(SOURCES / spec['archive']) as archive:
        member = next(m for m in archive
                      if m.name.lstrip('./') == 'omlx/patches/deepseek_v41/head.py')
        source = archive.extractfile(member).read()
    import hashlib
    assert hashlib.sha256(source).hexdigest() == before, \
        'archive head.py is not the recorded pre-overlay file'
    roots = {}
    for name in ('baseline', 'candidate'):
        root = tmp_path_factory.mktemp(f'wpv1-head-{name}')
        target = root / 'omlx/patches/deepseek_v41/head.py'
        target.parent.mkdir(parents=True)
        target.write_bytes(source)
        roots[name] = root
    apply_patch(roots['candidate'], LABEL)
    return dict(
        baseline=load_head('baseline', roots['baseline']),
        candidate=load_head('candidate', roots['candidate']),
        baseline_path=roots['baseline'] / 'omlx/patches/deepseek_v41/head.py',
        candidate_path=roots['candidate'] / 'omlx/patches/deepseek_v41/head.py',
        authority=authority)


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_overlay_identity(heads):
    import hashlib
    authority = heads['authority']
    assert authority['label'] == LABEL
    assert hashlib.sha256((SOURCES / f'{LABEL}.patch').read_bytes()).hexdigest() \
        == authority['patch_sha256']
    expected = authority['files']['omlx/patches/deepseek_v41/head.py']
    assert sha256(heads['baseline_path']) == expected['before']
    assert sha256(heads['candidate_path']) == expected['after']
    assert '1 <= x.size // width <= 5' in heads['candidate_path'].read_text()
    assert 'rows < 4096' in heads['candidate_path'].read_text()
    assert 'MAX_ROWS' not in heads['candidate_path'].read_text()


def kernel_used(module, x, weight):
    """Run one projection and report whether the Metal kernel would be entered.

    The Metal kernel is replaced by a shape-correct zero producer: the predicate
    cases only need the branch decision, and compiling thirteen Metal pipelines
    would dominate a leaf test.
    """
    hits = []

    def factory(*args, **kwargs):
        hits.append(True)
        shapes = kwargs.get('output_shapes') or [(*x.shape[:-1], weight.shape[0])]
        dtypes = kwargs.get('output_dtypes') or [mx.float32]
        return [mx.zeros(shape, dtype=dtype) for shape, dtype in zip(shapes, dtypes)]

    original = module._kernel
    module._kernel = lambda: factory
    try:
        out = module.project_logits(x, weight)
        mx.eval(out)
    finally:
        module._kernel = original
    return bool(hits)


def guard_case(heads, rows, width, *, weight_rows=4096, dtype=mx.bfloat16, cpu=False):
    weight = mx.zeros((weight_rows, width), dtype=dtype)
    x = mx.zeros((rows, width), dtype=mx.bfloat16)
    previous = mx.default_device()
    if cpu:
        mx.set_default_device(mx.cpu)
    try:
        return (kernel_used(heads['candidate'], x, weight),
                kernel_used(heads['baseline'], x, weight))
    finally:
        if cpu:
            mx.set_default_device(previous)


@pytest.mark.parametrize('rows,width,weight_rows,dtype,cpu,expected', [
    (1, 5120, 4096, mx.bfloat16, False, True),
    (2, 5120, 4096, mx.bfloat16, False, True),
    (3, 5120, 4096, mx.bfloat16, False, True),
    (4, 5120, 4096, mx.bfloat16, False, True),
    (5, 5120, 4096, mx.bfloat16, False, True),
    (6, 5120, 4096, mx.bfloat16, False, False),
    (8, 5120, 4096, mx.bfloat16, False, False),
    (0, 5120, 4096, mx.bfloat16, False, False),
    (2, 5120, 4096, mx.float16, False, False),
    (2, 258, 4096, mx.bfloat16, False, False),
    (2, 128, 4096, mx.bfloat16, False, False),
    (2, 256, 1024, mx.bfloat16, False, False),
    (2, 5120, 4096, mx.bfloat16, True, False),
])
def test_predicate_and_fallback(heads, rows, width, weight_rows, dtype, cpu, expected):
    if not mx.metal.is_available():
        pytest.skip('overlay contract requires a Metal device')
    candidate, baseline = guard_case(heads, rows, width, weight_rows=weight_rows,
                                     dtype=dtype, cpu=cpu)
    assert candidate == baseline, (rows, width, weight_rows, dtype, cpu)
    assert candidate is expected, (rows, width, weight_rows, dtype, cpu)


def test_bit_identity_1_to_5_rows(heads):
    if not mx.metal.is_available():
        pytest.skip('overlay contract requires a Metal device')
    mx.random.seed(20261202)
    weight = mx.random.normal((4096, 5120)).astype(mx.bfloat16)
    x = mx.random.normal((5, 5120)).astype(mx.bfloat16)
    mx.eval(weight, x)
    for rows in range(1, 6):
        baseline = heads['baseline'].project_logits(x[:rows], weight)
        candidate = heads['candidate'].project_logits(x[:rows], weight)
        mx.eval(baseline, candidate)
        assert candidate.shape == baseline.shape == (rows, 4096)
        assert candidate.dtype == baseline.dtype == mx.float32
        assert bool(mx.array_equal(candidate, baseline)), f'{rows} rows differ'


def test_row_independence(heads):
    if not mx.metal.is_available():
        pytest.skip('overlay contract requires a Metal device')
    mx.random.seed(7)
    weight = mx.random.normal((4096, 5120)).astype(mx.bfloat16)
    x = mx.random.normal((5, 5120)).astype(mx.bfloat16)
    mx.eval(weight, x)
    five = heads['candidate'].project_logits(x, weight)
    mx.eval(five)
    for row in range(5):
        single = heads['candidate'].project_logits(x[row:row + 1], weight)
        control = heads['baseline'].project_logits(x[row:row + 1], weight)
        mx.eval(single, control)
        assert bool(mx.array_equal(five[row:row + 1], single))
        assert bool(mx.array_equal(five[row:row + 1], control))


def test_fallback_bit_identity_six_rows(heads):
    if not mx.metal.is_available():
        pytest.skip('overlay contract requires a Metal device')
    mx.random.seed(11)
    weight = mx.random.normal((4096, 5120)).astype(mx.bfloat16)
    x = mx.random.normal((6, 5120)).astype(mx.bfloat16)
    mx.eval(weight, x)
    baseline = heads['baseline'].project_logits(x, weight)
    candidate = heads['candidate'].project_logits(x, weight)
    mx.eval(baseline, candidate)
    assert bool(mx.array_equal(candidate, baseline))
