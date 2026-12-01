"""Regression tests for compare_conditions.py."""
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = HERE / 'compare_conditions.py'


def dump(path, condition, rows):
    path.write_text(json.dumps(dict(schema='x', condition=condition,
                                    rows=[dict(input_sha256=k, status=200,
                                               prefill_proxy_s=v['prefill'],
                                               canonical=v['canonical'])
                                          for k, v in rows.items()])))


def run(*paths):
    return subprocess.run([sys.executable, '-I', str(SCRIPT), *map(str, paths)],
                          capture_output=True, text=True)


def case_truncated_output_is_a_difference(tmp):
    a = tmp / 'a.json'; b = tmp / 'b.json'; c = tmp / 'c.json'
    dump(a, 'current', {'i': dict(prefill=9.0, canonical=[1, 2])})
    dump(b, 'reserved-ordinary', {'i': dict(prefill=9.2, canonical=[1, 2, 3])})
    dump(c, 'reserved-cone', {'i': dict(prefill=8.5, canonical=[1, 2, 3])})
    out = run(a, b, c)
    assert 'identical=False lengths=2/3 first_diff=2 positions=[2]' in out.stdout, out.stdout


def case_early_eos_on_the_other_side(tmp):
    a = tmp / 'a.json'; b = tmp / 'b.json'; c = tmp / 'c.json'
    dump(a, 'current', {'i': dict(prefill=9.0, canonical=[1, 2, 3])})
    dump(b, 'reserved-ordinary', {'i': dict(prefill=9.2, canonical=[1, 2])})
    dump(c, 'reserved-cone', {'i': dict(prefill=8.5, canonical=[1, 2])})
    out = run(a, b, c)
    assert 'current vs res-ord: identical=False' in out.stdout, out.stdout
    assert 'lengths=3/2' in out.stdout, out.stdout


def case_conditions_are_checked(tmp):
    a = tmp / 'a.json'; b = tmp / 'b.json'; c = tmp / 'c.json'
    dump(a, 'current', {'i': dict(prefill=9.0, canonical=[1, 2])})
    dump(b, 'current', {'i': dict(prefill=9.2, canonical=[1, 2])})
    dump(c, 'reserved-cone', {'i': dict(prefill=8.5, canonical=[1, 2])})
    out = run(a, b, c)
    assert out.returncode != 0, out.stdout
    assert "expected 'reserved-ordinary'" in out.stderr, (out.stdout, out.stderr)
    assert 'cone vs reserved-ordinary' not in out.stdout


def case_no_shared_input(tmp):
    a = tmp / 'a.json'; b = tmp / 'b.json'; c = tmp / 'c.json'
    dump(a, 'current', {'x': dict(prefill=9.0, canonical=[1])})
    dump(b, 'reserved-ordinary', {'y': dict(prefill=9.0, canonical=[1])})
    dump(c, 'reserved-cone', {'z': dict(prefill=9.0, canonical=[1])})
    out = run(a, b, c)
    assert out.returncode == 2, (out.returncode, out.stdout)
    assert 'nothing comparable' in out.stdout


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        n = 0
        for name, fn in sorted(globals().items()):
            if name.startswith('case_'):
                fn(tmp)
                n += 1
                print('ok', name)
        print(f'{n} cases passed')
