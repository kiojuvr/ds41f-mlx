"""Regression tests for the E11 slot comparison — no model, no MLX.

    python3 test_slot_check.py
"""
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('slot_check', HERE / 'slot_check.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)


def slot(kind='target', layer=0, index=0, sha='a', none=None):
    out = dict(kind=kind, sha256=sha, shape=[2], dtype='float32')
    if kind == 'ring':
        out['ring'] = index
    else:
        out['layer'] = layer
        out['slot'] = index
    if none is not None:
        out['none'] = none
    return out


def dump(slots, tokens=8):
    return dict(tokens=tokens, slots=slots)


class SlotCheckTest(unittest.TestCase):
    def test_identical(self):
        result = fx.compare_dumps(dump([slot(sha='a')]), dump([slot(sha='a')]))
        self.assertTrue(result['identical'])
        self.assertEqual(result['compared'], 1)

    def test_hash_mismatch(self):
        result = fx.compare_dumps(dump([slot(sha='a')]), dump([slot(sha='b')]))
        self.assertFalse(result['identical'])
        self.assertEqual(result['differing'][0]['reason'], 'array mismatch')

    def test_none_mismatch(self):
        result = fx.compare_dumps(dump([slot(none=True)]), dump([slot(sha='b')]))
        self.assertFalse(result['identical'])
        self.assertEqual(result['differing'][0]['reason'], 'none mismatch')

    def test_slot_set_mismatch(self):
        result = fx.compare_dumps(dump([slot(layer=0)]), dump([slot(layer=1)]))
        self.assertFalse(result['identical'])
        self.assertIn('slot sets differ', result['reason'])

    def test_frontier_mismatch(self):
        result = fx.compare_dumps(dump([slot()], tokens=8), dump([slot()], tokens=9))
        self.assertFalse(result['identical'])
        self.assertIn('frontier length', result['reason'])

    def test_ring_compared(self):
        result = fx.compare_dumps(dump([slot(kind='ring', sha='x')]),
                               dump([slot(kind='ring', sha='x')]))
        self.assertTrue(result['identical'])

    def test_malformed_dump(self):
        good = dump([slot()])
        for bad in ({}, {'slots': []}, {'slots': [1]}, 1, []):
            result = fx.compare_dumps(bad, good)
            self.assertFalse(result['identical'])
            self.assertGreaterEqual(result['compared'], 0)
            result = fx.compare_dumps(good, bad)
            self.assertFalse(result['identical'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
