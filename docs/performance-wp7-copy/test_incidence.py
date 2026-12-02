"""Regression tests for the copy-incidence derivation — no model, no MLX.

    python3 test_incidence.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('incidence', HERE / 'incidence.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)


def row(generated, cycles, copy, native, cached=0, decode_s=1.0):
    return dict(trace=dict(generated=generated, cached_tokens=cached,
                           decode_s=decode_s,
                           mtp_stats=dict(cycles=cycles, copy_proposed=copy,
                                          copy_verified=copy, copy_accepted=max(copy - 1, 0),
                                          native_proposed=native, native_accepted=1)))


class IncidenceTest(unittest.TestCase):
    def build(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'traces.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
            return fx.build(path)

    def test_duplicates_are_counted_once(self):
        result = self.build([row(10, 5, 0, 10), row(10, 5, 0, 10, cached=2285),
                             row(20, 10, 2, 18)])
        self.assertEqual(result['requests'], dict(
            traces=3, unique_workloads=2, duplicate_rows=1,
            note=result['requests']['note']))
        self.assertEqual(result['totals']['copy_proposed'], 2)
        self.assertEqual(result['totals']['native_proposed'], 28)
        self.assertEqual(result['shares']['copy_bearing_workloads'], 1)

    def test_share_is_per_cent(self):
        result = self.build([row(20, 10, 2, 18)])
        self.assertEqual(result['shares']['copy_share_of_native_proposals_pct'], 11.111)
        self.assertEqual(result['shares']['copy_share_of_cycles_pct'], 20.0)

    def test_zero_native_is_not_a_division(self):
        result = self.build([row(1, 1, 0, 0)])
        self.assertIsNone(result['shares']['copy_share_of_native_proposals_pct'])

    def test_source_hash_is_recorded(self):
        result = self.build([row(10, 5, 0, 10)])
        self.assertEqual(len(result['source']['sha256']), 64)


if __name__ == '__main__':
    unittest.main(verbosity=2)
