"""Regression tests for the fixed-width summary — no model, no MLX, no network.

    python3 test_fixed_summary.py

The fixed-width experiment pins a different arm specification than G3: the
adaptive arm must be cap 3 and not fixed, the other arm must be 4 drafts with
`fixed: true`.  These cases cover that spec plus the same failure isolation the
G3 summary requires.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('run_fixed', HERE / 'run_fixed.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)


def make_row(arm: str, index: int, ms: float, cached: int) -> dict:
    cycles = 10
    return dict(label=f'{arm}-{index}', arm=arm, generated=128,
                cached_tokens=cached, decode_ms_per_token=ms,
                decode_tokens_per_s=round(1000.0 / ms, 3), mean_rows=3.0,
                settled_per_chain=2.0, verify_chains=cycles,
                backbone_per_chain_ms=70.0, submit_share_of_pass=0.4,
                verify_captures=cycles, canonical_generated=list(range(128)),
                stats=dict(accepts=8, rejects=1))


def make_receipt(*, prompt: int = 2040, target: int = 2048,
                 fixed: tuple = (False, True), requested: tuple = (3, 4),
                 canonical: tuple = (0, 0)) -> dict:
    rows = []
    for i, (arm, ms) in enumerate((('adaptive', 38.0), ('4', 39.0))):
        seq = list(range(128)) if canonical[i] == 0 else [canonical[i]] * 128
        for run in range(3):
            row = make_row(arm, run + 1, ms, prompt - 2)
            row['canonical_generated'] = seq
            rows.append(row)
    return dict(schema='ds41f.wp1.decode-step.v1', identity='test-identity',
                prompt_tokens=prompt, target_prompt_tokens=target,
                generation=128, repeats=3, arms=['adaptive', '4'],
                arms_applied={'adaptive': dict(requested=requested[0],
                                               fixed=fixed[0]),
                              '4': dict(requested=requested[1], fixed=fixed[1])},
                rows=rows)


def make_meta(label: str = '2k', exit_code: int | None = 0,
              timed_out: bool = False, status: str = 'finished') -> dict:
    return dict(label=label, status=status, exit_code=exit_code,
                timed_out=timed_out, wall_s=1.0, peak_rss_mb=100.0, python='test')


class FixedSummaryTest(unittest.TestCase):
    def summarise(self, receipts: dict[str, dict], metas: dict[str, dict]) -> dict:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        for label, receipt in receipts.items():
            (raw / f'{label}.json').write_text(json.dumps(receipt))
        return fx.summarise(metas, raw)

    def context(self, result: dict, label: str = '2k') -> dict:
        return next(c for c in result['contexts'] if c['label'] == label)

    def test_valid_context_is_eligible(self):
        ctx = self.context(self.summarise({'2k': make_receipt()},
                                          {'2k': make_meta()}))
        self.assertTrue(ctx['eligible'], ctx['reason'])
        self.assertTrue(all(ctx['checks'].values()))
        self.assertAlmostEqual(ctx['delta_ms_per_token_pct'],
                               100.0 * (39.0 - 38.0) / 38.0, places=3)

    def test_fixed_arm_not_fixed_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(fixed=(False, False))}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('arms_fixed', ctx['reason'])

    def test_adaptive_arm_marked_fixed_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(fixed=(True, True))}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('arms_fixed', ctx['reason'])

    def test_fixed_arm_wrong_width_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(requested=(3, 3))}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('arms_requested', ctx['reason'])

    def test_failed_or_running_run_is_ineligible(self):
        for meta in (make_meta(exit_code=1),
                     make_meta(timed_out=True),
                     make_meta(status='running', exit_code=None)):
            ctx = self.context(self.summarise({'2k': make_receipt()}, {'2k': meta}))
            self.assertFalse(ctx['eligible'])
            self.assertIn('run_succeeded', ctx['reason'])

    def test_sequence_mismatch_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(canonical=(0, 1))}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('canonical_identical_across_arms', ctx['reason'])

    def test_null_mean_rows_is_isolated(self):
        broken = make_receipt(prompt=132864, target=131072)
        broken['rows'][0]['mean_rows'] = None
        result = self.summarise(
            {'2k': make_receipt(), '128k': broken},
            {'2k': make_meta('2k'), '128k': make_meta('128k', exit_code=1)})
        self.assertTrue(self.context(result, '2k')['eligible'])
        ctx = self.context(result, '128k')
        self.assertFalse(ctx['eligible'])
        self.assertIn('receipt fields missing or invalid', ctx['reason'])
        self.assertIn('mean_rows=None', ctx['reason'])

    def test_non_dict_receipt_is_isolated(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        (raw / '128k.json').write_text('{}')
        result = fx.summarise({'2k': make_meta('2k'), '128k': make_meta('128k')}, raw)
        self.assertTrue(self.context(result, '2k')['eligible'])
        broken = self.context(result, '128k')
        self.assertFalse(broken['eligible'])
        self.assertIn('receipt fields missing or invalid (rows)', broken['reason'])
        fx.attach_identity(result)  # must not raise
        self.assertEqual(result['identity'], 'test-identity')

    def test_list_receipt_is_isolated(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        (raw / '128k.json').write_text('[]')
        result = fx.summarise({'2k': make_meta('2k'), '128k': make_meta('128k')}, raw)
        self.assertTrue(self.context(result, '2k')['eligible'])
        broken = self.context(result, '128k')
        self.assertFalse(broken['eligible'])
        self.assertIn('top level is not an object', broken['reason'])
        fx.attach_identity(result)
        self.assertEqual(result['identity'], 'test-identity')

    def test_nested_canonical_token_is_ineligible(self):
        broken = make_receipt(prompt=132864, target=131072)
        for row in broken['rows']:
            row['canonical_generated'] = [0] * 127 + [[1]]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        (raw / '128k.json').write_text(json.dumps(broken))
        result = fx.summarise({'2k': make_meta('2k'), '128k': make_meta('128k')}, raw)
        self.assertTrue(self.context(result, '2k')['eligible'])
        ctx = self.context(result, '128k')
        self.assertFalse(ctx['eligible'])
        self.assertIn('not token ids', ctx['reason'])

    def test_tiny_median_is_computed_from_the_unrounded_value(self):
        broken = make_receipt(prompt=132864, target=131072)
        for row in broken['rows']:
            row['decode_ms_per_token'] = 0.0004 if row['arm'] == 'adaptive' else 0.0008
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        (raw / '128k.json').write_text(json.dumps(broken))
        result = fx.summarise({'2k': make_meta('2k'), '128k': make_meta('128k')}, raw)
        ctx = self.context(result, '128k')
        self.assertTrue(ctx['eligible'], ctx['reason'])
        self.assertEqual(ctx['arms']['adaptive']['ms_per_token_median'], 0.0)
        self.assertAlmostEqual(ctx['delta_ms_per_token_pct'], 100.0, places=3)

    def test_zero_time_is_ineligible(self):
        broken = make_receipt(prompt=132864, target=131072)
        for row in broken['rows']:
            if row['arm'] == 'adaptive':
                row['decode_ms_per_token'] = 0.0
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        (raw / '128k.json').write_text(json.dumps(broken))
        result = fx.summarise({'2k': make_meta('2k'), '128k': make_meta('128k')}, raw)
        self.assertTrue(self.context(result, '2k')['eligible'])
        ctx = self.context(result, '128k')
        self.assertFalse(ctx['eligible'])
        self.assertIn('must be > 0', ctx['reason'])

    def test_broken_receipt_is_isolated(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        (raw / '128k.json').write_text('{"rows": [')
        result = fx.summarise({'2k': make_meta('2k'), '128k': make_meta('128k')}, raw)
        self.assertTrue(self.context(result, '2k')['eligible'])
        broken = self.context(result, '128k')
        self.assertFalse(broken['eligible'])
        self.assertIn('receipt unreadable', broken['reason'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
