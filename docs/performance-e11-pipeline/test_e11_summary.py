"""Regression tests for the E11 paired summary — no model, no MLX.

    python3 test_e11_summary.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('run_e11', HERE / 'run_e11.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

PROMPT = 2040
TARGET = 2048


def make_row(label, ms, cached, seq, generated=64):
    return dict(label=label, arm='adaptive', generated=generated, cached_tokens=cached,
                decode_ms_per_token=ms,
                decode_tokens_per_s=(round(1000.0 / ms, 3) if ms else 0.0),
                mean_rows=3.0, settled_per_chain=2.0, verify_chains=13,
                backbone_per_chain_ms=70.0, submit_share_of_pass=0.4,
                verify_captures=13,
                canonical_generated=(list(seq) if isinstance(seq, (list, tuple, range)) else seq),
                stats=dict(accepts=8, rejects=1))


def make_receipt(*, deltas=(0.8, 0.9, 1.0), attempts=8, failures=0,
                 seqs=None, cached=(PROMPT - 2, PROMPT - 2), target=TARGET,
                 generation=64, interval=8, zero_time=False, prompt=PROMPT,
                 generated=64, canonical=None):
    rows = [make_row('warmup', 23.5, 0, range(64))]
    base = [23.0, 23.1, 23.2]
    pairs = []
    for i in range(3):
        seq = list(range(64)) if seqs is None else seqs[i]
        off = base[i]
        on = off - deltas[i]
        if zero_time:
            off = 0.0
        rows.append(make_row(f'pair{i}-off', off, cached[0],
                             list(range(generated)), generated))
        rows.append(make_row(f'pair{i}-on', on, cached[1],
                             seq if canonical is None else canonical, generated))
        pairs.append(dict(async_attempts=attempts, async_failures=failures,
                          valid=failures == 0 and attempts > 0))
    return dict(schema='ds41f.wp1.decode-step.v1', identity='test-identity',
                prompt_tokens=prompt, target_prompt_tokens=target,
                generation=generation, repeats=0, arms=['adaptive'], rows=rows,
                paired_async=dict(interval_layers=interval, pairs=pairs))


def make_meta(label='2k'):
    return dict(label=label, status='finished', exit_code=0, timed_out=False,
                wall_s=1.0, peak_rss_mb=100.0, python='test')


class E11SummaryTest(unittest.TestCase):
    def summarise(self, receipts, metas):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        for label, receipt in receipts.items():
            (raw / f'{label}.json').write_text(json.dumps(receipt))
        return fx.summarise(metas, raw)

    def ctx(self, result, label='2k'):
        return next(c for c in result['contexts'] if c['label'] == label)

    def test_valid_pairs_are_eligible(self):
        context = self.ctx(self.summarise({'2k': make_receipt()}, {'2k': make_meta()}))
        self.assertTrue(context['eligible'], context['reason'])
        self.assertEqual(context['pairs_eligible'], 3)
        self.assertAlmostEqual(context['delta_median_pct'], -3.896, places=3)

    def test_failed_intervention_is_ineligible(self):
        context = self.ctx(self.summarise({'2k': make_receipt(failures=1)},
                                          {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertEqual(context['pairs_eligible'], 0)
        self.assertIn('intervention_clean', context['reason'])

    def test_not_attempted_is_ineligible(self):
        context = self.ctx(self.summarise({'2k': make_receipt(attempts=0)},
                                          {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertIn('intervention_attempted', context['reason'])

    def test_canonical_mismatch_is_ineligible(self):
        wrong = [range(64), range(64), list(range(1, 65))]
        context = self.ctx(self.summarise({'2k': make_receipt(seqs=wrong)},
                                          {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertEqual(context['pairs_eligible'], 2)
        self.assertIn('all_pairs_eligible', context['reason'])

    def test_cache_mismatch_is_ineligible(self):
        context = self.ctx(self.summarise({'2k': make_receipt(cached=(0, 78))},
                                          {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertEqual(context['pairs_eligible'], 0)

    def test_wrong_target_or_interval_or_generation_is_ineligible(self):
        for kwargs, check in ((dict(target=8192), 'target_prompt'),
                              (dict(interval=16), 'interval_8'),
                              (dict(generation=128), 'generation_64')):
            context = self.ctx(self.summarise(
                {'2k': make_receipt(**kwargs)}, {'2k': make_meta()}))
            self.assertFalse(context['eligible'], kwargs)
            self.assertIn(check, context['reason'])

    def test_cache_boundary_mismatch_is_ineligible(self):
        context = self.ctx(self.summarise({'2k': make_receipt(cached=(78, 78))},
                                          {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertIn('cache_boundary', context['reason'])

    def test_zero_time_is_ineligible_without_crashing(self):
        context = self.ctx(self.summarise({'2k': make_receipt(zero_time=True)},
                                          {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertEqual(context['pairs_eligible'], 0)
        self.assertIsNone(context['delta_median_pct'])

    def test_missing_failure_count_is_not_zero_failures(self):
        receipt = make_receipt()
        for info in receipt['paired_async']['pairs']:
            info.pop('async_failures')
        context = self.ctx(self.summarise({'2k': receipt}, {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertEqual(context['pairs_eligible'], 0)
        self.assertIn('intervention_clean', context['reason'])

    def test_null_pairs_metadata_does_not_stop_the_summary(self):
        receipt = make_receipt()
        receipt['paired_async'] = None
        context = self.ctx(self.summarise({'2k': receipt}, {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertEqual(context['pairs_eligible'], 0)

    def test_short_generation_is_ineligible(self):
        context = self.ctx(self.summarise({'2k': make_receipt(generated=1)},
                                          {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertEqual(context['pairs_eligible'], 0)
        self.assertIn('actual_generation', context['reason'])

    def test_prompt_outside_tolerance_is_ineligible(self):
        context = self.ctx(self.summarise(
            {'2k': make_receipt(prompt=8192, cached=(8190, 8190))},
            {'2k': make_meta()}))
        self.assertFalse(context['eligible'])
        self.assertIn('prompt_within_tolerance', context['reason'])

    def test_non_list_tokens_are_invalid(self):
        for bad in (1, 'abc'):
            receipt = make_receipt(canonical=bad)
            context = self.ctx(self.summarise({'2k': receipt}, {'2k': make_meta()}))
            self.assertFalse(context['eligible'], bad)
            self.assertEqual(context['pairs_eligible'], 0)
            self.assertIn('token_lists', context['reason'])

    def test_invalid_token_list_is_isolated(self):
        broken = make_receipt(canonical=1)
        result = self.summarise({'2k': make_receipt(), '8k': broken},
                                {'2k': make_meta('2k'), '8k': make_meta('8k')})
        self.assertTrue(self.ctx(result, '2k')['eligible'])
        self.assertFalse(self.ctx(result, '8k')['eligible'])

    def test_missing_label_is_isolated(self):
        broken = make_receipt()
        broken['rows'][1].pop('label')
        result = self.summarise({'2k': make_receipt(), '8k': broken},
                                {'2k': make_meta('2k'), '8k': make_meta('8k')})
        self.assertTrue(self.ctx(result, '2k')['eligible'])
        self.assertFalse(self.ctx(result, '8k')['eligible'])

    def test_failed_run_is_ineligible(self):
        meta = make_meta()
        meta['exit_code'] = 1
        context = self.ctx(self.summarise({'2k': make_receipt()}, {'2k': meta}))
        self.assertFalse(context['eligible'])
        self.assertIn('run_succeeded', context['reason'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
