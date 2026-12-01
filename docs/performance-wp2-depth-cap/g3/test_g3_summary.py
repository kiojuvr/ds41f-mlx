"""Regression tests for the G3 summary — no model, no MLX, no network.

Run with plain Python:

    python3 test_g3_summary.py

The cases pin the two review findings: a failed or timed-out *run* is
ineligible even when a complete receipt from an earlier attempt is on disk, and
eligibility checks the experiment (requested caps 3/4, three repeats, three runs
per arm, `cached_tokens = prompt_tokens - 2`) rather than only the receipt's own
self-consistency.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('run_g3', HERE / 'run_g3.py')
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)

PROMPT = 2040


def make_row(arm: str, index: int, ms: float, cached: int) -> dict:
    cycles = 10
    return dict(label=f'{arm}-{index}', arm=arm, generated=16,
                cached_tokens=cached, decode_ms_per_token=ms,
                decode_tokens_per_s=round(1000.0 / ms, 3), mean_rows=3.0,
                settled_per_chain=2.0, verify_chains=cycles,
                backbone_per_chain_ms=70.0, submit_share_of_pass=0.4,
                verify_captures=cycles, canonical_generated=list(range(16)),
                stats=dict(accepts=8, rejects=1))


def make_receipt(*, repeats: int = 3, requested: tuple = (3, 4),
                 cached: int | None = None, runs_per_arm: int | None = None) -> dict:
    cached = PROMPT - 2 if cached is None else cached
    runs = repeats if runs_per_arm is None else runs_per_arm
    rows = []
    for arm, cap, ms in (('adaptive', requested[0], 38.0),
                         ('cap4', requested[1], 39.0)):
        for i in range(runs):
            rows.append(make_row(arm, i + 1, ms, cached))
    return dict(schema='ds41f.wp1.decode-step.v1', prompt_tokens=PROMPT,
                generation=16, repeats=repeats, arms=['adaptive', 'cap4'],
                arms_applied={'adaptive': dict(requested=requested[0], fixed=False),
                              'cap4': dict(requested=requested[1], fixed=False)},
                rows=rows)


def make_meta(label: str = '2k', exit_code: int = 0, timed_out: bool = False) -> dict:
    # `summarise` receives {label: context-meta}, the shape `load_meta` returns.
    return dict(label=label, exit_code=exit_code, timed_out=timed_out,
                wall_s=1.0, peak_rss_mb=100.0, python='test')


def meta_file(meta: dict) -> dict:
    return dict(schema='ds41f.wp2.g3.run.v1', contexts=[meta])


class SummaryTest(unittest.TestCase):
    def summarise(self, receipts: dict[str, dict], metas: dict[str, dict]) -> dict:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        for label, receipt in receipts.items():
            (raw / f'{label}.json').write_text(json.dumps(receipt))
        return g3.summarise(metas, raw)

    def context(self, result: dict, label: str = '2k') -> dict:
        return next(c for c in result['contexts'] if c['label'] == label)

    def test_valid_context_is_eligible(self):
        ctx = self.context(self.summarise({'2k': make_receipt()},
                                          {'2k': make_meta()}))
        self.assertTrue(ctx['eligible'], ctx['reason'])
        self.assertTrue(all(ctx['checks'].values()))
        self.assertAlmostEqual(ctx['delta_ms_per_token_pct'],
                               100.0 * (39.0 - 38.0) / 38.0, places=3)

    def test_failed_run_is_ineligible_with_a_complete_receipt(self):
        ctx = self.context(self.summarise({'2k': make_receipt()},
                                          {'2k': make_meta(exit_code=1)}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('run_succeeded', ctx['reason'])
        self.assertIsNotNone(ctx['arms']['adaptive'])  # numbers still derived

    def test_timed_out_run_is_ineligible(self):
        ctx = self.context(self.summarise({'2k': make_receipt()},
                                          {'2k': make_meta(timed_out=True)}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('run_succeeded', ctx['reason'])

    def test_missing_run_meta_is_ineligible(self):
        ctx = self.context(self.summarise({'2k': make_receipt()}, {}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('run_succeeded', ctx['reason'])

    def test_wrong_caps_are_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(requested=(3, 3))}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('arms_requested', ctx['reason'])

    def test_single_repeat_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(repeats=1, runs_per_arm=1)}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('procedure_repeats', ctx['reason'])
        self.assertIn('expected_runs', ctx['reason'])

    def test_cache_not_at_prompt_minus_two_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(cached=PROMPT - 1)}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('cache_edge', ctx['reason'])

    def test_one_failed_context_does_not_poison_another(self):
        result = self.summarise(
            {'2k': make_receipt(), '8k': make_receipt()},
            {'2k': make_meta('2k'), '8k': make_meta('8k', exit_code=2)})
        self.assertTrue(self.context(result, '2k')['eligible'])
        self.assertFalse(self.context(result, '8k')['eligible'])
        self.assertIn('8k', result['validity']['ineligible_contexts'])

    def test_missing_receipt_is_ineligible_without_crashing(self):
        result = self.summarise({}, {'2k': make_meta()})
        ctx = self.context(result)
        self.assertFalse(ctx['eligible'])
        self.assertIn('no raw receipt', ctx['reason'])

    def test_run_meta_is_read_back_from_disk(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / 'run-meta.json').write_text(json.dumps(meta_file(make_meta('2k'))))
        self.assertEqual(g3.load_meta(raw)['2k']['exit_code'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
