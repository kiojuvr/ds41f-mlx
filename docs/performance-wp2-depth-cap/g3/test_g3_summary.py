"""Regression tests for the G3 summary — no model, no MLX, no network.

Run with plain Python:

    python3 test_g3_summary.py

The cases pin the review findings: a failed, timed-out or still-running *run* is
ineligible even when a complete receipt from an earlier attempt is on disk; a
receipt truncated by a timeout sinks only its own context; eligibility checks the
experiment itself (requested caps 3/4, three repeats, three runs per arm, the
label's prompt length, 128 generated tokens in every row, `cached_tokens =
prompt_tokens - 2`) rather than only the receipt's own self-consistency.
"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('run_g3', HERE / 'run_g3.py')
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)

PROMPT = 2040
TARGET = 2048  # the '2k' label's target


def make_row(arm: str, index: int, ms: float, cached: int, gen: int) -> dict:
    cycles = 10
    return dict(label=f'{arm}-{index}', arm=arm, generated=gen,
                cached_tokens=cached, decode_ms_per_token=ms,
                decode_tokens_per_s=round(1000.0 / ms, 3), mean_rows=3.0,
                settled_per_chain=2.0, verify_chains=cycles,
                backbone_per_chain_ms=70.0, submit_share_of_pass=0.4,
                verify_captures=cycles, canonical_generated=list(range(gen)),
                stats=dict(accepts=8, rejects=1))


def make_receipt(*, prompt: int = PROMPT, target: int = TARGET,
                 repeats: int = 3, requested: tuple = (3, 4),
                 cached: int | None = None, runs_per_arm: int | None = None,
                 gen: int = g3.G3_GENERATION) -> dict:
    cached = prompt - 2 if cached is None else cached
    runs = repeats if runs_per_arm is None else runs_per_arm
    rows = []
    for arm, cap, ms in (('adaptive', requested[0], 38.0),
                         ('cap4', requested[1], 39.0)):
        for i in range(runs):
            rows.append(make_row(arm, i + 1, ms, cached, gen))
    return dict(schema='ds41f.wp1.decode-step.v1', identity='test-identity',
                prompt_tokens=prompt, target_prompt_tokens=target,
                generation=gen, repeats=repeats, arms=['adaptive', 'cap4'],
                arms_applied={'adaptive': dict(requested=requested[0], fixed=False),
                              'cap4': dict(requested=requested[1], fixed=False)},
                rows=rows)


def make_meta(label: str = '2k', exit_code: int | None = 0,
              timed_out: bool = False, status: str = 'finished') -> dict:
    # `summarise` receives {label: context-meta}, the shape `load_meta` returns.
    return dict(label=label, status=status, exit_code=exit_code,
                timed_out=timed_out, wall_s=1.0, peak_rss_mb=100.0, python='test')


def meta_file(meta: dict) -> dict:
    return dict(schema='ds41f.wp2.g3.run.v1', contexts=[meta])


class SummaryTest(unittest.TestCase):
    def summarise(self, receipts: dict[str, dict], metas: dict[str, dict]) -> dict:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        for label, receipt in receipts.items():
            text = receipt if isinstance(receipt, str) else json.dumps(receipt)
            (raw / f'{label}.json').write_text(text)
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

    def test_running_run_is_ineligible(self):
        # Persisted before the child starts; an interrupted rerun leaves this.
        ctx = self.context(self.summarise(
            {'2k': make_receipt()},
            {'2k': make_meta(status='running', exit_code=None)}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('run_succeeded', ctx['reason'])
        self.assertEqual(ctx['run']['status'], 'running')

    def test_pending_meta_blocks_a_previous_success(self):
        # Exactly the interrupted --force rerun: the old receipt is complete and
        # the pre-launch metadata says `running`.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        meta = g3.pending_meta('2k', TARGET, raw)
        (raw / 'run-meta.json').write_text(json.dumps(meta_file(meta)))
        result = g3.summarise(g3.load_meta(raw), raw)
        ctx = self.context(result)
        self.assertEqual(ctx['run']['status'], 'running')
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

    def test_short_generation_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(gen=16)}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('procedure_generation', ctx['reason'])
        self.assertIn('generated_length', ctx['reason'])

    def test_wrong_target_prompt_is_ineligible(self):
        ctx = self.context(self.summarise(
            {'2k': make_receipt(target=8192)}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('target_prompt', ctx['reason'])

    def test_one_failed_context_does_not_poison_another(self):
        result = self.summarise(
            {'2k': make_receipt(), '8k': make_receipt(prompt=8182, target=8192)},
            {'2k': make_meta('2k'), '8k': make_meta('8k', exit_code=2)})
        self.assertTrue(self.context(result, '2k')['eligible'])
        self.assertFalse(self.context(result, '8k')['eligible'])
        self.assertIn('8k', result['validity']['ineligible_contexts'])

    def test_broken_receipt_is_isolated(self):
        # A timeout can leave the driver's JSON half written.
        result = self.summarise(
            {'2k': '{"rows": [', '8k': make_receipt(prompt=8182, target=8192)},
            {'2k': make_meta('2k'), '8k': make_meta('8k')})
        broken = self.context(result, '2k')
        self.assertFalse(broken['eligible'])
        self.assertIn('receipt unreadable', broken['reason'])
        self.assertTrue(self.context(result, '8k')['eligible'])

    def test_attach_identity_skips_a_broken_receipt(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text('{"rows": [')
        (raw / '8k.json').write_text(json.dumps(make_receipt(prompt=8182, target=8192)))
        result = g3.summarise(
            {'2k': make_meta('2k'), '8k': make_meta('8k')}, raw)
        g3.attach_identity(result)  # must not raise
        self.assertEqual(result['identity'], 'test-identity')

    def test_non_dict_receipt_is_isolated(self):
        # `{}` used to reach `.get('rows')` only here; attach_identity then mixed
        # the valid identity with None and raised.  Both must stay isolated.
        result = self.summarise(
            {'2k': make_receipt(), '128k': {}},
            {'2k': make_meta('2k'), '128k': make_meta('128k')})
        self.assertTrue(self.context(result, '2k')['eligible'])
        broken = self.context(result, '128k')
        self.assertFalse(broken['eligible'])
        self.assertIn('receipt fields missing or invalid (rows)', broken['reason'])
        g3.attach_identity(result)  # must not raise
        self.assertEqual(result['identity'], 'test-identity')

    def test_list_receipt_is_isolated(self):
        # A JSON list has no `.get`, so this used to raise AttributeError even
        # though the sibling context was valid.
        result = self.summarise(
            {'2k': make_receipt(), '128k': []},
            {'2k': make_meta('2k'), '128k': make_meta('128k')})
        self.assertTrue(self.context(result, '2k')['eligible'])
        broken = self.context(result, '128k')
        self.assertFalse(broken['eligible'])
        self.assertIn('top level is not an object', broken['reason'])
        g3.attach_identity(result)
        self.assertEqual(result['identity'], 'test-identity')

    def test_nested_canonical_token_is_ineligible(self):
        broken = make_receipt(prompt=132864, target=131072)
        for row in broken['rows']:
            row['canonical_generated'] = [0] * 127 + [[1]]
        result = self.summarise(
            {'2k': make_receipt(), '128k': broken},
            {'2k': make_meta('2k'), '128k': make_meta('128k')})
        self.assertTrue(self.context(result, '2k')['eligible'])
        ctx = self.context(result, '128k')
        self.assertFalse(ctx['eligible'])
        self.assertIn('not token ids', ctx['reason'])

    def test_tiny_median_is_computed_from_the_unrounded_value(self):
        # 0.0004 ms rounds to 0.000 in the table; the delta must not divide by
        # that rounded value.
        broken = make_receipt(prompt=132864, target=131072)
        for row in broken['rows']:
            row['decode_ms_per_token'] = 0.0004 if row['arm'] == 'adaptive' else 0.0008
        result = self.summarise(
            {'2k': make_receipt(), '128k': broken},
            {'2k': make_meta('2k'), '128k': make_meta('128k')})
        ctx = self.context(result, '128k')
        self.assertTrue(ctx['eligible'], ctx['reason'])
        self.assertEqual(ctx['arms']['adaptive']['ms_per_token_median'], 0.0)
        self.assertAlmostEqual(ctx['delta_ms_per_token_pct'], 100.0, places=3)

    def test_zero_time_is_ineligible(self):
        broken = make_receipt(prompt=132864, target=131072)
        for row in broken['rows']:
            if row['arm'] == 'adaptive':
                row['decode_ms_per_token'] = 0.0
        result = self.summarise(
            {'2k': make_receipt(), '128k': broken},
            {'2k': make_meta('2k'), '128k': make_meta('128k')})
        self.assertTrue(self.context(result, '2k')['eligible'])
        ctx = self.context(result, '128k')
        self.assertFalse(ctx['eligible'])
        self.assertIn('must be > 0', ctx['reason'])

    def test_malformed_arms_applied_is_ineligible(self):
        # A malformed `arms_applied` entry must fail the check, not raise.
        receipt = make_receipt()
        receipt['arms_applied'] = {'adaptive': 5, 'cap4': 'x'}
        ctx = self.context(self.summarise({'2k': receipt}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('arms_requested', ctx['reason'])

    def test_null_mean_rows_is_isolated(self):
        # The driver writes mean_rows=None when a request had no verify rows;
        # a failed 8K context must not stop the valid 2K one from summarising.
        broken = make_receipt(prompt=8182, target=8192)
        broken['rows'][0]['mean_rows'] = None
        result = self.summarise(
            {'2k': make_receipt(), '8k': broken},
            {'2k': make_meta('2k'), '8k': make_meta('8k', exit_code=1)})
        self.assertTrue(self.context(result, '2k')['eligible'])
        ctx = self.context(result, '8k')
        self.assertFalse(ctx['eligible'])
        self.assertIn('receipt fields missing or invalid', ctx['reason'])
        self.assertIn('mean_rows=None', ctx['reason'])

    def test_null_mean_rows_with_successful_run_is_ineligible(self):
        broken = make_receipt()
        broken['rows'][0]['mean_rows'] = None
        ctx = self.context(self.summarise({'2k': broken}, {'2k': make_meta()}))
        self.assertFalse(ctx['eligible'])
        self.assertIn('receipt fields missing or invalid', ctx['reason'])

    def test_corrupt_run_meta_leaves_every_context_ineligible(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / '2k.json').write_text(json.dumps(make_receipt()))
        (raw / 'run-meta.json').write_text('{"contexts": [')
        with contextlib.redirect_stderr(io.StringIO()):
            metas = g3.load_meta(raw)
        self.assertEqual(metas, {})
        result = g3.summarise(metas, raw)
        self.assertFalse(self.context(result)['eligible'])

    def test_tmp_file_is_ignored_by_the_reader(self):
        # Simulates a crash between the temp write and os.replace: the reader
        # must still see the previous complete record, not the temp file.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        g3.write_meta(raw, {'2k': make_meta('2k')})
        (raw / 'run-meta.json.tmp').write_text('{"contexts": [')
        self.assertEqual(g3.load_meta(raw)['2k']['exit_code'], 0)

    def test_write_meta_leaves_no_temp_file(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        g3.write_meta(raw, {'2k': make_meta('2k')})
        self.assertFalse((raw / 'run-meta.json.tmp').exists())
        self.assertTrue((raw / 'run-meta.json').exists())

    def test_missing_receipt_is_ineligible_without_crashing(self):
        result = self.summarise({}, {'2k': make_meta()})
        ctx = self.context(result)
        self.assertFalse(ctx['eligible'])
        self.assertIn('no raw receipt', ctx['reason'])

    def test_legacy_meta_without_status_is_finished(self):
        # The first recorded run wrote metadata without `status`; it is accepted.
        legacy = make_meta()
        legacy.pop('status')
        ctx = self.context(self.summarise({'2k': make_receipt()}, {'2k': legacy}))
        self.assertTrue(ctx['eligible'], ctx['reason'])

    def test_run_meta_is_read_back_from_disk(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name)
        (raw / 'run-meta.json').write_text(json.dumps(meta_file(make_meta('2k'))))
        self.assertEqual(g3.load_meta(raw)['2k']['exit_code'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
