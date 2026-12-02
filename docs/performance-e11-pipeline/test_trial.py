"""Regression tests for the E11 implementation-trial summary — no model, no MLX.

    python3 test_trial.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('e11_trial', HERE / 'trial.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

CANDIDATE = dict(prefix='/candidate', package='/candidate/ds41f_mlx',
                 decode_pipeline_sha256='a' * 64, production_mtp_sha256='b' * 64,
                 python='3.13.15')


def make_row(label, *, generated=None, canonical=None, prompt_tokens=None,
             cached_tokens=None, cycles=13, decode_ms=35.0, e2e=2.5, ttft=0.3,
             generation_s=2.2, prefill=5.0, attempts=None, failures=0):
    spec = fx.SPEC[label]
    if generated is None:
        generated = spec['generation']
    if canonical is None:
        canonical = list(range(generated))
    if prompt_tokens is None:
        prompt_tokens = 8260 if label == 'session-turn2' else spec['target']
    if cached_tokens is None:
        if spec['cache'] == 'cold':
            cached_tokens = 0
        elif spec['cache'] == 'session-warm':
            cached_tokens = 9005
        else:
            cached_tokens = prompt_tokens - 2
    if attempts is None:
        attempts = 4 if generated == 64 else 16
    return dict(label=label, kind=spec['cache'], target=spec['target'],
                generation=spec['generation'], prompt_tokens=prompt_tokens,
                generated=generated, canonical=canonical,
                canonical_sha256='canonical-' + label, cached_tokens=cached_tokens,
                verify_cycles=cycles, backbone_ms=70.0, accepts=8,
                prefill_handoff_s=prefill, server_ttft_s=prefill + 0.1,
                server_decode_s=1000.0 * decode_ms / generated,
                decode_ms_per_token=decode_ms, async_attempts=attempts,
                async_failures=failures, client_ttft_s=ttft,
                client_generation_s=generation_s, client_e2e_s=e2e,
                content_sha256='content-' + label, content_chars=100,
                client_wall_s=e2e)


def make_receipt(arm, *, rows=None, pipeline='auto', candidate=None, identity='identity-1'):
    if rows is None:
        rows = [make_row(label, attempts=0 if arm != 'on' else None)
                for label in fx.SPEC]
    if pipeline == 'auto':
        if arm != 'on':
            pipeline = None
        else:
            attempts = sum(row['async_attempts'] for row in rows)
            pipeline = dict(interval=fx.INTERVAL, installed=True, blocks=attempts * 8,
                            attempts=attempts, failures=0, first_error=None,
                            threads={'MainThread': attempts * 8})
    return dict(schema=fx.ARM_SCHEMA, arm=arm, identity=identity,
                checkpoint='/checkpoint', candidate=dict(CANDIDATE) if candidate is None
                else candidate, interval=fx.INTERVAL, pipeline=pipeline, requests=rows,
                load_s=100.0, targets={}, labels={}, pressure={}, error=None)


def make_meta(arm, **overrides):
    meta = dict(arm=arm, status='finished', exit_code=0, timed_out=False,
                timeout_s=3600.0, wall_s=500.0, peak_rss_mb=50000.0,
                python='/candidate/bin/python', command=['python'])
    meta.update(overrides)
    return meta


class TrialSummaryTest(unittest.TestCase):
    def write(self, directory, receipt, arm, meta=None):
        (Path(directory) / f'{arm}.json').write_text(json.dumps(receipt))
        with open(Path(directory) / f'{arm}.log', 'w') as fh:
            fh.write('log\n')
        return make_meta(arm) if meta is None else meta

    def run_summary(self, directory, off=None, on=None, off_meta=None, on_meta=None,
                    control=None, control_meta=None):
        off_receipt = make_receipt('off') if off is None else off
        on_receipt = make_receipt('on') if on is None else on
        pairs = [('off', off_receipt, off_meta), ('on', on_receipt, on_meta)]
        if control is not None or control_meta is not None:
            pairs.append(('control', make_receipt('control') if control is None else control,
                          control_meta))
        metas = {arm: self.write(directory, receipt, arm, meta)
                 for arm, receipt, meta in pairs}
        return fx.summarise(metas, Path(directory))

    def test_valid_pair_is_eligible_and_reports_deltas(self):
        with tempfile.TemporaryDirectory() as directory:
            off = make_receipt('off')
            on = make_receipt('on')
            for row in on['requests']:
                row['decode_ms_per_token'] = 33.25
                row['client_e2e_s'] = 2.375
            context = self.run_summary(directory, off, on)
        self.assertTrue(context['eligible'], context['reason'])
        self.assertTrue(all(context['checks'].values()), context['checks'])
        self.assertEqual(len(context['rows']), len(fx.SPEC))
        row = next(item for item in context['rows'] if item['label'] == 'warm-8k')
        self.assertEqual(row['decode_delta_pct'], -5.0)
        self.assertEqual(row['e2e_delta_pct'], -5.0)
        self.assertEqual(context['effects']['warm_decode_delta_pct_median'], -5.0)
        self.assertEqual(row['cached_tokens'], 8190)
        self.assertEqual(row['verify_cycles'], 13)

    def test_canonical_difference_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            on['requests'][0]['canonical'] = list(range(1, 65))
            context = self.run_summary(directory, on=on)
        self.assertFalse(context['eligible'])
        self.assertFalse(context['checks']['canonical_identical'])
        self.assertIn('canonical_identical', context['reason'])

    def test_intervention_failures_are_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            on['requests'][0]['async_failures'] = 1
            context = self.run_summary(directory, on=on)
        self.assertFalse(context['checks']['intervention_clean'])
        self.assertFalse(context['eligible'])

    def test_attempts_on_the_off_arm_are_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            off = make_receipt('off')
            off['requests'][0]['async_attempts'] = 3
            context = self.run_summary(directory, off=off)
        self.assertFalse(context['checks']['intervention_attempted'])

    def test_missing_label_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            on['requests'] = [row for row in on['requests']
                              if row['label'] != 'session-turn2']
            context = self.run_summary(directory, on=on)
        self.assertFalse(context['checks']['requests_complete'])
        self.assertIn('session-turn2', context['request_problems']['on'])

    def test_invalid_token_list_is_isolated(self):
        for bad in (1, 'abc', [], [1, 2.5]):
            with tempfile.TemporaryDirectory() as directory:
                on = make_receipt('on')
                on['requests'][0]['canonical'] = bad
                context = self.run_summary(directory, on=on)
            self.assertFalse(context['checks']['requests_complete'])
            self.assertIn('canonical token list',
                          context['request_problems']['on']['cold-2k'])

    def test_zero_times_are_ineligible_without_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            on['requests'][0]['client_e2e_s'] = 0.0
            context = self.run_summary(directory, on=on)
        self.assertFalse(context['checks']['requests_complete'])
        self.assertIn('client_e2e_s', context['request_problems']['on']['cold-2k'])
        # The remaining rows still carry deltas; the broken row is excluded.
        self.assertEqual(len(context['rows']), len(fx.SPEC) - 1)

    def test_cold_request_served_from_cache_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            on['requests'][0]['cached_tokens'] = 5
            context = self.run_summary(directory, on=on)
        self.assertIn('cold-2k was served', context['request_problems']['on']['cold-2k'])

    def test_warm_request_without_the_paired_prefix_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            on['requests'][1]['cached_tokens'] = 0
            context = self.run_summary(directory, on=on)
        self.assertIn('warm request cached', context['request_problems']['on']['warm-2k'])

    def test_foreign_generation_or_prompt_length_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            on['requests'][0]['generated'] = 1
            on['requests'][0]['canonical'] = [7]
            on['requests'][1]['prompt_tokens'] = 100
            context = self.run_summary(directory, on=on)
        problems = context['request_problems']['on']
        self.assertIn('generated', problems['cold-2k'])
        self.assertIn('prompt', problems['warm-2k'])

    def test_failed_run_metadata_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            context = self.run_summary(directory, on_meta=make_meta('on', exit_code=1))
        self.assertFalse(context['checks']['run_succeeded'])
        self.assertFalse(context['eligible'])

    def test_pipeline_snapshot_must_show_the_installed_correction(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on', pipeline=None)
            context = self.run_summary(directory, on=on)
        self.assertFalse(context['checks']['pipeline_on_clean'])
        with tempfile.TemporaryDirectory() as directory:
            off = make_receipt('off', pipeline=dict(interval=8, installed=True, attempts=5))
            context = self.run_summary(directory, off=off)
        self.assertFalse(context['checks']['pipeline_off_absent'])

    def test_candidate_mismatch_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on', candidate=dict(CANDIDATE, python='3.14'))
            context = self.run_summary(directory, on=on)
        self.assertFalse(context['checks']['candidate_identical'])

    def test_control_arm_reports_drift_and_delta_against_control(self):
        with tempfile.TemporaryDirectory() as directory:
            on = make_receipt('on')
            for row in on['requests']:
                row['decode_ms_per_token'] = 33.25
                row['client_e2e_s'] = 2.375
            context = self.run_summary(directory, on=on,
                                       control=make_receipt('control'))
        self.assertTrue(context['eligible'], context['reason'])
        self.assertTrue(context['checks']['control_receipt_present'])
        self.assertEqual(context['effects']['warm_decode_drift_pct_median'], 0.0)
        self.assertEqual(context['effects']['warm_decode_delta_vs_control_pct_median'], -5.0)
        row = next(item for item in context['rows'] if item['label'] == 'warm-8k')
        self.assertEqual(row['control_decode_ms_per_token'], 35.0)
        self.assertEqual(row['decode_delta_vs_control_pct'], -5.0)

    def test_control_arm_with_a_pipeline_or_missing_receipt_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            control = make_receipt('control', pipeline=dict(interval=8, installed=True,
                                                            attempts=5))
            context = self.run_summary(directory, control=control)
        self.assertFalse(context['checks']['pipeline_off_absent'])
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'off.json').write_text(json.dumps(make_receipt('off')))
            (Path(directory) / 'on.json').write_text(json.dumps(make_receipt('on')))
            with open(Path(directory) / 'control.log', 'w') as fh:
                fh.write('log\n')
            metas = {'off': make_meta('off'), 'on': make_meta('on'),
                     'control': make_meta('control')}
            context = fx.summarise(metas, Path(directory))
        self.assertFalse(context['checks']['control_receipt_present'])

    def test_metadata_round_trip_and_summary_from_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = make_receipt('off')
            (Path(directory) / 'off.json').write_text(json.dumps(receipt))
            (Path(directory) / 'on.json').write_text(json.dumps(make_receipt('on')))
            metas = {'off': make_meta('off'), 'on': make_meta('on')}
            fx.write_meta(Path(directory), metas)
            loaded = fx.load_meta(Path(directory))
            self.assertEqual(loaded, metas)
            self.assertEqual(fx.summarise(loaded, Path(directory)),
                             fx.summarise(metas, Path(directory)))
            out = Path(directory) / 'trial.json'
            with mock.patch('sys.argv', ['trial.py', '--summarise-only',
                                         '--raw-dir', directory, '--out', str(out)]):
                self.assertEqual(fx.main(), 0)
            first = out.read_bytes()
            with mock.patch('sys.argv', ['trial.py', '--summarise-only',
                                         '--raw-dir', directory, '--out', str(out)]):
                self.assertEqual(fx.main(), 0)
            self.assertEqual(out.read_bytes(), first)
            summary = json.loads(first)
            self.assertTrue(summary['eligible'], summary.get('reason'))


if __name__ == '__main__':
    unittest.main()
