"""Regression tests for the live-session summary — no model, no MLX.

    python3 test_session_check.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('session_check', HERE / 'session_check.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

LAYERS, SLOTS, RINGS = 40, 7, 3


def full_slots(sha='a' * 64):
    out = [dict(kind='target', layer=l, slot=s, shape=[2], dtype='float32', sha256=sha)
           for l in range(LAYERS) for s in range(SLOTS)]
    out += [dict(kind='ring', ring=r, shape=[2], dtype='uint32', sha256=sha)
            for r in range(RINGS)]
    return out


def slots():
    return dict(request='turn-2', tokens=9081, prompt_tokens=8192,
                target_layers=LAYERS, slots_per_layer=SLOTS, rings=RINGS,
                slots=full_slots())


def arm(canonical=('a', 'b'), slots_dump=None, attempts=10, failures=0):
    return dict(turns=[dict(turn=i + 1, status=200, generated=64, cached_tokens=0,
                            canonical_sha=canonical[i]) for i in range(2)],
                slots=slots() if slots_dump is None else slots_dump,
                intervention=dict(attempts=attempts, failures=failures))


def meta(status='finished', exit_code=0):
    return dict(label='x', status=status, exit_code=exit_code, timed_out=False)


class SessionCheckTest(unittest.TestCase):
    def summarise(self, off, on, metas=None):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / 'off.json').write_text(json.dumps(off))
            (raw / 'on.json').write_text(json.dumps(on))
            return fx.summarise(metas or {'off': meta(), 'on': meta()}, raw)

    def test_identical_session_is_eligible(self):
        result = self.summarise(arm(), arm())
        self.assertTrue(result['eligible'], result['reason'])
        self.assertEqual(result['slot_comparison']['compared'], 283)

    def test_canonical_mismatch_is_ineligible(self):
        result = self.summarise(arm(), arm(canonical=('a', 'c')))
        self.assertFalse(result['eligible'])
        self.assertIn('canonical_identical', result['reason'])

    def test_slot_mismatch_is_ineligible(self):
        bad = slots()
        bad['slots'][0]['sha256'] = 'b' * 64
        result = self.summarise(arm(), arm(slots_dump=bad))
        self.assertFalse(result['eligible'])
        self.assertIn('slots_identical', result['reason'])

    def test_intervention_failure_is_ineligible(self):
        result = self.summarise(arm(), arm(failures=1))
        self.assertFalse(result['eligible'])
        self.assertIn('intervention_clean', result['reason'])

    def test_missing_turn_is_ineligible(self):
        broken = arm()
        broken['turns'] = broken['turns'][:1]
        result = self.summarise(arm(), broken)
        self.assertFalse(result['eligible'])
        self.assertIn('two_turns_each', result['reason'])

    def test_failed_run_is_ineligible(self):
        result = self.summarise(arm(), arm(), {'off': meta(), 'on': meta(exit_code=1)})
        self.assertFalse(result['eligible'])
        self.assertIn('run_succeeded', result['reason'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
