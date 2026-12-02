"""Regression tests for the 256-token check — no model, no MLX.

    python3 test_long_check.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('long_check', HERE / 'long_check.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

LAYERS, SLOTS, RINGS = 40, 7, 3
PROMPT = 8182
GEN = 256
TOKENS = PROMPT + GEN


def full_slots(sha='a' * 64):
    out = [dict(kind='target', layer=l, slot=s, shape=[2], dtype='float32', sha256=sha)
           for l in range(LAYERS) for s in range(SLOTS)]
    out += [dict(kind='ring', ring=r, shape=[2], dtype='uint32', sha256=sha)
            for r in range(RINGS)]
    return out


def dump(sha='a' * 64, tokens=TOKENS):
    return dict(request='adaptive-1', tokens=tokens, prompt_tokens=PROMPT,
                target_layers=LAYERS, slots_per_layer=SLOTS, rings=RINGS,
                slots=full_slots(sha))


def receipt(seq=None, generated=GEN, attempts=5, failures=0):
    seq = list(range(GEN)) if seq is None else seq
    return dict(prompt_tokens=PROMPT, generation=GEN,
                rows=[dict(label='warmup'), dict(
                    label='adaptive-1', generated=generated, verify_chains=20,
                    decode_ms_per_token=35.0, canonical_generated=seq)],
                layer_async=dict(attempts=attempts, failures=failures))


def meta(status='finished', exit_code=0):
    return dict(label='x', status=status, exit_code=exit_code, timed_out=False)


class LongCheckTest(unittest.TestCase):
    def summarise(self, off_r, on_r, off_d=None, on_d=None, metas=None):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / 'off.json').write_text(json.dumps(off_r))
            (raw / 'on.json').write_text(json.dumps(on_r))
            (raw / 'off-slots.json').write_text(json.dumps(off_d or dump()))
            (raw / 'on-slots.json').write_text(json.dumps(on_d or dump()))
            return fx.summarise(metas or {'off': meta(), 'on': meta()}, raw)

    def test_identical_256_is_eligible(self):
        result = self.summarise(receipt(), receipt())
        self.assertTrue(result['eligible'], result['reason'])
        self.assertEqual(result['slot_comparison']['compared'], 283)

    def test_generated_64_is_ineligible(self):
        result = self.summarise(receipt(generated=64), receipt(generated=64))
        self.assertFalse(result['eligible'])
        self.assertIn('generated_256', result['reason'])

    def test_canonical_mismatch_is_ineligible(self):
        seq = list(range(GEN)); seq[100] = 999
        result = self.summarise(receipt(), receipt(seq=seq))
        self.assertFalse(result['eligible'])
        self.assertIn('canonical_identical', result['reason'])

    def test_slot_mismatch_is_ineligible(self):
        result = self.summarise(receipt(), receipt(), on_d=dump(sha='b' * 64))
        self.assertFalse(result['eligible'])
        self.assertIn('slots_identical', result['reason'])

    def test_frontier_mismatch_is_ineligible(self):
        result = self.summarise(receipt(), receipt(), on_d=dump(tokens=TOKENS + 1))
        self.assertFalse(result['eligible'])
        self.assertIn('frontier_length', result['reason'])

    def test_intervention_failure_is_ineligible(self):
        result = self.summarise(receipt(), receipt(failures=1))
        self.assertFalse(result['eligible'])
        self.assertIn('intervention_clean', result['reason'])

    def test_failed_run_is_ineligible(self):
        result = self.summarise(receipt(), receipt(),
                                metas={'off': meta(), 'on': meta(exit_code=1)})
        self.assertFalse(result['eligible'])
        self.assertIn('run_succeeded', result['reason'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
