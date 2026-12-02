"""Regression tests for the E11 slot comparison — no model, no MLX.

    python3 test_slot_check.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('slot_check', HERE / 'slot_check.py')
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

LAYERS, SLOTS, RINGS = 40, 7, 3
PROMPT = 2040


def slot(kind='target', layer=0, index=0, sha='a' * 64, none=None):
    out = dict(kind=kind, sha256=sha, shape=[2], dtype='float32')
    if kind == 'ring':
        out['ring'] = index
    else:
        out['layer'] = layer
        out['slot'] = index
    if none is not None:
        out['none'] = none
    return out


def full_slots(sha='a' * 64):
    out = [slot(layer=l, index=s, sha=sha) for l in range(LAYERS) for s in range(SLOTS)]
    out += [slot(kind='ring', index=r, sha=sha) for r in range(RINGS)]
    return out


def dump(slots=None, tokens=PROMPT + 64, request='adaptive-1'):
    return dict(tokens=tokens, prompt_tokens=PROMPT, request=request,
                target_layers=LAYERS, slots_per_layer=SLOTS, rings=RINGS,
                slots=full_slots() if slots is None else slots)


class SlotCheckTest(unittest.TestCase):
    def test_identical(self):
        result = fx.compare_dumps(dump(), dump())
        self.assertTrue(result['identical'], result['reason'])
        self.assertEqual(result['compared'], 283)

    def test_hash_mismatch(self):
        other = dump(full_slots('b' * 64))
        result = fx.compare_dumps(dump(), other)
        self.assertFalse(result['identical'])
        self.assertEqual(result['differing'][0]['reason'], 'array mismatch')

    def test_none_mismatch(self):
        other = dump(full_slots())
        other['slots'][0] = slot(layer=0, index=0, none=True)
        result = fx.compare_dumps(dump(), other)
        self.assertFalse(result['identical'])
        self.assertEqual(result['differing'][0]['reason'], 'none mismatch')

    def test_empty_dump_is_ineligible(self):
        result = fx.compare_dumps(dump([]), dump([]))
        self.assertFalse(result['identical'])
        self.assertIn('no slots', result['reason'])

    def test_duplicate_keys_are_ineligible(self):
        slots = full_slots()
        slots[1] = dict(slots[0])
        result = fx.compare_dumps(dump(slots), dump(slots))
        self.assertFalse(result['identical'])
        self.assertIn('duplicate', result['reason'])

    def test_wrong_count_is_ineligible(self):
        result = fx.compare_dumps(dump(full_slots()[:-1]), dump(full_slots()[:-1]))
        self.assertFalse(result['identical'])
        self.assertIn('expected 283', result['reason'])

    def test_missing_sha_is_ineligible(self):
        slots = full_slots()
        del slots[0]['sha256']
        result = fx.compare_dumps(dump(slots), dump(slots))
        self.assertFalse(result['identical'])
        self.assertIn('sha256', result['reason'])

    def test_slot_set_mismatch(self):
        other = dump(full_slots())
        other['slots'] = [s for s in other['slots'] if not (s.get('kind') == 'target'
                                                            and s.get('layer') == 39
                                                            and s.get('slot') == 6)]
        result = fx.compare_dumps(dump(), other)
        self.assertFalse(result['identical'])

    def test_frontier_mismatch(self):
        result = fx.compare_dumps(dump(tokens=PROMPT + 64), dump(tokens=PROMPT + 65))
        self.assertFalse(result['identical'])
        self.assertIn('frontier length', result['reason'])

    def test_warmup_dump_is_not_measured(self):
        warm = dump(request='warmup')
        result = fx.compare_dumps(warm, warm)
        self.assertTrue(result['identical'])  # compare_dumps is structural; summarise rejects it
        self.assertEqual(warm['request'], 'warmup')

    def test_metadata_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            metas = {'2k-off': dict(label='2k-off', status='running'),
                     '2k-on': dict(label='2k-on', status='finished', exit_code=0)}
            fx.write_meta(raw, metas)
            loaded = fx.load_meta(raw)
            self.assertEqual(set(loaded), {'2k-off', '2k-on'})
            self.assertEqual(loaded['2k-on']['exit_code'], 0)

    def test_summary_from_disk_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / '2k-off.json').write_text(json.dumps(dict(
                prompt_tokens=PROMPT, generation=64, rows=[])))
            (raw / '2k-on.json').write_text(json.dumps(dict(
                prompt_tokens=PROMPT, generation=64, rows=[],
                layer_async=dict(attempts=5, failures=0))))
            (raw / '2k-off-slots.json').write_text(json.dumps(dump()))
            (raw / '2k-on-slots.json').write_text(json.dumps(dump()))
            metas = {'2k-off': dict(label='2k-off', status='finished', exit_code=0,
                                    timed_out=False),
                     '2k-on': dict(label='2k-on', status='finished', exit_code=0,
                                   timed_out=False)}
            fx.write_meta(raw, metas)
            result = fx.summarise(fx.load_meta(raw), raw)
            context = next(c for c in result['contexts'] if c['label'] == '2k')
            self.assertTrue(context['eligible'], context['reason'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
