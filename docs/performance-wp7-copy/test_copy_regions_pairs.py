"""Pairing tests for copy_regions.summarise_pairs."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from copy_regions import summarise_pairs


def arm(label, status=200, cached=79, caps=13, cycles=13, ms=23.0):
    return dict(label=label, status=status, cached_tokens=cached, verify_captures=caps,
                verify_cycles=cycles, ms_per_token=ms, chain_ms_total=1000.0,
                verify_submit_ms_total=400.0, native_draft_ms_total=40.0,
                copy_lookup_ms_total=0.1, residency_ms=170.0, mean_verify_rows=4.0,
                generated=53, decode_s=1.2)


def case_capture_mismatch_excluded():
    rows = [arm('p0-off', caps=12), arm('p0-on', caps=13, ms=21.0)]
    pairs = summarise_pairs(rows, 1)
    assert pairs[0]['eligible'] is False, pairs
    assert pairs[0]['reason'] == 'capture_mismatch', pairs
    assert pairs[0]['off_captures'] == 12 and pairs[0]['on_cycles'] == 13


def case_zero_captures_excluded():
    rows = [arm('p0-off', caps=0, cycles=0), arm('p0-on', caps=0, cycles=0, ms=21.0)]
    assert summarise_pairs(rows, 1)[0]['reason'] == 'capture_mismatch'


def case_cache_mismatch_excluded():
    rows = [arm('p0-off', cached=0), arm('p0-on', cached=79, ms=21.0)]
    assert summarise_pairs(rows, 1)[0]['reason'] == 'cache_mismatch'


def case_eligible_pair():
    rows = [arm('p0-off'), arm('p0-on', ms=21.0)]
    p = summarise_pairs(rows, 1)[0]
    assert p['eligible'] is True, p
    assert abs(p['delta']['ms_per_token'] - (-2.0)) < 1e-6
    assert p['captures_match_cycles'] is True


def case_http_error_and_missing():
    rows = [arm('p0-off', status=503), arm('p0-on', ms=21.0), arm('p1-off')]
    pairs = summarise_pairs(rows, 2)
    assert pairs[0]['reason'] == 'http_error'
    assert pairs[1]['reason'] == 'http_error'


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('case_'):
            fn()
            print('ok', name)
