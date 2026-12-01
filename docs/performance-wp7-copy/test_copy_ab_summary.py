"""Pairing tests for copy_ab.summarise: a failed arm must not poison or mis-pair."""
import pathlib
import sys

# -I implies -P, so the script directory is not on sys.path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from copy_ab import summarise


def arm(label, ms, cached, status=200, copy=False, canonical=(1, 2, 3)):
    row = dict(label=label, copy_enabled=copy, status=status, ms_per_token=ms,
               cached_tokens=cached, mean_verify_rows=4.0, canonical=list(canonical))
    if status != 200:
        row['error'] = 'boom'
        row.pop('ms_per_token')
    return row


def case_success():
    rows = [arm('p0-off', 24.0, 0), arm('p0-on', 21.7, 79, copy=True),
            arm('p1-off', 23.8, 79), arm('p1-on', 21.7, 79, copy=True)]
    s = summarise(rows)
    assert s['pairs_total'] == 2 and s['pairs_measured'] == 2 and s['pairs_failed'] == 0
    assert s['pairs_eligible'] == 1, s
    assert abs(s['median_delta_eligible_pct'] - (-8.82)) < 0.01, s
    assert s['canonical_identical'] is True


def case_one_side_fails():
    rows = [arm('p0-off', 24.0, 79), arm('p0-on', 21.7, 79, copy=True),
            arm('p1-off', 23.8, 79), arm('p1-on', 0, 0, status=503, copy=True),
            arm('p2-off', 24.0, 79), arm('p2-on', 21.7, 79, copy=True)]
    # both measured pairs are identical, so the expected median is exact
    s = summarise(rows)
    assert s['pairs_total'] == 3
    assert s['pairs_measured'] == 2, s
    assert s['pairs_failed'] == 1 and s['failed'][0]['reason'] == 'http_error', s
    assert [p['pair'] for p in s['paired']] == ['p0', 'p2'], s
    # the failed pair contributes nothing and does not shift the successful ones
    expected = 100.0 * (21.7 - 24.0) / 24.0
    assert abs(s['median_paired_delta_pct'] - expected) < 0.01, s
    assert s['median_delta_eligible_pct'] is not None


def case_incomplete_and_swap():
    rows = [arm('p0-off', 24.0, 79), arm('p0-on', 21.7, 79, copy=True),
            arm('p1-off', 24.0, 79)]  # no p1-on
    s = summarise(rows)
    assert s['pairs_total'] == 2 and s['pairs_measured'] == 1 and s['pairs_failed'] == 1
    assert s['failed'][0]['reason'] == 'incomplete'
    swapped = [arm('p0-off', 21.7, 79, copy=True)]
    # a pair whose "off" arm actually had copy enabled is rejected, not silently used
    rows2 = [swapped[0], arm('p0-on', 24.0, 79)]
    s2 = summarise(rows2)
    assert s2['pairs_measured'] == 0 and s2['failed'][0]['reason'] == 'side_swap', s2


def case_no_complete_pairs():
    # One pair, off succeeds and on fails: there is no comparison, so output
    # equality is unverified (None), not True from the surviving arm.
    rows = [arm('p0-off', 24.0, 79), arm('p0-on', 0, 0, status=503, copy=True)]
    s = summarise(rows)
    assert s['pairs_measured'] == 0, s
    assert s['canonical_identical'] is None, s
    assert s['canonical_pairs_compared'] == 0, s
    # A complete pair still reports equality.
    ok = summarise([arm('p0-off', 24.0, 79), arm('p0-on', 21.7, 79, copy=True)])
    assert ok['canonical_identical'] is True and ok['canonical_pairs_compared'] == 1, ok


def case_all_fail():
    rows = [arm('p0-off', 0, 0, status=500), arm('p0-on', 0, 0, status=503, copy=True)]
    s = summarise(rows)
    assert s['pairs_measured'] == 0 and s['median_paired_delta_pct'] is None
    assert s['pairs_failed'] == 1


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('case_'):
            fn()
            print('ok', name)
