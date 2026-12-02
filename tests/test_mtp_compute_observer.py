"""CPU-only tests of the opt-in investigation's occupancy accounting."""
import pytest
from tools.profile_mtp_verification import occupancy, route_receipt


def test_expert_local_not_global_rows():
    value = occupancy([0, 1, 2, 3, 0, 4, 2, 5], 256)
    assert value['routes'] == 8
    assert value['active_experts'] == 6
    assert value['rows_per_active_expert_histogram'] == {1: 4, 2: 2}
    assert value['singleton_route_fraction'] == .5
    assert value['max_rows'] == 2


def test_empty_and_concentrated():
    assert occupancy([], 256)['max_rows'] == 0
    assert occupancy([7]*6, 256)['rows_per_active_expert_histogram'] == {6: 1}
    assert occupancy([7]*6, 256)['singleton_route_fraction'] == 0


def test_invalid_route_is_not_hidden():
    with pytest.raises(ValueError):
        occupancy([256], 256)


def test_route_receipt_keeps_per_row_ids():
    np = pytest.importorskip('numpy')
    indices = np.array([[[0, 1, 2], [2, 3, 0]]])  # (calls, rows, top-k)
    value = route_receipt(indices, 4)
    assert value['top_k'] == 3
    assert value['expert_ids'] == [[0, 1, 2], [2, 3, 0]]
    assert value['routes'] == 6
    assert value['active_experts'] == 4
    assert value['rows_per_active_expert_histogram'] == {1: 2, 2: 2}
    assert value['max_rows'] == 2
