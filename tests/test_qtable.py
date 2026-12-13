"""QIndex: the sparse-dict <-> dense-array bijection used by checkpoints + metrics."""

import numpy as np

from quasar.core.qtable import QIndex


def test_to_array_places_values_and_nans_missing():
    qi = QIndex(state_index=[0, 1, 2], action_index=["a", "b"])
    arr = qi.to_array({(0, "a"): 0.5, (2, "b"): 1.0})
    assert arr.shape == (3, 2)
    assert arr[0, 0] == 0.5
    assert arr[2, 1] == 1.0
    # Every (s, a) absent from the dict is NaN, not 0.
    assert np.isnan(arr[0, 1])
    assert np.isnan(arr[1, 0])
    assert np.isnan(arr[1, 1])


def test_stack_shapes_and_alignment():
    qi = QIndex([0, 1], ["a"])
    snaps = [(1, {(0, "a"): 0.1}), (10, {(0, "a"): 0.2, (1, "a"): 0.9})]
    t_array, Q_array = qi.stack(snaps)
    assert t_array.tolist() == [1, 10]
    assert Q_array.shape == (2, 2, 1)
    assert Q_array[0, 0, 0] == 0.1
    assert np.isnan(Q_array[0, 1, 0])  # state 1 absent at first checkpoint
    assert Q_array[1, 1, 0] == 0.9


def test_stack_empty_keeps_array_dims():
    qi = QIndex([0, 1, 2], ["a", "b"])
    t_array, Q_array = qi.stack([])
    assert t_array.shape == (0,)
    # Shape stays (0, |S|, |A|) so downstream shape checks still pass.
    assert Q_array.shape == (0, 3, 2)


def test_eq_keyed_on_index_lists_only():
    assert QIndex([0, 1], ["x"]) == QIndex([0, 1], ["x"])
    assert QIndex([0, 1], ["x"]) != QIndex([0, 1], ["y"])
