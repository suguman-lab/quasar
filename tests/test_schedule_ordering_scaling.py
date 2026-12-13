"""Unit + tiny integration tests for the schedule x ordering scaling sweep."""

import numpy as np
import pandas as pd
import pytest

from experiments.schedule_ordering_scaling import (
    CELLS,
    build_walk_mdp,
    run_one,
    samples_to_eps,
)


def test_walk_mdp_structure():
    sim = build_walk_mdp(4, 0.6)
    mdp = sim.gt_mdp
    assert len(mdp.states) == 5
    assert mdp.goal_states == {4}
    assert mdp.initial_state == 0
    # transition masses
    probs = mdp.get_transition_probabilities(2, "go")
    assert probs[3] == pytest.approx(0.6)
    assert probs[1] == pytest.approx(0.4)
    # boundary reflects to itself
    probs0 = mdp.get_transition_probabilities(0, "go")
    assert probs0[0] == pytest.approx(0.4)


def test_samples_to_eps_patience():
    df = pd.DataFrame(
        {
            "t": [1, 2, 3, 4, 5],
            "err_s0": [1.0, 0.005, 0.5, 0.004, 0.003],  # lone dip at t=2 ignored
        }
    )
    assert samples_to_eps(df, 0.01, patience=2) == 4.0
    assert np.isnan(samples_to_eps(df, 1e-9, patience=2))


def test_backward_cell_converges_fast_on_tiny_walk():
    rows = run_one("oneN_bwd", 4, 0.75, seed=0)
    final = rows[-1]
    assert final["early_stopped"]
    assert final["err_s0"] < 0.01
    assert final["total_samples"] < 10_000


def test_all_cells_are_valid_configs():
    from experiments.schedule_ordering_scaling import _make_config

    for cell in CELLS:
        _make_config(cell, 4, 0.6, 0).validate()
