"""The committed ``mdps/`` tree against what the paper states and an independent solver.

Storm produced these files (``python -m generators.build``). The tests below read only
the files, so they run without stormpy; ``test_rebuild_matches_committed`` re-runs Storm
when it is installed.
"""

import json

import numpy as np
import pytest

from generators.mec_detector import find_non_terminal_mecs
from ground_truth.value_iteration import compute_q_star, compute_v_star
from quasar.benchmarks import DAGGERED, SMALL_MODELS, TABLE1_ORDER, collapsed_id, training_id
from quasar.mdp_io import load_ground_truth, load_mdp
from quasar.paths import REPO_ROOT

MDPS = REPO_ROOT / "mdps"

#: Non-terminal MECs per model, by Storm's decomposition. All are single states.
N_MECS = {
    "ij.3": 0, "philosophers.3": 172, "rabin.3": 0, "ij.10": 0, "consensus.2": 0,
    "firewire": 0, "pacman": 33, "zeroconf": 2, "csma": 0, "ec_toy": 1,
}
#: The value every non-terminal MEC of the model has.
MEC_VALUE = {"philosophers.3": 1.0, "pacman": 0.0, "zeroconf": 0.0, "ec_toy": 0.5}
V_STAR_S0 = {
    "ij.3": 1.0, "philosophers.3": 1.0, "rabin.3": 1.0, "ij.10": 1.0, "consensus.2": 1.0,
    "firewire": 1.0, "pacman": 0.5511, "zeroconf": 2.0103281776956928e-05, "csma": 0.5,
    "ec_toy": 0.5,
}
ALL = [*TABLE1_ORDER, *SMALL_MODELS]
WITH_MECS = [n for n in ALL if N_MECS[n]]


def _config(mdp_id):
    return json.loads((MDPS / mdp_id / "config.json").read_text())


def test_daggered_set_is_exactly_the_benchmarks_with_mecs():
    assert set(DAGGERED) == {n for n in TABLE1_ORDER if N_MECS[n]}


@pytest.mark.parametrize("name", ALL)
def test_mec_count_and_initial_value(name):
    cfg = _config(name)
    assert cfg["n_nonterminal_mecs"] == N_MECS[name]
    assert cfg["v_star_s0"] == pytest.approx(V_STAR_S0[name], abs=1e-9)
    assert (MDPS / collapsed_id(name)).exists() == bool(N_MECS[name])


@pytest.mark.parametrize("name", WITH_MECS)
def test_mecs_are_single_states_with_value_zero_or_one_except_the_toy(name):
    for mec in _config(name)["mecs"]:
        assert len(mec["states"]) == 1
        assert mec["value"] == pytest.approx(MEC_VALUE[name], abs=1e-9)


@pytest.mark.parametrize("name", WITH_MECS)
def test_quotient_is_mec_free_and_keeps_the_value(name):
    quot = _config(collapsed_id(name))
    assert quot["n_nonterminal_mecs"] == 0
    assert quot["v_star_s0"] == pytest.approx(_config(name)["v_star_s0"], abs=1e-9)
    assert quot["n_states"] == _config(name)["n_states"]  # singletons: nothing merges


@pytest.mark.parametrize("mdp_id", [training_id(n) for n in TABLE1_ORDER] + WITH_MECS)
def test_in_house_solver_and_detector_agree_with_storm(mdp_id):
    """Value iteration and the MEC detector in this repo share no code with Storm."""
    mdp, states, actions = load_mdp(MDPS / mdp_id)
    q_storm, v_storm = load_ground_truth(MDPS / mdp_id)

    v = compute_v_star(compute_q_star(mdp), mdp)
    ours = np.array([v[s] for s in states])
    assert np.max(np.abs(ours - v_storm)) < 1e-6

    sinks = mdp.terminal_zero_states
    found = [C for C, _ in find_non_terminal_mecs(mdp) if not (len(C) == 1 and set(C) <= sinks)]
    assert len(found) == _config(mdp_id)["n_nonterminal_mecs"]


@pytest.mark.parametrize("mdp_id", [training_id(n) for n in TABLE1_ORDER])
def test_stored_q_star_is_a_bellman_fixed_point(mdp_id):
    q, v = load_ground_truth(MDPS / mdp_id)
    idx = json.loads((MDPS / mdp_id / "index.json").read_text())
    t = np.load(MDPS / mdp_id / "transitions.npz")
    backed_up = np.zeros_like(q)
    np.add.at(backed_up, (t["src"], t["act"]), t["prob"] * v[t["dst"]])
    goals = np.array(idx["goal_states"], dtype=int)
    defined = ~np.isnan(q)
    defined[goals] = False
    assert np.max(np.abs(backed_up[defined] - q[defined])) < 1e-12
    non_goal = np.setdiff1d(np.arange(len(v)), goals)
    assert np.max(np.abs(np.nanmax(q[non_goal], axis=1) - v[non_goal])) < 1e-9


def test_rebuild_matches_committed(tmp_path, monkeypatch):
    pytest.importorskip("stormpy")
    from generators.build import build_from_storm

    monkeypatch.setenv("QUASAR_MDP_ROOT", str(tmp_path))
    for name in ("ij.3", "pacman", "ec_toy"):
        for path in build_from_storm(name, force=True):
            new, old = np.load(path / "q_star.npz"), np.load(MDPS / path.name / "q_star.npz")
            assert np.allclose(new["v_star"], old["v_star"], atol=1e-12)
            assert (path / "index.json").read_text() == (MDPS / path.name / "index.json").read_text()
