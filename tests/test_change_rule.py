"""The ground-truth-free stopping rule (convergence_metric == "q_change") stops a
run at the same checkpoint as the offline replay in analysis.stopping_rules."""

import numpy as np

from mdp_simulator import MDPSimulator

from analysis.stopping_rules import first_true, signals
from quasar.config import AlgoConfig, ExperimentConfig, MDPRef, RunConfig, StepSizeConfig
from quasar.learner import run_quasar
from quasar.mdp_io import load_mdp
from quasar.paths import mdps_dir
from quasar.qtable import QIndex
from quasar.runner import _build_change_rule


def _config(samples, seed, **experiment):
    return RunConfig(
        mdp=MDPRef(id="consensus.2"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="one_over_N"),
                        update_ordering="backward_replay"),
        experiment=ExperimentConfig(max_samples=samples, seed=seed, **experiment),
    )


def test_online_rule_matches_offline_replay():
    mdp, states, actions = load_mdp(mdps_dir() / "consensus.2")
    np.random.seed(0)  # the simulator draws transitions from numpy's global generator
    full = run_quasar(MDPSimulator(mdp=mdp), _config(3_000_000, 0))
    index = QIndex(states, actions)
    t = np.array([t for t, _ in full["checkpoints"]])
    Q = np.stack([index.to_array(q) for _, q in full["checkpoints"]])
    N = np.nan_to_num(np.stack([index.to_array(n) for _, n in full["checkpoints_N"]]), nan=0.0)
    sig = signals(t, Q, N, 10)
    k = first_true(((sig["win10"] < 1e-3) & (sig["new10"] == 0) & sig["warm10"]).to_numpy())
    assert k is not None

    np.random.seed(0)
    stopped = run_quasar(MDPSimulator(mdp=mdp), _config(3_000_000, 0),
                         should_stop=_build_change_rule(1e-3, 10))
    assert stopped["early_stopped"]
    assert stopped["checkpoints"][-1][0] == t[k]


def test_does_not_stop_before_the_first_update():
    rule = _build_change_rule(1e-3, 10)
    Q, N = {("s", "a"): 0.0}, {}
    assert not any(rule(t, Q, N) for t in (1, 10, 100, 1000))


def test_window_only_hashed_for_the_change_rule():
    a = _config(10, 0, convergence_eps=1e-3, convergence_metric="q_error_max")
    b = _config(10, 0, convergence_eps=1e-3, convergence_metric="q_error_max", convergence_window=100)
    assert a.run_id() == b.run_id()
    c = _config(10, 0, convergence_eps=1e-3, convergence_metric="q_change")
    d = _config(10, 0, convergence_eps=1e-3, convergence_metric="q_change", convergence_window=100)
    assert c.run_id() != d.run_id()
