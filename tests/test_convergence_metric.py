"""The convergence_metric knob: the q_error_max early-stop fires on the full-table
sup-norm, agrees numerically with the post-hoc metric, and patience guards it.

The load-bearing invariant: the early-stop closure (quasar.runs.runner._build_should_stop)
and the post-hoc q_error_max (quasar.evaluation.metrics.compute_metrics) must measure the
*same* number on the *same* Q -- otherwise a run could early-stop while its recorded
samples_to_0.001 says it never crossed the bar.
"""

import numpy as np

from mdp import MDP

from quasar.core.config import (
    AlgoConfig,
    ExperimentConfig,
    MDPRef,
    RunConfig,
    StepSizeConfig,
)
from quasar.runs.runner import _build_should_stop


def _chain(length: int):
    """Deterministic chain 0 -> 1 -> ... -> length-1 (goal). V* == 1 everywhere."""
    mdp = MDP()
    for i in range(length):
        mdp.add_state(i, is_goal=(i == length - 1))
    mdp.set_initial_state(0)
    for i in range(length - 1):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i + 1, 1.0)
    mdp.add_action_to_state(length - 1, "stay")
    mdp.add_transition(length - 1, "stay", length - 1, 1.0)
    return mdp


def _ground_truth(mdp, length: int):
    """Dense q_star/v_star + index order for the chain (Q* == V* == 1)."""
    state_index = list(range(length))
    action_index = ["fwd", "stay"]
    a_to_j = {a: j for j, a in enumerate(action_index)}
    q_star = np.full((length, len(action_index)), np.nan)
    for i, s in enumerate(state_index):
        for a in mdp.topology[s]:
            q_star[i, a_to_j[a]] = 1.0
    v_star = np.ones(length)
    return state_index, action_index, q_star, v_star


def _config(metric: str, eps: float, patience: int) -> RunConfig:
    return RunConfig(
        mdp=MDPRef(id="dummy"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)),
        experiment=ExperimentConfig(
            max_samples=1000, seed=0,
            convergence_eps=eps, convergence_patience=patience,
            convergence_metric=metric,
        ),
    )


def test_qmax_stop_requires_patience_consecutive_checkpoints():
    mdp = _chain(3)
    si, ai, q_star, v_star = _ground_truth(mdp, 3)
    cfg = _config("q_error_max", eps=0.05, patience=2)
    should_stop = _build_should_stop(cfg, mdp, si, ai, v_star, q_star)

    # All pairs at Q*=1 except (0,"fwd") far off -> sup-norm = 1.0 >= eps.
    far = {(0, "fwd"): 0.0, (1, "fwd"): 1.0, (2, "stay"): 1.0}
    near = {(0, "fwd"): 0.99, (1, "fwd"): 1.0, (2, "stay"): 1.0}  # sup-norm 0.01 < eps
    assert should_stop(10, far) is False     # count resets
    assert should_stop(20, near) is False    # count -> 1, patience not met
    assert should_stop(30, near) is True     # count -> 2 == patience -> stop


def test_qmax_stop_resets_on_a_transient_dip():
    """A lone sub-eps checkpoint must not trip the stop -- the laggard pair bouncing
    back above eps resets the streak (the reason patience exists for q_error_max)."""
    mdp = _chain(3)
    si, ai, q_star, v_star = _ground_truth(mdp, 3)
    cfg = _config("q_error_max", eps=0.05, patience=2)
    should_stop = _build_should_stop(cfg, mdp, si, ai, v_star, q_star)
    near = {(0, "fwd"): 0.99, (1, "fwd"): 1.0, (2, "stay"): 1.0}
    bad = {(0, "fwd"): 0.5, (1, "fwd"): 1.0, (2, "stay"): 1.0}
    assert should_stop(10, near) is False    # 1
    assert should_stop(20, bad) is False     # reset to 0
    assert should_stop(30, near) is False    # 1 again, not 2
    assert should_stop(40, near) is True     # 2 -> stop


def test_qmax_closure_agrees_with_posthoc_metric():
    """The closure's sup-norm == quasar.evaluation.metrics' q_error_max on the same Q, so the
    early-stop boolean flips exactly at the metric's threshold (no drift)."""
    from quasar.evaluation.metrics import compute_metrics

    mdp = _chain(4)
    si, ai, q_star, v_star = _ground_truth(mdp, 4)
    rng = np.random.default_rng(0)

    # A random Q over the defined pairs; build both the dict (closure) and the dense
    # (n_ck=1, |S|, |A|) stack (metrics module) from the SAME values.
    Q_dict = {}
    Q_dense = np.full((1, 4, 2), np.nan)
    a_to_j = {a: j for j, a in enumerate(ai)}
    for i, s in enumerate(si):
        for a in mdp.topology[s]:
            val = float(rng.uniform(0.0, 1.0))
            Q_dict[(s, a)] = val
            Q_dense[0, i, a_to_j[a]] = val

    true_qmax = compute_metrics(
        t_array=np.array([1]), Q_array=Q_dense,
        q_star_arr=q_star, v_star_arr=v_star,
        mdp=mdp, state_index=si, action_index=ai,
    )[0]["q_error_max"]

    # eps just above the true sup-norm -> stops (patience 1); just below -> never.
    just_above = _build_should_stop(_config("q_error_max", true_qmax + 1e-6, 1), mdp, si, ai, v_star, q_star)
    just_below = _build_should_stop(_config("q_error_max", true_qmax - 1e-6, 1), mdp, si, ai, v_star, q_star)
    assert just_above(1, Q_dict) is True
    assert just_below(1, Q_dict) is False


def test_default_metric_still_tracks_s0_only():
    """Regression: the v_error_s0 branch is unchanged -- a Q with a bad interior pair
    but a correct s0 value still counts as converged under the default metric."""
    mdp = _chain(3)
    si, ai, q_star, v_star = _ground_truth(mdp, 3)
    cfg = _config("v_error_s0", eps=0.05, patience=1)
    should_stop = _build_should_stop(cfg, mdp, si, ai, v_star, q_star)
    # s0 value correct (=1), interior pair (1,"fwd") wildly wrong -> s0-only ignores it.
    Q = {(0, "fwd"): 1.0, (1, "fwd"): 0.0, (2, "stay"): 1.0}
    assert should_stop(10, Q) is True
