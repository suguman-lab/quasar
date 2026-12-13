"""Q-learning correctness on a tiny MDP.

Under Assumption 1, V*(s) = 1 for all transient s (Proposition 1 of the
proof). With the 1/N step-size schedule and uniform random behavior, the
Q-table should approach the all-ones vector. We verify this at a small
sample budget on a 3-state chain.
"""

import numpy as np

from mdp import MDP
from mdp_simulator import MDPSimulator

from quasar.core.config import (
    AlgoConfig,
    EpsScheduleConfig,
    ExperimentConfig,
    MDPRef,
    RunConfig,
    StepSizeConfig,
)
from quasar.core.learner import run_quasar, build_log_spaced_checkpoints


def _three_state_chain() -> MDPSimulator:
    mdp = MDP()
    for i in range(3):
        mdp.add_state(i, is_goal=(i == 2))
    mdp.set_initial_state(0)
    for i in range(2):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i + 1, 1.0)
    mdp.add_action_to_state(2, "stay")
    mdp.add_transition(2, "stay", 2, 1.0)
    return MDPSimulator(mdp=mdp)


def _config(behavior: str, step_size_type: str, alpha: float | None, max_samples: int, seed: int):
    return RunConfig(
        mdp=MDPRef(id="dummy"),
        algo=AlgoConfig(
            behavior=behavior,
            step_size=StepSizeConfig(type=step_size_type, value=alpha),
            eps_schedule=(
                EpsScheduleConfig(type="inverse_sqrt_t", floor=0.01)
                if behavior == "eps_greedy"
                else None
            ),
        ),
        experiment=ExperimentConfig(max_samples=max_samples, seed=seed),
    )


def test_one_over_N_converges_on_chain():
    sim = _three_state_chain()
    cfg = _config("uniform", "one_over_N", None, max_samples=20_000, seed=0)
    result = run_quasar(sim, cfg)
    final_Q = result["checkpoints"][-1][1]
    for (s, a), q in final_Q.items():
        assert abs(q - 1.0) < 5e-3, f"Q({s},{a}) = {q}, expected ~1.0"


def test_constant_alpha_enters_neighborhood():
    """Constant alpha should bring Q into an O(alpha)-radius ball of Q*=1."""
    sim = _three_state_chain()
    cfg = _config("uniform", "constant", 0.1, max_samples=20_000, seed=1)
    result = run_quasar(sim, cfg)
    final_Q = result["checkpoints"][-1][1]
    for (s, a), q in final_Q.items():
        assert 0.5 < q <= 1.0 + 1e-9, f"Q({s},{a}) = {q} outside neighborhood"


def test_episode_terminates_on_goal_hit():
    sim = _three_state_chain()
    cfg = _config("uniform", "one_over_N", None, max_samples=200, seed=42)
    result = run_quasar(sim, cfg)
    # Every episode in the 3-chain reaches goal in 2 steps under deterministic
    # transitions, so total_episodes ~ max_samples / 2.
    assert result["goal_hits"] > 0
    assert result["total_episodes"] > 0


def test_log_spaced_checkpoints_monotone():
    cps = build_log_spaced_checkpoints(10_000)
    assert cps[0] >= 1
    assert cps[-1] == 10_000
    for i in range(1, len(cps)):
        assert cps[i] > cps[i - 1]


def test_eps_greedy_runs_without_error():
    sim = _three_state_chain()
    cfg = _config("eps_greedy", "constant", 0.05, max_samples=1000, seed=3)
    result = run_quasar(sim, cfg)
    assert result["total_samples"] == 1000
