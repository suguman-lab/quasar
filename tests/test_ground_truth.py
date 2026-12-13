"""VI and policy evaluation converge to analytic answers on tiny MDPs."""

import pytest
from mdp import MDP
from quasar.evaluation.value_iteration import compute_q_star, compute_v_star
from quasar.evaluation.policy_evaluation import compute_v_pi


def _two_state_mdp(p: float) -> MDP:
    """State 0 transient, state 1 goal. From 0 'go' -> 1 w.p. p, 0 w.p. 1-p."""
    mdp = MDP()
    mdp.add_state(0)
    mdp.add_state(1, is_goal=True)
    mdp.set_initial_state(0)
    mdp.add_action_to_state(0, "go")
    mdp.add_transition(0, "go", 1, p)
    mdp.add_transition(0, "go", 0, 1 - p)
    mdp.add_action_to_state(1, "stay")
    mdp.add_transition(1, "stay", 1, 1.0)
    return mdp


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9, 0.99])
def test_vi_two_state_proper(p):
    """Under Assumption 1 (p>0), Q*(0,'go') = 1 (every path reaches goal eventually)."""
    mdp = _two_state_mdp(p)
    q = compute_q_star(mdp, tol=1e-10)
    assert abs(q[(0, "go")] - 1.0) < 1e-6


def test_pe_two_state():
    """V^pi(0) = 1 for proper pi (any positive p)."""
    mdp = _two_state_mdp(0.3)
    v = compute_v_pi(mdp, {0: "go"}, tol=1e-10)
    assert abs(v[0] - 1.0) < 1e-6
    assert v[1] == 1.0


def test_vi_chain_of_length_3():
    """Chain 0 -> 1 -> 2 (goal). All probabilities 1. Q*=1 everywhere."""
    mdp = MDP()
    for i in range(3):
        mdp.add_state(i, is_goal=(i == 2))
    mdp.set_initial_state(0)
    for i in range(2):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i + 1, 1.0)
    mdp.add_action_to_state(2, "stay")
    mdp.add_transition(2, "stay", 2, 1.0)

    q = compute_q_star(mdp, tol=1e-12)
    assert abs(q[(0, "fwd")] - 1.0) < 1e-10
    assert abs(q[(1, "fwd")] - 1.0) < 1e-10

    v = compute_v_star(q, mdp)
    assert v[0] == pytest.approx(1.0, abs=1e-10)


def test_pe_improper_policy_via_trap():
    """Improper policy at state 0 going to a non-terminal sink: V=0."""
    mdp = MDP()
    mdp.add_state(0)
    mdp.add_state(1)  # non-terminal sink
    mdp.add_state(2, is_goal=True)
    mdp.set_initial_state(0)
    mdp.add_action_to_state(0, "trap")
    mdp.add_transition(0, "trap", 1, 1.0)
    mdp.add_action_to_state(0, "good")
    mdp.add_transition(0, "good", 2, 1.0)
    mdp.add_action_to_state(1, "stay")
    mdp.add_transition(1, "stay", 1, 1.0)
    mdp.add_action_to_state(2, "stay")
    mdp.add_transition(2, "stay", 2, 1.0)
    # Policy choosing 'trap' is improper.
    v = compute_v_pi(mdp, {0: "trap", 1: "stay"}, tol=1e-10, max_iter=10000)
    assert abs(v[0] - 0.0) < 1e-6
    assert abs(v[1] - 0.0) < 1e-6
    assert v[2] == 1.0
