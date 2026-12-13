"""MEC detector identifies non-terminal ECs correctly."""

from mdp import MDP
from generators.mec_detector import (
    find_mecs,
    find_non_terminal_mecs,
    satisfies_no_mec_assumption,
)


def _chain(length: int) -> MDP:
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


def _chain_with_self_loops(length: int, p_stall: float) -> MDP:
    mdp = MDP()
    for i in range(length):
        mdp.add_state(i, is_goal=(i == length - 1))
    mdp.set_initial_state(0)
    for i in range(length - 1):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i, p_stall)
        mdp.add_transition(i, "fwd", i + 1, 1.0 - p_stall)
    mdp.add_action_to_state(length - 1, "stay")
    mdp.add_transition(length - 1, "stay", length - 1, 1.0)
    return mdp


def test_chain_has_only_terminal_mec():
    """Pure chain: only the goal forms a (terminal) MEC."""
    mdp = _chain(5)
    nt_mecs = find_non_terminal_mecs(mdp)
    assert nt_mecs == []
    assert satisfies_no_mec_assumption(mdp)


def test_chain_with_stalls_has_no_nt_mec():
    """Self-loop with positive forward prob: no MEC (action escapes)."""
    mdp = _chain_with_self_loops(5, p_stall=0.5)
    assert satisfies_no_mec_assumption(mdp)


def test_two_state_cycle_is_non_terminal_mec():
    """States {1, 2} cycle with action 'a', no escape."""
    mdp = MDP()
    for i in range(4):
        mdp.add_state(i, is_goal=(i == 3))
    mdp.set_initial_state(0)
    mdp.add_action_to_state(0, "safe")
    mdp.add_transition(0, "safe", 3, 1.0)
    mdp.add_action_to_state(0, "risky")
    mdp.add_transition(0, "risky", 1, 1.0)
    mdp.add_action_to_state(1, "a")
    mdp.add_transition(1, "a", 2, 1.0)
    mdp.add_action_to_state(2, "a")
    mdp.add_transition(2, "a", 1, 1.0)
    mdp.add_action_to_state(3, "stay")
    mdp.add_transition(3, "stay", 3, 1.0)

    nt = find_non_terminal_mecs(mdp)
    assert len(nt) == 1
    C, D = nt[0]
    assert C == frozenset({1, 2})
    assert not satisfies_no_mec_assumption(mdp)


def test_self_loop_sink_is_non_terminal_mec():
    """Single non-goal state with only a self-loop action: 1-state MEC."""
    mdp = MDP()
    mdp.add_state(0)
    mdp.add_state(1)  # trap
    mdp.add_state(2, is_goal=True)
    mdp.set_initial_state(0)
    mdp.add_action_to_state(0, "good")
    mdp.add_transition(0, "good", 2, 1.0)
    mdp.add_action_to_state(0, "bad")
    mdp.add_transition(0, "bad", 1, 1.0)
    mdp.add_action_to_state(1, "stay")
    mdp.add_transition(1, "stay", 1, 1.0)
    mdp.add_action_to_state(2, "stay")
    mdp.add_transition(2, "stay", 2, 1.0)

    assert not satisfies_no_mec_assumption(mdp)
    nt = find_non_terminal_mecs(mdp)
    assert any(C == frozenset({1}) for C, _ in nt)


def test_self_loop_found_when_goal_transitions_back_out():
    """philosophers.3 shape: state 0 can self-loop or move to goal 1, and the
    stored goal leads back to 0. Goals are absorbing, so {(0, wait)} is a
    non-terminal EC; the full-model MEC {0, 1} must not swallow it."""
    mdp = MDP()
    mdp.add_state(0)
    mdp.add_state(1, is_goal=True)
    mdp.set_initial_state(0)
    mdp.add_action_to_state(0, "go")
    mdp.add_transition(0, "go", 1, 1.0)
    mdp.add_action_to_state(0, "wait")
    mdp.add_transition(0, "wait", 0, 1.0)
    mdp.add_action_to_state(1, "restart")
    mdp.add_transition(1, "restart", 0, 1.0)
    nt_mecs = find_non_terminal_mecs(mdp)
    assert [(set(C), D) for C, D in nt_mecs] == [({0}, {0: ["wait"]})]
    assert not satisfies_no_mec_assumption(mdp)
