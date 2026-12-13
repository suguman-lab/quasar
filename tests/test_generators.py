"""Assumption-1 checks on hand-built MDP families.

Exercises `generators.mec_detector.satisfies_no_mec_assumption` on the two
structures the benchmark corpus is sorted by: layered DAGs, which cannot host a
non-terminal end component, and cycles, which do — until the cycle leaks.
`tests/test_mec_detector.py` covers the detector's return values directly; this
file is about the *families*, so it asserts the assumption verdict only.
"""

import pytest

from mdp import MDP
from generators.mec_detector import satisfies_no_mec_assumption


def layered_dag() -> MDP:
    """Y-shaped layered DAG: 6 transient states + a goal, no back-edges.

        0 --L--> {1, 2}      0 --R--> {2, 3}
        1 --a--> {4}         2 --a--> {4, 5}      3 --a--> {5}
        4 --a--> {6}         5 --a--> {6}         6 --stay--> {6}

    State indices strictly increase across every transition, so no set of
    non-goal states is closed: Assumption 1 holds by construction.
    """
    mdp = MDP()
    for i in range(7):
        mdp.add_state(i, is_goal=(i == 6))
    mdp.set_initial_state(0)

    mdp.add_action_to_state(0, "L")
    mdp.add_transition(0, "L", 1, 0.7)
    mdp.add_transition(0, "L", 2, 0.3)
    mdp.add_action_to_state(0, "R")
    mdp.add_transition(0, "R", 2, 0.3)
    mdp.add_transition(0, "R", 3, 0.7)

    mdp.add_action_to_state(1, "a")
    mdp.add_transition(1, "a", 4, 1.0)
    mdp.add_action_to_state(2, "a")
    mdp.add_transition(2, "a", 4, 0.5)
    mdp.add_transition(2, "a", 5, 0.5)
    mdp.add_action_to_state(3, "a")
    mdp.add_transition(3, "a", 5, 1.0)

    mdp.add_action_to_state(4, "a")
    mdp.add_transition(4, "a", 6, 1.0)
    mdp.add_action_to_state(5, "a")
    mdp.add_transition(5, "a", 6, 1.0)

    mdp.add_action_to_state(6, "stay")
    mdp.add_transition(6, "stay", 6, 1.0)
    return mdp


def stalling_chain(length: int = 5, p_stall: float = 0.3) -> MDP:
    """Chain 0 -> ... -> goal whose 'fwd' stalls in place w.p. ``p_stall``.

    The self-loop mass never closes the component: 'fwd' always keeps positive
    probability of leaving, so no non-terminal end component exists.
    """
    mdp = MDP()
    for i in range(length):
        mdp.add_state(i, is_goal=(i == length - 1))
    mdp.set_initial_state(0)
    for i in range(length - 1):
        mdp.add_action_to_state(i, "fwd")
        if p_stall > 0:
            mdp.add_transition(i, "fwd", i, p_stall)
        mdp.add_transition(i, "fwd", i + 1, 1.0 - p_stall)
    mdp.add_action_to_state(length - 1, "stay")
    mdp.add_transition(length - 1, "stay", length - 1, 1.0)
    return mdp


def leaky_two_cycle(epsilon: float) -> MDP:
    """Two-state cycle {1, 2} that leaks to the goal w.p. ``epsilon`` per step.

    At ``epsilon == 0`` the cycle is closed and goal-free: a genuine
    non-terminal MEC. Any ``epsilon > 0`` puts the goal in the support of the
    only action available inside the cycle, so the component is no longer
    closed and Assumption 1 is restored, however slowly the leak drains.
    """
    mdp = MDP()
    for i in range(4):
        mdp.add_state(i, is_goal=(i == 3))
    mdp.set_initial_state(0)

    mdp.add_action_to_state(0, "safe")
    mdp.add_transition(0, "safe", 3, 0.5)
    mdp.add_transition(0, "safe", 1, 0.5)
    mdp.add_action_to_state(0, "risky")
    mdp.add_transition(0, "risky", 1, 1.0)

    for s, nxt in ((1, 2), (2, 1)):
        mdp.add_action_to_state(s, "a")
        if epsilon > 0:
            mdp.add_transition(s, "a", 3, epsilon)
        mdp.add_transition(s, "a", nxt, 1.0 - epsilon)

    mdp.add_action_to_state(3, "stay")
    mdp.add_transition(3, "stay", 3, 1.0)
    return mdp


@pytest.mark.parametrize(
    "name, mdp",
    [
        ("layered_dag", layered_dag()),
        ("chain_no_stall", stalling_chain(length=3, p_stall=0.0)),
        ("chain_medium_stall", stalling_chain(length=5, p_stall=0.3)),
        ("chain_heavy_stall", stalling_chain(length=8, p_stall=0.7)),
    ],
)
def test_acyclic_families_satisfy_assumption_1(name, mdp):
    assert satisfies_no_mec_assumption(mdp), f"{name} violates Assumption 1"


def test_closed_cycle_violates_assumption_1():
    """epsilon = 0: {1, 2} is closed and goal-free, so the assumption fails."""
    assert not satisfies_no_mec_assumption(leaky_two_cycle(epsilon=0.0))


@pytest.mark.parametrize("epsilon", [0.001, 0.01, 0.1])
def test_any_leak_restores_assumption_1(epsilon):
    """Even a 0.1% leak to the goal breaks closure — the check is qualitative."""
    assert satisfies_no_mec_assumption(leaky_two_cycle(epsilon))
