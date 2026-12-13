"""Tests for analysis/mdp_structure.py.

Uses small inline-constructed MDPs with hand-computed answers rather than a
built ``mdps/{id}/`` fixture -- the Tier-3 artifacts are gitignored, so the
graph algorithms are pinned against known-by-hand structures instead.
"""

import math

import numpy as np
import pytest

# Importing the analysis package bootstraps env/ onto sys.path so `from mdp ...`
# and the simulator/mec_detector imports inside mdp_structure resolve.
from analysis.mdp_structure import (
    actions_per_state,
    bfs_hop_distance,
    expected_hitting_time,
    hitting_time_mc,
    k_shortest_paths,
    mec_details,
    modal_path_under_policy,
    most_probable_path,
    self_loop_prob,
)
from mdp import MDP


def build_chain() -> MDP:
    """s0 -(a)-> s1(.9)/self(.1); s1 -(a)-> G(.8)/s2(.2), -(b)-> G(.5)/s0(.5);
    s2 -(a)-> G; G absorbing. Most-probable path: s0->s1->G, prob .9*.8=.72."""
    m = MDP(initial_state="s0")
    for s in ("s0", "s1", "s2"):
        m.add_state(s)
    m.add_state("G", is_goal=True)
    m.add_action_to_state("s0", "a")
    m.add_transition("s0", "a", "s1", 0.9)
    m.add_transition("s0", "a", "s0", 0.1)
    m.add_action_to_state("s1", "a")
    m.add_transition("s1", "a", "G", 0.8)
    m.add_transition("s1", "a", "s2", 0.2)
    m.add_action_to_state("s1", "b")
    m.add_transition("s1", "b", "G", 0.5)
    m.add_transition("s1", "b", "s0", 0.5)
    m.add_action_to_state("s2", "a")
    m.add_transition("s2", "a", "G", 1.0)
    m.add_action_to_state("G", "a")
    m.add_transition("G", "a", "G", 1.0)
    return m


def build_nonterminal_mec() -> MDP:
    """c0<->c1 form a non-terminal MEC via 'stay'; each has an 'exit' to goal G
    (escape mass .3 from c0, 1.0 from c1)."""
    m = MDP(initial_state="c0")
    for s in ("c0", "c1"):
        m.add_state(s)
    m.add_state("G", is_goal=True)
    m.add_action_to_state("c0", "stay")
    m.add_transition("c0", "stay", "c1", 1.0)
    m.add_action_to_state("c1", "stay")
    m.add_transition("c1", "stay", "c0", 1.0)
    m.add_action_to_state("c0", "exit")
    m.add_transition("c0", "exit", "G", 0.3)
    m.add_transition("c0", "exit", "c0", 0.7)
    m.add_action_to_state("c1", "exit")
    m.add_transition("c1", "exit", "G", 1.0)
    m.add_action_to_state("G", "a")
    m.add_transition("G", "a", "G", 1.0)
    return m


def build_selfloop_to_goal() -> MDP:
    """x -(a)-> G(.5)/x(.5). Hop distance 1, but expected hitting time 2."""
    m = MDP(initial_state="x")
    m.add_state("x")
    m.add_state("G", is_goal=True)
    m.add_action_to_state("x", "a")
    m.add_transition("x", "a", "G", 0.5)
    m.add_transition("x", "a", "x", 0.5)
    m.add_action_to_state("G", "a")
    m.add_transition("G", "a", "G", 1.0)
    return m


# --- item 1 ---------------------------------------------------------------- #
def test_actions_per_state_sums_to_pair_count():
    m = build_chain()
    arr = actions_per_state(m)
    assert arr.sum() == len(m.state_action_pairs)


# --- item 2: most-probable path -------------------------------------------- #
def test_most_probable_path_chain():
    m = build_chain()
    p = most_probable_path(m)
    assert p is not None
    assert p.target == "G"
    assert p.states == ["s0", "s1", "G"]
    assert p.length == 2
    assert p.hops[0] == ("s0", "a", 0.9, "s1")
    assert p.hops[1][1] == "a" and math.isclose(p.hops[1][2], 0.8)
    assert math.isclose(p.total_prob, 0.72)


def test_path_probability_is_internally_consistent():
    m = build_chain()
    p = most_probable_path(m)
    prod = 1.0
    for _s, _a, prob, _s2 in p.hops:
        prod *= prob
    assert math.isclose(prod, p.total_prob)


# --- item 2: top-K ---------------------------------------------------------- #
def test_k_shortest_paths_ordered_and_simple():
    m = build_chain()
    paths = k_shortest_paths(m, k=20)
    assert len(paths) >= 2
    probs = [p.total_prob for p in paths]
    assert probs == sorted(probs, reverse=True)  # non-increasing probability
    assert math.isclose(probs[0], 0.72)
    for p in paths:  # loopless: no repeated states
        assert len(set(p.states)) == len(p.states)
    # the s2 detour (prob .18) is a distinct route that should appear
    assert any("s2" in p.states for p in paths)


def test_modal_path_uses_only_policy_actions():
    m = build_chain()
    policy = {"s0": "a", "s1": "a", "s2": "a"}
    p = modal_path_under_policy(m, policy)
    assert p is not None and p.target == "G"
    assert all(a == "a" for _s, a, _p, _s2 in p.hops)
    assert math.isclose(p.total_prob, 0.72)


# --- item 2: hitting-time MC ------------------------------------------------ #
def test_hitting_time_mc_reaches_almost_surely():
    m = build_chain()
    policy = {"s0": "a", "s1": "a", "s2": "a"}
    res = hitting_time_mc(m, policy, n=2_000, seed=0)
    assert res["reach_rate"] == 1.0
    assert res["steps_when_reached"].min() >= 2  # at least s0->s1->G


# --- item 3: self-loop ------------------------------------------------------ #
def test_self_loop_prob():
    m = build_chain()
    assert math.isclose(self_loop_prob(m, "s0", "a"), 0.1)
    assert self_loop_prob(m, "s1", "a") == 0.0


# --- item 4: hitting-time graph metrics ------------------------------------- #
def test_expected_hitting_time_exceeds_bfs_under_self_loop():
    m = build_selfloop_to_goal()
    bfs = bfs_hop_distance(m)
    eh = expected_hitting_time(m)
    assert bfs["x"] == 1
    assert math.isclose(eh["x"], 2.0, rel_tol=1e-6)
    assert eh["x"] > bfs["x"]


def test_expected_hitting_time_at_least_bfs_elementwise():
    m = build_chain()
    bfs = bfs_hop_distance(m)
    eh = expected_hitting_time(m)
    for s in set(bfs) & set(eh):
        assert eh[s] >= bfs[s] - 1e-9


# --- item 4: MEC detail ----------------------------------------------------- #
def test_mec_details_nonterminal_exit_pairs():
    m = build_nonterminal_mec()
    details = mec_details(m)
    nt = [d for d in details if not d["terminal"]]
    assert len(nt) == 1
    d = nt[0]
    assert d["n_states"] == 2
    assert d["n_internal_pairs"] == 2  # only the two 'stay' actions are internal
    assert d["n_exit_pairs"] == 2
    assert math.isclose(d["escape_min"], 0.3)
    assert math.isclose(d["escape_max"], 1.0)


def test_mec_details_terminal_hitting_times():
    m = build_nonterminal_mec()
    details = mec_details(m)
    terminal = [d for d in details if d["terminal"]]
    assert terminal, "the goal forms a terminal MEC"
    g = terminal[0]
    assert g["exp_hit_max"] >= g["bfs_max"] - 1e-9
