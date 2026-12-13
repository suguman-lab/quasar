"""Tests for analysis/mdp_stats.py.

Covers the action_gap proxy math directly (hand-built Q*/V* arrays) and the full
load -> compute path on a tiny saved MDP with a known optimal value, a deliberately
suboptimal action, and a trap (non-terminal) MEC.
"""

from __future__ import annotations

import numpy as np

from mdp import MDP
from quasar.mdp_io import save_mdp
from ground_truth.value_iteration import compute_q_star, compute_v_star
from analysis.mdp_stats import compute_action_gaps, mdp_stats


def test_action_gaps_basic():
    # 3 "states": a decision state, a goal-like state, a dead-like state.
    #   row 0: actions [0.8, 0.5, nan] -> V*=0.8, best suboptimal 0.5 -> gap 0.3
    #   row 1: [1.0, 1.0]              -> no strictly-worse action  -> no gap
    #   row 2: [0.0, 0.0]              -> no strictly-worse action  -> no gap
    q = np.array([[0.8, 0.5, np.nan], [1.0, 1.0, np.nan], [0.0, 0.0, np.nan]])
    v = np.array([0.8, 1.0, 0.0])
    gaps = compute_action_gaps(q, v)
    assert gaps.shape == (1,)
    assert np.isclose(gaps[0], 0.3)


def test_action_gaps_empty_when_no_decision_state():
    q = np.array([[1.0, 1.0], [0.0, 0.0]])
    v = np.array([1.0, 0.0])
    assert compute_action_gaps(q, v).size == 0


def _build_fixture_mdp() -> MDP:
    """s0 chooses 'good' (-> goal, a.s.) or 'bad' (-> a trapping dead loop)."""
    m = MDP()
    m.add_state("s0")
    m.add_state("g", is_goal=True)
    m.add_state("dead")
    m.set_initial_state("s0")

    m.add_action_to_state("s0", "good")
    m.add_transition("s0", "good", "g", 1.0)
    m.add_action_to_state("s0", "bad")
    m.add_transition("s0", "bad", "dead", 1.0)

    m.add_action_to_state("g", "loop")
    m.add_transition("g", "loop", "g", 1.0)
    m.add_action_to_state("dead", "loop")
    m.add_transition("dead", "loop", "dead", 1.0)
    return m


def test_mdp_stats_full_path(tmp_path):
    m = _build_fixture_mdp()
    q_star = compute_q_star(m)
    v_star = compute_v_star(q_star, m)
    save_mdp(m, tmp_path, gen_config={}, q_star=q_star, v_star=v_star)

    s = mdp_stats(tmp_path)

    # structural
    assert s["states"] == 3
    assert s["actions"] == 3  # good, bad, loop
    assert s["target_states"] == 1

    # value: optimal is to take 'good' -> reach goal a.s.
    assert np.isclose(s["v_star_s0"], 1.0)
    assert s["n_v_one"] == 2   # s0 and g
    assert s["n_v_zero"] == 1  # dead

    # action gap at s0: V*(s0)=1 minus the bad action's value 0 -> 1.0
    assert s["n_decision_states"] == 1
    assert np.isclose(s["action_gap_min"], 1.0)

    # MEC structure: {g} terminal, {dead} non-terminal (a trap) -> Assumption 1 fails
    assert s["n_non_terminal_mecs"] == 1
    assert s["no_mec"] is False

    # zero sinks / collapse (ADR 0005): `dead` is a structural sink, and it is the
    # only non-terminal MEC, so the MDP is already "MEC-free modulo sinks".
    assert s["n_zero_sinks"] == 1
    assert s["mec_free_modulo_sinks"] is True
    assert s["derived_from"] == ""  # a base MDP, no provenance


def _two_cycle_trap() -> MDP:
    """States {1, 2} form a two-state cycle with no way out.

    0 --safe--> goal w.p. 0.5 / 1 w.p. 0.5;  0 --risky--> 1.
    1 --a--> 2 and 2 --a--> 1, so {1, 2} is a closed, strongly connected,
    goal-free component: a size-2 non-terminal MEC with no exit pair (a trap).
    Collapsing it yields exactly one super-state, and that super-state is a
    zero sink -- which is what this file's collapse-provenance test needs.
    """
    m = MDP()
    for i in range(4):
        m.add_state(i, is_goal=(i == 3))
    m.set_initial_state(0)

    m.add_action_to_state(0, "safe")
    m.add_transition(0, "safe", 3, 0.5)
    m.add_transition(0, "safe", 1, 0.5)
    m.add_action_to_state(0, "risky")
    m.add_transition(0, "risky", 1, 1.0)

    m.add_action_to_state(1, "a")
    m.add_transition(1, "a", 2, 1.0)
    m.add_action_to_state(2, "a")
    m.add_transition(2, "a", 1, 1.0)

    m.add_action_to_state(3, "stay")
    m.add_transition(3, "stay", 3, 1.0)
    return m


def test_stats_surface_collapse_provenance_and_sinks(tmp_path):
    """A collapsed two-cycle trap: super-state is a marked zero sink; the row
    carries `derived_from` and reads MEC-free-modulo-sinks."""
    from generators.collapse import collapse_mdp

    collapsed, sinks, prov = collapse_mdp(_two_cycle_trap())
    q_star = compute_q_star(collapsed)
    v_star = compute_v_star(q_star, collapsed)
    save_mdp(
        collapsed,
        tmp_path,
        gen_config={"derived_from": "two_cycle_trap", **prov},
        q_star=q_star,
        v_star=v_star,
        terminal_zero_states=sinks,
    )

    s = mdp_stats(tmp_path)
    assert s["derived_from"] == "two_cycle_trap"
    assert s["n_zero_sinks"] == 1            # the collapsed trap super-state
    assert s["mec_free_modulo_sinks"] is True


def test_collect_all_pairs_base_with_collapsed(tmp_path):
    """collect_all yields base then its __collapsed sibling when both are built."""
    from generators.collapse import collapse_mdp

    base = _build_fixture_mdp()
    qb = compute_q_star(base)
    save_mdp(base, tmp_path / "m", gen_config={},
             q_star=qb, v_star=compute_v_star(qb, base))
    # Build collapsed sibling dir
    collapsed, sinks, prov = collapse_mdp(base)
    qc = compute_q_star(collapsed)
    save_mdp(collapsed, tmp_path / "m__collapsed",
             gen_config={"derived_from": "m", **prov},
             q_star=qc, v_star=compute_v_star(qc, collapsed),
             terminal_zero_states=sinks)

    from analysis.mdp_stats import collect_all
    rows = collect_all(tmp_path, ids=["m"])
    assert [r["mdp_id"] for r in rows] == ["m", "m__collapsed"]
    assert rows[1]["derived_from"] == "m"
