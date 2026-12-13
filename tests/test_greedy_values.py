"""Exact greedy-policy evaluation (quasar.evaluation.greedy_values).

(a) an optimal policy built from argmax Q* evaluates to V* on every benchmark;
(b) hand-built MDPs with closed-form answers, including the tied self-loop trap
    that makes plain argmax Q* fail on philosophers.3;
(c) no policy beats V* anywhere.
Plus a cross-check against the iterative quasar.evaluation.policy_evaluation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quasar.evaluation.greedy_values import (
    _first_pair,
    evaluate_policy,
    greedy_ties,
    load_model,
    optimal_argmax_policy,
    rows_to_policy,
    solve_restricted,
    switch_values,
)

REPO = Path(__file__).resolve().parent.parent
TOL = 1e-9


def _trained_models():
    """benchmark -> model dir QUASAR trained on (from the paper's run configs)."""
    manifest = REPO / "results" / "MANIFEST.csv"
    if not manifest.exists():
        return {}
    cells = pd.read_csv(manifest)
    out = {}
    for c in cells[(cells.algorithm == "quasar-br") & (cells.seed == 0)].itertuples():
        cfg = REPO / "runs" / c.source_run_id / "config.json"
        if cfg.exists():
            out[c.benchmark] = REPO / "mdps" / json.loads(cfg.read_text())["mdp"]["id"]
    return out


TRAINED = _trained_models()
needs_runs = pytest.mark.skipif(len(TRAINED) != 9, reason="paper run bundles not present locally")


def _write_mdp(d: Path, states, actions, goal, sinks, init, trans, q_star):
    """Store a hand-built MDP in the on-disk format. ``trans``: {(s, a): {s': p}}."""
    d.mkdir(parents=True, exist_ok=True)
    s_i = {s: i for i, s in enumerate(states)}
    a_j = {a: j for j, a in enumerate(actions)}
    (d / "index.json").write_text(json.dumps({
        "states": states, "actions": actions, "initial_state": init,
        "goal_states": goal, "terminal_zero_states": sinks,
    }))
    src, act, dst, prob = zip(*[(s_i[s], a_j[a], s_i[t], p)
                                for (s, a), succ in trans.items() for t, p in succ.items()])
    np.savez(d / "transitions.npz", src=np.array(src), act=np.array(act),
             dst=np.array(dst), prob=np.array(prob, dtype=float))
    q = np.full((len(states), len(actions)), np.nan)
    for (s, a), v in q_star.items():
        q[s_i[s], a_j[a]] = v
    v = np.array([np.nanmax(q[i]) for i in range(len(states))])
    np.savez(d / "q_star.npz", q_star=q, v_star=v)
    return load_model(d)


@pytest.fixture
def two_action(tmp_path):
    """Appendix example: a reaches g w.p. 1/2, b w.p. 3/4, the rest goes to sink d."""
    return _write_mdp(
        tmp_path / "two_action", ["d", "g", "s0"], ["a", "b", "stay"], ["g"], ["d"], "s0",
        {("s0", "a"): {"g": .5, "d": .5}, ("s0", "b"): {"g": .75, "d": .25},
         ("g", "stay"): {"g": 1.0}, ("d", "stay"): {"d": 1.0}},
        {("s0", "a"): .5, ("s0", "b"): .75, ("g", "stay"): 1.0, ("d", "stay"): 0.0},
    )


@pytest.fixture
def loop_trap(tmp_path):
    """s0 -go-> s1, s0 -loop-> s0; s1 -try-> g .3 / d .2 / s1 .5, s1 -back-> s0.
    V* = 0.6 at both states, and every action ties in Q*, so lowest-index argmax
    picks `back` at s1 and gets 0 -- the philosophers.3 failure in miniature."""
    return _write_mdp(
        tmp_path / "loop_trap", ["d", "g", "s0", "s1"], ["back", "go", "loop", "stay", "try"],
        ["g"], ["d"], "s0",
        {("s0", "go"): {"s1": 1.0}, ("s0", "loop"): {"s0": 1.0},
         ("s1", "try"): {"g": .3, "d": .2, "s1": .5}, ("s1", "back"): {"s0": 1.0},
         ("g", "stay"): {"g": 1.0}, ("d", "stay"): {"d": 1.0}},
        {("s0", "go"): .6, ("s0", "loop"): .6, ("s1", "try"): .6, ("s1", "back"): .6,
         ("g", "stay"): 1.0, ("d", "stay"): 0.0},
    )


@pytest.fixture
def self_loop_trap(tmp_path):
    """loop_trap with `back` replaced by a self-loop `wait` at s1: every trap is a
    one-state loop, as on philosophers.3."""
    return _write_mdp(
        tmp_path / "self_loop_trap", ["d", "g", "s0", "s1"], ["go", "loop", "stay", "try", "wait"],
        ["g"], ["d"], "s0",
        {("s0", "go"): {"s1": 1.0}, ("s0", "loop"): {"s0": 1.0},
         ("s1", "try"): {"g": .3, "d": .2, "s1": .5}, ("s1", "wait"): {"s1": 1.0},
         ("g", "stay"): {"g": 1.0}, ("d", "stay"): {"d": 1.0}},
        {("s0", "go"): .6, ("s0", "loop"): .6, ("s1", "try"): .6, ("s1", "wait"): .6,
         ("g", "stay"): 1.0, ("d", "stay"): 0.0},
    )


def _pol(model, choice):
    p = np.full(model.n_states, -1)
    for s, a in choice.items():
        p[s] = model.actions.index(a)
    return p


# --- (b) hand-built ------------------------------------------------------------------

def test_two_action_closed_form(two_action):
    m = two_action  # states sorted: d=0, g=1, s0=2
    assert evaluate_policy(m, _pol(m, {2: "a"})).tolist() == [0.0, 1.0, 0.5]
    assert evaluate_policy(m, _pol(m, {2: "b"})).tolist() == [0.0, 1.0, 0.75]


def test_loop_trap_closed_form(loop_trap):
    m = loop_trap  # d=0, g=1, s0=2, s1=3
    cases = {("go", "try"): (0.6, 0.6), ("loop", "try"): (0.0, 0.6),
             ("go", "back"): (0.0, 0.0), ("loop", "back"): (0.0, 0.0)}
    for (a0, a1), (v0, v1) in cases.items():
        V = evaluate_policy(m, _pol(m, {2: a0, 3: a1}))
        assert V[2] == pytest.approx(v0, abs=1e-15) and V[3] == pytest.approx(v1, abs=1e-15)
        assert V[0] == 0.0 and V[1] == 1.0


def test_loop_trap_tie_range(loop_trap):
    m = loop_trap
    ties = greedy_ties(m, m.q_star)                     # every action ties
    lowest = evaluate_policy(m, rows_to_policy(m, _first_pair(m, ties)))
    worst, _, d_w = solve_restricted(m, ties, "min")
    best, _, d_b = solve_restricted(m, ties, "max")
    assert lowest[2] == 0.0                              # go, back -> trapped
    assert worst[2] == 0.0 and best[2] == pytest.approx(0.6, abs=1e-15)
    assert d_w["bellman_res"] < 1e-15 and d_b["bellman_res"] < 1e-15
    V = evaluate_policy(m, optimal_argmax_policy(m))
    assert V[2] == pytest.approx(0.6, abs=1e-15) and V[3] == pytest.approx(0.6, abs=1e-15)


def test_switch_escapes_self_loop_trap(self_loop_trap):
    m = self_loop_trap
    ties = greedy_ties(m, m.q_star)
    assert solve_restricted(m, ties, "min")[0][2] == 0.0   # plain greedy can loop forever
    low, worst, best, res, d_min, d_max = switch_values(m, ties)
    for V in (low, worst, best):
        assert V[2] == pytest.approx(0.6, abs=1e-15) and V[3] == pytest.approx(0.6, abs=1e-15)
    assert res < 1e-15 and d_min["bellman_res"] < 1e-15 and d_max["bellman_res"] < 1e-15


def test_switch_misses_two_cycle(loop_trap):
    """`back` (s1 -> s0 -> s1 ...) never returns to s1 in one step, so the rule
    never switches off it."""
    m = loop_trap
    low, worst, best, *_ = switch_values(m, greedy_ties(m, m.q_star))
    assert low[2] == 0.0 and worst[2] == 0.0           # go, then back (b < t)
    assert best[2] == pytest.approx(0.6, abs=1e-15)


def test_switch_without_ties_is_the_greedy_policy(two_action):
    """One greedy action per state: switching cycles back to it, nothing changes."""
    m = two_action
    Q = m.q_star.copy()
    low, worst, best, *_ = switch_values(m, greedy_ties(m, Q))
    assert low[2] == worst[2] == best[2] == pytest.approx(0.75, abs=1e-15)


def test_switch_matches_simulation(self_loop_trap):
    """Monte Carlo of the rule as an agent would run it, from observed successors only."""
    m = self_loop_trap
    rng = np.random.default_rng(0)
    T = m.T.toarray()
    ties = greedy_ties(m, m.q_star)
    tie_rows = {s: np.flatnonzero(ties & (m.pair_state == s)) for s in range(m.n_states)}
    hits, n = 0, 20_000
    for _ in range(n):
        s, j = m.s0, 0
        for _step in range(200):
            if m.terminal[s]:
                break
            p = tie_rows[s][j]
            s2 = rng.choice(m.n_states, p=T[p])
            j = (j + 1) % len(tie_rows[s]) if s2 == s else 0
            s = s2
        hits += bool(m.goal[s])
    assert hits / n == pytest.approx(switch_values(m, ties)[0][m.s0], abs=0.015)


def test_unvisited_rows_tie(loop_trap):
    """A zero-initialised table ties every action at every state."""
    m = loop_trap
    Q0 = np.where(np.isnan(m.q_star), np.nan, 0.0)
    assert greedy_ties(m, Q0).all()


# --- (a) optimal policy reproduces V* on every benchmark --------------------------------

@needs_runs
@pytest.mark.parametrize("bench", sorted(TRAINED))
def test_argmax_qstar_policy_is_optimal(bench):
    m = load_model(TRAINED[bench])
    V = evaluate_policy(m, optimal_argmax_policy(m))
    assert np.abs(V - m.v_star).max() <= TOL
    V_max, _, diag = solve_restricted(m, np.ones(m.pair_state.size, bool), "max")
    assert np.abs(V_max - m.v_star).max() <= TOL
    assert diag["bellman_res"] <= 1e-12


@needs_runs
@pytest.mark.parametrize("bench", sorted(TRAINED))
def test_switch_on_qstar_ties_is_optimal(bench):
    """The switch rule on argmax Q* is optimal on these nine models whatever tie it
    starts from (plain argmax Q* is not, on philosophers.3)."""
    m = load_model(TRAINED[bench])
    _low, worst, _best, res, d_min, _d_max = switch_values(m, greedy_ties(m, m.q_star))
    assert abs(worst[m.s0] - m.v_star[m.s0]) <= TOL
    assert res <= 1e-12 and d_min["bellman_res"] <= 1e-12


# --- (c) nothing beats V* ---------------------------------------------------------------

@needs_runs
@pytest.mark.parametrize("bench", sorted(TRAINED))
def test_no_policy_beats_v_star(bench):
    m = load_model(TRAINED[bench])
    rng = np.random.default_rng(0)
    every = np.ones(m.pair_state.size, bool)
    policies = [rows_to_policy(m, _first_pair(m, every)),
                rows_to_policy(m, solve_restricted(m, every, "min")[1])]
    starts = np.searchsorted(m.pair_state, np.arange(m.n_states))
    counts = np.bincount(m.pair_state, minlength=m.n_states)
    for _ in range(10):
        pick = starts + (rng.random(m.n_states) * np.maximum(counts, 1)).astype(int)
        policies.append(rows_to_policy(m, np.where(counts > 0, pick, -1)))
    for p in policies:
        V = evaluate_policy(m, p)
        assert (V <= m.v_star + TOL).all()
        assert (V >= -1e-12).all()


# --- cross-check against the repo's iterative evaluator ---------------------------------

@needs_runs
@pytest.mark.parametrize("bench", ["ij.3", "pacman", "csma"])
def test_matches_iterative_policy_evaluation(bench):
    from quasar.evaluation.policy_evaluation import compute_v_pi
    from quasar.models.mdp_io import load_mdp

    m = load_model(TRAINED[bench])
    mdp, states, actions = load_mdp(TRAINED[bench])
    rng = np.random.default_rng(1)
    counts = np.bincount(m.pair_state, minlength=m.n_states)
    starts = np.searchsorted(m.pair_state, np.arange(m.n_states))
    pick = starts + (rng.random(m.n_states) * np.maximum(counts, 1)).astype(int)
    p = rows_to_policy(m, np.where(counts > 0, pick, -1))
    V = evaluate_policy(m, p)
    policy = {states[i]: actions[p[i]] for i in range(m.n_states)
              if states[i] not in mdp.goal_states and p[i] >= 0}
    for s in mdp.goal_states | getattr(mdp, "terminal_zero_states", set()):
        policy.setdefault(s, next(iter(mdp.topology[s])))
    v_it = compute_v_pi(mdp, policy)
    assert max(abs(V[i] - v_it[states[i]]) for i in range(m.n_states)) <= TOL
