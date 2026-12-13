"""Exact value iteration for reachability MDPs.

Computes the optimal action-value function Q*(s, a) = max_pi P_pi(<>T | s, a)
by iterating the Bellman operator H from Q_0 = 0 until convergence in the
sup-norm. Used as ground truth for evaluating Q-learning runs.

Reference: Theorem 3 (monotone convergence) and Theorem 6 (n-step contraction)
in Proof of Q-Learning Convergence to Optimal Reachability.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Tuple, Hashable

from mdp import MDP


Q_TYPE = Dict[Tuple[Hashable, Hashable], float]
V_TYPE = Dict[Hashable, float]


def compute_q_star(
    mdp: MDP,
    tol: float = 1e-12,
    max_iter: int = 1_000_000,
) -> Q_TYPE:
    """Compute Q*(s, a) via deterministic Bellman iteration.

    For s in T (goal): Q*(s, a) = 1 (boundary condition).
    For s not in T:
        Q*(s, a) = sum_{s' in T} P(s'|s,a) * 1
                 + sum_{s' not in T} P(s'|s,a) * max_{a'} Q*(s', a')

    Iterates until ||H Q - Q||_inf < tol. Theorem 6 guarantees geometric
    convergence at rate (1 - p)^(1/n) under Assumption 1.
    """
    goals = mdp.goal_states
    states = mdp.states

    Q: Q_TYPE = {}
    for s in states:
        for a in mdp.topology[s]:
            Q[(s, a)] = 1.0 if s in goals else 0.0

    V: V_TYPE = {s: (1.0 if s in goals else 0.0) for s in states}

    for it in range(max_iter):
        max_delta = 0.0
        new_Q: Q_TYPE = {}
        new_V: V_TYPE = {s: (1.0 if s in goals else 0.0) for s in states}

        for s in states:
            for a in mdp.topology[s]:
                if s in goals:
                    new_Q[(s, a)] = 1.0
                    continue
                target = 0.0
                for s_next, p in mdp.transition_probabilities[(s, a)].items():
                    if s_next in goals:
                        target += p * 1.0
                    else:
                        target += p * V[s_next]
                new_Q[(s, a)] = target
                if abs(target - Q[(s, a)]) > max_delta:
                    max_delta = abs(target - Q[(s, a)])

        for s in states:
            if s in goals:
                continue
            best = max((new_Q[(s, a)] for a in mdp.topology[s]), default=0.0)
            new_V[s] = best

        Q = new_Q
        V = new_V

        if max_delta < tol:
            return Q

    raise RuntimeError(
        f"value iteration did not converge in {max_iter} iterations "
        f"(last delta = {max_delta:.3e}, tol = {tol:.3e})"
    )


def compute_v_star(q_star: Q_TYPE, mdp: MDP) -> V_TYPE:
    """V*(s) = max_a Q*(s, a). For goals V*(s) = 1."""
    V: V_TYPE = {}
    for s in mdp.states:
        if s in mdp.goal_states:
            V[s] = 1.0
        else:
            V[s] = max(q_star[(s, a)] for a in mdp.topology[s])
    return V


def q_star_to_array(
    q_star: Q_TYPE, mdp: MDP
) -> Tuple[np.ndarray, list, list]:
    """Materialize Q* as a 2D array for storage.

    Returns (Q_array, state_index, action_index) where:
      - Q_array[i, j] = Q*(state_index[i], action_index[j]) if defined, else nan.
      - state_index lists states in a deterministic order.
      - action_index lists the union of all actions across the MDP.
    """
    state_index = sorted(mdp.states, key=lambda x: (str(type(x).__name__), str(x)))
    all_actions = set()
    for s in mdp.states:
        all_actions.update(mdp.topology[s])
    action_index = sorted(all_actions, key=lambda x: (str(type(x).__name__), str(x)))

    s_idx = {s: i for i, s in enumerate(state_index)}
    a_idx = {a: j for j, a in enumerate(action_index)}

    arr = np.full((len(state_index), len(action_index)), np.nan, dtype=np.float64)
    for (s, a), q in q_star.items():
        arr[s_idx[s], a_idx[a]] = q
    return arr, state_index, action_index
