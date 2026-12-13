"""Exact policy evaluation for reachability.

Computes V^pi(s) = P_pi(<>T | s) for a stationary deterministic policy pi.

For proper pi, V^pi is the unique fixed point of V = R^pi + P^pi V on the
transient states. For improper pi, V^pi is the *minimal non-negative* fixed
point of that equation. Both cases are obtained by Bellman iteration from
V_0 = 0 (which always converges to the minimal fixed point).

Used to compute policy_loss = V*(s_0) - V^{pi_t}(s_0), where pi_t is the
greedy policy from the current Q-table.
"""

from __future__ import annotations

from typing import Dict, Hashable

from mdp import MDP


V_TYPE = Dict[Hashable, float]
POLICY_TYPE = Dict[Hashable, Hashable]


def compute_v_pi(
    mdp: MDP,
    policy: POLICY_TYPE,
    tol: float = 1e-12,
    max_iter: int = 100_000,
) -> V_TYPE:
    """Compute V^pi by iterating V = R^pi + P^pi V from V_0 = 0.

    Works for proper and improper policies. For improper pi the iteration
    converges to the minimal fixed point (the true reachability probability),
    *not* the only fixed point (which is non-unique for improper pi).
    """
    goals = mdp.goal_states
    V: V_TYPE = {s: (1.0 if s in goals else 0.0) for s in mdp.states}

    for it in range(max_iter):
        max_delta = 0.0
        new_V: V_TYPE = {}
        for s in mdp.states:
            if s in goals:
                new_V[s] = 1.0
                continue
            if s not in policy:
                raise ValueError(f"policy missing action for state {s!r}")
            a = policy[s]
            if a not in mdp.topology[s]:
                raise ValueError(
                    f"policy chose invalid action {a!r} at state {s!r}; "
                    f"available: {sorted(mdp.topology[s])}"
                )
            target = 0.0
            for s_next, p in mdp.transition_probabilities[(s, a)].items():
                target += p * (1.0 if s_next in goals else V[s_next])
            new_V[s] = target
            d = abs(target - V[s])
            if d > max_delta:
                max_delta = d
        V = new_V
        if max_delta < tol:
            return V

    raise RuntimeError(
        f"policy evaluation did not converge in {max_iter} iterations "
        f"(last delta = {max_delta:.3e}, tol = {tol:.3e})"
    )


def greedy_policy_from_q(q_table, mdp: MDP) -> POLICY_TYPE:
    """Extract greedy policy pi(s) = argmax_a Q(s, a) for s not in T.

    `q_table` is a dict (s, a) -> float. Goal states are excluded from the
    returned policy (no action is taken there).
    """
    policy: POLICY_TYPE = {}
    for s in mdp.states:
        if s in mdp.goal_states:
            continue
        actions = list(mdp.topology[s])
        if not actions:
            raise ValueError(f"non-goal state {s!r} has no actions")
        best_a = max(actions, key=lambda a: q_table.get((s, a), 0.0))
        policy[s] = best_a
    return policy
