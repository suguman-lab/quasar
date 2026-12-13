"""End-component detection.

Implements MEC (Maximal End Component) detection per Definition 1 of the
proof. An end component (C, D) requires:

  1. Closure:        For all s in C, a in D(s), supp(P(.|s,a)) is a subset of C.
  2. Strong Conn.:   The directed graph induced by (C, D) is strongly connected.

A *non-terminal* EC has C disjoint from the goal set T. Assumption 1 of the
proof states no such non-terminal EC exists. This module detects them so
that (i) JANI benchmarks can be filtered, (ii) the Tier-2 synthetic
generator can be property-tested, (iii) Tier-4 MEC-bearing MDPs can be
constructed with intentional MECs that are then verified to be present.

Algorithm: standard Baier-Katoen MEC computation (Principles of Model
Checking, Algorithm 47). Iteratively computes SCCs of the action-restricted
graph, splits SCCs whose states lack any "stay-in-SCC" action.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Hashable, Iterable, List, Set, Tuple, FrozenSet

from mdp import MDP


def _tarjan_sccs(
    nodes: Iterable[Hashable], edges: Dict[Hashable, Set[Hashable]]
) -> List[Set[Hashable]]:
    """Tarjan's SCC algorithm. Returns list of SCCs as sets of nodes."""
    index_counter = [0]
    stack: List[Hashable] = []
    on_stack: Dict[Hashable, bool] = {}
    index: Dict[Hashable, int] = {}
    lowlink: Dict[Hashable, int] = {}
    sccs: List[Set[Hashable]] = []

    def strongconnect(v: Hashable) -> None:
        index[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack[v] = True

        for w in edges.get(v, ()):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif on_stack.get(w, False):
                lowlink[v] = min(lowlink[v], index[w])

        if lowlink[v] == index[v]:
            scc: Set[Hashable] = set()
            while True:
                w = stack.pop()
                on_stack[w] = False
                scc.add(w)
                if w == v:
                    break
            sccs.append(scc)

    import sys

    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(old_limit, 10_000 + len(list(nodes))))
        for v in nodes:
            if v not in index:
                strongconnect(v)
    finally:
        sys.setrecursionlimit(old_limit)
    return sccs


def _stay_actions(
    mdp: MDP, s: Hashable, C: Set[Hashable]
) -> List[Hashable]:
    """Actions at s whose support is contained in C."""
    out = []
    for a in mdp.topology[s]:
        succs = set(mdp.transition_probabilities[(s, a)].keys())
        if succs.issubset(C):
            out.append(a)
    return out


def _action_restricted_edges(
    mdp: MDP, C: Set[Hashable]
) -> Dict[Hashable, Set[Hashable]]:
    """For each s in C, edges to successors reachable via actions that stay in C."""
    edges: Dict[Hashable, Set[Hashable]] = defaultdict(set)
    for s in C:
        for a in _stay_actions(mdp, s, C):
            for s_next in mdp.transition_probabilities[(s, a)]:
                edges[s].add(s_next)
    return edges


def find_mecs(
    mdp: MDP, within: Iterable[Hashable] | None = None
) -> List[Tuple[FrozenSet[Hashable], Dict[Hashable, List[Hashable]]]]:
    """Find all Maximal End Components of the MDP (of its restriction to the
    states ``within``, when given: only actions whose support stays inside count).

    Returns a list of (C, D) pairs:
      C : frozenset of states in the MEC
      D : dict mapping each s in C to the list of actions in D(s)
          (actions whose successor support is contained in C)

    Includes terminal MECs (those intersecting goal_states). Use
    `find_non_terminal_mecs` to filter.
    """
    mecs: List[Tuple[FrozenSet[Hashable], Dict[Hashable, List[Hashable]]]] = []
    worklist: List[Set[Hashable]] = [set(mdp.states if within is None else within)]

    while worklist:
        C = worklist.pop()
        if not C:
            continue
        edges = _action_restricted_edges(mdp, C)
        sccs = _tarjan_sccs(C, edges)

        for scc in sccs:
            scc_set = set(scc)

            # Skip trivial singleton SCCs without a self-action.
            if len(scc_set) == 1:
                (s,) = scc_set
                if not edges.get(s):
                    continue
                # Has at least one action staying in scc (i.e., self-loop in
                # the restricted graph), so it's an EC of size 1.

            stay = {s: _stay_actions(mdp, s, scc_set) for s in scc_set}
            states_with_stay = {s for s, acts in stay.items() if acts}

            # Accept only at a fixpoint: the SCC is the whole candidate, so the
            # edges it was found with are exactly its own stay actions. An SCC of
            # a larger candidate may be connected only through actions that leave
            # it (philosophers.3 has such 4-cycles, which Storm correctly reports
            # as four single-state MECs); it goes back on the worklist instead.
            if states_with_stay == scc_set and scc_set == C:
                mecs.append((frozenset(scc_set), stay))
            elif states_with_stay:
                worklist.append(states_with_stay)

    return mecs


def find_non_terminal_mecs(
    mdp: MDP,
) -> List[Tuple[FrozenSet[Hashable], Dict[Hashable, List[Hashable]]]]:
    """MECs among the non-goal states (violators of Assumption 1).

    Goals are absorbing -- an episode ends on entering one -- so a goal's own
    actions are never part of an end component. Computing MECs on the full model
    and then discarding those that touch a goal is not the same thing: when a
    stored model lets goals transition back out (philosophers.3 does), every EC
    among the non-goal states gets swallowed by a MEC through a goal and is lost.
    """
    return find_mecs(mdp, within=set(mdp.states) - set(mdp.goal_states))


def satisfies_no_mec_assumption(mdp: MDP) -> bool:
    """True iff the MDP satisfies Assumption 1 of the proof."""
    return len(find_non_terminal_mecs(mdp)) == 0
