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

The decomposition itself is Storm's (``generators.storm.end_components``); this
module only translates between the simulator's ``MDP`` objects and Storm, so
there is no second implementation of the algorithm to keep in agreement with it.
Calling it needs the ``build`` extra (stormpy).
"""

from __future__ import annotations

from typing import Dict, Hashable, Iterable, List, Tuple, FrozenSet

from mdp import MDP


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
    from generators import storm  # lazy: only this call needs stormpy

    states = sorted(mdp.states if within is None else within, key=repr)
    index = {s: i for i, s in enumerate(states)}
    # Per state, the actions whose whole support stays inside, as successor lists.
    actions = [
        [a for a in sorted(mdp.topology[s], key=repr)
         if all(t in index for t in mdp.transition_probabilities[(s, a)])]
        for s in states
    ]
    successors = [
        [[index[t] for t in mdp.transition_probabilities[(s, a)]] for a in acts]
        for s, acts in zip(states, actions)
    ]
    return [
        (frozenset(states[i] for i in members),
         {states[i]: [actions[i][c] for c in choices] for i, choices in members.items()})
        for members in storm.end_components(successors)
    ]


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
