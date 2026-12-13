"""MEC-quotient collapse for ground-truth MDPs (the *self-loop convention*).

Replaces each non-terminal MEC ``(C, D)`` of a fully-specified MDP with a single
super-state ``c̄`` so the result has no non-terminal end component other than
absorbing zero sinks (which the learner treats as terminal). Unlike the friend's
``MDP.collapse()`` -- which targets the online sample-count model and leaves
``transition_probabilities`` for ``bvi_update`` to re-derive -- this operates
directly on the ground-truth ``transition_probabilities`` and produces a correct
quotient (CONTEXT.md: *MEC-quotient / collapsed MDP*; ADR 0005).

Construction (self-loop convention):
  - **inbound** mass from external pairs ``(s, a)``, ``s ∉ C`` is redirected onto
    ``c̄`` (every successor is mapped through ``image()``);
  - each **exit pair** ``(s, a)``, ``s ∈ C`` with support ⊄ ``C`` becomes an
    action ``(s, a)`` of ``c̄`` keeping its out-of-``C`` successors, with the
    re-entry mass (successors inside ``C``) turned into a **self-loop** on ``c̄``;
  - **internal pairs** (support ⊆ ``C``) are dropped;
  - a **trap** MEC (no exit pairs) yields a self-loop-only super-state -- i.e. a
    zero sink.

Value-exact: because an exit pair's in-mass and out-mass sum to 1, the retry
series telescopes to the normalized exit value, so ``V*`` is unchanged at every
surviving state.

Single-state non-terminal MECs are pure self-loop **sinks** (``TRAP``, ``fail``)
unless they carry an exit action; pure sinks are *left in place* (label
preserved) and merely **marked** terminal-zero, not relabelled to a super-state.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, FrozenSet, Hashable, List, Tuple

from mdp import MDP

from generators.mec_detector import find_non_terminal_mecs


def _sort_key(x: Hashable) -> Tuple[str, str]:
    return (type(x).__name__, str(x))


def _is_internal(mdp: MDP, s: Hashable, a: Hashable, C: FrozenSet[Hashable]) -> bool:
    """True iff every successor of (s, a) stays inside C (an internal pair)."""
    return set(mdp.transition_probabilities[(s, a)].keys()).issubset(C)


def _has_exit(mdp: MDP, C: FrozenSet[Hashable]) -> bool:
    return any(
        not _is_internal(mdp, s, a, C) for s in C for a in mdp.topology[s]
    )


def find_zero_sinks(mdp: MDP) -> List[Hashable]:
    """Non-goal states whose every action self-loops w.p. 1 (CONTEXT.md: zero sink).

    Purely structural -- no V* needed. Returns a deterministically sorted list.
    """
    sinks: List[Hashable] = []
    for s in mdp.states:
        if s in mdp.goal_states:
            continue
        actions = mdp.topology[s]
        if actions and all(
            set(mdp.transition_probabilities[(s, a)].keys()) == {s} for a in actions
        ):
            sinks.append(s)
    return sorted(sinks, key=_sort_key)


#: The single action left at a goal by :func:`restrict_to_reachable`.
GOAL_ABSORB = "__goal"


def restrict_to_reachable(mdp: MDP) -> Tuple[MDP, dict]:
    """The MDP an episode actually lives in: goals absorbing, and only the states
    reachable from the initial state without passing through a goal.

    A stored model may let goals transition back out (philosophers.3, rabin.3,
    pacman). The learner never acts at a goal -- the episode ends -- so states
    reachable only through a goal are never visited, their Q stays at its
    initial value, and they keep ``q_error_max`` away from 0 forever. Each kept
    goal gets the one self-loop action ``GOAL_ABSORB``; every other kept state
    keeps all its actions, whose successors are kept by construction.
    """
    keep = {mdp.initial_state}
    frontier = [mdp.initial_state]
    while frontier:
        s = frontier.pop()
        if s in mdp.goal_states:
            continue
        for a in mdp.topology[s]:
            for s_next in mdp.transition_probabilities[(s, a)]:
                if s_next not in keep:
                    keep.add(s_next)
                    frontier.append(s_next)

    out = MDP()
    for s in sorted(keep, key=_sort_key):
        out.add_state(s, is_goal=(s in mdp.goal_states))
    out.set_initial_state(mdp.initial_state)
    for s in sorted(keep, key=_sort_key):
        if s in mdp.goal_states:
            out.add_action_to_state(s, GOAL_ABSORB)
            out.add_transition(s, GOAL_ABSORB, s, 1.0)
            continue
        for a in mdp.topology[s]:
            out.add_action_to_state(s, a)
            for s_next, p in mdp.transition_probabilities[(s, a)].items():
                out.add_transition(s, a, s_next, p)
    _assert_stochastic(out)
    provenance = {
        "restricted_to_reachable": True,
        "n_states_dropped_unreachable": len(mdp.states) - len(keep),
    }
    return out, provenance


def collapse_mdp(mdp: MDP) -> Tuple[MDP, List[Hashable], dict]:
    """Collapse non-terminal MECs into super-states.

    Returns ``(collapsed_mdp, terminal_zero_states, provenance)``:
      - ``collapsed_mdp``  a fresh ``MDP`` (the original is never mutated);
      - ``terminal_zero_states``  the absorbing non-goal sinks of the collapsed
        MDP (pre-existing single-state sinks + trap super-states), sorted;
      - ``provenance``  JSON-serializable record of the transform for gen_config.
    """
    mecs = find_non_terminal_mecs(mdp)

    # Three dispositions for a non-terminal MEC (C, D):
    #   - size >= 2          -> collapse C into a super-state (genuine merge);
    #   - size 1 with exit   -> a "dithering" singleton (a pure self-loop action
    #                           alongside a real escape). Keep the state and its
    #                           label, just DROP the self-loop (internal) action so
    #                           the trivial EC disappears. Relabelling a singleton
    #                           to a super-state would only lose its identity.
    #   - size 1, no exit    -> a pure self-loop sink ("TRAP"/"fail"): leave it
    #                           entirely and merely mark it terminal-zero.
    # Dropping a self-loop action is value-exact: a pure self-loop has Q* = 0, so
    # it is weakly dominated by any escape and never uniquely optimal.
    multi: List[FrozenSet[Hashable]] = []
    drop_actions: Dict[Hashable, set] = {}
    for C, _D in mecs:
        if len(C) >= 2:
            multi.append(C)
        elif _has_exit(mdp, C):
            (s,) = tuple(C)
            drop_actions[s] = {
                a for a in mdp.topology[s] if _is_internal(mdp, s, a, C)
            }
    multi.sort(key=lambda C: [_sort_key(s) for s in sorted(C, key=_sort_key)])

    existing = set(map(str, mdp.states))
    state_to_super: Dict[Hashable, str] = {}
    super_members: Dict[str, FrozenSet[Hashable]] = {}
    for i, C in enumerate(multi):
        label = f"mec_{i + 1}"
        assert label not in existing, (
            f"super-state label {label!r} collides with an existing state"
        )
        super_members[label] = C
        for s in C:
            state_to_super[s] = label

    def image(s: Hashable) -> Hashable:
        return state_to_super.get(s, s)

    collapsed = MDP()

    # Goals are disjoint from every non-terminal MEC, so they survive unchanged.
    for s in mdp.states:
        if s in state_to_super:
            continue
        collapsed.add_state(s, is_goal=(s in mdp.goal_states))
    for label in super_members:
        collapsed.add_state(label, is_goal=False)

    collapsed.set_initial_state(image(mdp.initial_state))

    # Non-collapsed states: keep their actions (minus any dropped dithering
    # self-loop), redirect successors via image() (inbound edges into a collapsed
    # MEC land on its super-state).
    for s in mdp.states:
        if s in state_to_super:
            continue
        for a in mdp.topology[s]:
            if a in drop_actions.get(s, ()):
                continue
            dist: Dict[Hashable, float] = defaultdict(float)
            for s_next, p in mdp.transition_probabilities[(s, a)].items():
                dist[image(s_next)] += p
            collapsed.add_action_to_state(s, a)
            for s_next, p in dist.items():
                collapsed.add_transition(s, a, s_next, p)

    # Super-states: keep exit pairs (re-entry mass -> self-loop); drop internals.
    for label, C in super_members.items():
        n_exits = 0
        for s in sorted(C, key=_sort_key):
            for a in mdp.topology[s]:
                if _is_internal(mdp, s, a, C):
                    continue
                n_exits += 1
                exit_action = (s, a)
                dist = defaultdict(float)
                for s_next, p in mdp.transition_probabilities[(s, a)].items():
                    dist[image(s_next)] += p  # in-C successors -> label (self-loop)
                collapsed.add_action_to_state(label, exit_action)
                for s_next, p in dist.items():
                    collapsed.add_transition(label, exit_action, s_next, p)
        if n_exits == 0:
            # Trap MEC: nothing leaves -> the super-state is a zero sink.
            collapsed.add_action_to_state(label, "__selfloop")
            collapsed.add_transition(label, "__selfloop", label, 1.0)

    _assert_stochastic(collapsed)
    terminal_zero_states = find_zero_sinks(collapsed)

    provenance = {
        "transform": "collapse+sink_mark",
        "collapsed_mecs": {
            label: [str(s) for s in sorted(C, key=_sort_key)]
            for label, C in super_members.items()
        },
        "n_singleton_selfloops_dropped": len(drop_actions),
        "terminal_zero_states": [str(s) for s in terminal_zero_states],
    }
    return collapsed, terminal_zero_states, provenance


def assert_mec_free_modulo_sinks(
    collapsed: MDP, terminal_zero_states: List[Hashable]
) -> None:
    """Post-condition: every remaining non-terminal MEC is a single marked sink.

    The collapsed MDP is "MEC-free" only in the operative sense the learner cares
    about -- a zero sink is itself a size-1 non-terminal MEC, but it is treated as
    terminal (episode-ending, value pinned to 0), so it does not threaten
    convergence. No size->=2 non-terminal MEC may survive.
    """
    sink_set = set(terminal_zero_states)
    for C, _D in find_non_terminal_mecs(collapsed):
        assert len(C) == 1, (
            f"collapsed MDP still has a size-{len(C)} non-terminal MEC: "
            f"{sorted(map(str, C))}"
        )
        (s,) = tuple(C)
        assert s in sink_set, (
            f"collapsed MDP has a residual non-terminal MEC {{{s!r}}} that is not "
            f"a marked zero sink"
        )


def _assert_stochastic(mdp: MDP, tol: float = 1e-9) -> None:
    for (s, a), dist in mdp.transition_probabilities.items():
        total = sum(dist.values())
        assert abs(total - 1.0) < tol, (
            f"({s!r}, {a!r}) transition mass sums to {total}, not 1"
        )
