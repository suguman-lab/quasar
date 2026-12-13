"""On-disk MDP format: save / load to mdps/{mdp_id}/.

Each MDP is stored as:
  mdps/{mdp_id}/
    config.json       generation parameters; not used at load time
    index.json        {states, actions, initial_state, goal_states}
    transitions.npz   COO: src_idx, act_idx, dst_idx, prob
    q_star.npz        q_star (|S|, |A|) float64 with NaN for missing (s,a),
                      v_star (|S|,) float64

The friend's `MDP` class is reconstructed at load time so it can be wrapped
in `MDPSimulator` and used uniformly with the rest of the codebase.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Hashable, List, Tuple

import numpy as np

from mdp import MDP


def save_mdp(
    mdp: MDP,
    out_dir: Path,
    gen_config: dict,
    q_star: Dict[Tuple[Hashable, Hashable], float],
    v_star: Dict[Hashable, float],
    terminal_zero_states: "List[Hashable] | None" = None,
) -> Tuple[List, List]:
    """Persist an MDP + its precomputed Q*, V* to `out_dir`.

    `terminal_zero_states` (optional): the absorbing non-goal *zero sinks*
    (CONTEXT.md) -- non-goal states whose every action self-loops w.p. 1.
    Recorded in index.json so the learner ends an episode on entering one
    (mirroring goal states). Omitted/empty for ordinary MDPs; defaults to `[]`
    on load, so existing on-disk MDPs are unaffected (ADR 0005).

    Returns (state_index, action_index) so callers can construct matching
    representations of Q-tables.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state_index = sorted(mdp.states, key=_sort_key)
    all_actions = set()
    for s in mdp.states:
        all_actions.update(mdp.topology[s])
    action_index = sorted(all_actions, key=_sort_key)

    s_to_i = {s: i for i, s in enumerate(state_index)}
    a_to_j = {a: j for j, a in enumerate(action_index)}

    with (out_dir / "index.json").open("w") as f:
        json.dump(
            {
                "states": [_to_serializable(s) for s in state_index],
                "actions": [_to_serializable(a) for a in action_index],
                "initial_state": _to_serializable(mdp.initial_state),
                "goal_states": [_to_serializable(s) for s in sorted(mdp.goal_states, key=_sort_key)],
                "terminal_zero_states": [
                    _to_serializable(s)
                    for s in sorted(terminal_zero_states or [], key=_sort_key)
                ],
            },
            f,
            indent=2,
        )

    src, act, dst, prob = [], [], [], []
    for (s, a), trans in mdp.transition_probabilities.items():
        for s_next, p in trans.items():
            src.append(s_to_i[s])
            act.append(a_to_j[a])
            dst.append(s_to_i[s_next])
            prob.append(float(p))
    np.savez_compressed(
        out_dir / "transitions.npz",
        src=np.array(src, dtype=np.int32),
        act=np.array(act, dtype=np.int32),
        dst=np.array(dst, dtype=np.int32),
        prob=np.array(prob, dtype=np.float64),
    )

    q_arr = np.full((len(state_index), len(action_index)), np.nan, dtype=np.float64)
    for (s, a), q in q_star.items():
        q_arr[s_to_i[s], a_to_j[a]] = q
    v_arr = np.zeros(len(state_index), dtype=np.float64)
    for s, v in v_star.items():
        v_arr[s_to_i[s]] = v
    np.savez_compressed(out_dir / "q_star.npz", q_star=q_arr, v_star=v_arr)

    with (out_dir / "config.json").open("w") as f:
        json.dump(gen_config, f, indent=2)

    return state_index, action_index


def load_mdp(mdp_dir: Path) -> Tuple[MDP, List, List]:
    """Reconstruct an MDP and return (mdp, state_index, action_index)."""
    mdp_dir = Path(mdp_dir)
    with (mdp_dir / "index.json").open() as f:
        idx = json.load(f)
    states = idx["states"]
    actions = idx["actions"]
    initial_state = idx["initial_state"]
    goal_states = set(idx["goal_states"])
    # Default [] keeps pre-ADR-0005 MDPs (no such key) behaving exactly as before.
    terminal_zero_states = set(idx.get("terminal_zero_states", []))

    npz = np.load(mdp_dir / "transitions.npz")
    src = npz["src"]
    act = npz["act"]
    dst = npz["dst"]
    prob = npz["prob"]

    mdp = MDP()
    for s in states:
        mdp.add_state(s, is_goal=(s in goal_states))
    mdp.set_initial_state(initial_state)

    seen_sa = set()
    for i in range(len(src)):
        s = states[int(src[i])]
        a = actions[int(act[i])]
        if (s, a) not in seen_sa:
            mdp.add_action_to_state(s, a)
            seen_sa.add((s, a))

    for i in range(len(src)):
        s = states[int(src[i])]
        a = actions[int(act[i])]
        s_next = states[int(dst[i])]
        mdp.add_transition(s, a, s_next, float(prob[i]))

    # Attach the zero-sink set to the loaded object (the friend's `env/mdp.py`
    # has no such field, so it lives only on instances QUASAR reconstructs). The
    # learner reads it via getattr with an empty-set default (ADR 0005).
    mdp.terminal_zero_states = terminal_zero_states

    return mdp, states, actions


def load_ground_truth(mdp_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (q_star (|S|, |A|), v_star (|S|,))."""
    npz = np.load(Path(mdp_dir) / "q_star.npz")
    return npz["q_star"], npz["v_star"]


def _sort_key(x):
    return (type(x).__name__, str(x))


def _to_serializable(x):
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return str(x)
