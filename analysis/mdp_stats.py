"""Per-MDP statistics for the benchmark MDPs (the 9 Tier-3 set, or any built dir).

Computes three families of stats from a *built* ``mdps/{id}/`` artifact directory
(``index.json`` + ``transitions.npz`` + ``q_star.npz``). It loads those artifacts
rather than re-converting the ``.jani`` source, so it stays fast even for
``rabin.3`` (27k states) -- the expensive enumeration already happened once at
build time.

  structural   : states, actions, state-action pairs, transitions, p_min, targets
  ec_structure : number of MECs, their sizes, and how many are *non-terminal*
                 (the Assumption-1 violators -- see ``generators/mec_detector.py``)
  value        : V*(s0) optimal reachability, the V* distribution (how many states
                 sit at 0 / 1 / strictly fractional), and ``action_gap`` -- the
                 per-state min/distribution of V*(s) minus the best *suboptimal*
                 action's value.

``action_gap`` is a tractable *proxy* for the paper's policy-level ``eps_diff``;
they are related but NOT equal (eps_diff enumerates deterministic policies and is
intractable at these sizes). See the ``CONTEXT.md`` glossary entries for both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from quasar import benchmarks
from quasar.mdp_io import load_mdp, load_ground_truth
from generators.collapse import find_zero_sinks
from generators.mec_detector import find_mecs, find_non_terminal_mecs

# Suffix of the derived MEC-collapsed variant of a built MDP (ADR 0005). The
# stats pipeline reports each base MDP and its `{id}__collapsed` sibling
# side-by-side so the effect of collapse is visible in one table.
COLLAPSED_SUFFIX = benchmarks.COLLAPSED_SUFFIX

#: The nine benchmarks, in Table 1 order. Sorted alphabetically here because
#: this table is read as a reference rather than in the paper's figure order.
BENCHMARK_IDS: List[str] = sorted(benchmarks.TABLE1_ORDER)


def _p_min(mdp) -> float:
    """Smallest positive transition probability in the model (NaN if none)."""
    best = None
    for dests in mdp.transition_probabilities.values():
        for p in dests.values():
            if p > 0 and (best is None or p < best):
                best = p
    return best if best is not None else float("nan")


def compute_action_gaps(
    q_star: np.ndarray, v_star: np.ndarray, tol: float = 1e-9
) -> np.ndarray:
    """Per-(decision-)state action gap: V*(s) - max{Q*(s,a) : Q*(s,a) < V*(s)}.

    Only states that *have* a strictly-suboptimal, defined action contribute, so
    goals (all actions = 1 = V*) and dead-ends (all actions = 0 = V*) drop out on
    their own. Returns a 1-D array of gaps (possibly empty), one per decision
    state. A tractable proxy for policy-level ``eps_diff`` -- see module docstring.

    ``tol`` must sit *above* the VI convergence residual (value iteration stops at
    a 1e-12 sup-norm delta, so two truly-equal-optimal actions can differ by
    ~1e-12). The 1e-9 default treats sub-nanoscale differences as ties, so VI
    numerical noise is not mistaken for a genuine suboptimal action.
    """
    gaps: List[float] = []
    for i in range(q_star.shape[0]):
        row = q_star[i]
        valid = row[~np.isnan(row)]
        if valid.size == 0:
            continue
        v = v_star[i]
        suboptimal = valid[valid < v - tol]
        if suboptimal.size == 0:
            continue  # no strictly-worse action -> not a decision state
        gaps.append(float(v - suboptimal.max()))
    return np.asarray(gaps, dtype=np.float64)


def mdp_stats(mdp_dir: Path) -> Dict[str, object]:
    """Compute the full stat bundle for one built ``mdps/{id}/`` directory."""
    mdp_dir = Path(mdp_dir)
    mdp, states, actions = load_mdp(mdp_dir)
    q_star, v_star = load_ground_truth(mdp_dir)

    # --- structural ---
    n_states = len(mdp.states)
    n_actions = len({a for (_s, a) in mdp.state_action_pairs})
    n_sa = len(mdp.state_action_pairs)
    n_trans = sum(len(d) for d in mdp.transition_probabilities.values())

    # --- EC / MEC structure ---
    mecs = find_mecs(mdp)
    nt_mecs = find_non_terminal_mecs(mdp)
    mec_sizes = sorted((len(C) for (C, _D) in mecs), reverse=True)
    nt_mec_sizes = sorted((len(C) for (C, _D) in nt_mecs), reverse=True)

    # --- zero sinks / collapse (ADR 0005) ---
    # Structural absorbing non-goal dead-ends (CONTEXT.md: zero sink), reported
    # for every MDP whether or not they are *marked* terminal-zero on disk.
    zero_sinks = set(find_zero_sinks(mdp))
    n_zero_sinks = len(zero_sinks)
    # True iff the only Assumption-1 violations are single absorbing sinks -- the
    # operative form the learner can converge on (every non-terminal MEC is a
    # size-1 zero sink). Trivially True for genuinely MEC-free MDPs; False while a
    # size->=2 MEC or a dithering self-loop singleton (size-1, non-sink) remains.
    mec_free_modulo_sinks = all(
        len(C) == 1 and next(iter(C)) in zero_sinks for (C, _D) in nt_mecs
    )
    # Provenance: "" for a base MDP, else the parent id this was collapsed from.
    gen_config = {}
    cfg_path = mdp_dir / "config.json"
    if cfg_path.exists():
        with cfg_path.open() as f:
            gen_config = json.load(f)
    derived_from = gen_config.get("derived_from", "") or ""

    # --- ground-truth value ---
    s0_row = states.index(mdp.initial_state)
    v_s0 = float(v_star[s0_row])
    n_v_zero = int(np.isclose(v_star, 0.0).sum())
    n_v_one = int(np.isclose(v_star, 1.0).sum())
    n_v_frac = int(n_states - n_v_zero - n_v_one)

    gaps = compute_action_gaps(q_star, v_star)
    action_gap_min = float(gaps.min()) if gaps.size else float("nan")

    return {
        "mdp_id": mdp_dir.name,
        # structural
        "states": n_states,
        "actions": n_actions,
        "state_action_pairs": n_sa,
        "transitions": n_trans,
        "target_states": len(mdp.goal_states),
        "p_min": _p_min(mdp),
        # EC / MEC structure
        "n_mecs": len(mecs),
        "n_non_terminal_mecs": len(nt_mecs),
        "no_mec": len(nt_mecs) == 0,  # Assumption 1 holds
        "mec_sizes": mec_sizes,
        "non_terminal_mec_sizes": nt_mec_sizes,
        "largest_mec": mec_sizes[0] if mec_sizes else 0,
        # zero sinks / collapse provenance (ADR 0005)
        "n_zero_sinks": n_zero_sinks,
        "mec_free_modulo_sinks": mec_free_modulo_sinks,
        "derived_from": derived_from,
        # value
        "v_star_s0": v_s0,
        "n_v_zero": n_v_zero,
        "n_v_one": n_v_one,
        "n_v_frac": n_v_frac,
        "n_decision_states": int(gaps.size),
        "action_gap_min": action_gap_min,
        "action_gap_mean": float(gaps.mean()) if gaps.size else float("nan"),
        "action_gap_median": float(np.median(gaps)) if gaps.size else float("nan"),
        # raw arrays kept for the notebook's per-MDP plots (not for the CSV)
        "_v_star": v_star,
        "_action_gaps": gaps,
    }


# Columns persisted to mdps/stats.csv (scalars only; the leading-underscore raw
# arrays are dropped so the CSV stays a clean one-row-per-MDP table).
SCALAR_COLUMNS: List[str] = [
    "mdp_id", "states", "actions", "state_action_pairs", "transitions",
    "target_states", "p_min", "n_mecs", "n_non_terminal_mecs", "no_mec",
    "largest_mec", "n_zero_sinks", "mec_free_modulo_sinks", "derived_from",
    "v_star_s0", "n_v_zero", "n_v_one", "n_v_frac",
    "n_decision_states", "action_gap_min", "action_gap_mean", "action_gap_median",
]


def collect_all(
    mdp_root: Path,
    ids: Optional[List[str]] = None,
    include_collapsed: bool = True,
) -> List[Dict[str, object]]:
    """Compute stats for each id under ``mdp_root``; skip ids not yet built.

    With ``include_collapsed`` (default), each base MDP is immediately followed
    by its ``{id}__collapsed`` variant when that has been built (ADR 0005), so the
    table reads base-then-collapsed for every MEC-bearing benchmark.
    """
    mdp_root = Path(mdp_root)
    ids = ids if ids is not None else BENCHMARK_IDS
    rows: List[Dict[str, object]] = []
    for mid in ids:
        candidates = [mid, mid + COLLAPSED_SUFFIX] if include_collapsed else [mid]
        for cand in candidates:
            d = mdp_root / cand
            if not (d / "q_star.npz").exists():
                continue  # not built (base missing, or no collapse was emitted)
            rows.append(mdp_stats(d))
    return rows
