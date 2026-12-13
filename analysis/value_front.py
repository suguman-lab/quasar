"""Value-front analysis: how far back from the goal has truth propagated?

Reachability value is seeded at the goal and must travel backward through the
bootstrap chain. These helpers slice a run's per-checkpoint Q stack by each
state's **goal depth** (BFS hops to the nearest target,
:func:`analysis.mdp_structure.bfs_hop_distance`) to expose the propagation
front:

  * :func:`front_profile` -- err(depth) at each checkpoint (the §5-style value
    profile of the self-loop thought experiment, on real MDPs).
  * :func:`front_position` -- per checkpoint, the deepest d such that all
    depths <= d have median error below a threshold: the front's position.

Forward one_over_N should show a front stalled at ~log(t) hops; backward
replay should drop whole profiles at once. All inputs come from the run
bundle -- no new instrumentation (ADR 0001/0002).
"""

from __future__ import annotations

from typing import Dict, Hashable, Optional

import numpy as np
import pandas as pd

from analysis.mdp_structure import bfs_hop_distance
from quasar.run_bundle import RunBundle


def state_depths(bundle: RunBundle) -> np.ndarray:
    """Goal depth per state, aligned to ``bundle.state_index``.

    Unreachable-from-T states (none in the grid MDPs) get -1.
    """
    dist: Dict[Hashable, int] = bfs_hop_distance(bundle.mdp)
    return np.asarray(
        [dist.get(s, -1) for s in bundle.state_index], dtype=int
    )


def _v_t(bundle: RunBundle) -> np.ndarray:
    """V_t(s) = max_a Q_t(s, a), NaN-safe over missing (s, a): (n_ckpt, |S|)."""
    with np.errstate(all="ignore"):
        return np.nanmax(bundle.Q, axis=2)


def front_profile(bundle: RunBundle, visited_only: bool = False) -> pd.DataFrame:
    """Tidy frame: one row per (checkpoint, depth) with median/max |V_t - V*|
    plus the visited fraction at that depth.

    ``visited_only`` masks states with no sampled pair by that checkpoint
    (NaN'd before the median). This is the honest view for backward replay,
    which converges s0 along the episode *path* without covering the state
    space -- the all-states median would read "unlearned" for cells that are
    in fact converged at s0. Goal states (depth 0) anchor every profile.
    """
    depths = state_depths(bundle)
    v_err = np.abs(_v_t(bundle) - bundle.v_star[None, :])  # (n_ckpt, |S|)
    # nansum: the stacked N carries NaN at (s, a) slots that don't exist in the
    # MDP (QIndex pads to the global action set); a plain sum would poison
    # every state that lacks some action.
    visited = np.nansum(bundle.N, axis=2) > 0  # (n_ckpt, |S|)
    if visited_only:
        v_err = np.where(visited, v_err, np.nan)
    t = bundle.t
    rows = []
    for d in np.unique(depths[depths >= 0]):
        cols = depths == d
        with np.errstate(all="ignore"):
            med = np.nanmedian(v_err[:, cols], axis=1)
            mx = np.nanmax(v_err[:, cols], axis=1)
        frac_vis = visited[:, cols].mean(axis=1)
        for k in range(len(t)):
            rows.append(
                {
                    "t": int(t[k]),
                    "checkpoint_index": k,
                    "depth": int(d),
                    "n_states": int(cols.sum()),
                    "v_err_median": float(med[k]),
                    "v_err_max": float(mx[k]),
                    "frac_visited": float(frac_vis[k]),
                }
            )
    return pd.DataFrame(rows)


def front_position(
    profile: pd.DataFrame, threshold: float = 0.5
) -> pd.DataFrame:
    """Per checkpoint: the deepest depth d such that every depth <= d has
    median error < threshold (front position; 0 if not even depth-1 learned).
    """
    out = []
    for t_val, g in profile.groupby("t"):
        g = g.sort_values("depth")
        front = 0
        for _, row in g.iterrows():
            if row["depth"] == 0:
                continue
            if row["v_err_median"] < threshold:
                front = int(row["depth"])
            else:
                break
        out.append({"t": int(t_val), "front_depth": front})
    return pd.DataFrame(out).sort_values("t").reset_index(drop=True)


def err_s0_curve(bundle: RunBundle) -> pd.DataFrame:
    """Per checkpoint |V_t(s0) - V*(s0)| -- the convergence-metric curve, straight
    from the bundle (matches metrics.parquet's v_error_s0 by construction)."""
    s0 = bundle.mdp.initial_state
    i0 = bundle.state_index.index(s0)
    v_err = np.abs(_v_t(bundle)[:, i0] - bundle.v_star[i0])
    return pd.DataFrame({"t": bundle.t.astype(int), "v_error_s0": v_err})
