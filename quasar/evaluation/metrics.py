"""Derived per-checkpoint metrics, computable post-hoc from stored data.

The runner computes these inline at run time and writes metrics.parquet,
but the same functions are invoked when adding a new metric definition
later: load checkpoints + q_star + mdp from disk, call compute_metrics,
write a new metrics.parquet -- no re-simulation needed.

Metrics defined here:
  q_error_max   ||Q_t - Q*||_inf over (s,a) pairs defined in both.
  v_error_s0    |max_a Q_t(s0, a) - V*(s0)|.
  policy_loss   V*(s0) - V^{pi_t}(s0), with pi_t = argmax_a Q_t(s, a).
  samples_to_eps(eps)  First t such that q_error_max(t) < eps, else -1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Hashable, List, Tuple

import numpy as np

from mdp import MDP
from quasar.evaluation.policy_evaluation import compute_v_pi


def compute_metrics(
    *,
    t_array: np.ndarray,
    Q_array: np.ndarray,
    q_star_arr: np.ndarray,
    v_star_arr: np.ndarray,
    mdp: MDP,
    state_index: List,
    action_index: List,
) -> List[dict]:
    """Compute the per-checkpoint metric rows.

    Args:
      t_array       (n_ckpt,) int64
      Q_array       (n_ckpt, |S|, |A|) float64, NaN for missing (s,a).
      q_star_arr    (|S|, |A|) float64, NaN for missing.
      v_star_arr    (|S|,)
      mdp           friend's MDP (needed for policy evaluation).
      state_index   ordered states matching Q_array axis-1.
      action_index  ordered actions matching Q_array axis-2.
    """
    if Q_array.ndim != 3:
        raise ValueError(f"Q_array must be 3D, got shape {Q_array.shape}")
    n_ck, n_s, n_a = Q_array.shape
    if q_star_arr.shape != (n_s, n_a):
        raise ValueError(
            f"q_star shape {q_star_arr.shape} != Q shape ({n_s}, {n_a})"
        )

    s_to_i = {s: i for i, s in enumerate(state_index)}
    s0_idx = s_to_i[mdp.initial_state]
    v_star_s0 = float(v_star_arr[s0_idx])

    rows: List[dict] = []
    for k in range(n_ck):
        Q_t = Q_array[k]
        defined = ~np.isnan(q_star_arr) & ~np.isnan(Q_t)
        diff = np.where(defined, np.abs(Q_t - q_star_arr), 0.0)
        q_err = float(diff.max())

        if np.all(np.isnan(Q_t[s0_idx])):
            v_t_s0 = 0.0
        else:
            v_t_s0 = float(np.nanmax(Q_t[s0_idx]))
        v_err_s0 = abs(v_t_s0 - v_star_s0)

        try:
            policy = greedy_policy_from_array(
                Q_t, state_index, action_index, mdp
            )
            v_pi = compute_v_pi(mdp, policy)
            policy_loss = v_star_s0 - float(v_pi[mdp.initial_state])
        except Exception:
            policy_loss = float("nan")

        rows.append(
            {
                "t": int(t_array[k]),
                "q_error_max": q_err,
                "v_error_s0": v_err_s0,
                "policy_loss": policy_loss,
            }
        )
    return rows


def samples_to_threshold(rows: List[dict], eps: float, key: str = "q_error_max") -> int:
    for r in rows:
        if r[key] < eps:
            return int(r["t"])
    return -1


def samples_to_converge(
    rows: List[dict],
    eps: float,
    patience: int = 2,
    key: str = "v_error_s0",
) -> int:
    """First t that *begins* `patience` consecutive checkpoints with rows[key] < eps.

    Unlike :func:`samples_to_threshold` (first single crossing), this is robust to
    the non-monotonic dips of ``v_error_s0``: a lone sub-eps checkpoint that bounces
    back above eps must NOT count as convergence. Convergence is only declared once
    the metric has stayed below ``eps`` for ``patience`` checkpoints in a row, and we
    report the timestep of the FIRST checkpoint of that run (when convergence began),
    not the patience-th (when it was confirmed). Returns -1 if never sustained.

    `rows` are the per-checkpoint metric dicts from :func:`compute_metrics`, in
    ascending-t order. This is the post-hoc twin of the live early-stop callback in
    quasar.runs.runner: same eps/patience semantics, but that callback necessarily fires
    at the patience-th checkpoint (it cannot confirm a run before seeing it), whereas
    here we have the whole curve and can name the run's onset.
    """
    count = 0
    run_start = -1
    for r in rows:
        if r[key] < eps:
            if count == 0:
                run_start = int(r["t"])
            count += 1
            if count >= patience:
                return run_start
        else:
            count = 0
    return -1


def greedy_policy_from_array(
    Q_t: np.ndarray, state_index: List, action_index: List, mdp: MDP
) -> Dict[Hashable, Hashable]:
    """Canonical greedy policy pi(s) = argmax_a Q_t(s, a) from a dense Q array.

    Operates on the (|S|, |A|) array representation that is stored on disk
    (checkpoints.npz), so the live run path and the post-hoc recompute path share
    exactly one greedy extractor. Skips NaN (undefined) entries; falls back to the
    first valid action when a transient state has no defined Q-value yet.
    """
    s_to_i = {s: i for i, s in enumerate(state_index)}
    a_to_j = {a: j for j, a in enumerate(action_index)}
    policy = {}
    for s in mdp.states:
        if s in mdp.goal_states:
            continue
        i = s_to_i[s]
        valid_actions = list(mdp.topology[s])
        best_a, best_q = None, -np.inf
        for a in valid_actions:
            j = a_to_j[a]
            q = Q_t[i, j]
            if np.isnan(q):
                continue
            if q > best_q:
                best_q = q
                best_a = a
        if best_a is None:
            best_a = valid_actions[0]
        policy[s] = best_a
    return policy


def load_and_compute(run_dir: Path, mdp_dir: Path | None = None) -> List[dict]:
    """Load a run bundle from disk and recompute its metrics."""
    from quasar.runs.run_bundle import RunBundle

    bundle = RunBundle(run_dir, mdp_dir=mdp_dir)
    rows = compute_metrics(
        t_array=bundle.t,
        Q_array=bundle.Q,
        q_star_arr=bundle.q_star,
        v_star_arr=bundle.v_star,
        mdp=bundle.mdp,
        state_index=bundle.state_index,
        action_index=bundle.action_index,
    )

    # Re-attach per-checkpoint wall-clock if it was recorded, so the post-hoc
    # recompute stays byte-identical to the live metrics.parquet (the runner
    # stamps wall_s the same way). Older runs without a `wall` array are left
    # untouched.
    if bundle.wall is not None:
        for row, w in zip(rows, bundle.wall):
            row["wall_s"] = float(w)

    return rows
