"""Replay candidate stopping rules that do not use the true values on saved runs.

    python -m analysis.stopping_rules --runs-root <runs> [--out results/stopping_rules.csv]

Each run saved its Q-table at log-spaced sample counts (six per decade). A rule looks
only at those tables and the visit counts; the true values are used afterwards, to
grade the moment the rule would have stopped.

Signals at checkpoint k (sample count t_k):

* ``adj``   max_{s,a} |Q_k - Q_{k-1}|             change since the previous checkpoint
* ``win``   max_{s,a} |Q_k - Q_j|, t_j <= t_k / W  change over a window of a factor W
* ``new``   number of state-action pairs first visited inside that window

Rules (delta = threshold):

* A(delta, m)   ``adj < delta`` at m consecutive checkpoints
* B(delta, W)   ``win < delta``
* C(delta, W)   ``win < delta`` and ``new == 0``
* D(delta, W)   C, and the window starts after the first update, i.e. some pair has a
  positive visit count at t_j (backward replay updates nothing until an episode ends)

A run that was stopped by the experiment's ground-truth rule has no checkpoints after
that point, so a rule that has not fired by then is reported as ``censored``.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DELTAS = (1e-2, 1e-3, 1e-4)
WINDOWS = (10, 100)
PATIENCE = (3, 6)


def signals(t: np.ndarray, Q: np.ndarray, N: np.ndarray, window: int) -> pd.DataFrame:
    """Per-checkpoint change signals. An entry not yet defined counts as its initial value 0."""
    Q = np.nan_to_num(Q, nan=0.0)
    visited = (N > 0).reshape(len(t), -1)
    adj = np.full(len(t), np.inf)
    win = np.full(len(t), np.inf)
    new = np.full(len(t), np.inf)
    warm = np.zeros(len(t), dtype=bool)
    for k in range(1, len(t)):
        adj[k] = np.abs(Q[k] - Q[k - 1]).max()
        j = np.searchsorted(t, t[k] / window, side="right") - 1
        if j >= 0:
            win[k] = np.abs(Q[k] - Q[j]).max()
            new[k] = (visited[k] & ~visited[j]).sum()
            warm[k] = bool(visited[j].any())
    return pd.DataFrame({"t": t, "adj": adj, f"win{window}": win, f"new{window}": new,
                         f"warm{window}": warm})


def first_true(mask: np.ndarray, run_length: int = 1):
    """Index of the first checkpoint ending ``run_length`` consecutive True values."""
    streak = 0
    for k, ok in enumerate(mask):
        streak = streak + 1 if ok else 0
        if streak >= run_length:
            return k
    return None


def rules(sig: dict) -> dict:
    """{rule name: stopping checkpoint index or None}."""
    out = {}
    for d, m in itertools.product(DELTAS, PATIENCE):
        out[f"A({d:g},{m})"] = first_true(sig[WINDOWS[0]]["adj"].to_numpy() < d, m)
    for d, w in itertools.product(DELTAS, WINDOWS):
        win, new = sig[w][f"win{w}"].to_numpy(), sig[w][f"new{w}"].to_numpy()
        out[f"B({d:g},{w})"] = first_true(win < d)
        out[f"C({d:g},{w})"] = first_true((win < d) & (new == 0))
        out[f"D({d:g},{w})"] = first_true((win < d) & (new == 0) & sig[w][f"warm{w}"].to_numpy())
    return out


def grade(meta, t, Q, N, err_s0, q_err, run_stop):
    """(rule rows, signal curve) for one run."""
    sig = {w: signals(t, Q, N, w) for w in WINDOWS}
    curve = pd.DataFrame({**meta, "t": t, "adj": sig[10]["adj"], "win10": sig[10]["win10"],
                          "win100": sig[100]["win100"], "new10": sig[10]["new10"],
                          "warm10": sig[10]["warm10"], "err_s0": err_s0, "q_err": q_err})
    rows = []
    for name, k in rules(sig).items():
        fired = k is not None
        rows.append({**meta, "rule": name, "fired": fired,
                     "censored": (not fired) and run_stop == "converged",
                     "stop_samples": int(t[k]) if fired else np.nan,
                     "err_s0_at_stop": err_s0[k] if fired else np.nan,
                     "q_err_at_stop": q_err[k] if fired else np.nan,
                     "run_samples": int(t[-1]), "run_stop": run_stop,
                     "final_err_s0": err_s0[-1], "final_q_err": q_err[-1]})
    return rows, curve


def replay(manifest: pd.DataFrame, truth: pd.DataFrame, runs_root: Path, label: str):
    rows, curves = [], []
    for run in manifest.itertuples():
        if run.algorithm not in ("quasar-br", "quasar-naive"):
            continue
        ck = np.load(runs_root / run.source_run_id / "checkpoints.npz")
        gt = truth[(truth.benchmark == run.benchmark) & (truth.algorithm == run.algorithm)
                   & (truth.seed == run.seed)].sort_values("samples")
        assert np.array_equal(gt["samples"].to_numpy(), ck["t"]), run
        meta = {"set": label, "benchmark": run.benchmark, "algorithm": run.algorithm, "seed": run.seed}
        r, c = grade(meta, ck["t"], ck["Q"], ck["N"], (gt["maxQ_i0"] - gt["V_star_i0"]).abs().to_numpy(),
                     gt["q_error_max"].to_numpy(), run.stop_reason)
        rows += r
        curves.append(c)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def replay_fixed_budget(root: Path):
    """Runs written by ``experiments.stopping_rule_runs`` (QUASAR-BR, no early stop)."""
    rows, curves = [], []
    for path in sorted(root.glob("*_seed*.npz")):
        model, seed = path.stem.rsplit("_seed", 1)
        z = np.load(path)
        meta = {"set": "fixed-budget", "benchmark": model, "algorithm": "quasar-br", "seed": int(seed)}
        r, c = grade(meta, z["t"], z["Q"].astype(np.float64), z["N"], z["err_s0"], z["q_err"], "budget")
        rows += r
        curves.append(c)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--fixed-budget", type=Path, help="directory of experiments.stopping_rule_runs outputs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "stopping_rules.csv")
    args = p.parse_args(argv)
    parts, curves = [], []
    for label, root in (("quotient", REPO_ROOT / "results"), ("plain", REPO_ROOT / "results_plain")):
        r, c = replay(pd.read_csv(root / "MANIFEST.csv"), pd.read_csv(root / "greedy_values.csv"),
                      args.runs_root, label)
        parts.append(r)
        curves.append(c)
    if args.fixed_budget:
        r, c = replay_fixed_budget(args.fixed_budget)
        parts.append(r)
        curves.append(c)
    pd.concat(parts, ignore_index=True).to_csv(args.out, index=False)
    pd.concat(curves, ignore_index=True).to_csv(args.out.with_name("stopping_signals.csv"), index=False)
    print("wrote", args.out, "and stopping_signals.csv")


if __name__ == "__main__":
    main()
