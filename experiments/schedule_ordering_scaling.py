"""Schedule x ordering scaling law on synthetic random-walk chains.

Claim under test: the sample cost of driving the reachability error at s0
below epsilon is governed by the MDP's **goal depth** d (the bootstrap-chain
length) and **drift** p, with a scaling exponent characteristic of the
(step-size schedule, update ordering) cell:

  * one_over_N + forward   -> exponential in d (the freeze; Even-Dar-Mansour)
  * polynomial + forward   -> polynomial in d
  * constant   + forward   -> ~linear in d, down to an O(alpha)-ball floor
  * any        + backward  -> full-depth propagation per episode

The MDP family -- a reflecting random walk ("consensus in miniature"):
states 0..d, goal = d, ONE action per state ("go"); from i: advance to i+1
w.p. p, slip back to max(0, i-1) w.p. 1-p. Every state reaches the goal a.s.,
so Q* = 1 for every transient pair and err_s0 = |max_a Q(s0,a) - 1| needs no
ground-truth solver. consensus.2 (depth 12, p ~ 0.5 counter walk) and firewire
(depth 76 retry chain) sit inside this family's axes; the Phoenix grid on the
real MDPs tests the law's predictions out-of-family.

Unlike the selfloop thought experiment (which re-implemented the loop), this
sweep calls the **production** ``quasar.learner.run_quasar`` directly -- the
schedules and orderings are first-class config now, so fidelity is by
construction. Identical (depth, p, seed) cells share the same global-RNG
transition stream, making cell comparisons paired.

Results stream to ``experiments/schedule_ordering_scaling/results.csv`` one
run-row batch at a time (crash-safe; re-running skips completed (cell, depth,
p, seed) keys).

Usage:
    python -m experiments.schedule_ordering_scaling            # full grid
    python -m experiments.schedule_ordering_scaling --smoke    # tiny grid
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Hashable, List, Optional, Tuple

import numpy as np
import pandas as pd

from mdp import MDP  # env/ is on sys.path via experiments/__init__.py
from mdp_simulator import MDPSimulator

from quasar.config import (
    AlgoConfig,
    ExperimentConfig,
    MDPRef,
    RunConfig,
    StepSizeConfig,
)
from quasar.learner import run_quasar

GO = "go"
GOAL_ACTION = "stay"

RESULTS_DIR = Path(__file__).resolve().parent / "schedule_ordering_scaling"
RESULTS_CSV = RESULTS_DIR / "results.csv"

# The 8 law-relevant cells (constant x backward dropped: constant-forward is
# already linear-in-depth, so its backward variant adds little to the law).
CELLS: Dict[str, Tuple[dict, str]] = {
    "oneN_fwd": ({"type": "one_over_N"}, "forward"),
    "oneN_bwd": ({"type": "one_over_N"}, "backward_replay"),
    "poly077_fwd": ({"type": "polynomial", "value": 0.77}, "forward"),
    "poly077_bwd": ({"type": "polynomial", "value": 0.77}, "backward_replay"),
    "const01_fwd": ({"type": "constant", "value": 0.1}, "forward"),
    "const001_fwd": ({"type": "constant", "value": 0.01}, "forward"),
    "hyb01_077_fwd": ({"type": "hybrid", "value": 0.1, "omega": 0.77}, "forward"),
    "hyb01_077_bwd": ({"type": "hybrid", "value": 0.1, "omega": 0.77}, "backward_replay"),
}

DEPTHS = (4, 8, 16, 32, 64, 128)
DRIFTS = (0.5, 0.6, 0.75)
SEEDS = 3

MAX_SAMPLES = 8_000_000
MAX_WALL_SECONDS = 300.0
STOP_EPS = 0.005  # local early-stop on err_s0, patience 2 checkpoints
# Reflected p=0.5 walks need ~d^2 steps to hit the goal; the default cap
# (10 x d) would truncate almost every episode at d >= 32 and measure the
# truncation regime instead of the propagation regime.
EPISODE_CAP_MULTIPLIER = 200


def build_walk_mdp(depth: int, p_advance: float) -> MDPSimulator:
    """Reflecting random-walk chain with goal at `depth`."""
    mdp = MDP()
    for i in range(depth + 1):
        mdp.add_state(i, is_goal=(i == depth))
    mdp.set_initial_state(0)
    for i in range(depth):
        mdp.add_action_to_state(i, GO)
        back = max(0, i - 1)
        # Insertion order fixed (advance, then slip) for a deterministic
        # sampling order in MDPSimulator.
        mdp.add_transition(i, GO, i + 1, p_advance)
        mdp.add_transition(i, GO, back, 1.0 - p_advance)
    mdp.add_action_to_state(depth, GOAL_ACTION)
    mdp.add_transition(depth, GOAL_ACTION, depth, 1.0)
    return MDPSimulator(mdp=mdp)


def _make_config(cell: str, depth: int, p: float, seed: int) -> RunConfig:
    ss_spec, ordering = CELLS[cell]
    return RunConfig(
        mdp=MDPRef(id=f"walk_d{depth}_p{p:g}"),  # label only; sim is in-memory
        algo=AlgoConfig(
            behavior="uniform",
            step_size=StepSizeConfig(**ss_spec),
            update_ordering=ordering,
            episode_cap_multiplier=EPISODE_CAP_MULTIPLIER,
        ),
        experiment=ExperimentConfig(
            max_samples=MAX_SAMPLES,
            seed=seed,
            max_wall_seconds=MAX_WALL_SECONDS,
        ),
    )


def run_one(cell: str, depth: int, p: float, seed: int) -> List[dict]:
    """One run -> one row per checkpoint (plus final flags on every row)."""
    np.random.seed(seed)  # global RNG drives transition sampling (paired across cells)
    sim = build_walk_mdp(depth, p)
    config = _make_config(cell, depth, p, seed)

    s0 = sim.gt_mdp.initial_state
    s0_actions = list(sim.gt_mdp.topology[s0])
    patience = {"count": 0}

    def should_stop(t: int, Q: dict) -> bool:
        err = abs(max(Q[(s0, a)] for a in s0_actions) - 1.0)
        patience["count"] = patience["count"] + 1 if err < STOP_EPS else 0
        return patience["count"] >= 2

    result = run_quasar(sim, config, should_stop=should_stop)

    ss_spec, ordering = CELLS[cell]
    rows: List[dict] = []
    for k, (t, Q) in enumerate(result["checkpoints"]):
        err_s0 = abs(max(Q[(s0, a)] for a in s0_actions) - 1.0)
        rows.append(
            {
                "cell": cell,
                "schedule": ss_spec["type"],
                "ordering": ordering,
                "depth": depth,
                "p": p,
                "seed": seed,
                "checkpoint_index": k,
                "t": t,
                "err_s0": err_s0,
                "total_samples": result["total_samples"],
                "total_episodes": result["total_episodes"],
                "goal_hits": result["goal_hits"],
                "truncations": result["truncations"],
                "early_stopped": result["early_stopped"],
                "wall_stopped": result["wall_stopped"],
                "wallclock_s": result["wallclock_s"],
            }
        )
    return rows


def samples_to_eps(
    group: pd.DataFrame, eps: float, patience: int = 2
) -> float:
    """First checkpoint t opening `patience` consecutive sub-eps checkpoints;
    NaN if never (right-censored at the run's budget)."""
    g = group.sort_values("t")
    below = (g["err_s0"] < eps).to_numpy()
    run = 0
    for i, b in enumerate(below):
        run = run + 1 if b else 0
        if run >= patience:
            return float(g["t"].iloc[i - patience + 1])
    return float("nan")


def _done_keys(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path, usecols=["cell", "depth", "p", "seed"])
    return {tuple(r) for r in df.drop_duplicates().itertuples(index=False)}


def run_grid(
    *,
    depths=DEPTHS,
    drifts=DRIFTS,
    seeds: int = SEEDS,
    cells: Optional[List[str]] = None,
    csv_path: Path = RESULTS_CSV,
    max_workers: Optional[int] = None,
) -> pd.DataFrame:
    """Run the grid, streaming each completed run's rows to `csv_path`."""
    cells = list(CELLS) if cells is None else cells
    done = _done_keys(csv_path)
    jobs = [
        (c, d, p, s)
        for c in cells
        for d in depths
        for p in drifts
        for s in range(seeds)
        if (c, d, float(p), s) not in done
    ]
    print(f"[scaling] {len(jobs)} runs to do ({len(done)} already cached)")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    workers = max_workers or max(1, (os.cpu_count() or 4) - 2)
    n_done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_one, *job): job for job in jobs}
        for fut in as_completed(futures):
            job = futures[fut]
            rows = fut.result()
            pd.DataFrame(rows).to_csv(
                csv_path, mode="a", header=not csv_path.exists(), index=False
            )
            n_done += 1
            last = rows[-1]
            print(
                f"[scaling] {n_done}/{len(jobs)} {job}: err_s0={last['err_s0']:.4g} "
                f"t={last['t']:,} early_stop={last['early_stopped']}",
                flush=True,
            )
    return pd.read_csv(csv_path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny grid for CI")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    if args.smoke:
        run_grid(depths=(4, 8), drifts=(0.6,), seeds=1, max_workers=args.workers)
    else:
        run_grid(max_workers=args.workers)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
