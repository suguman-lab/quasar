"""Runs for the stopping-rule study: QUASAR-BR with a fixed sample budget and no
early stopping, so a candidate rule can be replayed past the point where the
paper's ground-truth rule would have ended the run.

    python -m experiments.stopping_rule_runs consensus.2 --seed 0 --samples 2000000 --out <dir>

Writes ``<out>/<model>_seed<k>.npz`` with the checkpoint grid ``t``, the Q-tables
``Q``, the visit counts ``N`` and, for grading only, the true errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import quasar  # noqa: E402,F401
from mdp_simulator import MDPSimulator  # noqa: E402

from quasar.benchmarks import training_id  # noqa: E402
from quasar.config import AlgoConfig, ExperimentConfig, MDPRef, RunConfig, StepSizeConfig  # noqa: E402
from quasar.learner import run_quasar  # noqa: E402
from quasar.mdp_io import load_mdp  # noqa: E402
from quasar.paths import mdps_dir  # noqa: E402
from quasar.qtable import QIndex  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("benchmark")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--samples", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plain", action="store_true", help="use the original model, not the MEC quotient")
    p.add_argument("--forward", action="store_true", help="run QUASAR-NAIVE (forward updates) instead of QUASAR-BR")
    args = p.parse_args(argv)

    mdp_id = args.benchmark if args.plain else training_id(args.benchmark)
    mdp, states, actions = load_mdp(mdps_dir() / mdp_id)
    config = RunConfig(
        mdp=MDPRef(id=mdp_id),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="one_over_N"),
                        update_ordering="forward" if args.forward else "backward_replay"),
        experiment=ExperimentConfig(max_samples=args.samples, seed=args.seed),
    )
    np.random.seed(args.seed)  # the simulator draws transitions from numpy's global generator
    result = run_quasar(MDPSimulator(mdp=mdp), config)
    index = QIndex(states, actions)
    t = np.array([t for t, _ in result["checkpoints"]])
    Q = np.stack([index.to_array(q) for _, q in result["checkpoints"]])
    N = np.nan_to_num(np.stack([index.to_array(n) for _, n in result["checkpoints_N"]]), nan=0.0)
    q_star = np.load(mdps_dir() / mdp_id / "q_star.npz")["q_star"]
    s0 = states.index(json.loads((mdps_dir() / mdp_id / "index.json").read_text())["initial_state"])
    q_err = np.nanmax(np.abs(np.nan_to_num(Q, nan=0.0) - q_star[None]), axis=(1, 2))
    err_s0 = np.abs(np.nanmax(np.nan_to_num(Q[:, s0], nan=0.0), axis=1) - np.nanmax(q_star[s0]))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{mdp_id}{'__naive' if args.forward else ''}_seed{args.seed}.npz"
    np.savez_compressed(path, t=t, Q=Q.astype(np.float32), N=N.astype(np.float32),
                        q_err=q_err, err_s0=err_s0, wall=result["wallclock_s"])
    print(f"{mdp_id} seed {args.seed}: {t[-1]} samples in {result['wallclock_s']:.0f}s, "
          f"final q_err {q_err[-1]:.2e}, err_s0 {err_s0[-1]:.2e} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
