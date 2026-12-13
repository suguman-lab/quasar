"""QUASAR end to end on one benchmark, in under a minute.

    python scripts/quickstart.py                      # consensus.2, 200,000 samples
    python scripts/quickstart.py pacman --samples 2000000 --seed 3

What it does, in order:

  1. loads a benchmark MDP and its exact optimal values from ``models/built/`` (built by
     Storm, committed -- nothing to install beyond this package);
  2. runs QUASAR-BR (backward replay) and QUASAR-Naive (forward updates) with the
     paper's settings: step size 1/N(s,a), uniform exploration, zero initialization;
  3. at log-spaced checkpoints prints the estimate ``V_t(s0) = max_a Q_t(s0, a)`` of
     both, and for QUASAR-BR the exact value ``V^pi_t(s0)`` of its greedy policy;
  4. saves the three curves against ``V*(s0)`` to ``quickstart.png``.

For a benchmark with end components (philosophers.3, pacman, zeroconf) the MEC
quotient ``<name>__collapsed`` is used, as in the paper. Pass ``--plain`` to see what
happens without it, or try ``ec_toy --plain``, where QUASAR overestimates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import quasar  # noqa: E402,F401  (puts the env/ submodule on sys.path)
from mdp_simulator import MDPSimulator  # noqa: E402

from quasar.evaluation.greedy_values import _evaluate_rows, _first_pair, greedy_ties, load_model  # noqa: E402
from quasar.models.benchmarks import SMALL_MODELS, TABLE1_ORDER, collapsed_id  # noqa: E402
from quasar.core.config import AlgoConfig, ExperimentConfig, MDPRef, RunConfig, StepSizeConfig  # noqa: E402
from quasar.core.learner import run_quasar  # noqa: E402
from quasar.models.mdp_io import load_mdp  # noqa: E402
from quasar.runs.paths import mdps_dir  # noqa: E402
from quasar.core.qtable import QIndex  # noqa: E402


def learn(mdp, mdp_id: str, ordering: str, samples: int, seed: int):
    """Run QUASAR for ``samples`` samples; return its ``(t, Q)`` checkpoints."""
    config = RunConfig(
        mdp=MDPRef(id=mdp_id),
        algo=AlgoConfig(
            behavior="uniform",  # epsilon = 1: actions sampled uniformly
            step_size=StepSizeConfig(type="one_over_N"),
            update_ordering=ordering,
        ),
        experiment=ExperimentConfig(max_samples=samples, seed=seed),
    )
    np.random.seed(seed)  # the simulator draws transitions from numpy's global generator
    return run_quasar(MDPSimulator(mdp=mdp), config)["checkpoints"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("benchmark", nargs="?", default="consensus.2", choices=[*TABLE1_ORDER, *SMALL_MODELS])
    parser.add_argument("--samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plain", action="store_true", help="do not use the MEC quotient")
    parser.add_argument("--out", type=Path, default=Path("quickstart.png"))
    args = parser.parse_args(argv)

    # 1. The model. A benchmark with non-terminal end components has a quotient next to it.
    quotient = mdps_dir() / collapsed_id(args.benchmark)
    mdp_id = collapsed_id(args.benchmark) if quotient.exists() and not args.plain else args.benchmark
    mdp, states, actions = load_mdp(mdps_dir() / mdp_id)
    model = load_model(mdps_dir() / mdp_id)  # the same model as flat arrays, for policy evaluation
    v_star = float(model.v_star[model.s0])
    print(f"{mdp_id}: {int((~model.terminal).sum())} non-terminal states, "
          f"{len(model.pair_state)} state-action pairs, V*(s0) = {v_star:.6g}\n")

    # 2. Learn.
    index = QIndex(states, actions)
    br = learn(mdp, mdp_id, "backward_replay", args.samples, args.seed)
    naive = learn(mdp, mdp_id, "forward", args.samples, args.seed)

    # 3. Read off the estimate and the greedy policy's true value at each checkpoint.
    def v_t(Q) -> float:
        return float(np.nanmax(index.to_array(Q)[model.s0]))

    def v_greedy(Q) -> float:
        ties = greedy_ties(model, index.to_array(Q))        # argmax_a Q_t(s, a), all ties
        values, _ = _evaluate_rows(model, _first_pair(model, ties))  # lowest-index tie-break
        return float(values[model.s0])

    naive_at = dict((t, v_t(Q)) for t, Q in naive)
    rows = [(t, v_t(Q), v_greedy(Q), naive_at.get(t, np.nan)) for t, Q in br]
    print(f"{'samples':>10}  {'BR  V_t(s0)':>12}  {'BR  V^pi_t(s0)':>15}  {'Naive  V_t(s0)':>15}")
    for t, a, b, c in rows:
        print(f"{t:>10}  {a:>12.6f}  {b:>15.6f}  {c:>15.6f}")
    t, a, b, c = rows[-1]
    print(f"\nafter {t} samples:  |V_t - V*| = {abs(a - v_star):.2e} (BR), {abs(c - v_star):.2e} (Naive);"
          f"  greedy policy of BR is {'optimal' if abs(b - v_star) < 1e-6 else 'not optimal'}")

    # 4. Plot.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from quasar.paper.plotstyle import PALETTE, use_magazine_style

    use_magazine_style()
    ts = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(ts, [r[1] for r in rows], color=PALETTE[0], label=r"QUASAR-BR  $V_t(s_0)$")
    ax.plot(ts, [r[2] for r in rows], color=PALETTE[0], ls=":", label=r"QUASAR-BR  $V^{\pi_t}(s_0)$")
    ax.plot(ts, [r[3] for r in rows], color=PALETTE[1], label=r"QUASAR-Naive  $V_t(s_0)$")
    ax.axhline(v_star, color=PALETTE[6], lw=1.0, ls="--", label=r"$V^*(s_0)$")
    ax.set_xscale("log")
    ax.set_xlabel("samples")
    ax.set_title(mdp_id, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
