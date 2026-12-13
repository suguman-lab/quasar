"""The smallest MDP on which QUASAR overestimates: Assumption 1 is necessary.

``models/built/ec_toy`` has one non-terminal state ``s`` with two actions:

    stay   s -> s                       (a non-terminal end component)
    try    s -> target w.p. 1/2, else a zero sink

so V*(s) = 1/2. Under QUASAR, ``Q(s, stay)`` bootstraps from ``max_a Q(s, a)``, that is,
from itself as soon as it is the larger entry. Whatever value it holds at that moment
is frozen, while ``Q(s, try)`` goes on to converge to 1/2. The estimate
``V_t(s) = max_a Q_t(s, a)`` therefore converges to a seed-dependent limit at or above
1/2, and wherever it is strictly above, the greedy policy plays ``stay`` forever and
reaches the target with probability 0.

``models/built/ec_toy__collapsed`` is the MEC quotient (``stay`` removed); there QUASAR converges.

Writes ``results/toy/results.csv`` (one row per model, seed, checkpoint) and
``results/toy/fig_ec_toy.pdf``. Takes about three minutes.

Usage:
    python scripts/toy_experiment.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import quasar  # noqa: E402,F401  (puts the env/ submodule on sys.path)
from mdp_simulator import MDPSimulator  # noqa: E402

from quasar.core.config import AlgoConfig, ExperimentConfig, MDPRef, RunConfig, StepSizeConfig
from quasar.core.learner import run_quasar
from quasar.models.mdp_io import load_ground_truth, load_mdp
from quasar.runs.paths import mdps_dir

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "toy"
MODELS = ("ec_toy", "ec_toy__collapsed")
STAY, TRY = 0, 1  # action indices at s in models/built/ec_toy, in Storm's order
MAX_SAMPLES = 1_000_000
SEEDS = 15
#: An estimate this far above V* counts as an overestimate.
TOL = 1e-3


def run_one(model: str, seed: int, max_samples: int = MAX_SAMPLES) -> pd.DataFrame:
    """QUASAR-BR on ``model`` for a fixed sample budget; one row per checkpoint."""
    mdp, states, _ = load_mdp(mdps_dir() / model)
    _, v_star = load_ground_truth(mdps_dir() / model)
    s0 = mdp.initial_state
    config = RunConfig(
        mdp=MDPRef(id=model),
        algo=AlgoConfig(
            behavior="uniform",
            step_size=StepSizeConfig(type="one_over_N"),
            update_ordering="backward_replay",
        ),
        experiment=ExperimentConfig(max_samples=max_samples, seed=seed),
    )
    np.random.seed(seed)  # the simulator draws transitions from numpy's global generator
    result = run_quasar(MDPSimulator(mdp=mdp), config)
    rows = []
    for t, Q in result["checkpoints"]:
        q = {a: Q[(s0, a)] for a in mdp.topology[s0]}
        best = max(q.values())
        # The greedy policy, ties broken by the lowest action index (`stay`), reaches
        # the target w.p. 1/2 exactly when it plays `try`; on the quotient `try` is
        # the only action.
        plays_try = model != "ec_toy" or q[TRY] > q[STAY]
        rows.append({
            "model": model, "seed": seed, "samples": t, "V_t": best,
            "Q_stay": q.get(STAY) if model == "ec_toy" else np.nan,
            "Q_try": q[TRY] if model == "ec_toy" else best,
            "V_pi": 0.5 if plays_try else 0.0,
            "V_star": float(v_star[states.index(s0)]),
        })
    return pd.DataFrame(rows)


def run_all(seeds: int = SEEDS, max_samples: int = MAX_SAMPLES) -> pd.DataFrame:
    return pd.concat(
        [run_one(m, seed, max_samples) for m in MODELS for seed in range(seeds)], ignore_index=True
    )


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per model: how the final checkpoint of each seed compares with V*."""
    final = df.sort_values("samples").groupby(["model", "seed"]).tail(1)
    out = []
    for model, g in final.groupby("model"):
        over = g.V_t - g.V_star
        out.append({
            "model": model,
            "seeds": len(g),
            "overestimate (> 1e-3)": int((over > TOL).sum()),
            "stuck at 1": int((g.V_t > 1 - 1e-12).sum()),
            "median V_t": float(g.V_t.median()),
            "max V_t": float(g.V_t.max()),
            "greedy policy has value 0": int((g.V_pi == 0).sum()),
            "max |V_t - V*|": float(over.abs().max()),
        })
    return pd.DataFrame(out)


def plot(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from quasar.paper.plotstyle import PALETTE, serif_title, use_magazine_style

    use_magazine_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, facecolor="white")
    titles = {"ec_toy": "With the end component", "ec_toy__collapsed": "MEC quotient"}
    for ax, model in zip(axes, MODELS):
        g = df[df.model == model]
        for _, run in g.groupby("seed"):
            ax.plot(run.samples, run.V_t, color=PALETTE[2], lw=0.9, alpha=0.75)  # QUASAR-BR colour of the paper
        ax.axhline(0.5, color=PALETTE[6], lw=1.0, ls=":")
        ax.set_facecolor("white")
        ax.grid(True, which="major", alpha=0.25)
        ax.set_xscale("log")
        ax.set_xlabel("samples")
        serif_title(ax, titles[model])
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel(r"$V_t(s)$")
    axes[1].text(0.98, 0.56, r"$V^*(s)=\frac{1}{2}$", transform=axes[1].transAxes, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    args = parser.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = run_all(args.seeds, args.max_samples)
    df.to_csv(OUT_DIR / "results.csv", index=False)
    plot(df, OUT_DIR / "fig_ec_toy.pdf")
    print(summarize(df).to_string(index=False))
    print(f"wrote {OUT_DIR / 'results.csv'} and {OUT_DIR / 'fig_ec_toy.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
