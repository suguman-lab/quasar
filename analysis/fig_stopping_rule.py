"""Figure for the stopping-rule study: the change signal against the true error.

    python -m analysis.fig_stopping_rule [--rule "D(0.001,10)"]

One panel per benchmark, QUASAR-BR, one thin line per seed:
  change over a factor-10 window  max |Q_t - Q_{t/10}|   (what the rule sees)
  true full-table error           max |Q_t - Q*|         (what it cannot see)
  true initial-state error        |V_t(s0) - V*(s0)|
A dot marks where the rule stops each run. Fast benchmarks use the fixed-budget reruns
(no early stop); the others use the 36 h runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis.plotstyle import PALETTE, serif_title, use_magazine_style  # noqa: E402
from quasar.benchmarks import DAGGERED, TABLE1_ORDER, training_id  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
FLOOR = 1e-7  # zero on a log axis


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rule", default="D(0.001,10)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "figures" / "fig_stopping_rule.pdf")
    args = p.parse_args(argv)
    use_magazine_style()
    sig = pd.read_csv(REPO_ROOT / "results" / "stopping_signals.csv")
    rules = pd.read_csv(REPO_ROOT / "results" / "stopping_rules.csv")
    rules = rules[rules.rule == args.rule]
    delta = float(args.rule.split("(")[1].split(",")[0])
    c_sig, c_q, c_s0 = PALETTE[2], PALETTE[0], PALETTE[1]

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), facecolor="white")
    for ax, bench in zip(axes.flat, TABLE1_ORDER):
        fixed = sig[(sig.set == "fixed-budget") & (sig.benchmark == training_id(bench))]
        if len(fixed):
            runs, which, key = fixed, "fixed budget", ("fixed-budget", training_id(bench))
        else:
            runs = sig[(sig.set == "quotient") & (sig.benchmark == bench) & (sig.algorithm == "quasar-br")]
            which, key = "36 h run", ("quotient", bench)
        for _seed, r in runs.groupby("seed"):
            t = r["t"].to_numpy()
            ax.plot(t, np.clip(r["q_err"], FLOOR, None), color=c_q, lw=0.7, alpha=0.5)
            ax.plot(t, np.clip(r["err_s0"], FLOOR, None), color=c_s0, lw=0.7, alpha=0.5, ls=(0, (4, 2)))
            w = r["win10"].replace(np.inf, np.nan).to_numpy()
            ax.plot(t, np.clip(w, FLOOR, None), color=c_sig, lw=0.9, alpha=0.7)
        stops = rules[(rules.set == key[0]) & (rules.benchmark == key[1])
                      & (rules.algorithm == "quasar-br") & rules.fired]
        ax.scatter(stops["stop_samples"], np.clip(stops["q_err_at_stop"], FLOOR, None),
                   s=22, color="black", zorder=5)
        ax.axhline(delta, color=PALETTE[6], ls=":", lw=1.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(FLOOR / 2, 3)
        n = runs["seed"].nunique()
        serif_title(ax, f"{bench}{' †' if bench in DAGGERED else ''}   ({which}; rule stops {len(stops)}/{n})")
        ax.grid(True, which="major", alpha=0.25)
        ax.set_xlabel("samples")
    handles = [Line2D([], [], color=c_sig, lw=1.5, label=r"change over a decade, $\max|Q_t - Q_{t/10}|$"),
               Line2D([], [], color=c_q, lw=1.5, label=r"true table error $\|Q_t - Q^*\|_\infty$"),
               Line2D([], [], color=c_s0, lw=1.5, ls=(0, (4, 2)), label=r"true error at $s_0$"),
               Line2D([], [], color="black", marker="o", lw=0, label=f"rule {args.rule} stops (at true table error)"),
               Line2D([], [], color=PALETTE[6], ls=":", lw=1.0, label=r"threshold $\delta$")]
    fig.legend(handles=handles, ncol=5, loc="lower center", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(args.out, bbox_inches="tight", facecolor="white")
    fig.savefig(args.out.with_suffix(".png"), dpi=110, bbox_inches="tight", facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
