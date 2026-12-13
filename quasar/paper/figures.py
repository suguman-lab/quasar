"""Every figure of the paper, one PDF per panel, from ``results/main/`` and ``results/no_quotient/``.

    python -m quasar.paper.figures --out results/figures

Inputs (all committed): ``results/<benchmark>/<algorithm>_seed<k>/metrics.parquet`` and
``results/greedy_values.csv`` (written by ``quasar.evaluation.greedy_values`` from the Q-table
checkpoints; it holds both the estimate ``V_t(s0) = max_a Q_t(s0, a)`` and the exact
value ``V^{pi_t}(s0)`` of the greedy policy with lowest-index tie-breaking).

Figures written:

* ``fig_vt_s0_bounds_<b>.pdf``  main figure: seed mean and min-max band of V_t(s0) for
  both QUASAR variants, dashed V^{pi_t}(s0), and Staged PAC's bounds [L, U];
* ``fig_vt_i0_perseed_<b>.pdf`` and ``fig_qerr_backward_perseed_<b>.pdf``  one line per run;
* ``fig_plain_<b>.pdf``  QUASAR-BR on the three models with end components, no quotient;
* the shared legend strips.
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

from quasar.paper.plotstyle import PALETTE, serif_title, use_magazine_style  # noqa: E402
from quasar.models.benchmarks import DAGGERED, TABLE1_ORDER  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
COLORS = {"quasar-br": PALETTE[2], "quasar-naive": PALETTE[1], "staged-pac": PALETTE[0], "rule": PALETTE[6]}
LABELS = {"quasar-br": "QUASAR-BR", "quasar-naive": "QUASAR-NAIVE"}
PANEL = (4.5, 11 / 3)  # one cell of the paper's 3x3 grid
MAIN_PANEL = (4.5, 2.5)  # flatter cell for the main-text figure, which must fit the page limit
GREEDY_LS = (0, (4, 2))
PAC_LS = (0, (2, 1.5))
SMALL_V_STAR = 1e-2  # below this the [0, 1] axis shows nothing: draw the panel on a log axis


def wide(cell: pd.DataFrame, column: str) -> pd.DataFrame:
    """samples x seed. A seed that has stopped holds its last value, so the right
    edge of the mean still averages all seeds, not whichever ran longest."""
    return cell.pivot(index="samples", columns="seed", values=column).sort_index().ffill()


def cell(gv: pd.DataFrame, bench: str, algorithm: str) -> pd.DataFrame:
    return gv[(gv.benchmark == bench) & (gv.algorithm == algorithm)]


def title(bench: str, dagger: bool) -> str:
    return bench + (" †" if dagger else "")


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def new_panel(figsize=PANEL, **kwargs):
    fig, ax = plt.subplots(figsize=figsize, facecolor="white", **kwargs)
    ax.set_facecolor("white")
    return fig, ax


def finish(ax, name: str, ylabel: str) -> None:
    ax.set_xscale("log")
    serif_title(ax, name)
    ax.grid(True, which="major", alpha=0.25)
    ax.set_xlabel("samples / updates")
    ax.set_ylabel(ylabel)


# --- main figure --------------------------------------------------------------

def quasar_lines(ax, gv, bench, algorithms, log_floor=None) -> None:
    for algorithm in algorithms:
        c, runs = COLORS[algorithm], cell(gv, bench, algorithm)
        if runs.empty:
            continue
        v_t = wide(runs, "maxQ_i0")
        clip = (lambda v: np.maximum(v, log_floor)) if log_floor else (lambda v: v)
        ax.fill_between(v_t.index, clip(v_t.min(axis=1)), clip(v_t.max(axis=1)), color=c, alpha=0.14, lw=0)
        ax.plot(v_t.index, clip(v_t.mean(axis=1)), color=c, lw=1.7)
        v_pi = wide(runs, "V_pi_lowest_i0")
        ax.plot(v_pi.index, clip(v_pi.mean(axis=1)), color=c, lw=1.3, ls=GREEDY_LS)


def log_value_axis(ax, v_star: float) -> None:
    """Log value axis for a benchmark whose optimum is tiny. Zero cannot be drawn on
    a log axis, so values below the floor (the initial estimate 0, a lower bound of
    0) sit on the bottom edge."""
    ax.set_yscale("log")
    ax.set_ylim(v_star / 1e3, 2.0)
    ax.text(0.03, 0.06, "log scale; bottom edge = 0", transform=ax.transAxes, fontsize=8, color="0.35")


def floor(values, v_star: float, on: bool):
    return np.maximum(values, v_star / 1e3) if on else values


def pac_bounds(results: Path, manifest: pd.DataFrame, bench: str):
    """Checkpoint-aligned seed means of samples, L, U and the midpoint."""
    runs = []
    for r in manifest[(manifest.benchmark == bench) & (manifest.algorithm == "staged-pac")].itertuples():
        runs.append(pd.read_parquet(results / bench / f"staged-pac_seed{r.seed}" / "metrics.parquet"))
    if not runs:
        return None
    cat = pd.concat(runs, ignore_index=True)
    cat["midpoint"] = 0.5 * (cat["v_s0_lower"] + cat["v_s0_upper"])
    g = cat.groupby("checkpoint_index")
    return (g["total_samples"].mean().values, g["v_s0_lower"].mean().values,
            g["v_s0_upper"].mean().values, g["midpoint"].mean().values)


def main_figure(results: Path, out: Path) -> None:
    manifest = pd.read_csv(results / "MANIFEST.csv")
    gv = pd.read_csv(results / "greedy_values.csv")
    for bench in TABLE1_ORDER:
        v_star = float(cell(gv, bench, "quasar-br")["V_star_i0"].iloc[0])
        small = v_star < SMALL_V_STAR
        fig, ax = new_panel(MAIN_PANEL)
        quasar_lines(ax, gv, bench, LABELS, v_star / 1e3 if small else None)
        pac = pac_bounds(results, manifest, bench)
        if pac is not None:
            x, lower, upper, midpoint = (pac[0], *(floor(v, v_star, small) for v in pac[1:]))
            c = COLORS["staged-pac"]
            ax.fill_between(x, lower, upper, color=c, alpha=0.12, lw=0)
            ax.plot(x, upper, color=c, lw=0.9, ls=PAC_LS)
            ax.plot(x, lower, color=c, lw=0.9, ls=PAC_LS)
            ax.plot(x, midpoint, color=c, lw=1.7)
        ax.axhline(v_star, color=COLORS["rule"], ls=":", lw=1.0)
        finish(ax, title(bench, bench in DAGGERED), r"$V_t(s_0)$")
        if small:
            log_value_axis(ax, v_star)
        fig.tight_layout()
        save(fig, out / f"fig_vt_s0_bounds_{bench.replace('.', '-')}.pdf")

    entries = []
    for a, label in LABELS.items():
        entries.append(Line2D([], [], color=COLORS[a], lw=1.7, label=label + r" $V_t$"))
        entries.append(Line2D([], [], color=COLORS[a], lw=1.3, ls=GREEDY_LS, label=label + r" $V^{\pi_t}$"))
    c = COLORS["staged-pac"]
    entries += [Line2D([], [], color=c, lw=1.7, label="Staged PAC midpoint"),
                Line2D([], [], color=c, lw=0.9, ls=PAC_LS, label="Staged PAC $[L,U]$"),
                Line2D([], [], color=COLORS["rule"], ls=":", lw=1.0, label=r"$V^*(s_0)$")]
    legend(entries, 11.5, out / "fig_vt_s0_bounds_legend.pdf")


def legend(entries, width: float, path: Path) -> None:
    fig = plt.figure(figsize=(width, 0.35), facecolor="white")
    fig.legend(handles=entries, ncol=len(entries), loc="center", frameon=False)
    save(fig, path)


# --- per-seed grids -------------------------------------------------------------

def format_wall(seconds, _pos=None) -> str:
    if seconds < 1:
        return f"{seconds * 1e3:.0f}ms" if seconds >= 1e-3 else f"{seconds:.1e}s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.0f}h"


def add_wall_axis(ax, runs: pd.DataFrame) -> None:
    """Top wall-time axis aligned to the samples axis by the median QUASAR-BR rate."""
    last = runs.sort_values("samples").groupby("seed").tail(1)
    rate = float(np.median(last["samples"] / last["wall_s"].clip(lower=1e-9)))
    top = ax.twiny()
    top.set_xscale(ax.get_xscale())
    lo, hi = ax.get_xlim()
    top.set_xlim(lo / rate, hi / rate)
    top.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(format_wall))
    top.tick_params(axis="x", labelsize=7, pad=1)
    top.grid(False)


def per_seed(results: Path, out: Path) -> None:
    gv = pd.read_csv(results / "greedy_values.csv")
    for column, ylabel, stem, logy in (
        ("maxQ_i0", r"$V_t(s_0)$", "fig_vt_i0_perseed", False),
        ("q_error_max", r"$\|Q_t - Q^*\|_\infty$", "fig_qerr_backward_perseed", True),
    ):
        for bench in TABLE1_ORDER:
            fig, ax = new_panel(constrained_layout=True)
            for algorithm in LABELS:
                for _seed, run in cell(gv, bench, algorithm).groupby("seed"):
                    y = run[column].to_numpy()
                    ax.plot(run["samples"], np.clip(y, 1e-16, None) if logy else y,
                            lw=0.9, alpha=0.6, color=COLORS[algorithm])
            if logy:
                ax.set_yscale("log")
            else:
                ax.axhline(float(gv[gv.benchmark == bench]["V_star_i0"].iloc[0]),
                           color=COLORS["rule"], ls=":", lw=1.0, alpha=0.9)
            finish(ax, title(bench, bench in DAGGERED), ylabel)
            add_wall_axis(ax, cell(gv, bench, "quasar-br"))
            save(fig, out / f"{stem}_{bench.replace('.', '-')}.pdf")
    variants = [Line2D([], [], color=COLORS["quasar-br"], lw=1.7, label="QUASAR-BR (backward · 1/N)"),
                Line2D([], [], color=COLORS["quasar-naive"], lw=1.7, label="QUASAR-NAIVE (forward · 1/N)")]
    rule = Line2D([], [], color=COLORS["rule"], ls=":", lw=1.0, label=r"$V^*(s_0)$")
    legend(variants + [rule], 7.0, out / "fig_perseed_legend.pdf")
    legend(variants, 5.5, out / "fig_perseed_qerr_legend.pdf")


# --- no quotient ------------------------------------------------------------------

def plain(results_no_quotient: Path, out: Path) -> None:
    gv = pd.read_csv(results_no_quotient / "greedy_values.csv")
    for bench in DAGGERED:
        runs = cell(gv, bench, "quasar-br")
        v_star = float(runs["V_star_i0"].iloc[0])
        small = v_star < SMALL_V_STAR
        fig, ax = new_panel()
        quasar_lines(ax, gv, bench, ["quasar-br"], v_star / 1e3 if small else None)
        ax.axhline(v_star, color=COLORS["rule"], ls=":", lw=1.0)
        ax.set_ylim(-0.05, 1.05)
        finish(ax, bench + " (no quotient)", r"$V_t(s_0)$")
        if small:
            log_value_axis(ax, v_star)
        fig.tight_layout()
        save(fig, out / f"fig_plain_{bench.replace('.', '-')}.pdf")
    c = COLORS["quasar-br"]
    legend([Line2D([], [], color=c, lw=1.7, label=r"QUASAR-BR $V_t$"),
            Line2D([], [], color=c, lw=1.3, ls=GREEDY_LS, label=r"QUASAR-BR $V^{\pi_t}$"),
            Line2D([], [], color=COLORS["rule"], ls=":", lw=1.0, label=r"$V^*(s_0)$")],
           5.5, out / "fig_plain_legend.pdf")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "main")
    p.add_argument("--results-no-quotient", type=Path, default=REPO_ROOT / "results" / "no_quotient")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "figures")
    args = p.parse_args(argv)
    use_magazine_style()
    args.out.mkdir(parents=True, exist_ok=True)
    main_figure(args.results, args.out)
    per_seed(args.results, args.out)
    plain(args.results_no_quotient, args.out)


if __name__ == "__main__":
    main()
