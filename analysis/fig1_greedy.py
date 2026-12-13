"""Copy of the paper's Figure 1 (fig:headline) with the greedy policy's true value.

Same panels, colours, line weights and V* rule as ``reproduce.ipynb`` cell 15 in
the artifact, with two changes:

* the solid QUASAR line is the learner's actual estimate max_a Q_t(i0, a), read
  from the saved checkpoints (the shipped curve was V* - |error|, which hides the
  overshoot on csma and pacman);
* a dashed line per QUASAR method is V^{pi_t}(i0) of the greedy policy, worst case
  over exact argmax ties (``V_pi_worst_i0`` in results/greedy_values.csv). It is
  drawn only for methods that greedy_values has been run on.

Staged PAC is drawn exactly as in the original, from the artifact CSVs.

``--quotient-runs CSV`` swaps a benchmark's QUASAR curves for reruns on its MEC
quotient: every ``<bench>__collapsed`` row of that greedy_values CSV replaces the
paper runs of ``<bench>`` (philosophers.3, whose end components the detector
missed), and the panel gets the dagger.

    python3 -m analysis.fig1_greedy --benchmarks pacman zeroconf csma
    python3 -m analysis.fig1_greedy --quotient-runs results/greedy_values_philosophers_collapsed.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.greedy_values import BENCHMARK_ORDER, DEFAULT_OUT, REPO_ROOT, load_model

ARTIFACT_ROOT = REPO_ROOT.parent / "quasar-artifact-anon"
PAPER_RESULTS = ARTIFACT_ROOT / "results" / "paper"
FIG_DIR = REPO_ROOT / "results" / "figures"
PANEL_FIGSIZE = (4.5, 11 / 3)  # one cell of the paper's 3x3 minipage grid
DAGGERED = {"pacman", "zeroconf", "csma"}  # trained on the MEC quotient
SWITCH_LS = (0, (6, 2, 1, 2))  # dash-dot: greedy value under the empirical switch rule
METHODS = [("quasar-br", "QUASAR-BR", "quasar_br"),
           ("quasar-naive", "QUASAR-NAIVE", "quasar_naive")]

sys.path.insert(0, str(ARTIFACT_ROOT))  # the paper's own plotstyle (SERIES_COLORS)
from plotstyle import SERIES_COLORS, serif_title, use_magazine_style  # noqa: E402


def _wide(per_seed: dict) -> pd.DataFrame:
    """{seed: Series indexed by samples} -> samples x seed. A seed that has stopped
    (wall clock or early stop) holds its final value, so the right edge of the
    mean still averages all seeds instead of whichever one ran longest."""
    return pd.concat(per_seed, axis=1).sort_index().ffill()


def true_max_q(manifest: pd.DataFrame, bench: str, algorithm: str) -> pd.DataFrame:
    """max_a Q_t(i0, a) at every checkpoint, straight from checkpoints.npz.
    ``manifest`` needs only benchmark, algorithm, seed and source_run_id."""
    per_seed = {}
    for c in manifest[(manifest.benchmark == bench) & (manifest.algorithm == algorithm)].itertuples():
        run_dir = REPO_ROOT / "runs" / c.source_run_id
        mdp_id = json.loads((run_dir / "config.json").read_text())["mdp"]["id"]
        s0 = load_model(REPO_ROOT / "mdps" / mdp_id).s0
        ck = np.load(run_dir / "checkpoints.npz")
        per_seed[c.seed] = pd.Series(np.nanmax(ck["Q"][:, s0, :], axis=1), index=ck["t"])
    return _wide(per_seed)


def greedy_value(gv: pd.DataFrame, bench: str, algorithm: str, col: str = "V_pi_worst_i0"):
    cell = gv[(gv.benchmark == bench) & (gv.algorithm == algorithm)]
    if cell.empty:
        return None
    return _wide({s: d.set_index("samples")[col] for s, d in cell.groupby("seed")})


def pac_stage_aggregate(bench: str):
    """Stage-aligned seed means of samples, L, U and (L+U)/2, as in the paper."""
    runs = [pd.read_csv(p) for p in sorted((PAPER_RESULTS / bench).glob("staged_pac_seed*.csv"))]
    if not runs:
        return None
    cat = pd.concat(runs, ignore_index=True)
    cat["midpoint"] = 0.5 * (cat["v_s0_lower"] + cat["v_s0_upper"])
    g = cat.groupby("stage")
    return (g["samples"].mean().values, g["v_s0_lower"].mean().values,
            g["v_s0_upper"].mean().values, g["midpoint"].mean().values)


def _quasar_lines(ax, bench, manifest, gv):
    for algorithm, label, key in METHODS:
        c = SERIES_COLORS[key]
        q = true_max_q(manifest, bench, algorithm)
        if q.empty:
            continue
        ax.fill_between(q.index, q.min(axis=1), q.max(axis=1), color=c, alpha=0.14, lw=0)
        ax.plot(q.index, q.mean(axis=1), color=c, lw=1.7, label=label)
        v = greedy_value(gv, bench, algorithm)
        if v is not None:
            ax.plot(v.index, v.mean(axis=1), color=c, lw=1.4, ls=(0, (4, 2)),
                    label=label + r" $V^{\pi_t}$")
        v = greedy_value(gv, bench, algorithm, "V_pi_switch_worst_i0")
        if v is not None:
            ax.plot(v.index, v.mean(axis=1), color=c, lw=1.2, ls=SWITCH_LS,
                    label=label + r" $V^{\pi_t}$ switch rule")


def _small_v_star_inset(ax, bench, manifest, gv, v_star):
    """V* ~ 2e-5 (zeroconf) is flat at 0 on the [0, 1] axis: repeat the QUASAR
    lines in a log-y inset so the estimate and the greedy value can be read."""
    ins = ax.inset_axes([0.42, 0.30, 0.54, 0.50])
    ins.set_facecolor("white")
    _quasar_lines(ins, bench, manifest, gv)
    ins.axhline(v_star, color=SERIES_COLORS["rule"], ls=":", lw=1.0)
    ins.set_xscale("log")
    ins.set_yscale("log")
    ins.set_xlim(1e5, None)
    ins.set_ylim(v_star / 100, v_star * 20)
    ins.grid(True, which="major", alpha=0.25)
    ins.tick_params(labelsize=7)
    ins.set_title("log scale", fontsize=7, loc="left")


def use_quotient_runs(manifest, gv, quotient):
    """Replace each ``<bench>__collapsed`` benchmark's paper runs and greedy values
    with the quotient reruns in ``quotient``; returns the daggered benchmarks."""
    quotient = quotient.assign(benchmark=quotient.benchmark.str.removesuffix("__collapsed"))
    benches = set(quotient.benchmark)
    runs = quotient[["benchmark", "algorithm", "seed", "source_run_id"]].drop_duplicates()
    manifest = pd.concat([manifest[~manifest.benchmark.isin(benches)], runs], ignore_index=True)
    gv = pd.concat([gv[~gv.benchmark.isin(benches)], quotient], ignore_index=True)
    return manifest, gv, benches


def draw_panel(ax, bench, manifest, gv, v_star, daggered=DAGGERED):
    _quasar_lines(ax, bench, manifest, gv)
    if v_star < 1e-2:
        _small_v_star_inset(ax, bench, manifest, gv, v_star)
    pac = pac_stage_aggregate(bench)
    if pac is not None:
        x, lower, upper, midpoint = pac
        c = SERIES_COLORS["staged_pac"]
        ax.fill_between(x, lower, upper, color=c, alpha=0.12, lw=0)
        ax.plot(x, upper, color=c, lw=0.9, ls=(0, (2, 1.5)), label="Staged PAC $[L,U]$")
        ax.plot(x, lower, color=c, lw=0.9, ls=(0, (2, 1.5)))
        ax.plot(x, midpoint, color=c, lw=1.7, label="Staged PAC midpoint")
    ax.axhline(v_star, color=SERIES_COLORS["rule"], ls=":", lw=1.0)
    ax.set_xscale("log")
    serif_title(ax, bench + (" †" if bench in daggered else ""))
    ax.grid(True, which="major", alpha=0.25)
    ax.set_xlabel("samples / updates")
    ax.set_ylabel(r"$V_t(s_0)$")


def legend_handles(gv):
    from matplotlib.lines import Line2D
    out = []
    for algorithm, label, key in METHODS:
        c = SERIES_COLORS[key]
        out.append(Line2D([], [], color=c, lw=1.7, label=label + r" max$_a\,Q_t$"))
        if (gv.algorithm == algorithm).any():
            out.append(Line2D([], [], color=c, lw=1.4, ls=(0, (4, 2)),
                              label=label + r" $V^{\pi_t}$ (worst tie)"))
            out.append(Line2D([], [], color=c, lw=1.2, ls=SWITCH_LS,
                              label=label + r" $V^{\pi_t}$ switch rule (worst tie)"))
    c = SERIES_COLORS["staged_pac"]
    out += [Line2D([], [], color=c, lw=1.7, label="Staged PAC midpoint"),
            Line2D([], [], color=c, lw=0.9, ls=(0, (2, 1.5)), label="Staged PAC $[L,U]$"),
            Line2D([], [], color=SERIES_COLORS["rule"], ls=":", lw=1.0, label=r"$V^*(s_0)$")]
    return out


def main(argv=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARK_ORDER)
    p.add_argument("--values", type=Path, default=DEFAULT_OUT)
    p.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    p.add_argument("--quotient-runs", type=Path,
                   help="greedy_values CSV of <bench>__collapsed reruns to draw instead of the paper runs")
    args = p.parse_args(argv)

    use_magazine_style()
    manifest = pd.read_csv(REPO_ROOT / "results" / "MANIFEST.csv", dtype={"seed": int})
    gv = pd.read_csv(args.values)
    daggered = set(DAGGERED)
    if args.quotient_runs:
        manifest, gv, benches = use_quotient_runs(manifest, gv, pd.read_csv(args.quotient_runs))
        daggered |= benches
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    v_star = {b: gv.loc[gv.benchmark == b, "V_star_i0"].iloc[0] for b in gv.benchmark.unique()}

    for bench in args.benchmarks:
        fig, ax = plt.subplots(figsize=PANEL_FIGSIZE, facecolor="white")
        ax.set_facecolor("white")
        draw_panel(ax, bench, manifest, gv, v_star[bench], daggered)
        fig.tight_layout()
        path = args.fig_dir / f"fig1_greedy_{bench.replace('.', '-')}.pdf"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("wrote", path)

    handles = legend_handles(gv)
    fig = plt.figure(figsize=(9.0, 0.6), facecolor="white")
    fig.legend(handles=handles, ncol=4, loc="center", frameon=False)
    path = args.fig_dir / "fig1_greedy_legend.pdf"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)

    # One-page preview of the requested panels with the shared legend underneath.
    n = len(args.benchmarks)
    ncols = min(n, 3)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(PANEL_FIGSIZE[0] * ncols, PANEL_FIGSIZE[1] * nrows + 0.8),
                             facecolor="white", squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, bench in zip(axes.flat, args.benchmarks):
        ax.set_facecolor("white")
        draw_panel(ax, bench, manifest, gv, v_star[bench], daggered)
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.8 / (PANEL_FIGSIZE[1] * nrows + 0.8) * 1.4, 1, 1))
    path = args.fig_dir / "fig1_greedy_preview.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    main()
