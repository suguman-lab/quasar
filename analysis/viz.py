"""Plotting + aggregation helpers for the head-to-head comparison notebook.

Thin-notebook convention (mirrors ``analysis/inspector.py``): the generated
notebook calls these; the reusable logic and the cross-seed aggregation live
here so they are importable and unit-testable.

Cross-seed aggregation keys on ``checkpoint_index`` -- QUASAR seeds share a
deterministic log-spaced checkpoint grid, but the PAC learner seeds land at slightly
different ``total_samples`` per iteration, so aggregating on raw samples would
misalign them. We aggregate err/value by ``checkpoint_index`` and report the
mean ``total_samples`` as the x-position.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from analysis.plotstyle import PALETTE, serif_title, use_magazine_style

COMPARISON_DIR = Path(__file__).resolve().parent

#: Stable per-algorithm colors drawn from the editorial palette (slate / brick).
ALGO_COLORS = {"quasar": PALETTE[3], "pac": PALETTE[2]}
ALGO_ORDER = ["quasar", "pac"]

#: Stable colors for the three configurations of :data:`quasar.registry.REPORTED`
#: (teal / brick / slate), so every figure drawn off the published ``results/``
#: tree names the same algorithm with the same colour.
REPORTED_COLORS = {
    "quasar-br": PALETTE[0],
    "quasar-naive": PALETTE[2],
    "staged-pac": PALETTE[3],
}


# --------------------------------------------------------------------------- IO

def list_comparisons() -> list[str]:
    """mdp_ids that have a written ``unified.parquet`` under comparison/."""
    return sorted(
        p.parent.name
        for p in COMPARISON_DIR.glob("*/unified.parquet")
    )


def _normalize_algorithm(df: pd.DataFrame) -> pd.DataFrame:
    """Tables assembled before the ADR 0007 rename carry the legacy series
    value ``"amogh"``; map it to ``"pac"`` so every consumer sees one name."""
    if "algorithm" in df.columns:
        df["algorithm"] = df["algorithm"].replace({"amogh": "pac"})
    return df


def load_unified(mdp_id: str) -> pd.DataFrame:
    return _normalize_algorithm(
        pd.read_parquet(COMPARISON_DIR / mdp_id / "unified.parquet")
    )


def load_run_summary(mdp_id: str) -> pd.DataFrame:
    return _normalize_algorithm(
        pd.read_parquet(COMPARISON_DIR / mdp_id / "run_summary.parquet")
    )


def v_star_s0(df: pd.DataFrame) -> float:
    return float(df["v_star_s0"].iloc[0])


# -------------------------------------------------------------------- aggregate

def aggregate_curve(
    df: pd.DataFrame, value: str = "err_s0", *, group_col: str = "algorithm",
    x_col: str = "total_samples",
) -> pd.DataFrame:
    """Per (``group_col``, checkpoint_index): mean x and mean/std of ``value``.

    ``group_col`` is the series axis -- ``"algorithm"`` for the quasar-vs-pac
    comparison (default), but any column (e.g. ``"behavior"`` for a uniform-vs-
    eps_greedy A/B) works. Cross-seed aggregation keys on ``checkpoint_index``
    because seeds share a deterministic log-spaced checkpoint grid but land at
    slightly different x per checkpoint.

    ``x_col`` is the horizontal axis to average per checkpoint -- ``"total_samples"``
    by default, or ``"wall_s"`` to plot the same curve against wall-clock time.

    Returns columns: ``group_col``, checkpoint_index, x (mean ``x_col``),
    mean, std, lo (mean-std), hi (mean+std).
    """
    g = df.groupby([group_col, "checkpoint_index"])
    out = g.agg(
        x=(x_col, "mean"),
        mean=(value, "mean"),
        std=(value, "std"),
    ).reset_index()
    out["std"] = out["std"].fillna(0.0)
    out["lo"] = out["mean"] - out["std"]
    out["hi"] = out["mean"] + out["std"]
    return out


def final_checkpoint_table(df: pd.DataFrame) -> pd.DataFrame:
    """Last checkpoint per (algorithm, seed): the at-a-glance numeric summary."""
    finals = (
        df.sort_values("total_samples").groupby(["algorithm", "seed"]).tail(1)
    )
    cols = ["algorithm", "seed", "total_samples", "v_s0_est", "err_s0"]
    return finals[cols].sort_values(["algorithm", "seed"]).reset_index(drop=True)


# ----------------------------------------------------------------------- plots

def _seed_mask(df: pd.DataFrame, seeds: Optional[Iterable[int]]) -> pd.DataFrame:
    if seeds is None:
        return df
    return df[df["seed"].isin(list(seeds))]


def _resolve_order(df: pd.DataFrame, group_col: str, order) -> list:
    """Series draw-order: explicit ``order``, else ALGO_ORDER for algorithm, else sorted."""
    if order is not None:
        return [k for k in order if k in set(df[group_col].unique())]
    if group_col == "algorithm":
        present = set(df["algorithm"].unique())
        ranked = [a for a in ALGO_ORDER if a in present]
        return ranked + sorted(present - set(ranked))
    return sorted(df[group_col].dropna().unique())


def _resolve_colors(order: list, colors, group_col: str) -> dict:
    """Per-series colors: explicit ``colors``, else ALGO_COLORS, else cycle PALETTE."""
    if colors is not None:
        return {k: colors[k] for k in order}
    base = ALGO_COLORS if group_col == "algorithm" else {}
    return {k: base.get(k, PALETTE[i % len(PALETTE)]) for i, k in enumerate(order)}


def plot_err_vs_samples(
    df: pd.DataFrame,
    *,
    seeds: Optional[Iterable[int]] = None,
    logx: bool = True,
    logy: bool = True,
    show_seeds: bool = False,
    ax=None,
    group_col: str = "algorithm",
    order: Optional[Iterable] = None,
    colors: Optional[dict] = None,
    labels: Optional[dict] = None,
    value: str = "err_s0",
    x_col: str = "total_samples",
    xlabel: str = "total samples (env transitions)",
    title: str = "s0 reachability error vs samples",
    ylabel: str = "err_s0 = |V(s0) - V*(s0)|",
):
    """``value`` vs ``x_col``, one mean +/- std band per series.

    Series are the distinct values of ``group_col`` (default ``"algorithm"`` ->
    quasar vs pac; pass ``group_col="behavior"`` for a uniform-vs-eps_greedy
    A/B). ``order`` / ``colors`` / ``labels`` override the draw order, per-series
    color, and legend text; defaults fall back to ALGO_ORDER/ALGO_COLORS so the
    head-to-head comparison notebook is unchanged.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _fig, ax = plt.subplots(figsize=(8, 5))
    sub = _seed_mask(df, seeds)
    order = _resolve_order(sub, group_col, order)
    colors = _resolve_colors(order, colors, group_col)
    labels = labels or {}

    for key in order:
        a = sub[sub[group_col] == key]
        if a.empty:
            continue
        c = colors[key]
        if show_seeds:
            for _seed, g in a.groupby("seed"):
                g = g.sort_values(x_col)
                ax.plot(g[x_col], g[value], color=c, alpha=0.35, lw=1.0)
        agg = aggregate_curve(a, value, group_col=group_col, x_col=x_col).sort_values("x")
        marker = "o" if (group_col == "algorithm" and key == "pac") else None
        ax.plot(agg["x"], agg["mean"], color=c, lw=2.0,
                marker=marker, ms=3, label=labels.get(key, key))
        ax.fill_between(agg["x"], agg["lo"].clip(lower=1e-12), agg["hi"],
                        color=c, alpha=0.15, lw=0)

    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    serif_title(ax, title)
    return ax


def plot_seed_curves(
    df: pd.DataFrame,
    *,
    value: str = "v_error_s0",
    x_col: str = "samples",
    group_col: str = "algorithm",
    seeds: Optional[Iterable[int]] = None,
    order: Optional[Iterable] = None,
    colors: Optional[dict] = None,
    labels: Optional[dict] = None,
    ax=None,
    logx: bool = True,
    logy: bool = True,
    show_seeds: bool = True,
    floor: float = 1e-12,
    legend: bool = True,
    xlabel: str = "samples (env transitions)",
    ylabel: str = "|V(s0) - V*(s0)|",
    title: Optional[str] = None,
):
    """``value`` vs ``x_col``: a thin line per seed, plus the bold cross-seed median.

    The companion of :func:`plot_err_vs_samples` for frames that carry no
    ``checkpoint_index`` -- notably the tidy frame from
    :func:`analysis.results.load_curves`. Seeds are aligned on ``x_col`` itself,
    which is sound for QUASAR because its checkpoint grid is deterministic and
    log-spaced: seeds share a prefix and differ only in where they stopped.

    A seed that stopped early is carried forward at its last value rather than
    dropped, so the median does not jump upward at the moment a *converged* seed
    leaves the pool. On a log y-axis exact zeros would be undrawable, so values
    are clipped up to ``floor`` -- the bottom of the panel means "0, or below
    ``floor``".
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _fig, ax = plt.subplots(figsize=(8, 5))
    sub = _seed_mask(df, seeds)
    order = _resolve_order(sub, group_col, order)
    colors = _resolve_colors(order, colors, group_col)
    labels = labels or {}
    clip = (lambda v: np.clip(v, floor, None)) if logy else (lambda v: v)

    for key in order:
        a = sub[sub[group_col] == key]
        if a.empty:
            continue
        c = colors[key]
        if show_seeds:
            for _seed, g in a.groupby("seed"):
                g = g.sort_values(x_col)
                ax.plot(g[x_col], clip(g[value].to_numpy()),
                        color=c, lw=0.8, alpha=0.35)
        wide = a.pivot_table(
            index=x_col, columns="seed", values=value, aggfunc="last"
        ).sort_index().ffill()
        med = wide.median(axis=1)
        ax.plot(med.index, clip(med.to_numpy()), color=c, lw=2.0,
                label=labels.get(key, str(key)))

    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend()
    if title is not None:
        serif_title(ax, title)
    return ax


def plot_value_trajectory(
    df: pd.DataFrame,
    *,
    seeds: Optional[Iterable[int]] = None,
    logx: bool = True,
    ax=None,
    group_col: str = "algorithm",
    order: Optional[Iterable] = None,
    colors: Optional[dict] = None,
    labels: Optional[dict] = None,
    band: str = "bounds",
    title: str = "Approach to the true reachability value",
):
    """V(s0) estimate vs samples, with V*(s0) as a dashed reference.

    ``band`` controls the shaded region per series:
      - ``"bounds"`` (default, algorithm comparison): the epistemic [L, U]
        interval (``v_s0_lower``/``v_s0_upper``). QUASAR is a point estimate
        (L==U==est) so it renders as a bare line; the PAC learner shows its [L, U] band.
      - ``"std"``: the cross-seed mean +/- std of ``v_s0_est`` -- use this for a
        within-QUASAR A/B (e.g. uniform vs eps_greedy) where every series is a
        point estimate and the shadow should be seed variability, not bounds.

    ``group_col`` / ``order`` / ``colors`` / ``labels`` work as in
    :func:`plot_err_vs_samples`.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _fig, ax = plt.subplots(figsize=(8, 5))
    sub = _seed_mask(df, seeds)
    vstar = v_star_s0(df)
    order = _resolve_order(sub, group_col, order)
    colors = _resolve_colors(order, colors, group_col)
    labels = labels or {}

    for key in order:
        a = sub[sub[group_col] == key]
        if a.empty:
            continue
        c = colors[key]
        mid = aggregate_curve(a, "v_s0_est", group_col=group_col).sort_values("x")
        if band == "std":
            ax.plot(mid["x"], mid["mean"], color=c, lw=2.0,
                    label=labels.get(key, key))
            ax.fill_between(mid["x"], mid["lo"], mid["hi"], color=c, alpha=0.15, lw=0)
        else:  # "bounds": shade the [L, U] interval; point estimates draw a bare line
            lo = aggregate_curve(a, "v_s0_lower", group_col=group_col).sort_values("x")
            hi = aggregate_curve(a, "v_s0_upper", group_col=group_col).sort_values("x")
            has_band = bool(((hi["mean"] - lo["mean"]).abs() > 1e-12).any())
            marker = "o" if (group_col == "algorithm" and key == "pac") else None
            ax.plot(mid["x"], mid["mean"], color=c, lw=2.0, marker=marker, ms=3,
                    label=labels.get(key, key))
            if has_band:
                ax.fill_between(lo["x"], lo["mean"], hi["mean"], color=c,
                                alpha=0.18, lw=0)

    ax.axhline(vstar, color="#3A3A3A", ls="--", lw=1.0, alpha=0.8,
               label=f"V*(s0) = {vstar:.3f}")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel("total samples (env transitions)")
    ax.set_ylabel("V(s0) estimate")
    ax.legend()
    serif_title(ax, title)
    return ax


def plot_extra(df: pd.DataFrame, which: str, *, seeds: Optional[Iterable[int]] = None, ax=None):
    """Algorithm-specific extra vs samples.

    ``which`` in {"coverage" (QUASAR), "n_states_discovered" (the PAC learner)}.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _fig, ax = plt.subplots(figsize=(8, 5))
    algo = "quasar" if which == "coverage" else "pac"
    sub = _seed_mask(df[df["algorithm"] == algo], seeds)
    c = ALGO_COLORS[algo]
    for _seed, g in sub.groupby("seed"):
        g = g.sort_values("total_samples")
        ax.plot(g["total_samples"], g[which], color=c, alpha=0.4, lw=1.0)
    agg = aggregate_curve(sub, which).sort_values("x")
    ax.plot(agg["x"], agg["mean"], color=c, lw=2.0, marker="o", ms=3, label=f"{algo} {which}")
    ax.set_xscale("log")
    ax.set_xlabel("total samples (env transitions)")
    ax.set_ylabel(which)
    ax.legend()
    serif_title(ax, f"{algo}: {which.replace('_', ' ')} vs samples")
    return ax


# ------------------------------------------------------------------- resources

#: Human labels for the resource columns shown as bar charts.
RESOURCE_METRICS = {
    "wall_clock_s": "wall-clock (s)",
    "peak_rss_mb": "peak RSS (MB)",
    "throughput_samp_per_s": "throughput (samples/s)",
    "samples_to_0.01": "samples to err<0.01",
}


def plot_resource_bars(summary_df: pd.DataFrame, metric: str, *, ax=None):
    """Grouped bar of a resource metric per algorithm (mean +/- std across seeds)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _fig, ax = plt.subplots(figsize=(6, 4.5))
    vals = summary_df.copy()
    vals[metric] = vals[metric].replace(-1, np.nan)  # NEVER_REACHED sentinel
    stats = vals.groupby("algorithm")[metric].agg(["mean", "std"]).reindex(ALGO_ORDER).dropna(how="all")
    colors = [ALGO_COLORS[a] for a in stats.index]
    ax.bar(stats.index, stats["mean"], yerr=stats["std"].fillna(0.0),
           color=colors, width=0.55, capsize=4)
    ax.set_ylabel(RESOURCE_METRICS.get(metric, metric))
    serif_title(ax, RESOURCE_METRICS.get(metric, metric))
    return ax


def scorecard_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate resource scorecard: mean +/- std per algorithm, formatted.

    Returns a tidy DataFrame indexed by algorithm with 'mean +/- std' strings,
    so the raw cost and normalized columns read side by side.
    """
    metrics = [
        "wall_clock_s", "peak_rss_mb", "throughput_samp_per_s",
        "total_samples", "final_err_s0",
        "samples_to_0.1", "samples_to_0.01",
        "time_to_0.1", "time_to_0.01",
    ]
    df = summary_df.copy()
    for m in ("samples_to_0.1", "samples_to_0.01"):
        df[m] = df[m].replace(-1, np.nan)
    rows = {}
    for algo, g in df.groupby("algorithm"):
        row = {}
        for m in metrics:
            mu, sd = g[m].mean(), g[m].std()
            if np.isnan(mu):
                row[RESOURCE_METRICS.get(m, m)] = "n/a"
            elif np.isnan(sd):
                row[RESOURCE_METRICS.get(m, m)] = f"{mu:.3g}"
            else:
                row[RESOURCE_METRICS.get(m, m)] = f"{mu:.3g} ± {sd:.2g}"
        rows[algo] = row
    return pd.DataFrame(rows).T.reindex([a for a in ALGO_ORDER if a in rows])


# ---------------------------------------------------------------- value front


def plot_front_profile(
    profile: pd.DataFrame,
    *,
    ax=None,
    checkpoints: Optional[Iterable[int]] = None,
    value: str = "v_err_median",
    title: str = "value front: error vs goal depth",
    cmap_name: str = "viridis",
):
    """Error-vs-depth profile lines, one per selected checkpoint (darker = later).

    ``profile`` comes from :func:`analysis.value_front.front_profile`. By default
    six log-spaced checkpoints are drawn. Lower curves = more propagated.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if ax is None:
        _fig, ax = plt.subplots(figsize=(8, 4.5))
    ts = np.sort(profile["t"].unique())
    if checkpoints is None:
        idx = np.unique(np.geomspace(1, len(ts), min(6, len(ts))).astype(int) - 1)
        checkpoints = ts[idx]
    cmap = plt.get_cmap(cmap_name)
    for i, t_val in enumerate(checkpoints):
        g = profile[profile["t"] == t_val].sort_values("depth")
        ax.plot(
            g["depth"], g[value],
            color=cmap(0.15 + 0.75 * i / max(1, len(list(checkpoints)) - 1)),
            lw=1.8, label=f"t={int(t_val):,}",
        )
    ax.set_xlabel("goal depth (BFS hops to T)")
    ax.set_ylabel("|V_t - V*|  (median over states at depth)")
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=8)
    serif_title(ax, title)
    return ax


def plot_scaling_law(
    per_run: pd.DataFrame,
    *,
    ax=None,
    group_col: str = "cell",
    x_col: str = "depth",
    y_col: str = "samples_to_eps",
    budget_col: str = "budget",
    order: Optional[Iterable] = None,
    colors: Optional[dict] = None,
    labels: Optional[dict] = None,
    linestyles: Optional[dict] = None,
    legend: bool = True,
    title: str = "samples to err<eps vs goal depth",
):
    """Median samples-to-threshold vs depth (log-log), one series per cell.

    ``per_run`` has one row per run with ``y_col`` NaN when right-censored;
    censored cells are drawn as upward open triangles at the run budget --
    "at least this much" -- so a frozen cell is visibly a bound, not a point.

    ``linestyles`` maps a series to its line style (default solid). Two cells
    that coincide exactly would otherwise hide each other; drawing the later one
    dashed makes the coincidence visible instead of merely claimed.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if ax is None:
        _fig, ax = plt.subplots(figsize=(8, 5))
    order = _resolve_order(per_run, group_col, order)
    cmap = _resolve_colors(order, colors, group_col)
    labels = labels or {}
    linestyles = linestyles or {}
    for key in order:
        g = per_run[per_run[group_col] == key]
        med = g.groupby(x_col)[y_col].median()
        ok = med.dropna()
        ax.plot(ok.index, ok.values, marker="o", ls=linestyles.get(key, "-"),
                lw=1.8, color=cmap[key], label=labels.get(key, str(key)))
        cens = g[g[y_col].isna()].groupby(x_col)[budget_col].median()
        if len(cens):
            ax.plot(cens.index, cens.values, "^", mfc="none", ms=9, ls="none",
                    color=cmap[key])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("goal depth d")
    ax.set_ylabel("median samples to convergence (^ = censored at budget)")
    if legend:
        ax.legend(fontsize=8)
    serif_title(ax, title)
    return ax
