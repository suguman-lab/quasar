"""The reporting layer: the paper's figures and tables over ``results/``.

Every figure QUASAR reports has the same shape -- a 3x3 grid of benchmarks in
:data:`~quasar.models.benchmarks.FIGURE_ORDER`, log sample count on x, one series per
reported algorithm -- and every table is a fold of the same tidy frame that
:func:`quasar.paper.results.load_curves` returns. That shape lives here so the panel layout, colours
and cross-seed aggregation are exercised by one implementation.

Cross-seed aggregation (:func:`seed_band`) treats each seed's curve as the step
function it is: forward-filled onto the union sample grid, then masked past that
seed's own last checkpoint. A seed that stopped early therefore *leaves* the
band instead of being extrapolated across a decade of samples it never ran.

Colours come from :mod:`quasar.paper.plotstyle`; labels come from
:data:`quasar.runs.registry.REPORTED`, so a rename of an algorithm propagates here.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from quasar.paper.plotstyle import PALETTE, serif_title
from quasar.models.benchmarks import DAGGERED, FIGURE_ORDER, TABLE1_ORDER
from quasar.runs.registry import REPORTED

#: Draw order of the three reported algorithms, and their stable colours
#: (teal / ochre / brick from the editorial palette).
ALGO_ORDER: list[str] = list(REPORTED)
ALGO_COLORS: dict[str, str] = {
    "quasar-br": PALETTE[0],
    "quasar-naive": PALETTE[1],
    "staged-pac": PALETTE[2],
}

#: Log axes cannot show an exact zero. Errors are clipped here, one decade
#: below the 1e-12 sup-norm tolerance of the exact value iteration that produced
#: Q* -- everything at the floor is "zero to the resolution of the ground truth".
LOG_FLOOR = 1e-13

#: Convergence threshold on |V_t(s0) - V*(s0)| used by :func:`head_to_head`.
EPS = 1e-2


def panel_label(benchmark: str) -> str:
    """Benchmark name, daggered when QUASAR trains on its MEC quotient."""
    return f"{benchmark} †" if benchmark in DAGGERED else benchmark


def algo_label(key: str) -> str:
    """The paper's label for a reported algorithm, e.g. ``"Staged PAC"``."""
    return REPORTED[key].label


# --------------------------------------------------- the models on their own


def model_v_star_s0() -> dict[str, float]:
    """V*(s0) per benchmark, read from the exact ground truth built in ``models/built/``.

    The counterpart of :func:`quasar.paper.results.v_star_s0`, which reports what
    the *runs* recorded. Comparing the two checks that the published results
    were produced against the models this repository builds.
    """
    from quasar.models.mdp_io import load_ground_truth, load_mdp  # needs the env submodule
    from quasar.runs.paths import mdps_dir

    out = {}
    for name in TABLE1_ORDER:
        mdp, state_index, _actions = load_mdp(mdps_dir() / name)
        _q_star, v_star = load_ground_truth(mdps_dir() / name)
        out[name] = float(v_star[state_index.index(mdp.initial_state)])
    return out


def goal_depth(mdp) -> Optional[int]:
    """Fewest transitions from the initial state to a goal, ignoring probabilities."""
    from collections import defaultdict, deque

    pred = defaultdict(set)
    for (s, _a), dests in mdp.transition_probabilities.items():
        for s2 in dests:
            pred[s2].add(s)
    dist = {g: 0 for g in mdp.goal_states}
    queue = deque(mdp.goal_states)
    while queue:
        u = queue.popleft()
        for p in pred.get(u, ()):
            if p not in dist:
                dist[p] = dist[u] + 1
                queue.append(p)
    return dist.get(mdp.initial_state)


def benchmark_structure() -> pd.DataFrame:
    """Table 1: the nine benchmarks, plus the model QUASAR actually trains on.

    Structure only -- size, how deep the goal set sits, the optimal reachability
    probability, and whether Assumption 1 (no non-terminal end component) holds on
    the original model, as Storm's decomposition recorded it at build time.
    """
    import json

    from quasar.models.benchmarks import training_id
    from quasar.models.mdp_io import load_ground_truth, load_mdp
    from quasar.runs.paths import mdps_dir

    rows = []
    for name in TABLE1_ORDER:
        mdp, states, _actions = load_mdp(mdps_dir() / name)
        _q_star, v_star = load_ground_truth(mdps_dir() / name)
        built = json.loads((mdps_dir() / name / "config.json").read_text())
        trained = training_id(name)
        trained_mdp, _s, _a = load_mdp(mdps_dir() / trained)
        rows.append(
            {
                "MDP": panel_label(name),
                "|S|": len(mdp.states),
                "|A|": len({a for (_s, a) in mdp.state_action_pairs}),
                "|S x A|": len(mdp.state_action_pairs),
                "goals |T|": len(mdp.goal_states),
                "goal depth d(s0)": goal_depth(mdp),
                "V*(s0)": float(v_star[states.index(mdp.initial_state)]),
                "Assumption 1": "holds" if built["n_nonterminal_mecs"] == 0 else "violated",
                "QUASAR trains on": trained,
                "|S x A| trained on": len(trained_mdp.state_action_pairs),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------- aggregation


def seed_band(df: pd.DataFrame, column: str) -> Optional[pd.DataFrame]:
    """Cross-seed median of ``column`` with a min-max band.

    ``df`` is the slice of :func:`quasar.paper.results.load_curves` for one
    (benchmark, algorithm) cell. Returns columns ``x`` / ``median`` / ``lo`` /
    ``hi`` on the union of the seeds' sample grids, or ``None`` when no seed
    records ``column`` (staged PAC has no Q-table, so its ``q_error_max`` is
    empty).
    """
    series = []
    for seed, g in df.groupby("seed"):
        g = g.dropna(subset=[column]).drop_duplicates("samples", keep="last")
        if not g.empty:
            series.append(
                pd.Series(g[column].to_numpy(), index=g["samples"].to_numpy(), name=seed)
            )
    if not series:
        return None

    grid = np.unique(np.concatenate([s.index.to_numpy() for s in series]))
    wide = {}
    for s in series:
        filled = s.reindex(grid).ffill()
        filled[grid > s.index.max()] = np.nan  # do not extrapolate a stopped seed
        wide[s.name] = filled
    wide = pd.DataFrame(wide, index=grid)
    return pd.DataFrame(
        {
            "x": grid,
            "median": wide.median(axis=1).to_numpy(),
            "lo": wide.min(axis=1).to_numpy(),
            "hi": wide.max(axis=1).to_numpy(),
        }
    ).dropna()


def value_curves(curves: pd.DataFrame, v_star: Mapping[str, float]) -> pd.DataFrame:
    """Add a ``v_s0`` column: each learner's own estimate of V*(s0).

    Neither learner's estimate survives the export directly, but both can be
    recovered. Staged PAC reports the interval it certifies, so its estimate is
    the midpoint (L+U)/2. QUASAR reports only |V_t(s0) - V*(s0)|; its Q-values
    rise monotonically from 0 (Theorem 3), so V_t(s0) <= V*(s0) throughout and
    V*(s0) - error recovers it. Reconstructing staged PAC the same way would be
    wrong -- its midpoint sits *above* V*(s0) on the low-value benchmarks.
    """
    est = curves["v_s0_lower"].add(curves["v_s0_upper"]).div(2.0)
    below = curves["benchmark"].map(lambda b: v_star[b]).astype(float) - curves["v_error_s0"]
    return curves.assign(v_s0=est.fillna(below))


def samples_to_eps(samples, errors, eps: float = EPS) -> float:
    """First sample count from which ``errors <= eps`` holds to the end.

    A *sustained* crossing, not the first touch: a curve that dips under the
    threshold and comes back out has not converged. NaN when the run never
    settles below ``eps``.
    """
    below = np.asarray(errors, dtype=float) <= eps
    if below.size == 0 or not below[-1]:
        return float("nan")
    sustained = np.cumprod(below[::-1])[::-1].astype(bool)
    return float(np.asarray(samples)[sustained.argmax()])


# ------------------------------------------------------------------- figures


def _grid(figsize, xlabel: str, ylabel: str):
    """A 3x3 benchmark grid: ``(fig, {benchmark: ax})``, axes already labelled."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=figsize, constrained_layout=True)
    for ax, bench in zip(axes.flat, FIGURE_ORDER):
        serif_title(ax, panel_label(bench))
        ax.set_xscale("log")
        ax.grid(True, which="major", alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    return fig, dict(zip(FIGURE_ORDER, axes.flat))


def _grid_legend(fig, panels: Mapping[str, object], ncol: int = 4) -> None:
    """One de-duplicated legend above the grid, pooled over every panel.

    Series are drawn back-to-front (staged PAC first, QUASAR-BR last) so the
    protagonist is never hidden under a baseline that happens to coincide with
    it; the legend is re-sorted into :data:`ALGO_ORDER` regardless.
    """
    handles: dict[str, object] = {}
    for ax in panels.values():
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    ordered = [
        label
        for algo in ALGO_ORDER
        for label in handles
        if label.startswith(algo_label(algo))
    ]
    ordered += [label for label in handles if label not in ordered]
    fig.legend(
        [handles[label] for label in ordered], ordered, ncol=ncol,
        loc="outside upper center", frameon=False, fontsize=9,
    )


def convergence_grid(
    curves: pd.DataFrame,
    *,
    algorithms: Optional[Iterable[str]] = None,
    figsize=(13.5, 11.5),
):
    """Figure 1: |V_t(s0) - V*(s0)| vs samples, log-log, median + min-max band.

    Staged PAC additionally certifies an interval [L, U] containing V*(s0); its
    width is drawn dotted, so its *claimed* accuracy and its *actual* error are
    readable on the same axis.
    """
    algorithms = list(algorithms) if algorithms is not None else ALGO_ORDER
    fig, panels = _grid(figsize, "samples (env transitions)", r"$|V_t(s_0)-V^*(s_0)|$")

    for bench, ax in panels.items():
        for algo in reversed(algorithms):
            cell = curves[(curves["benchmark"] == bench) & (curves["algorithm"] == algo)]
            if cell.empty:
                continue
            colour = ALGO_COLORS[algo]
            band = seed_band(cell, "v_error_s0")
            if band is not None:
                ax.fill_between(
                    band["x"], band["lo"].clip(lower=LOG_FLOOR),
                    band["hi"].clip(lower=LOG_FLOOR),
                    color=colour, alpha=0.16, lw=0,
                )
                ax.plot(
                    band["x"], band["median"].clip(lower=LOG_FLOOR),
                    color=colour, lw=1.9, label=algo_label(algo),
                )
            if cell["v_s0_upper"].notna().any():
                width = cell.assign(width=cell["v_s0_upper"] - cell["v_s0_lower"])
                interval = seed_band(width, "width")
                if interval is not None:
                    ax.plot(
                        interval["x"], interval["median"].clip(lower=LOG_FLOOR),
                        color=colour, lw=1.0, ls=(0, (2, 1.5)),
                        label=f"{algo_label(algo)} interval width $U-L$",
                    )
        ax.set_yscale("log")

    _grid_legend(fig, panels)
    return fig


def per_seed_grid(
    curves: pd.DataFrame,
    column: str,
    *,
    ylabel: str,
    logy: bool = False,
    hline: Optional[Mapping[str, float]] = None,
    algorithms: Optional[Iterable[str]] = None,
    figsize=(13.5, 11.5),
):
    """Figures 2-3: one thin line per seed, coloured by algorithm.

    ``hline`` draws a per-panel reference rule -- pass ``{benchmark: V*(s0)}``
    alongside ``column="v_s0"``. An algorithm that does not record ``column``
    (staged PAC has no Q-table) simply does not appear.
    """
    algorithms = list(algorithms) if algorithms is not None else ALGO_ORDER
    fig, panels = _grid(figsize, "samples (env transitions)", ylabel)

    for bench, ax in panels.items():
        for algo in reversed(algorithms):
            cell = curves[(curves["benchmark"] == bench) & (curves["algorithm"] == algo)]
            cell = cell.dropna(subset=[column])
            if cell.empty:
                continue
            colour = ALGO_COLORS[algo]
            for i, (_seed, g) in enumerate(cell.groupby("seed")):
                g = g.sort_values("samples")
                y = g[column].to_numpy()
                if logy:
                    y = np.clip(y, LOG_FLOOR, None)
                ax.plot(
                    g["samples"], y, lw=1.0, alpha=0.75, color=colour,
                    label=algo_label(algo) if i == 0 else None,
                )
        if hline is not None:
            ax.axhline(hline[bench], color=PALETTE[6], ls=":", lw=1.0, alpha=0.9)
        if logy:
            ax.set_yscale("log")

    _grid_legend(fig, panels, ncol=3)
    return fig


# -------------------------------------------------------------------- tables


def head_to_head(
    curves: pd.DataFrame, manifest: pd.DataFrame, *, eps: float = EPS
) -> pd.DataFrame:
    """Table 2: one row per (benchmark, algorithm), folded over seeds.

    ``samples to eps`` is the median over the seeds that *reached* it (a median
    over all five would silently invent a value for a run that never converged);
    ``reached`` reports how many did. Wall-clock comes from the manifest, since
    staged PAC records no per-checkpoint wall time.
    """
    wall = manifest.groupby(["benchmark", "algorithm"], observed=True)["wallclock_s"].median()
    stops = manifest.groupby(["benchmark", "algorithm"], observed=True)["stop_reason"].agg(
        lambda s: ", ".join(f"{k}×{v}" for k, v in s.value_counts().items())
    )

    rows = []
    for bench in TABLE1_ORDER:
        for algo in ALGO_ORDER:
            cell = curves[(curves["benchmark"] == bench) & (curves["algorithm"] == algo)]
            if cell.empty:
                continue
            crossings, finals = [], []
            for _seed, g in cell.groupby("seed"):
                g = g.sort_values("samples")
                crossings.append(samples_to_eps(g["samples"], g["v_error_s0"], eps))
                finals.append(float(g["v_error_s0"].iloc[-1]))
            reached = [c for c in crossings if np.isfinite(c)]
            rows.append(
                {
                    "MDP": panel_label(bench),
                    "algorithm": algo_label(algo),
                    "seeds": cell["seed"].nunique(),
                    f"reached {eps:g}": f"{len(reached)}/{len(crossings)}",
                    f"median samples to {eps:g}": np.median(reached) if reached else np.nan,
                    "median final error": float(np.median(finals)),
                    "median wall-clock (s)": float(wall.get((bench, algo), np.nan)),
                    "stop reasons": stops.get((bench, algo), ""),
                }
            )
    return pd.DataFrame(rows)
