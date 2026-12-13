"""Read the published ``results/`` tree.

``results/`` is an *export*, not a copy of the raw run archive: one directory
per reported cell, written by ``scripts/export_results.py``.

    results/MANIFEST.csv                       one row per cell
    results/<benchmark>/<algorithm>_seed<n>/
        metrics.parquet    per-checkpoint measurements
        summary.json       the run's headline numbers
        config.json        the RunConfig that produced it

Because selection and supersession were resolved once at export time, reading a
cell here is a path join -- there is no index to rebuild, no grid to merge, and
no hash to resolve.

The two learners record different things, so :func:`load_curves` normalises them
onto one tidy frame:

===============  =========================  ==========================
unified column   QUASAR                     staged PAC
===============  =========================  ==========================
``samples``      ``t``                      ``total_samples``
``v_error_s0``   ``v_error_s0``             ``err_s0``
``q_error_max``  ``q_error_max``            (absent -- no Q-table)
``wall_s``       ``wall_s``                 (absent -- no per-checkpoint wall)
===============  =========================  ==========================

The PAC learner additionally reports interval bounds (``v_s0_lower`` /
``v_s0_upper``), which are carried through and are NaN for QUASAR rows.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from analysis.metrics import samples_to_converge
from quasar.benchmarks import TABLE1_ORDER
from quasar.registry import REPORTED

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Columns every row of :func:`load_curves` carries, in order.
CURVE_COLUMNS = [
    "benchmark", "algorithm", "seed",
    "samples", "v_error_s0", "q_error_max", "wall_s",
    "v_s0_lower", "v_s0_upper",
]

# Per-learner source column -> unified name. A source column that is absent
# simply yields NaN, which is the honest answer: the PAC learner has no Q-table
# and records no per-checkpoint wall clock.
_RENAMES = {
    "quasar": {"t": "samples"},
    "pac": {"total_samples": "samples", "err_s0": "v_error_s0"},
}


def results_dir() -> Path:
    """Root of the published results tree (``QUASAR_RESULTS_ROOT`` overrides)."""
    return Path(os.environ.get("QUASAR_RESULTS_ROOT", REPO_ROOT / "results"))


def cell_dir(benchmark: str, algorithm: str, seed: int) -> Path:
    """Directory holding one (benchmark, algorithm, seed) cell."""
    return results_dir() / benchmark / f"{algorithm}_seed{seed}"


def manifest() -> pd.DataFrame:
    """The export manifest: one row per cell, in Table 1 benchmark order."""
    df = pd.read_csv(results_dir() / "MANIFEST.csv")
    df["benchmark"] = pd.Categorical(df["benchmark"], TABLE1_ORDER, ordered=True)
    return df.sort_values(["benchmark", "algorithm", "seed"]).reset_index(drop=True)


def load_summary(benchmark: str, algorithm: str, seed: int) -> dict:
    """One cell's ``summary.json``."""
    with (cell_dir(benchmark, algorithm, seed) / "summary.json").open() as f:
        return json.load(f)


def load_metrics(benchmark: str, algorithm: str, seed: int) -> pd.DataFrame:
    """One cell's per-checkpoint measurements, normalised to :data:`CURVE_COLUMNS`.

    The stored parquet keeps each learner's own schema (and, for staged PAC, the
    pre-rename ``mdp_id`` / ``algorithm`` values it was recorded under). This is
    the one place that translates; nothing downstream should look at the raw
    column names.
    """
    raw = pd.read_parquet(cell_dir(benchmark, algorithm, seed) / "metrics.parquet")
    kind = "pac" if algorithm == "staged-pac" else "quasar"
    df = raw.rename(columns=_RENAMES[kind])
    # Identity comes from the path, never from the file's own stale fields.
    df["benchmark"] = benchmark
    df["algorithm"] = algorithm
    df["seed"] = seed
    # A metric this learner does not record becomes a float NaN column rather
    # than pd.NA, so concatenating QUASAR and PAC frames keeps a numeric dtype.
    for col in CURVE_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
    return df[CURVE_COLUMNS].sort_values("samples").reset_index(drop=True)


def v_star_s0() -> dict[str, float]:
    """V*(s0) per benchmark, as recorded by the runs themselves.

    The staged-PAC summaries carry ``v_star_s0`` (the baseline compares its
    interval against ground truth), so the published results are self-describing
    -- a reader can plot values rather than errors without rebuilding the models.

    This is a convenience, not the source of truth: ``ground_truth.value_iteration``
    computes V* exactly from the model, and a notebook that builds the benchmarks
    should prefer that and use this to *check* it.
    """
    out: dict[str, float] = {}
    for benchmark in TABLE1_ORDER:
        for seed in (0, 1, 2, 3, 4):
            if not cell_dir(benchmark, "staged-pac", seed).is_dir():
                continue
            value = load_summary(benchmark, "staged-pac", seed).get("v_star_s0")
            if value is not None:
                out[benchmark] = float(value)
                break
    return out


def load_curves(
    benchmarks: Optional[Iterable[str]] = None,
    algorithms: Optional[Iterable[str]] = None,
    seeds: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """Every requested cell as one tidy long frame (default: all 135).

    Cells absent from disk are skipped silently -- a caller that needs to know
    what exists should consult :func:`manifest`.
    """
    benchmarks = list(benchmarks) if benchmarks is not None else TABLE1_ORDER
    algorithms = list(algorithms) if algorithms is not None else list(REPORTED)
    seeds = list(seeds) if seeds is not None else sorted(manifest()["seed"].unique())

    frames = [
        load_metrics(b, a, s)
        for b in benchmarks
        for a in algorithms
        for s in seeds
        if cell_dir(b, a, s).is_dir()
    ]
    if not frames:
        return pd.DataFrame(columns=CURVE_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out["benchmark"] = pd.Categorical(out["benchmark"], TABLE1_ORDER, ordered=True)
    return out


def samples_to_eps(
    curves: pd.DataFrame,
    *,
    eps: float = 0.01,
    patience: int = 2,
    key: str = "v_error_s0",
) -> pd.DataFrame:
    """Per (benchmark, algorithm, seed): when ``key`` first *stays* below ``eps``.

    Threshold semantics are :func:`analysis.metrics.samples_to_converge`'s -- the
    reported sample count is the ONSET of the first run of ``patience``
    consecutive sub-``eps`` checkpoints, not its confirmation, so a lone dip
    below ``eps`` that bounces back does not count.

    One row per cell present in ``curves``. ``samples_to_eps`` is NaN when the
    run never sustained the threshold, i.e. is right-censored at ``budget`` (its
    final sample count) -- NaN rather than a sentinel so that ``median`` skips
    censored seeds and ``count`` counts the ones that reached.
    """
    rows = []
    for (benchmark, algorithm, seed), g in curves.groupby(
        ["benchmark", "algorithm", "seed"], observed=True
    ):
        g = g.sort_values("samples")
        onset = samples_to_converge(
            [{"t": t, key: v} for t, v in zip(g["samples"], g[key])],
            eps,
            patience=patience,
            key=key,
        )
        rows.append(
            {
                "benchmark": benchmark,
                "algorithm": algorithm,
                "seed": int(seed),
                "samples_to_eps": float("nan") if onset < 0 else float(onset),
                "budget": float(g["samples"].iloc[-1]),
                "final_error": float(g[key].iloc[-1]),
            }
        )
    out = pd.DataFrame(rows, columns=[
        "benchmark", "algorithm", "seed", "samples_to_eps", "budget", "final_error",
    ])
    out["benchmark"] = pd.Categorical(out["benchmark"], TABLE1_ORDER, ordered=True)
    return out.sort_values(["benchmark", "algorithm", "seed"]).reset_index(drop=True)


def threshold_summary(per_run: pd.DataFrame) -> pd.DataFrame:
    """Collapse :func:`samples_to_eps` over seeds, one row per (benchmark, algorithm).

    ``median_samples`` is the median over the seeds that *reached* the threshold
    (censored seeds are NaN and drop out), which is only meaningful next to
    ``seeds_reached`` -- a median of 1 seed out of 5 is not a convergence claim.
    """
    out = (
        per_run.groupby(["benchmark", "algorithm"], observed=True)
        .agg(
            seeds=("seed", "size"),
            seeds_reached=("samples_to_eps", "count"),
            median_samples=("samples_to_eps", "median"),
            median_budget=("budget", "median"),
            median_final_error=("final_error", "median"),
        )
        .reset_index()
    )
    return out.sort_values(["benchmark", "algorithm"]).reset_index(drop=True)
