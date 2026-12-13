"""Regenerate the paper's figures and head-to-head table from ``results/``.

    python scripts/reproduce_paper.py            # writes results/figures/ and prints Table 1

Reads only the committed measurements under ``results/`` and the committed models under
``models/built/``; runs no learner. Steps:

  1. the benchmark structure (sizes, goal depth, V*(s0), end components);
  2. a cross-check that V*(s0) from the models equals what every run recorded;
  3. the inventory of runs and how each one stopped;
  4. every figure panel of the paper (main figure, per-seed grids, runs without the quotient);
  5. Table 1 (final error and samples to a sustained error below 1e-2).

To produce new measurements instead, see ``scripts/quickstart.py`` for one run and
``quasar/runs/runner.py`` for the run format.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from quasar.paper import figures, report  # noqa: E402
from quasar.paper.plotstyle import use_magazine_style  # noqa: E402
from quasar.paper.results import load_curves, manifest, v_star_s0  # noqa: E402

FIG_DIR = REPO_ROOT / "results" / "figures"
TOL = 1e-9


def _show(title: str, df: pd.DataFrame) -> None:
    print(f"\n== {title} ==")
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.max_columns", None):
        print(df.to_string(index=False))


def main() -> int:
    use_magazine_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _show("Benchmarks", report.benchmark_structure())

    from_model, recorded = report.model_v_star_s0(), v_star_s0()
    cross = pd.DataFrame({"model": from_model, "runs": recorded})
    worst = (cross["model"] - cross["runs"]).abs().max()
    assert worst < TOL, f"V*(s0) from the models and from the runs differ by {worst:.3e}"
    print(f"\nV*(s0): models and runs agree on {len(cross)} benchmarks (worst difference {worst:.1e})")

    man = manifest()
    print(f"\n{len(man)} runs = {man['benchmark'].nunique()} benchmarks x "
          f"{man['algorithm'].nunique()} algorithms x {man['seed'].nunique()} seeds")
    _show("How the runs stopped", pd.crosstab(man["algorithm"], man["stop_reason"]).reset_index())

    curves = load_curves()
    figures.main([])  # every panel of the paper's figures -> results/figures/

    _show("Table 1: head to head", report.head_to_head(curves, man))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
