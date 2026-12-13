"""Plotting helpers in :mod:`analysis.viz`.

These were part of the cross-algorithm comparison harness, whose run-assembly
half moved to the private lab repo. The aggregation helper is kept and tested
here because the notebooks depend on it; the frames it consumes are built
inline rather than through the harness's row constructor, so this test has no
dependency on the moved code.
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis.viz import REPORTED_COLORS, aggregate_curve


def _two_seed_curve() -> pd.DataFrame:
    """Two seeds on a shared checkpoint grid, with known per-index means."""
    rows = []
    for seed, errs in [(0, [0.4, 0.2]), (1, [0.6, 0.1])]:
        for index, err in enumerate(errs):
            rows.append(
                {
                    "algorithm": "quasar",
                    "mdp_id": "x",
                    "seed": seed,
                    "checkpoint_index": index,
                    "total_samples": (index + 1) * 100,
                    "err_s0": err,
                }
            )
    return pd.DataFrame(rows)


def test_aggregate_curve_keys_on_checkpoint_index():
    agg = aggregate_curve(_two_seed_curve(), "err_s0").sort_values("checkpoint_index")

    assert list(agg["checkpoint_index"]) == [0, 1]
    assert agg.iloc[0]["mean"] == pytest.approx(0.5)   # (0.4 + 0.6) / 2
    assert agg.iloc[1]["mean"] == pytest.approx(0.15)  # (0.2 + 0.1) / 2


def test_aggregate_curve_band_brackets_the_mean():
    agg = aggregate_curve(_two_seed_curve(), "err_s0")

    assert (agg["hi"] >= agg["mean"]).all()
    assert (agg["lo"] <= agg["mean"]).all()


def test_reported_colors_cover_every_reported_algorithm():
    """Every algorithm the paper reports must have a stable color assigned."""
    from quasar.registry import REPORTED

    assert set(REPORTED) <= set(REPORTED_COLORS)
