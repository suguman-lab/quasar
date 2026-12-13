"""Metric definitions live in exactly one place.

The keystone test runs a config end-to-end through the runner, then recomputes
the metrics from the on-disk checkpoints via the post-hoc path
(quasar.evaluation.metrics.load_and_compute) and asserts they are identical. This is the
guarantee that collapsing the two former metric implementations into one held:
the live run and the post-hoc recompute cannot drift.
"""

import numpy as np
import pandas as pd

from mdp import MDP

from quasar.evaluation.metrics import compute_metrics, load_and_compute, samples_to_converge
from quasar.evaluation.value_iteration import compute_q_star, compute_v_star
from quasar.runs import runner
from quasar.core.config import AlgoConfig, ExperimentConfig, MDPRef, RunConfig, StepSizeConfig
from quasar.models.mdp_io import load_ground_truth, load_mdp, save_mdp


def _chain_mdp() -> MDP:
    mdp = MDP()
    for i in range(3):
        mdp.add_state(i, is_goal=(i == 2))
    mdp.set_initial_state(0)
    for i in range(2):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i + 1, 1.0)
    mdp.add_action_to_state(2, "stay")
    mdp.add_transition(2, "stay", 2, 1.0)
    return mdp


def _save_chain(mdp_dir):
    mdp = _chain_mdp()
    q_star = compute_q_star(mdp)
    v_star = compute_v_star(q_star, mdp)
    save_mdp(mdp, mdp_dir, {"name": "chain"}, q_star, v_star)


def test_runner_metrics_identical_to_post_hoc_recompute(tmp_path, monkeypatch):
    mdps_root = tmp_path / "mdps"
    mdp_id = "chain_test"
    mdp_dir = mdps_root / mdp_id
    _save_chain(mdp_dir)

    monkeypatch.setenv("QUASAR_MDP_ROOT", str(mdps_root))
    monkeypatch.setenv("QUASAR_RUNS_ROOT", str(tmp_path / "runs"))

    cfg = RunConfig(
        mdp=MDPRef(id=mdp_id),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="one_over_N")),
        experiment=ExperimentConfig(max_samples=3000, seed=0),
    )
    run_path = runner.run_from_config(cfg)

    live = pd.read_parquet(run_path / "metrics.parquet")
    post = pd.DataFrame(load_and_compute(run_path, mdp_dir))

    pd.testing.assert_frame_equal(
        live.reset_index(drop=True), post.reset_index(drop=True), check_dtype=False
    )


def test_compute_metrics_zero_error_when_q_equals_qstar(tmp_path):
    mdp_dir = tmp_path / "m"
    _save_chain(mdp_dir)
    mdp, state_index, action_index = load_mdp(mdp_dir)
    q_star_arr, v_star_arr = load_ground_truth(mdp_dir)

    # A single checkpoint whose Q-table IS Q* must show zero error and loss.
    Q_array = q_star_arr[None, :, :].copy()
    t_array = np.array([100], dtype=np.int64)

    rows = compute_metrics(
        t_array=t_array,
        Q_array=Q_array,
        q_star_arr=q_star_arr,
        v_star_arr=v_star_arr,
        mdp=mdp,
        state_index=state_index,
        action_index=action_index,
    )
    assert rows[0]["q_error_max"] == 0.0
    assert rows[0]["v_error_s0"] == 0.0
    assert abs(rows[0]["policy_loss"]) < 1e-9


# --- convergence detection (patience-K sustained crossing) ---------------------

def _rows(values, key="v_error_s0"):
    """Build per-checkpoint metric rows with t = 1,2,3,... and the given errors."""
    return [{"t": i + 1, key: v} for i, v in enumerate(values)]


def test_samples_to_converge_ignores_lone_dip():
    # A single sub-eps checkpoint (idx 2) that bounces back must NOT count with
    # patience=2; the sustained run begins at the last two checkpoints.
    rows = _rows([1.0, 0.5, 0.005, 0.5, 0.004, 0.003])
    assert samples_to_converge(rows, eps=0.01, patience=2) == 5  # t of first-of-run


def test_samples_to_converge_reports_onset_not_confirmation():
    # Sustained from idx 1 onward; with patience=2 we report the ONSET (t=2),
    # not the checkpoint where the run is confirmed (t=3).
    rows = _rows([1.0, 0.005, 0.004, 0.003])
    assert samples_to_converge(rows, eps=0.01, patience=2) == 2


def test_samples_to_converge_minus_one_when_never_sustained():
    rows = _rows([0.005, 0.5, 0.005, 0.5, 0.005])  # never two in a row
    assert samples_to_converge(rows, eps=0.01, patience=2) == -1


def test_samples_to_converge_patience_one_is_first_crossing():
    rows = _rows([1.0, 0.5, 0.009, 0.5])
    assert samples_to_converge(rows, eps=0.01, patience=1) == 3
