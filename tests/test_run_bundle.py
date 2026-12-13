"""Run bundle: visit-count tensor (ADR 0002) + early-stop (ADR 0003) + RunBundle.

Covers five claims:
  1. The per-checkpoint visit counts N are a *sufficient statistic* for the
     trajectory's only consumed content (cumulative visits per pair at t_k).
  2. The default run holds no per-step trajectory in RAM; --raw-trajectory restores it.
  3. quasar.runs.run_bundle.load_visits prefers the stored N and falls back to the
     trajectory for legacy runs (matching the old searchsorted semantics).
  4. The early-stop callback honours patience-K and actually terminates the loop.
  5. RunBundle is the one interface over a written run: what the runner writes
     is exactly what the bundle reads back (keys, shapes, index alignment).
"""

import numpy as np
import pandas as pd

from mdp import MDP
from mdp_simulator import MDPSimulator

from quasar.runs.run_bundle import RunBundle, is_run_complete, load_visits
from quasar.evaluation.value_iteration import compute_q_star, compute_v_star
from quasar.runs import runner
from quasar.core.config import AlgoConfig, ExperimentConfig, MDPRef, RunConfig, StepSizeConfig
from quasar.core.learner import run_quasar
from quasar.core.qtable import QIndex
from quasar.runs.runner import _build_should_stop


def _chain_sim() -> MDPSimulator:
    mdp = MDP()
    for i in range(3):
        mdp.add_state(i, is_goal=(i == 2))
    mdp.set_initial_state(0)
    for i in range(2):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i + 1, 1.0)
    mdp.add_action_to_state(2, "stay")
    mdp.add_transition(2, "stay", 2, 1.0)
    return MDPSimulator(mdp=mdp)


def _cfg(max_samples=2000, seed=0, **exp):
    return RunConfig(
        mdp=MDPRef(id="dummy"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="one_over_N")),
        experiment=ExperimentConfig(max_samples=max_samples, seed=seed, **exp),
    )


# --- 1. sufficient statistic ---------------------------------------------------

def test_visit_snapshots_match_trajectory_counts():
    sim = _chain_sim()
    result = run_quasar(sim, _cfg(), raw_trajectory=True)
    traj = result["trajectory"]
    # Checkpoints of N align 1:1 (same t) with the Q checkpoints.
    assert [t for t, _ in result["checkpoints_N"]] == [t for t, _ in result["checkpoints"]]
    for t_cp, N_dict in result["checkpoints_N"]:
        for (s, a), count in N_dict.items():
            expected = sum(
                1
                for r in traj
                if r["s"] == str(s) and r["a"] == str(a) and r["t"] <= t_cp
            )
            assert count == expected, f"N[{t_cp}][{s},{a}]={count} != {expected}"


# --- 2. no per-step log by default ---------------------------------------------

def test_no_trajectory_in_ram_by_default():
    sim = _chain_sim()
    result = run_quasar(sim, _cfg())
    assert result["trajectory"] == []
    assert len(result["checkpoints_N"]) == len(result["checkpoints"]) > 0


# --- 3. load_visits prefer-N / fallback ----------------------------------------

def test_load_visits_prefers_stored_N(tmp_path):
    state_index, action_index = [0, 1, 2], ["fwd", "stay"]
    t = np.array([2, 5], dtype=np.int64)
    Q = np.zeros((2, 3, 2))
    N = np.array([[[1, 0], [1, 0], [0, 3]], [[3, 0], [2, 0], [0, 9]]], dtype=np.int64)
    np.savez_compressed(tmp_path / "checkpoints.npz", t=t, Q=Q, N=N)
    t_out, N_out = load_visits(tmp_path, state_index, action_index)
    assert np.array_equal(t_out, t)
    assert np.array_equal(N_out, N)


def test_load_visits_reconstructs_from_legacy_trajectory(tmp_path):
    state_index, action_index = [0, 1, 2], ["fwd", "stay"]
    t = np.array([2, 5], dtype=np.int64)
    # Legacy run: checkpoints.npz has no N array.
    np.savez_compressed(tmp_path / "checkpoints.npz", t=t, Q=np.zeros((2, 3, 2)))
    pd.DataFrame(
        {
            "t": [1, 2, 3, 4, 5],
            "s": ["0", "1", "0", "1", "0"],
            "a": ["fwd", "fwd", "fwd", "fwd", "fwd"],
        }
    ).to_parquet(tmp_path / "trajectory.parquet")

    _t, N = load_visits(tmp_path, state_index, action_index)
    # (0,fwd) sampled at t=1,3,5 -> 1 by t=2, 3 by t=5; (1,fwd) at t=2,4 -> 1, 2.
    assert N[0, 0, 0] == 1 and N[1, 0, 0] == 3
    assert N[0, 1, 0] == 1 and N[1, 1, 0] == 2
    assert N[:, 2, :].sum() == 0  # never sampled


def test_load_visits_zeros_when_no_coverage(tmp_path):
    np.savez_compressed(tmp_path / "checkpoints.npz", t=np.array([1]), Q=np.zeros((1, 3, 2)))
    _t, N = load_visits(tmp_path, [0, 1, 2], ["fwd", "stay"])
    assert N.shape == (1, 3, 2)
    assert N.sum() == 0


# --- 4. early-stop callback patience + loop termination ------------------------

def test_build_should_stop_honours_patience():
    sim = _chain_sim()
    mdp = sim.gt_mdp
    state_index = list(mdp.states)
    action_index = ["fwd", "stay"]
    v_star_arr = np.ones(len(state_index))  # V*(s)=1 on the chain
    q_star_arr = np.ones((len(state_index), len(action_index)))  # unused on the v_error_s0 path
    cfg = _cfg(convergence_eps=0.01, convergence_patience=2)
    ss = _build_should_stop(cfg, mdp, state_index, action_index, v_star_arr, q_star_arr)

    assert ss(1, {(0, "fwd"): 0.5}) is False      # err .5
    assert ss(2, {(0, "fwd"): 0.995}) is False     # err .005 < eps, count=1
    assert ss(3, {(0, "fwd"): 0.5}) is False        # dip resets count
    assert ss(4, {(0, "fwd"): 0.995}) is False      # count=1
    assert ss(5, {(0, "fwd"): 0.996}) is True       # count=2 -> stop


def test_should_stop_terminates_loop_early():
    sim = _chain_sim()
    calls = {"n": 0}

    def stop_at_second_checkpoint(t, Q):
        calls["n"] += 1
        return calls["n"] >= 2

    result = run_quasar(sim, _cfg(max_samples=5000), should_stop=stop_at_second_checkpoint)
    cps = [t for t, _ in result["checkpoints"]]
    assert result["early_stopped"] is True
    assert len(cps) == 2
    assert result["total_samples"] == cps[-1] < 5000


# --- runner integration: default omits trajectory, N present, summary annotated -

def _save_chain(mdp_dir):
    sim = _chain_sim()
    mdp = sim.gt_mdp
    q_star = compute_q_star(mdp)
    v_star = compute_v_star(q_star, mdp)
    from quasar.models.mdp_io import save_mdp

    save_mdp(mdp, mdp_dir, {"name": "chain"}, q_star, v_star)


def test_runner_default_writes_N_not_trajectory(tmp_path, monkeypatch):
    mdps_root = tmp_path / "mdps"
    mdp_id = "chain_test"
    _save_chain(mdps_root / mdp_id)
    monkeypatch.setenv("QUASAR_MDP_ROOT", str(mdps_root))
    monkeypatch.setenv("QUASAR_RUNS_ROOT", str(tmp_path / "runs"))

    cfg = RunConfig(
        mdp=MDPRef(id=mdp_id),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="one_over_N")),
        experiment=ExperimentConfig(max_samples=3000, seed=0),
    )
    run_path = runner.run_from_config(cfg)

    assert not (run_path / "trajectory.parquet").exists()
    ck = np.load(run_path / "checkpoints.npz")
    assert "N" in ck.files and ck["N"].shape == ck["Q"].shape

    import json

    summary = json.loads((run_path / "summary.json").read_text())
    for key in ("converged", "samples_to_converge", "early_stopped", "convergence_metric"):
        assert key in summary
    assert summary["convergence_eps"] is None  # not opted into early-stop

    # --raw-trajectory restores the heavy log.
    run_path2 = runner.run_from_config(cfg, force=True, raw_trajectory=True)
    assert (run_path2 / "trajectory.parquet").exists()


def test_runner_early_stops_on_q_error_max_supnorm(tmp_path, monkeypatch):
    """End-to-end: a run opting into convergence_metric='q_error_max' early-stops on
    the full-table sup-norm, and the summary's `converged` flag (recomputed post-hoc
    on the same metric) agrees with the early-stop -- the integrity invariant."""
    import json

    mdps_root = tmp_path / "mdps"
    mdp_id = "chain_supnorm"
    _save_chain(mdps_root / mdp_id)
    monkeypatch.setenv("QUASAR_MDP_ROOT", str(mdps_root))
    monkeypatch.setenv("QUASAR_RUNS_ROOT", str(tmp_path / "runs"))

    cfg = RunConfig(
        mdp=MDPRef(id=mdp_id),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.3)),
        experiment=ExperimentConfig(
            max_samples=2_000_000, seed=0,
            convergence_eps=0.01, convergence_patience=2,
            convergence_metric="q_error_max",
        ),
    )
    run_path = runner.run_from_config(cfg)
    summary = json.loads((run_path / "summary.json").read_text())

    # The chain is V*=1 everywhere -> the whole table reaches the bar, so the run
    # stops on the sup-norm well before max_samples.
    assert summary["convergence_metric"] == "q_error_max"
    assert summary["early_stopped"] is True
    assert summary["stop_reason"] == "converged"
    assert summary["converged"] is True
    assert summary["total_samples"] < cfg.experiment.max_samples
    # The recorded final sup-norm is actually under the bar at the stop point.
    assert summary["final_q_err_max"] < cfg.experiment.convergence_eps


# --- 5. RunBundle reads back exactly what the runner writes ---------------------

def test_run_bundle_reads_back_what_runner_writes(tmp_path, monkeypatch):
    """The bundle's interface is the test surface: one load, every artifact aligned."""
    mdps_root = tmp_path / "mdps"
    mdp_id = "chain_bundle"
    _save_chain(mdps_root / mdp_id)
    monkeypatch.setenv("QUASAR_MDP_ROOT", str(mdps_root))
    monkeypatch.setenv("QUASAR_RUNS_ROOT", str(tmp_path / "runs"))

    cfg = RunConfig(
        mdp=MDPRef(id=mdp_id),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="one_over_N")),
        experiment=ExperimentConfig(max_samples=3000, seed=0),
    )
    run_path = runner.run_from_config(cfg)

    bundle = RunBundle(run_path)
    assert bundle.is_complete and is_run_complete(cfg.run_id())
    assert bundle.mdp_id == mdp_id
    assert bundle.summary["mdp_id"] == mdp_id
    assert bundle.config["mdp"]["id"] == mdp_id

    # Arrays share axes: Q/N are (n_ckpt, |S|, |A|) on the qindex orderings.
    n_s, n_a = bundle.qindex.shape
    assert bundle.Q.shape == bundle.N.shape == (len(bundle.t), n_s, n_a)
    assert bundle.q_star.shape == (n_s, n_a)
    assert bundle.v_star.shape == (n_s,)
    assert bundle.wall is not None and len(bundle.wall) == len(bundle.t)

    # Index alignment: the qindex lookups address the same cell in N and q_star
    # ((0, "fwd") is on every episode's path; the chain reaches the goal w.p. 1).
    i, j = bundle.qindex.s_to_i[0], bundle.qindex.a_to_j["fwd"]
    assert bundle.N[-1, i, j] > 0
    assert bundle.q_star[i, j] == 1.0

    # metrics.parquet round-trips through the bundle.
    assert bundle.metrics is not None
    assert "v_error_s0" in bundle.metrics.columns

    # An unfinished bundle (no summary.json yet) reports incomplete.
    bare = tmp_path / "bare_run"
    bare.mkdir()
    assert not RunBundle(bare).is_complete
