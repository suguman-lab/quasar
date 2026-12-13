"""Single-run entry point. Reads a RunConfig JSON, executes Q-learning,
writes the full runs/{run_id}/ output bundle.

Idempotent: if runs/{run_id}/summary.json already exists, the run is
skipped (unless --force is passed). This is how the SLURM dispatcher
implements resumability at zero infrastructure cost.

Outputs (per the audit layer in the plan):
  runs/{run_id}/
    config.json         the canonical RunConfig
    trajectory.parquet  per-step trajectory
    checkpoints.npz     t (n_ckpt,), Q (n_ckpt, |S|, |A|) with NaN for missing
    metrics.parquet     per-checkpoint derived metrics
    summary.json        one-row roll-up
    stdout.log          captured stdout
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np

from mdp_simulator import MDPSimulator
from analysis.metrics import (
    compute_metrics,
    samples_to_converge,
    samples_to_threshold,
)
from quasar import __project__
from quasar.config import RunConfig
from quasar.learner import run_quasar
from quasar.mdp_io import load_ground_truth, load_mdp
from quasar.nicknames import nicknamed_run_id
from quasar.qtable import QIndex

# Path resolution lives in the dependency-free quasar.paths so analysis/notebook
# code can resolve run folders without importing the simulation stack. Re-export
# here for backward compatibility (existing `from quasar.runner import ...`).
from quasar.paths import mdps_dir, resolve_run_path, runs_dir


# Reachability-error threshold for the always-on convergence *annotation* when a
# run does not opt into early-stop (convergence_eps is None). Mirrors the existing
# canonical q_error_max ladder (samples_to_0.1/0.01/0.001); 0.01 is the headline
# "converged" bar. When early-stop IS active, convergence_eps drives the flag.
DEFAULT_ANNOTATION_EPS = 0.01


def run_from_config(
    config: RunConfig,
    force: bool = False,
    verbose: bool = False,
    raw_trajectory: bool = False,
) -> Path:
    """Execute a single run from a RunConfig. Returns the runs/{run_id}/ path.

    `raw_trajectory` (default False): persist the legacy per-step trajectory.parquet.
    Off by default -- coverage is reconstructed from the per-checkpoint visit-count
    tensor N in checkpoints.npz, so the heavy per-step log is opt-in (debugging only).
    """
    config.validate()
    run_id = config.run_id()
    existing = resolve_run_path(run_id)
    run_path = existing if existing is not None else runs_dir() / nicknamed_run_id(run_id)
    summary_path = run_path / "summary.json"

    if summary_path.exists() and not force:
        if verbose:
            print(f"[runner] skip: {run_id} already complete", file=sys.stderr)
        return run_path

    run_path.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    stdout_buffer = io.StringIO()

    try:
        with contextlib.redirect_stdout(stdout_buffer):
            mdp_path = mdps_dir() / config.mdp.id
            mdp, state_index, action_index = load_mdp(mdp_path)
            q_star_arr, v_star_arr = load_ground_truth(mdp_path)

            # Transition sampling goes through the legacy global np.random
            # (MDPSimulator.step uses np.random.choice); the learner's own
            # Generator only drives action selection. Seed the global stream
            # here so a run is reproducible end-to-end -- same convention as
            # comparison/{quasar,pac}_adapter. No effect on run_ids.
            np.random.seed(config.experiment.seed)
            simulator = MDPSimulator(mdp=mdp)
            should_stop = _build_should_stop(
                config, mdp, state_index, action_index, v_star_arr, q_star_arr
            )
            result = run_quasar(
                simulator,
                config,
                raw_trajectory=raw_trajectory,
                should_stop=should_stop,
            )

            # Stack the sparse-dict checkpoints into the dense (n_ck, |S|, |A|)
            # array ONCE; the same arrays feed both the on-disk checkpoints.npz
            # and the metric computation, so the two can never disagree. The visit
            # counts N are stacked the same way (all pairs init 0 -> no NaN cells,
            # so `N > 0` is the canonical "pair visited by checkpoint k" test).
            qindex = QIndex(state_index, action_index)
            t_array, Q_array = qindex.stack(result["checkpoints"])
            _, N_array = qindex.stack(result["checkpoints_N"])
            # Wall-clock seconds elapsed at each checkpoint, parallel to t_array
            # (the learner appends them in the same checkpoint order). Lets the
            # analysis read off the run's state at any wall-time mark.
            wall_array = np.asarray(result.get("checkpoints_wall", []), dtype=float)

            _write_config(run_path, config)
            if raw_trajectory:
                _write_trajectory(run_path, result["trajectory"])
            _write_checkpoints(run_path, t_array, Q_array, N_array, wall_array)

            summary, metrics_rows = _compute_summary_and_metrics(
                config=config,
                result=result,
                t_array=t_array,
                Q_array=Q_array,
                wall_array=wall_array,
                state_index=state_index,
                action_index=action_index,
                q_star_arr=q_star_arr,
                v_star_arr=v_star_arr,
                mdp=mdp,
                run_id=run_id,
                started_at=started_at,
            )
            _write_metrics(run_path, metrics_rows)
            _write_summary(summary_path, summary)
    finally:
        (run_path / "stdout.log").write_text(stdout_buffer.getvalue())

    return run_path


def _write_config(run_path: Path, config: RunConfig) -> None:
    with (run_path / "config.json").open("w") as f:
        f.write(config.canonical_json())


def _write_trajectory(run_path: Path, trajectory: List[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not trajectory:
        return
    table = pa.Table.from_pylist(trajectory)
    pq.write_table(table, run_path / "trajectory.parquet", compression="zstd")


def _write_checkpoints(
    run_path: Path,
    t_array: np.ndarray,
    Q_array: np.ndarray,
    N_array: np.ndarray,
    wall_array: np.ndarray | None = None,
) -> None:
    """Persist the stacked checkpoint arrays produced by QIndex.stack.

    `N` is the per-checkpoint visit-count tensor (same (n_ckpt, |S|, |A|) shape as
    `Q`): N[k, i, j] is how many times pair (state_index[i], action_index[j]) had
    been sampled by checkpoint t[k]. It supersedes the per-step trajectory as the
    coverage source for downstream analysis (see quasar.run_bundle / ADR 0002).

    `wall` (optional, shape (n_ckpt,)) is the wall-clock seconds elapsed at each
    checkpoint -- empty for runs predating wall-time stamping.

    The array names and file name come from quasar.run_bundle, the single
    reader of this file -- writer and reader import the same constants so the
    checkpoint schema cannot drift.
    """
    from quasar.run_bundle import CHECKPOINTS_FILE, KEY_N, KEY_Q, KEY_T, KEY_WALL

    arrays = {KEY_T: t_array, KEY_Q: Q_array, KEY_N: N_array}
    if wall_array is not None:
        arrays[KEY_WALL] = wall_array
    np.savez_compressed(run_path / CHECKPOINTS_FILE, **arrays)


def _build_should_stop(
    config: RunConfig,
    mdp,
    state_index: List,
    action_index: List,
    v_star_arr: np.ndarray,
    q_star_arr: np.ndarray,
):
    """Build the checkpoint-level early-stop callback, or None if not opted in.

    The learner stays ground-truth-agnostic; the convergence policy lives here in a
    closure over ground truth. Patience: only after `convergence_patience`
    *consecutive* checkpoints with the error < eps do we stop, so a lone transient
    dip does not end the run. The error tracked is selected by
    ``convergence_metric``:

    - "v_error_s0" (default): |V_t(s0) - V*(s0)| -- a max over s0's actions, no
      dense stacking, no policy eval.
    - "q_error_max": ||Q_t - Q*||_inf over all defined (s,a) pairs. Q's keys are
      exactly the topology pairs, which are exactly the non-NaN q_star cells, so
      iterating the dict reproduces compute_metrics' `defined` mask (the early-stop
      and the post-hoc q_error_max metric agree by construction).
    """
    eps = config.experiment.convergence_eps
    if eps is None:
        return None
    patience = config.experiment.convergence_patience
    state = {"count": 0}

    if config.experiment.convergence_metric == "q_change":
        return _build_change_rule(eps, config.experiment.convergence_window)

    if config.experiment.convergence_metric == "q_error_max":
        a_to_j = {a: j for j, a in enumerate(action_index)}
        # Precompute Q*(s,a) for every topology pair once, keyed identically to the
        # learner's Q dict, so each checkpoint is a single O(|pairs|) max -- no
        # dense (|S|,|A|) stacking on the hot path.
        q_star_lookup = {
            (s, a): float(q_star_arr[i, a_to_j[a]])
            for i, s in enumerate(state_index)
            for a in mdp.topology[s]
        }

        def should_stop(t: int, Q: dict) -> bool:
            q_err = max(abs(Q[k] - q_star_lookup[k]) for k in Q)
            if q_err < eps:
                state["count"] += 1
            else:
                state["count"] = 0
            return state["count"] >= patience

        return should_stop

    s0 = mdp.initial_state
    s0_actions = list(mdp.topology[s0])
    v_star_s0 = float(v_star_arr[state_index.index(s0)])

    def should_stop(t: int, Q: dict) -> bool:
        v_t_s0 = max(Q[(s0, a)] for a in s0_actions)
        if abs(v_t_s0 - v_star_s0) < eps:
            state["count"] += 1
        else:
            state["count"] = 0
        return state["count"] >= patience

    return should_stop


def _build_change_rule(delta: float, window: int):
    """Stopping rule that never looks at the true values.

    Stop at checkpoint t when, against the last checkpoint at or before t/window:
    (1) no table entry moved by delta or more, (2) no pair was visited for the
    first time, and (3) some pair had already been updated there. Without (3) the
    all-zero initial table counts as "unchanged" and backward replay, which only
    updates when an episode ends, would stop before its first update. The same
    rule is replayed offline by analysis.stopping_rules (rule D).
    """
    history: list = []  # (t, table, visited pairs) per checkpoint still inside a window

    def should_stop(t: int, Q: dict, N: dict) -> bool:
        # The table can gain keys as states are discovered, so compare by key; a
        # pair absent from an older snapshot still had its initial value 0 there.
        table = dict(Q)
        visited = {k for k, n in N.items() if n > 0}
        past = [h for h in history if h[0] <= t / window]
        history.append((t, table, visited))
        if not past:
            return False
        del history[: len(past) - 1]  # older checkpoints can never be a window start again
        _, old_table, old_visited = past[-1]
        return bool(
            old_visited
            and visited <= old_visited
            and max(abs(v - old_table.get(k, 0.0)) for k, v in table.items()) < delta
        )

    should_stop.needs_counts = True
    return should_stop


def _compute_summary_and_metrics(
    *,
    config: RunConfig,
    result: dict,
    t_array: np.ndarray,
    Q_array: np.ndarray,
    wall_array: np.ndarray,
    state_index: List,
    action_index: List,
    q_star_arr: np.ndarray,
    v_star_arr: np.ndarray,
    mdp,
    run_id: str,
    started_at: str,
):
    """Compute the one-row summary, delegating the per-checkpoint metrics to the
    single definition in :func:`analysis.metrics.compute_metrics`.

    The runner used to inline its own metric loop; it now consumes the same
    array-based metrics module as the post-hoc recompute path
    (:func:`analysis.metrics.load_and_compute`), so live and recomputed metrics
    are identical by construction.
    """
    metrics_rows = compute_metrics(
        t_array=t_array,
        Q_array=Q_array,
        q_star_arr=q_star_arr,
        v_star_arr=v_star_arr,
        mdp=mdp,
        state_index=state_index,
        action_index=action_index,
    )

    # Stamp each per-checkpoint metric row with the wall-clock seconds elapsed at
    # that checkpoint (rows are in t_array order, parallel to wall_array), so the
    # convergence curve can be plotted against wall-time, not just samples.
    if wall_array is not None and len(wall_array) == len(metrics_rows):
        for row, w in zip(metrics_rows, wall_array):
            row["wall_s"] = float(w)

    # Convergence annotation (always on, post-hoc). The flag is computed on the
    # configured convergence_metric (v_error_s0 default, or the q_error_max sup-norm)
    # with patience -- the same error the early-stop fired on, so `converged` and the
    # early-stop never disagree. The active threshold is the early-stop eps when
    # opted in, else the default annotation bar. samples_to_converge names the ONSET
    # of the sustained sub-eps run (see metrics module).
    conv_eps = config.experiment.convergence_eps
    eff_eps = conv_eps if conv_eps is not None else DEFAULT_ANNOTATION_EPS
    patience = config.experiment.convergence_patience
    conv_metric = config.experiment.convergence_metric
    s_to_converge = samples_to_converge(
        metrics_rows, eff_eps, patience=patience, key=conv_metric
    )

    summary = {
        "project": __project__,
        "run_id": run_id,
        "mdp_id": config.mdp.id,
        "behavior": config.algo.behavior,
        "step_size_type": config.algo.step_size.type,
        "step_size_value": config.algo.step_size.value,
        "step_size_omega": config.algo.step_size.omega,
        "update_ordering": config.algo.update_ordering,
        "eps_floor": (
            config.algo.eps_schedule.floor
            if config.algo.eps_schedule is not None
            else None
        ),
        "seed": config.experiment.seed,
        "episode_cap_multiplier": config.algo.episode_cap_multiplier,
        "max_samples": config.experiment.max_samples,
        "total_samples": int(result["total_samples"]),
        "total_episodes": int(result["total_episodes"]),
        "goal_hits": int(result["goal_hits"]),
        # Episodes that ended in an absorbing zero sink (ADR 0005). Non-zero only
        # for collapsed/sink-marked MDPs; goal_hits + sink_hits + truncations =
        # total_episodes. Defaults to 0 for results predating the sink counter.
        "sink_hits": int(result.get("sink_hits", 0)),
        "truncations": int(result["truncations"]),
        "final_q_err_max": metrics_rows[-1]["q_error_max"] if metrics_rows else float("nan"),
        "final_v_err_s0": metrics_rows[-1]["v_error_s0"] if metrics_rows else float("nan"),
        "final_policy_loss": metrics_rows[-1]["policy_loss"] if metrics_rows else float("nan"),
        "samples_to_0.1": samples_to_threshold(metrics_rows, 0.1),
        "samples_to_0.01": samples_to_threshold(metrics_rows, 0.01),
        "samples_to_0.001": samples_to_threshold(metrics_rows, 0.001),
        # Convergence (reachability-error based). convergence_eps is the early-stop
        # knob (null unless opted in); convergence_eps_used is the threshold the
        # `converged` flag is actually about.
        "convergence_metric": conv_metric,
        "convergence_eps": conv_eps,
        "convergence_eps_used": eff_eps,
        "convergence_patience": patience,
        "converged": s_to_converge >= 0,
        "samples_to_converge": s_to_converge,
        "early_stopped": bool(result["early_stopped"]),
        # Wall-clock budget (scientific stopping rule, see ADR 0004). max_wall
        # _seconds is the configured cap (null unless set); stop_reason is why the
        # run ended ("converged" | "walltime" | "max_samples"); wall_stopped is
        # True iff the wall budget bound. When stop_reason == "converged",
        # wallclock_s is effectively the time-to-converge.
        "max_wall_seconds": config.experiment.max_wall_seconds,
        "stop_reason": result.get("stop_reason"),
        "wall_stopped": bool(result.get("wall_stopped", False)),
        "wallclock_s": float(result["wallclock_s"]),
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        # Provenance: the exact code that produced this result. The dispatcher
        # sets QUASAR_CODE_SHA to the commit it snapshotted before submitting;
        # None for ad-hoc local runs outside the snapshot flow. This is the
        # code<->result link relied on when writing the paper.
        "code_sha": os.environ.get("QUASAR_CODE_SHA"),
        # True when the dispatcher snapshotted a dirty working tree (WARN+TAG
        # policy): code_sha names a commit the snapshot does not exactly match.
        "code_dirty": os.environ.get("QUASAR_CODE_DIRTY") == "1",
    }
    return summary, metrics_rows


def _write_metrics(run_path: Path, rows: List[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        return
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, run_path / "metrics.parquet", compression="zstd")


def _write_summary(summary_path: Path, summary: dict) -> None:
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a single Q-learning experiment.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a RunConfig JSON file (or '-' to read from stdin).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing run.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--raw-trajectory",
        action="store_true",
        help="Persist the legacy per-step trajectory.parquet (heavy; debugging "
        "only). Default off: coverage comes from the visit-count tensor N in "
        "checkpoints.npz. Also enabled by QUASAR_RAW_TRAJECTORY=1.",
    )
    args = parser.parse_args(argv)

    if args.config == "-":
        cfg_dict = json.load(sys.stdin)
    else:
        with open(args.config) as f:
            cfg_dict = json.load(f)
    config = RunConfig.from_dict(cfg_dict)

    # Env mirror so the SLURM dispatcher can flip raw capture for a whole array
    # without editing per-run configs (logging knob, deliberately out of run_id).
    raw_trajectory = args.raw_trajectory or os.environ.get(
        "QUASAR_RAW_TRAJECTORY"
    ) == "1"

    run_path = run_from_config(
        config,
        force=args.force,
        verbose=args.verbose,
        raw_trajectory=raw_trajectory,
    )
    print(run_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
