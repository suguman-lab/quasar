"""Tabular asynchronous Q-learning for reachability.

Implements Eq. 4 of the proof:

    Q_{t+1}(s, a) = (1 - a_t) Q_t(s, a) + a_t [r + max_{a'} Q_t(s', a')]

with the SSP/reachability formulation:
  - r = 1 if s' in T, else 0.
  - Episode terminates when s' in T; target = r (no bootstrap).
  - Q(s, a) for s in T is pinned to 1 (boundary condition; never updated).
  - Episode also terminates when s' is a *zero sink* (an absorbing non-goal
    state, CONTEXT.md / ADR 0005): the bootstrap target is already 0 there (a
    self-loop's Q sits at its 0 fixed point), so this changes sampling only --
    not values -- ending the episode instead of wandering H steps in the sink.
    The sink set is a structural property of the stored MDP
    (mdp.terminal_zero_states); empty for ordinary MDPs.

Step-size schedules:
  - "one_over_N":  alpha_t(s,a) = 1 / N_t(s,a)       (Robbins-Monro, theorem-blessed;
                                                       propagation exponential in goal depth)
  - "constant":    alpha_t(s,a) = value              (practitioner default; violates R-M,
                                                       converges to an O(alpha) ball)
  - "polynomial":  alpha_t(s,a) = 1 / N_t(s,a)^omega (omega = value in (1/2, 1]; R-M with
                                                       polynomial-in-depth propagation)
  - "hybrid":      min(alpha_0, 1 / N_t(s,a)^omega)  (alpha_0 = value; constant warm-up,
                                                       polynomial R-M tail)

Update orderings (orthogonal to the schedule):
  - "forward":          update each transition as it is sampled (original algorithm)
  - "backward_replay":  buffer the episode, apply the identical updates in reverse
                        chronological order at episode end (Lin 1992); same fixed
                        points, full-episode-depth propagation per episode

Behavior policies:
  - "uniform":     a ~ Uniform(A(s))                 (stateless of Q_t)
  - "eps_greedy":  argmax_a Q_t(s,a) w.p. 1-eps_t,
                   uniform w.p. eps_t                (eps_t per schedule config)

Restart: episode begins at s_0 = mdp.initial_state, runs until s' in T or
H steps elapsed, where H = episode_cap_multiplier * |S \\ T|.

Outputs a structured result dict with per-step trajectory and log-spaced
Q-table checkpoints for downstream metric computation.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Callable, Dict, Hashable, List, Tuple

import numpy as np

from mdp import MDP
from quasar.config import RunConfig


def build_log_spaced_checkpoints(max_samples: int, per_decade: int = 6) -> List[int]:
    """Log-spaced checkpoint timesteps from 1 up to max_samples.

    Returns a sorted list of strictly increasing ints. The last entry is
    always exactly `max_samples`.
    """
    if max_samples < 1:
        return []
    if max_samples == 1:
        return [1]
    log_max = math.log10(max_samples)
    n = max(2, int(math.ceil(log_max * per_decade)) + 1)
    raw = np.logspace(0.0, log_max, n)
    cps = sorted({int(round(x)) for x in raw if 1 <= x <= max_samples})
    if cps[-1] != max_samples:
        cps.append(max_samples)
    return cps


def _alpha_one_over_N(N_sa: int) -> float:
    return 1.0 / N_sa


def _make_alpha_fn(step_size_type: str, value: float | None, omega: float | None = None):
    if step_size_type == "one_over_N":
        return _alpha_one_over_N
    if step_size_type == "constant":
        v = float(value)
        return lambda N_sa: v
    if step_size_type == "polynomial":
        # alpha = 1/N^omega, omega in (1/2, 1]: still Robbins-Monro, but
        # propagation through goal depth is polynomial instead of exponential
        # (Even-Dar & Mansour 2003). `value` carries omega.
        w = float(value)
        return lambda N_sa: N_sa ** -w
    if step_size_type == "hybrid":
        # alpha = min(alpha_0, 1/N^omega): flat warm-up at alpha_0 while N is
        # small, polynomial Robbins-Monro tail once 1/N^omega < alpha_0.
        a0 = float(value)
        w = float(omega)
        return lambda N_sa: min(a0, N_sa ** -w)
    raise ValueError(f"unknown step size type: {step_size_type!r}")


def _make_behavior_fn(
    config_algo,
    rng: np.random.Generator,
    topology: Dict[Hashable, set],
):
    """Returns a callable (s, Q, t) -> action."""
    if config_algo.behavior == "uniform":
        def behavior(s, Q, t):
            actions = list(topology[s])
            return actions[rng.integers(len(actions))]
        return behavior

    if config_algo.behavior == "eps_greedy":
        floor = config_algo.eps_schedule.floor

        def eps_at(t: int) -> float:
            return max(floor, 1.0 / math.sqrt(max(1, t)))

        def behavior(s, Q, t):
            actions = list(topology[s])
            if rng.random() < eps_at(t):
                return actions[rng.integers(len(actions))]
            best_q = -math.inf
            best_actions: List[Hashable] = []
            for a in actions:
                q = Q[(s, a)]
                if q > best_q:
                    best_q = q
                    best_actions = [a]
                elif q == best_q:
                    best_actions.append(a)
            return best_actions[rng.integers(len(best_actions))]

        return behavior

    raise ValueError(f"unknown behavior: {config_algo.behavior!r}")


def run_quasar(
    simulator,
    config: RunConfig,
    on_progress: Callable[[int], None] | None = None,
    *,
    raw_trajectory: bool = False,
    should_stop: Callable[[int, Dict[Tuple[Hashable, Hashable], float]], bool]
    | None = None,
) -> dict:
    """Execute Q-learning per `config` against `simulator`.

    `simulator` must expose:
      - .gt_mdp (an MDP-like with .states, .goal_states, .topology,
                  .transition_probabilities, .initial_state)
      - .step(s, a) -> (s_next, r)

    `raw_trajectory` (default False): when True, accumulate the per-step trajectory
    list (the legacy heavy log). When False, no per-step rows are allocated -- RAM
    stays O(n_ckpt * |S| * |A|) regardless of max_samples -- and downstream coverage
    comes from the per-checkpoint visit-count snapshots instead.

    `should_stop` (optional): evaluated at each checkpoint with (t, Q). Returning
    True stops the run early after recording that checkpoint. The learner itself
    holds no ground-truth knowledge; the convergence policy lives in the caller's
    closure (see quasar.runner).

    Returns a result dict:
      {
        "trajectory": list of per-step dicts (empty unless raw_trajectory),
        "checkpoints": list of (t, Q_dict),
        "checkpoints_N": list of (t, N_dict),   # per-checkpoint visit counts
        "wallclock_s": float,
        "total_samples": int,
        "total_episodes": int,
        "goal_hits": int,
        "truncations": int,
        "early_stopped": bool,
      }
    """
    config.validate()

    rng = np.random.default_rng(config.experiment.seed)
    mdp: MDP = simulator.gt_mdp
    goals = mdp.goal_states
    # Zero sinks: absorbing non-goal states the episode ends on (ADR 0005). A
    # structural property of the stored MDP, attached by quasar.mdp_io.load_mdp;
    # MDPs built directly (tests, comparison adapters) simply have none.
    sinks = getattr(mdp, "terminal_zero_states", None) or set()
    states = mdp.states
    topology = mdp.topology
    s0 = mdp.initial_state
    if s0 is None:
        raise ValueError("simulator MDP has no initial_state set")

    n_transient = len(states) - len(goals)
    H = config.algo.episode_cap_multiplier * n_transient

    # Q-table and visit counts. Goals pinned to 1.
    Q: Dict[Tuple[Hashable, Hashable], float] = {}
    N: Dict[Tuple[Hashable, Hashable], int] = {}
    for s in states:
        for a in topology[s]:
            Q[(s, a)] = 1.0 if s in goals else 0.0
            N[(s, a)] = 0

    alpha_fn = _make_alpha_fn(
        config.algo.step_size.type,
        config.algo.step_size.value,
        config.algo.step_size.omega,
    )
    behavior_fn = _make_behavior_fn(config.algo, rng, topology)

    # Backward replay (update_ordering == "backward_replay"): transitions are
    # buffered during the episode and the *identical* Eq.-4 updates are applied
    # in reverse chronological order when the episode ends (goal, truncation,
    # wall/sample budget, or early-stop). The successor's Q is then fresh at
    # update time, so the goal's value crosses the whole episode depth in one
    # episode. Fixed points are unchanged -- asynchronous SA is order-
    # indifferent -- but two read paths see Q up to one episode stale:
    # checkpoint snapshots taken mid-episode, and eps_greedy action selection.
    # Both lags are <= one episode and vanish at log-spaced checkpoint scale.
    backward = config.algo.update_ordering == "backward_replay"
    episode_buffer: List[Tuple[Hashable, Hashable, Hashable, float, int, int]] = []

    def _flush_backward() -> None:
        """Apply buffered transitions in reverse order, then clear the buffer.

        Every sampled transition is applied exactly once (sum(N) stays equal to
        total_samples) no matter why the episode ended -- including a wall-stop
        or max_samples cut mid-episode.
        """
        for b_s, b_a, b_s_next, b_r, b_t, b_ep in reversed(episode_buffer):
            N[(b_s, b_a)] += 1
            b_alpha = alpha_fn(N[(b_s, b_a)])
            if b_s_next in goals:
                b_target = 1.0
            else:
                b_target = max(Q[(b_s_next, a2)] for a2 in topology[b_s_next])
            Q[(b_s, b_a)] = (1.0 - b_alpha) * Q[(b_s, b_a)] + b_alpha * b_target
            if raw_trajectory:
                trajectory.append(
                    {
                        "t": b_t,
                        "episode": b_ep,
                        "s": _to_serializable(b_s),
                        "a": _to_serializable(b_a),
                        "s_next": _to_serializable(b_s_next),
                        "r": float(b_r),
                        "alpha": b_alpha,
                        "N_sa": N[(b_s, b_a)],
                    }
                )
        episode_buffer.clear()

    checkpoints_t = build_log_spaced_checkpoints(config.experiment.max_samples)
    cp_idx = 0
    next_cp = checkpoints_t[0] if checkpoints_t else None

    trajectory: List[dict] = []
    snapshots: List[Tuple[int, Dict[Tuple[Hashable, Hashable], float]]] = []
    snapshots_N: List[Tuple[int, Dict[Tuple[Hashable, Hashable], int]]] = []
    snapshots_wall: List[float] = []  # wall-clock seconds elapsed at each checkpoint

    max_wall = config.experiment.max_wall_seconds

    t = 0
    episode = 0
    goal_hits = 0
    sink_hits = 0
    truncations = 0
    early_stopped = False
    wall_stopped = False

    start = time.perf_counter()
    while t < config.experiment.max_samples:
        s = s0
        hit_goal_or_truncated = False
        for step in range(H):
            if t >= config.experiment.max_samples:
                break

            a = behavior_fn(s, Q, t + 1)
            s_next, r = simulator.step(s, a)
            t += 1

            if backward:
                episode_buffer.append((s, a, s_next, r, t, episode))
            else:
                N[(s, a)] += 1
                alpha = alpha_fn(N[(s, a)])

                if s_next in goals:
                    target = 1.0  # r = 1, no bootstrap (terminal)
                else:
                    target = max(Q[(s_next, a2)] for a2 in topology[s_next])

                Q[(s, a)] = (1.0 - alpha) * Q[(s, a)] + alpha * target

                if raw_trajectory:
                    trajectory.append(
                        {
                            "t": t,
                            "episode": episode,
                            "s": _to_serializable(s),
                            "a": _to_serializable(a),
                            "s_next": _to_serializable(s_next),
                            "r": float(r),
                            "alpha": alpha,
                            "N_sa": N[(s, a)],
                        }
                    )

            while next_cp is not None and t >= next_cp:
                snapshots.append((next_cp, copy.copy(Q)))
                snapshots_N.append((next_cp, copy.copy(N)))
                snapshots_wall.append(time.perf_counter() - start)
                if should_stop is not None and (
                    should_stop(next_cp, Q, N)
                    if getattr(should_stop, "needs_counts", False)
                    else should_stop(next_cp, Q)
                ):
                    early_stopped = True
                cp_idx += 1
                next_cp = (
                    checkpoints_t[cp_idx] if cp_idx < len(checkpoints_t) else None
                )

            if early_stopped:
                break

            # Wall-clock budget: a scientific stopping rule (see config). Checked
            # on a coarse sample cadence -- 1k samples is sub-ms here, so the cap
            # is honoured to well under a second while perf_counter cost stays
            # negligible over hundreds of millions of steps.
            if max_wall is not None and t % 1_000 == 0:
                if (time.perf_counter() - start) >= max_wall:
                    wall_stopped = True
                    break

            if on_progress is not None and t % 10_000 == 0:
                on_progress(t)

            if s_next in goals:
                goal_hits += 1
                hit_goal_or_truncated = True
                break
            if s_next in sinks:
                # Absorbing non-goal sink: end the episode (target is already 0).
                sink_hits += 1
                hit_goal_or_truncated = True
                break
            s = s_next
        else:
            truncations += 1
            hit_goal_or_truncated = True

        # Backward replay: the episode is over (goal / truncation / budget /
        # early-stop) -- apply its updates now, in reverse order.
        if backward and episode_buffer:
            _flush_backward()

        if early_stopped or wall_stopped:
            break

        if not hit_goal_or_truncated:
            # max_samples reached mid-episode
            pass

        episode += 1

    elapsed = time.perf_counter() - start

    # Capture the final state if the last log-spaced checkpoint is behind the
    # actual stop point (true for any wall-/convergence-stopped run), so the
    # summary's final metrics reflect where the run actually ended.
    if t > 0 and (not snapshots or snapshots[-1][0] != t):
        snapshots.append((t, copy.copy(Q)))
        snapshots_N.append((t, copy.copy(N)))
        snapshots_wall.append(elapsed)
    elif t > 0 and backward and snapshots and snapshots[-1][0] == t:
        # Backward replay: a checkpoint that landed exactly at the stop point
        # was snapshotted *before* the episode's terminal flush. Refresh it so
        # the final metrics include every applied update.
        snapshots[-1] = (t, copy.copy(Q))
        snapshots_N[-1] = (t, copy.copy(N))
        snapshots_wall[-1] = elapsed

    stop_reason = (
        "converged" if early_stopped
        else "walltime" if wall_stopped
        else "max_samples"
    )

    return {
        "trajectory": trajectory,
        "checkpoints": snapshots,
        "checkpoints_N": snapshots_N,
        "checkpoints_wall": snapshots_wall,
        "wallclock_s": elapsed,
        "stop_reason": stop_reason,
        "wall_stopped": wall_stopped,
        "total_samples": t,
        "total_episodes": episode,
        "goal_hits": goal_hits,
        "sink_hits": sink_hits,
        "truncations": truncations,
        "early_stopped": early_stopped,
    }


def _to_serializable(x):
    """Coerce state/action labels to str for stable Parquet column types.

    MDPs can mix int and str state labels (e.g., Tier 4's "TRAP" alongside
    integer-indexed states). Arrow requires uniform column type, so we
    stringify everything in the trajectory log. The Q-table itself keeps
    the native labels for action selection / bootstrap lookups.
    """
    if x is None:
        return None
    if isinstance(x, bool):
        return str(x)
    return str(x)
