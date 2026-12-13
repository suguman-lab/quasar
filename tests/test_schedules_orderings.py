"""Polynomial/hybrid step-size schedules + backward-replay update ordering.

Three invariants under test:
  1. run_id stability -- configs that don't use the new knobs hash exactly as
     they did before the knobs existed (the omit-at-inert-default rule).
  2. Schedule math -- alpha(N) values for polynomial / hybrid.
  3. Backward-replay semantics -- identical updates in reverse order: full-depth
     propagation in one episode, and every sampled transition applied exactly
     once no matter where the budget cuts the episode.
"""

import numpy as np
import pytest

from mdp import MDP
from mdp_simulator import MDPSimulator

from quasar.core.config import (
    AlgoConfig,
    ExperimentConfig,
    MDPRef,
    RunConfig,
    StepSizeConfig,
)
from quasar.core.learner import _make_alpha_fn, run_quasar


# ---------------------------------------------------------------- fixtures

def _chain(length: int) -> MDPSimulator:
    """Deterministic chain s0 -> s1 -> ... -> s_{length-1} (goal)."""
    mdp = MDP()
    for i in range(length):
        mdp.add_state(i, is_goal=(i == length - 1))
    mdp.set_initial_state(0)
    for i in range(length - 1):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i + 1, 1.0)
    mdp.add_action_to_state(length - 1, "stay")
    mdp.add_transition(length - 1, "stay", length - 1, 1.0)
    return MDPSimulator(mdp=mdp)


def _config(
    step_size: StepSizeConfig,
    *,
    ordering: str = "forward",
    max_samples: int = 1000,
    seed: int = 0,
) -> RunConfig:
    return RunConfig(
        mdp=MDPRef(id="dummy"),
        algo=AlgoConfig(
            behavior="uniform",
            step_size=step_size,
            update_ordering=ordering,
        ),
        experiment=ExperimentConfig(max_samples=max_samples, seed=seed),
    )


# ---------------------------------------------------------- run_id stability

def test_golden_run_id_survives_new_fields():
    """Same fixture as test_config_hash's golden: a config that uses neither new
    knob must hash exactly as it did before omega/update_ordering existed, so
    adding them cannot fork its run_id. (The golden constant itself moved when
    the tier taxonomy was dropped -- see test_config_hash.)"""
    cfg = RunConfig(
        mdp=MDPRef(id="chain_L3_pstall0.00"),
        algo=AlgoConfig(
            behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)
        ),
        experiment=ExperimentConfig(max_samples=1000, seed=42),
    )
    assert cfg.run_id() == "ba592c42122a9690"
    assert "omega" not in cfg.canonical_json()
    assert "update_ordering" not in cfg.canonical_json()


def test_legacy_dict_without_new_keys_roundtrips():
    cfg = _config(StepSizeConfig(type="one_over_N"))
    legacy = cfg.to_dict()
    legacy["algo"].pop("update_ordering", None)
    legacy["algo"]["step_size"].pop("omega", None)
    assert RunConfig.from_dict(legacy).run_id() == cfg.run_id()


def test_new_knobs_fork_run_ids():
    base = _config(StepSizeConfig(type="one_over_N"))
    bwd = _config(StepSizeConfig(type="one_over_N"), ordering="backward_replay")
    poly = _config(StepSizeConfig(type="polynomial", value=0.77))
    hyb = _config(StepSizeConfig(type="hybrid", value=0.1, omega=0.77))
    ids = {c.run_id() for c in (base, bwd, poly, hyb)}
    assert len(ids) == 4
    assert "update_ordering" in bwd.canonical_json()
    assert "omega" in hyb.canonical_json()


def test_new_configs_roundtrip_through_canonical_json():
    import json

    for cfg in (
        _config(StepSizeConfig(type="polynomial", value=0.77), ordering="backward_replay"),
        _config(StepSizeConfig(type="hybrid", value=0.1, omega=0.77)),
    ):
        rt = RunConfig.from_dict(json.loads(cfg.canonical_json()))
        assert rt.run_id() == cfg.run_id()


# ------------------------------------------------------------- schedule math

def test_polynomial_alpha_values():
    fn = _make_alpha_fn("polynomial", 0.77)
    assert fn(1) == pytest.approx(1.0)
    assert fn(100) == pytest.approx(100 ** -0.77)


def test_hybrid_alpha_is_min_of_constant_and_polynomial():
    fn = _make_alpha_fn("hybrid", 0.1, 0.77)
    assert fn(1) == pytest.approx(0.1)  # warm-up: 1/1^0.77 = 1 > 0.1
    assert fn(10) == pytest.approx(0.1)  # 10^-0.77 ~ 0.17 > 0.1
    assert fn(100) == pytest.approx(100 ** -0.77)  # ~0.029 < 0.1 -> tail


def test_validate_rejects_bad_schedule_params():
    bad = [
        StepSizeConfig(type="polynomial", value=None),
        StepSizeConfig(type="polynomial", value=0.5),  # not > 0.5
        StepSizeConfig(type="polynomial", value=1.2),
        StepSizeConfig(type="hybrid", value=0.1, omega=None),
        StepSizeConfig(type="hybrid", value=None, omega=0.77),
        StepSizeConfig(type="hybrid", value=0.1, omega=0.4),
        StepSizeConfig(type="constant", value=0.1, omega=0.77),  # stray omega
        StepSizeConfig(type="nope", value=None),
    ]
    for ss in bad:
        with pytest.raises(ValueError):
            _config(ss).validate()
    with pytest.raises(ValueError):
        _config(StepSizeConfig(type="one_over_N"), ordering="sideways").validate()


# ------------------------------------------------------- backward semantics

def test_backward_replay_propagates_full_depth_in_one_episode():
    """Deterministic 5-chain, alpha = 1/N, exactly one episode (4 samples).

    Forward: only the goal-adjacent pair learns (Q(s3)=1; s0..s2 still 0).
    Backward: the reverse flush bootstraps each pair off its already-updated
    successor, so the whole chain is exact after ONE episode.
    """
    fwd = run_quasar(
        _chain(5), _config(StepSizeConfig(type="one_over_N"), max_samples=4)
    )
    q_fwd = fwd["checkpoints"][-1][1]
    assert q_fwd[(3, "fwd")] == pytest.approx(1.0)
    assert q_fwd[(0, "fwd")] == pytest.approx(0.0)

    bwd = run_quasar(
        _chain(5),
        _config(
            StepSizeConfig(type="one_over_N"),
            ordering="backward_replay",
            max_samples=4,
        ),
    )
    q_bwd = bwd["checkpoints"][-1][1]
    for i in range(4):
        assert q_bwd[(i, "fwd")] == pytest.approx(1.0), f"Q(s{i}) not propagated"
    assert bwd["goal_hits"] == 1
    assert bwd["total_samples"] == 4


def test_backward_flushes_partial_episode_on_sample_budget():
    """Budget cuts episode 2 in half: every sampled transition must still be
    applied exactly once (sum N == total_samples)."""
    result = run_quasar(
        _chain(5),
        _config(
            StepSizeConfig(type="one_over_N"),
            ordering="backward_replay",
            max_samples=6,  # episode 1 = 4 samples, episode 2 cut at 2
        ),
    )
    final_N = result["checkpoints_N"][-1][1]
    assert sum(final_N.values()) == result["total_samples"] == 6


def test_backward_matches_forward_fixed_point():
    """Both orderings share fixed points: on the 3-chain both end ~1."""
    for ordering in ("forward", "backward_replay"):
        result = run_quasar(
            _chain(3),
            _config(
                StepSizeConfig(type="one_over_N"),
                ordering=ordering,
                max_samples=20_000,
            ),
        )
        final_Q = result["checkpoints"][-1][1]
        for (s, a), q in final_Q.items():
            assert abs(q - 1.0) < 5e-3, f"{ordering}: Q({s},{a}) = {q}"


def test_polynomial_converges_on_chain():
    result = run_quasar(
        _chain(3),
        _config(StepSizeConfig(type="polynomial", value=0.77), max_samples=20_000),
    )
    final_Q = result["checkpoints"][-1][1]
    for (s, a), q in final_Q.items():
        assert abs(q - 1.0) < 5e-2, f"Q({s},{a}) = {q}"


