"""Canonical hashing of RunConfig is stable and discriminative."""

from quasar.core.config import (
    AlgoConfig,
    EpsScheduleConfig,
    ExperimentConfig,
    MDPRef,
    RunConfig,
    StepSizeConfig,
)


def _basic_config(seed: int = 0, alpha: float = 0.1) -> RunConfig:
    return RunConfig(
        mdp=MDPRef(id="chain_L3_pstall0.00"),
        algo=AlgoConfig(
            behavior="uniform",
            step_size=StepSizeConfig(type="constant", value=alpha),
        ),
        experiment=ExperimentConfig(max_samples=1000, seed=seed),
    )


def test_run_id_is_stable_across_constructions():
    a = _basic_config(seed=42).run_id()
    b = _basic_config(seed=42).run_id()
    assert a == b
    assert len(a) == 16


def test_run_id_differs_on_seed():
    a = _basic_config(seed=0).run_id()
    b = _basic_config(seed=1).run_id()
    assert a != b


def test_run_id_differs_on_alpha():
    a = _basic_config(alpha=0.1).run_id()
    b = _basic_config(alpha=0.3).run_id()
    assert a != b


def test_from_dict_round_trip():
    cfg = _basic_config(seed=7, alpha=0.05)
    d = cfg.to_dict()
    cfg2 = RunConfig.from_dict(d)
    assert cfg.run_id() == cfg2.run_id()


def test_run_id_unchanged_when_convergence_unset():
    """The load-bearing guard: a config that does not opt into early-stop must
    not carry the convergence fields into its hash at all, so adding the feature
    cannot fork the run_id of a config that ignores it (ADR 0003).

    The golden below was recomputed when the tier taxonomy was dropped: removing
    ``MDPRef.tier`` changes canonical_json, hence every run_id (ADR 0008). It no
    longer certifies continuity with the 2026-06 archive -- it pins the hash
    going forward, and pins the *omissions* the two asserts below check.
    """
    cfg = RunConfig(
        mdp=MDPRef(id="chain_L3_pstall0.00"),
        algo=AlgoConfig(
            behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)
        ),
        experiment=ExperimentConfig(max_samples=1000, seed=42),
    )
    assert cfg.run_id() == "ba592c42122a9690"
    assert "convergence" not in cfg.canonical_json()
    # max_wall_seconds (ADR 0004) is omitted the same way, so the golden holds.
    assert "max_wall_seconds" not in cfg.canonical_json()
    # The dropped tier is not smuggled back in under any spelling (ADR 0008).
    assert "tier" not in cfg.canonical_json()


def test_run_id_changes_when_max_wall_set():
    """max_wall_seconds is a scientific stop (ADR 0004): None omits it (golden
    above unchanged); setting it forks a distinct run_id."""
    base = ExperimentConfig(max_samples=1000, seed=42)
    capped = ExperimentConfig(max_samples=1000, seed=42, max_wall_seconds=7200)
    mk = lambda exp: RunConfig(
        mdp=MDPRef(id="x"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)),
        experiment=exp,
    )
    assert mk(base).run_id() != mk(capped).run_id()
    assert "max_wall_seconds" in mk(capped).canonical_json()
    # round-trips through from_dict (new field deserializes)
    import json
    rt = RunConfig.from_dict(json.loads(mk(capped).canonical_json()))
    assert rt.run_id() == mk(capped).run_id()


def test_run_id_changes_when_convergence_set():
    base = ExperimentConfig(max_samples=1000, seed=42)
    conv = ExperimentConfig(max_samples=1000, seed=42, convergence_eps=0.01)
    mk = lambda exp: RunConfig(
        mdp=MDPRef(id="x"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)),
        experiment=exp,
    )
    assert mk(base).run_id() != mk(conv).run_id()
    assert "convergence_eps" in mk(conv).canonical_json()


def test_run_id_unchanged_at_default_convergence_metric():
    """convergence_metric defaults to v_error_s0 and is omitted from the hash at
    that default, so the golden run_id above is unmoved by the knob's existence."""
    cfg = RunConfig(
        mdp=MDPRef(id="chain_L3_pstall0.00"),
        algo=AlgoConfig(
            behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)
        ),
        experiment=ExperimentConfig(
            max_samples=1000, seed=42, convergence_metric="v_error_s0"
        ),
    )
    assert cfg.run_id() == "ba592c42122a9690"
    assert "convergence_metric" not in cfg.canonical_json()


def test_run_id_changes_when_convergence_metric_supnorm():
    """Stopping on q_error_max moves the stop point -> scientifically distinct run,
    so it must fork a new run_id and round-trip through from_dict."""
    import json
    base = ExperimentConfig(max_samples=1000, seed=42, convergence_eps=0.001)
    sup = ExperimentConfig(
        max_samples=1000, seed=42, convergence_eps=0.001,
        convergence_metric="q_error_max",
    )
    mk = lambda exp: RunConfig(
        mdp=MDPRef(id="x"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)),
        experiment=exp,
    )
    assert mk(base).run_id() != mk(sup).run_id()
    assert "q_error_max" in mk(sup).canonical_json()
    rt = RunConfig.from_dict(json.loads(mk(sup).canonical_json()))
    assert rt.run_id() == mk(sup).run_id()


def test_validate_rejects_unknown_convergence_metric():
    cfg = RunConfig(
        mdp=MDPRef(id="x"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)),
        experiment=ExperimentConfig(max_samples=100, seed=0, convergence_metric="bogus"),
    )
    try:
        cfg.validate()
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown convergence_metric")


def test_legacy_dict_without_convergence_keys_roundtrips():
    """A config.json written before this feature (no convergence_* keys) must
    deserialize and hash identically to a default-constructed config."""
    cfg = _basic_config(seed=7)
    legacy = cfg.to_dict()
    legacy["experiment"].pop("convergence_eps", None)
    legacy["experiment"].pop("convergence_patience", None)
    assert RunConfig.from_dict(legacy).run_id() == cfg.run_id()


def test_legacy_dict_with_tier_key_is_read_and_discarded():
    """An archived config.json still carries ``mdp.tier`` (ADR 0008). It must
    deserialize -- those bundles are immutable -- and the discarded key must not
    reappear in the hash, so it reads back as a plain tier-free config."""
    cfg = _basic_config(seed=7)
    archived = cfg.to_dict()
    archived["mdp"]["tier"] = 1
    assert RunConfig.from_dict(archived).run_id() == cfg.run_id()
    assert "tier" not in RunConfig.from_dict(archived).canonical_json()


def test_validate_rejects_bad_convergence():
    mk = lambda **kw: RunConfig(
        mdp=MDPRef(id="x"),
        algo=AlgoConfig(behavior="uniform", step_size=StepSizeConfig(type="constant", value=0.1)),
        experiment=ExperimentConfig(max_samples=100, seed=0, **kw),
    )
    for bad in (mk(convergence_eps=0.0), mk(convergence_eps=-1.0), mk(convergence_patience=0)):
        try:
            bad.validate()
        except ValueError:
            continue
        raise AssertionError("expected ValueError for invalid convergence params")


def test_eps_greedy_requires_eps_schedule():
    cfg = RunConfig(
        mdp=MDPRef(id="x"),
        algo=AlgoConfig(
            behavior="eps_greedy",
            step_size=StepSizeConfig(type="one_over_N"),
            eps_schedule=None,
        ),
        experiment=ExperimentConfig(max_samples=100, seed=0),
    )
    try:
        cfg.validate()
    except ValueError:
        return
    raise AssertionError("expected ValueError for missing eps_schedule")


def test_uniform_rejects_eps_schedule():
    cfg = RunConfig(
        mdp=MDPRef(id="x"),
        algo=AlgoConfig(
            behavior="uniform",
            step_size=StepSizeConfig(type="one_over_N"),
            eps_schedule=EpsScheduleConfig(type="inverse_sqrt_t", floor=0.01),
        ),
        experiment=ExperimentConfig(max_samples=100, seed=0),
    )
    try:
        cfg.validate()
    except ValueError:
        return
    raise AssertionError("expected ValueError for uniform + eps_schedule")
