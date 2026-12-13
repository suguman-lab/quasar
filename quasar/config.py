"""Run configuration: dataclasses, canonical JSON serialization, run_id hashing.

A `RunConfig` fully specifies what an experiment does. Two RunConfigs with
the same canonical-JSON representation produce the same run_id, which is the
directory name in runs/. This is the foundation of the content-addressed
audit layer: same config => same run_id => idempotent re-runs.

Float values are rounded to FLOAT_PRECISION before hashing to defeat
platform-specific JSON-float quirks.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Optional


FLOAT_PRECISION = 1e-12
RUN_ID_HEX_CHARS = 16


@dataclass(frozen=True)
class StepSizeConfig:
    type: str  # "one_over_N" | "constant" | "polynomial" | "hybrid"
    # Meaning of `value` per type: constant -> alpha; polynomial -> omega
    # (alpha = 1/N^omega); hybrid -> alpha_0 (alpha = min(alpha_0, 1/N^omega)).
    value: Optional[float] = None
    # Hybrid's decay exponent. None for every other type; omitted from the
    # canonical JSON when None so pre-existing run_ids are unchanged.
    omega: Optional[float] = None


@dataclass(frozen=True)
class EpsScheduleConfig:
    type: str  # "inverse_sqrt_t"
    floor: float


@dataclass(frozen=True)
class AlgoConfig:
    behavior: str  # "uniform" or "eps_greedy"
    step_size: StepSizeConfig
    eps_schedule: Optional[EpsScheduleConfig] = None  # required iff behavior == "eps_greedy"
    q_init: str = "zero"
    episode_cap_multiplier: int = 10
    # When the Eq.-4 update is applied. "forward": online, per step (the
    # original algorithm). "backward_replay": the episode is buffered and the
    # identical updates are applied in reverse chronological order at episode
    # end -- same fixed points, different propagation schedule (see CONTEXT.md
    # "Update ordering"). Omitted from canonical JSON at the "forward" default
    # so pre-existing run_ids are unchanged.
    update_ordering: str = "forward"


@dataclass(frozen=True)
class ExperimentConfig:
    max_samples: int
    seed: int
    checkpoint_schedule: str = "log_spaced"
    # Optional early-stop knobs. When convergence_eps is None the run exhausts
    # max_samples exactly as before AND these keys are dropped from the canonical
    # JSON (see RunConfig.canonical_json), so legacy run_ids are unchanged. A run
    # that *sets* convergence_eps is scientifically different (it may stop early),
    # so it legitimately hashes to a new run_id.
    convergence_eps: Optional[float] = None
    convergence_patience: int = 2
    # Which error the convergence criterion (early-stop + `converged` annotation)
    # is measured against: "v_error_s0" (default -- initial-state reachability, the
    # headline reach probability) or "q_error_max" (the full-table sup-norm
    # ||Q_t - Q*||_inf, i.e. the *whole* value function has settled). Since
    # q_error_max >= v_error_s0 always, a run that stops on q_error_max has already
    # passed the s0 bar, so both crossings are recoverable post-hoc from one run.
    # An output-changing knob (it moves the stop point), so it is content-addressed
    # in run_id -- but omitted from the canonical JSON at its "v_error_s0" default,
    # so every pre-existing run keeps its run_id (ADR 0003).
    convergence_metric: str = "v_error_s0"
    # Window factor W of the ground-truth-free rule (convergence_metric ==
    # "q_change"): stop at a checkpoint t once the table moved by less than
    # convergence_eps since the checkpoint at t/W, no pair was first visited in
    # between, and some pair had already been updated at t/W. Only meaningful for
    # "q_change", so it is omitted from the canonical JSON otherwise.
    convergence_window: int = 10
    # Optional wall-clock budget (seconds). When set, the learner stops once this
    # much wall-time has elapsed -- a *scientific* stopping rule (the run ends
    # earlier, producing a different result), so it is content-addressed (in
    # run_id) and three time-budget variants of the same config fork distinct
    # run_ids. Distinct from the SLURM --time ceiling, which is a pure safety
    # kill and stays out of the hash (see ADR 0004). Omitted from canonical JSON
    # when None so legacy run_ids are unchanged.
    max_wall_seconds: Optional[float] = None


@dataclass(frozen=True)
class MDPRef:
    #: The benchmark's paper name, e.g. ``"rabin.3"`` or ``"csma__collapsed"``
    #: (see :mod:`quasar.benchmarks`). Runs archived before the tier taxonomy
    #: was removed carry ids of the form ``tier3_rabin_3_v1``; those bundles are
    #: immutable and :func:`from_dict` still reads them.
    id: str


@dataclass(frozen=True)
class RunConfig:
    mdp: MDPRef
    algo: AlgoConfig
    experiment: ExperimentConfig

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return cls(
            # ``tier`` was dropped from MDPRef when the tier taxonomy was
            # removed; archived configs still carry it, so it is read and
            # discarded rather than rejected (ADR 0003).
            mdp=MDPRef(id=d["mdp"]["id"]),
            algo=AlgoConfig(
                behavior=d["algo"]["behavior"],
                step_size=StepSizeConfig(**d["algo"]["step_size"]),
                eps_schedule=(
                    EpsScheduleConfig(**d["algo"]["eps_schedule"])
                    if d["algo"].get("eps_schedule") is not None
                    else None
                ),
                q_init=d["algo"].get("q_init", "zero"),
                episode_cap_multiplier=d["algo"].get("episode_cap_multiplier", 10),
                update_ordering=d["algo"].get("update_ordering", "forward"),
            ),
            experiment=ExperimentConfig(**d["experiment"]),
        )

    def canonical_json(self) -> str:
        return json.dumps(
            _canonicalize_floats(self._canonical_dict()),
            sort_keys=True,
            separators=(",", ":"),
        )

    def _canonical_dict(self) -> dict:
        """to_dict, minus optional knobs left at their inert default.

        Early-stop is inactive when convergence_eps is None; in that case the
        convergence_* keys carry no scientific meaning, so we omit them from the
        hashed form. This keeps run_ids of pre-existing (early-stop-free) configs
        byte-identical to before this feature landed. Keys are only restored once
        convergence_eps is set, which correctly forks a new run_id.
        """
        d = self.to_dict()
        exp = d["experiment"]
        if self.experiment.convergence_eps is None:
            exp.pop("convergence_eps", None)
            exp.pop("convergence_patience", None)
        if self.experiment.max_wall_seconds is None:
            exp.pop("max_wall_seconds", None)
        algo = d["algo"]
        # Same omit-at-inert-default rule for the schedule/ordering extensions:
        # a config that doesn't use them hashes exactly as it did before they
        # existed, so every pre-existing run keeps its run_id.
        if self.algo.step_size.omega is None:
            algo["step_size"].pop("omega", None)
        if self.algo.update_ordering == "forward":
            algo.pop("update_ordering", None)
        # Convergence metric: omit at the "v_error_s0" default so every run that
        # predates this knob (and every run that keeps the default) hashes exactly
        # as before. Setting "q_error_max" moves the stop point, so it forks a new
        # run_id -- which is correct, the scientific output differs.
        if self.experiment.convergence_metric == "v_error_s0":
            exp.pop("convergence_metric", None)
        if self.experiment.convergence_metric != "q_change":
            exp.pop("convergence_window", None)
        return d

    def run_id(self) -> str:
        digest = hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
        return digest[:RUN_ID_HEX_CHARS]

    def validate(self) -> None:
        if self.algo.behavior == "eps_greedy" and self.algo.eps_schedule is None:
            raise ValueError("eps_greedy behavior requires eps_schedule")
        if self.algo.behavior == "uniform" and self.algo.eps_schedule is not None:
            raise ValueError("uniform behavior must not specify eps_schedule")
        ss = self.algo.step_size
        if ss.type == "constant" and ss.value is None:
            raise ValueError("constant step size requires value")
        if ss.type == "one_over_N" and ss.value is not None:
            raise ValueError("one_over_N step size must not specify value")
        if ss.type == "polynomial":
            if ss.value is None or not (0.5 < ss.value <= 1.0):
                raise ValueError(
                    "polynomial step size requires value (omega) in (0.5, 1] "
                    "-- the Robbins-Monro range"
                )
        if ss.type == "hybrid":
            if ss.value is None or not (0.0 < ss.value <= 1.0):
                raise ValueError("hybrid step size requires value (alpha_0) in (0, 1]")
            if ss.omega is None or not (0.5 < ss.omega <= 1.0):
                raise ValueError("hybrid step size requires omega in (0.5, 1]")
        if ss.type in ("one_over_N", "constant", "polynomial") and ss.omega is not None:
            raise ValueError(f"{ss.type} step size must not specify omega")
        if ss.type not in ("one_over_N", "constant", "polynomial", "hybrid"):
            raise ValueError(f"unknown step size type: {ss.type!r}")
        if self.algo.update_ordering not in ("forward", "backward_replay"):
            raise ValueError(
                f"unknown update_ordering: {self.algo.update_ordering!r}"
            )
        if self.algo.episode_cap_multiplier < 1:
            raise ValueError("episode_cap_multiplier must be >= 1")
        if self.experiment.max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        if (
            self.experiment.convergence_eps is not None
            and self.experiment.convergence_eps <= 0
        ):
            raise ValueError("convergence_eps must be > 0 when set")
        if self.experiment.convergence_patience < 1:
            raise ValueError("convergence_patience must be >= 1")
        if self.experiment.convergence_metric not in ("v_error_s0", "q_error_max", "q_change"):
            raise ValueError(
                "convergence_metric must be 'v_error_s0', 'q_error_max' or 'q_change', "
                f"got {self.experiment.convergence_metric!r}"
            )
        if (
            self.experiment.max_wall_seconds is not None
            and self.experiment.max_wall_seconds <= 0
        ):
            raise ValueError("max_wall_seconds must be > 0 when set")


def _canonicalize_floats(obj):
    if isinstance(obj, float):
        return round(obj / FLOAT_PRECISION) * FLOAT_PRECISION
    if isinstance(obj, dict):
        return {k: _canonicalize_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_floats(v) for v in obj]
    return obj
