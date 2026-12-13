"""The algorithm vocabulary: what can vary in a run, and what the paper reports.

These constants used to live in ``dispatch/`` because that is where sweeps are
enumerated. That made the *analysis* layer depend on the *cluster* layer for
its vocabulary -- ``comparison.overlay`` and ``experiments.spec`` both imported
from ``dispatch`` just to learn which behaviors exist. The knowledge is about
the algorithm, not about SLURM, so it belongs here.

Two groups of names live in this module:

* the **axes** of the sweep grid (:data:`BEHAVIORS`, :data:`STEP_SIZES`,
  :data:`UPDATE_ORDERINGS`) -- every value that may appear in an
  :class:`~quasar.config.AlgoConfig`;
* the **three configurations the paper reports** (:data:`REPORTED`), which name
  the specific points in that grid the results are drawn from.

A behavior string is content-addressed into the ``run_id`` of every completed
run, so a value may be added but never renamed once runs exist under it. That
is why ``"amogh"`` survives alongside ``"pac"``: it is the label the 2026-06
sweep ran under, and ~26 archived bundles hash it (ADR 0007).
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Sequence

from quasar.benchmarks import base_name, training_id

# --- sweep axes --------------------------------------------------------------

#: QUASAR's own exploration behaviors. ``eps_greedy`` additionally requires an
#: :class:`~quasar.config.EpsScheduleConfig`.
BEHAVIORS: tuple[str, ...] = ("uniform", "eps_greedy")

#: ``algo.behavior`` value routing a config to the staged-PAC baseline learner.
PAC_BEHAVIOR = "pac"

#: The label the 2026-06 paper-reproduction sweep ran under, before the
#: rename in ADR 0007. Its completed run_ids hash this string, so it stays
#: readable forever; new configs must use :data:`PAC_BEHAVIOR`.
LEGACY_PAC_BEHAVIOR = "amogh"

#: Both strings meaning "the staged-PAC learner" -- use when classifying
#: archived runs, so pre-rename bundles keep matching.
PAC_BEHAVIORS: tuple[str, ...] = (PAC_BEHAVIOR, LEGACY_PAC_BEHAVIOR)

#: Step-size schedule types. ``value`` means alpha for ``constant``, omega for
#: ``polynomial`` (alpha = 1/N^omega), and alpha_0 for ``hybrid``.
STEP_SIZE_TYPES: tuple[str, ...] = ("one_over_N", "constant", "polynomial", "hybrid")

#: The step sizes of the canonical sweep grid.
STEP_SIZES: list[dict] = [
    {"type": "one_over_N", "value": None},
    {"type": "constant", "value": 0.01},
    {"type": "constant", "value": 0.05},
    {"type": "constant", "value": 0.1},
    {"type": "constant", "value": 0.3},
]

#: When the Eq.-4 update is applied -- see CONTEXT.md, "Update ordering".
UPDATE_ORDERINGS: tuple[str, ...] = ("forward", "backward_replay")

#: Exploration floor for the ``eps_greedy`` behavior.
EPS_FLOOR = 0.01


# --- the configurations the paper reports ------------------------------------


class Algorithm(NamedTuple):
    """One of the three configurations the paper's results are drawn from.

    ``behaviors`` / ``step_size_type`` / ``update_ordering`` are the fields to
    match against a run's ``summary.json`` when classifying archived runs;
    ``None`` means "unconstrained" (the staged-PAC learner has no QUASAR
    step-size or ordering of its own).
    """

    key: str
    label: str
    behaviors: tuple[str, ...]
    step_size_type: Optional[str]
    update_ordering: Optional[str]
    #: True when this algorithm trains on the MEC-quotient variant of the
    #: daggered benchmarks (see :func:`quasar.benchmarks.training_id`).
    trains_on_collapsed: bool


QUASAR_BR = Algorithm(
    key="quasar-br",
    label="QUASAR (backward replay, 1/N)",
    behaviors=("uniform",),
    step_size_type="one_over_N",
    update_ordering="backward_replay",
    trains_on_collapsed=True,
)

QUASAR_NAIVE = Algorithm(
    key="quasar-naive",
    label="QUASAR (forward, 1/N)",
    behaviors=("uniform",),
    step_size_type="one_over_N",
    update_ordering="forward",
    trains_on_collapsed=True,
)

STAGED_PAC = Algorithm(
    key="staged-pac",
    label="Staged PAC",
    behaviors=PAC_BEHAVIORS,
    step_size_type=None,
    update_ordering=None,
    # The baseline collapses MECs internally, so it always runs the original.
    trains_on_collapsed=False,
)

#: The three reported configurations, in the order figures and tables use.
REPORTED: Dict[str, Algorithm] = {
    a.key: a for a in (QUASAR_BR, QUASAR_NAIVE, STAGED_PAC)
}

#: Seeds run for every (benchmark, algorithm) cell.
SEEDS: Sequence[int] = range(15)


def expected_mdp_id(algo: Algorithm, benchmark: str) -> str:
    """The model ``algo`` is supposed to train on for ``benchmark``.

    QUASAR trains on the MEC quotient of the daggered benchmarks; the
    staged-PAC baseline always trains on the original.
    """
    return training_id(benchmark) if algo.trains_on_collapsed else base_name(benchmark)


def on_protocol(algo: Algorithm, mdp_id: str) -> bool:
    """Whether a run of ``algo`` against ``mdp_id`` is part of the reported set.

    The archive contains off-protocol exploratory runs -- notably staged-PAC
    against ``csma__collapsed`` / ``pacman__collapsed`` / ``zeroconf__collapsed``
    for seeds 0-2 only. Those are not the published baseline (which collapses
    MECs internally and therefore runs the original model), so they must be
    excluded from results rather than treated as duplicate candidates.
    """
    return mdp_id == expected_mdp_id(algo, base_name(mdp_id))


def classify(summary: dict) -> Optional[Algorithm]:
    """Which reported algorithm produced a run, from its ``summary.json``.

    Returns ``None`` for a run outside the three reported configurations --
    the archive holds many such runs (other step sizes, other orderings,
    eps-greedy), and they are simply not part of the published results.
    """
    behavior = summary.get("behavior")
    for algo in REPORTED.values():
        if behavior not in algo.behaviors:
            continue
        if algo.step_size_type is not None:
            if summary.get("step_size_type") != algo.step_size_type:
                continue
        if algo.update_ordering is not None:
            if summary.get("update_ordering") != algo.update_ordering:
                continue
        return algo
    return None
