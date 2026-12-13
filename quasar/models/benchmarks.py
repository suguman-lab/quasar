"""The nine benchmark MDPs, named as the paper names them.

This module is the single registry of *which* models QUASAR is evaluated on.
Before it existed the list was duplicated three times in three different naming
conventions (per-MDP stats, the head-to-head overlay, and the reviewer
artifact), which is how `firewire_abst_v1`, `tier3_firewire_abst_v1`, and
`firewire` all came to mean the same model.

An ``mdp_id`` is the directory name under ``models/built/`` and the ``mdp.id`` field of
a :class:`~quasar.core.config.RunConfig`. It is now the paper name verbatim --
``ij.3``, ``rabin.3``, ``csma`` -- so a reader never has to translate.

MEC-quotient variants
---------------------
Three benchmarks (the *daggered* set: ``philosophers.3``, ``pacman``,
``zeroconf``) contain non-terminal end components, by Storm's decomposition, and
therefore violate Assumption 1 in their original form. QUASAR trains on their MEC-quotient variant, ``<name>__collapsed``,
produced by :mod:`quasar.models.quotient`. The staged-PAC baseline always runs the
original, because it collapses MECs internally. :func:`training_id` encodes
that protocol so no caller has to remember it.

Legacy identifiers
------------------
Runs archived before the tier taxonomy was removed carry ids of the form
``tier3_rabin_3_v1``. Those bundles are immutable, so :data:`LEGACY_IDS` maps
them onto paper names for the results export. Nothing else should need it.
"""

from __future__ import annotations

from typing import Dict, List, Optional

#: Paper name -> the JANI source file in ``models/sources/``.
#: Row order of Table 1 in the paper is the insertion order of this mapping.
BENCHMARKS: Dict[str, str] = {
    "ij.3": "ij.3.v1.jani",
    "philosophers.3": "philosophers-mdp.3.v1.jani",
    "rabin.3": "rabin.3.v1.jani",
    "ij.10": "ij.10.v1.jani",
    "consensus.2": "consensus.2.v1.jani",
    "firewire": "firewire_abst.v1.jani",
    "pacman": "pacman.v2.jani",
    "zeroconf": "zeroconf.v1.jani",
    "csma": "csma.2-2.v1.jani",
}

#: Paper name -> the name of the reachability property in the JANI source.
PROPERTIES: Dict[str, str] = {
    "ij.3": "stable",
    "philosophers.3": "eat",
    "rabin.3": "live",
    "ij.10": "stable",
    "consensus.2": "c1",
    "firewire": "elected",
    "pacman": "crash",
    "zeroconf": "correct_max",
    "csma": "some_before",
}

#: Hand-written PRISM models under ``models/sources/small/``, each with a label
#: ``"target"``. Not part of Table 1. ``ec_toy`` is the appendix example on which
#: QUASAR overestimates because Assumption 1 fails.
SMALL_MODELS: tuple[str, ...] = ("ec_toy",)

#: Row order of Table 1.
TABLE1_ORDER: List[str] = list(BENCHMARKS)

#: Panel order of the paper's 3x3 figure grids, in reading order.
FIGURE_ORDER: List[str] = [
    "ij.3", "consensus.2", "ij.10",
    "firewire", "philosophers.3", "rabin.3",
    "csma", "pacman", "zeroconf",
]

#: The daggered benchmarks: they contain non-terminal end components, so QUASAR
#: trains on their MEC-quotient variant rather than the original. Checked against
#: Storm by tests/test_storm_build.py. (The submission listed csma instead of
#: philosophers.3; csma's only candidate is a zero sink, which is terminal.)
DAGGERED: tuple[str, ...] = ("philosophers.3", "pacman", "zeroconf")

#: Suffix marking a MEC-quotient variant (see :mod:`quasar.models.quotient`).
COLLAPSED_SUFFIX = "__collapsed"

#: Sample budget for a benchmark run, unless a config overrides it.
MAX_SAMPLES = 10_000_000

#: Pre-tier-removal ``mdp_id`` -> paper name. Archived run bundles are
#: content-addressed and cannot be rewritten, so the export reads through here.
LEGACY_IDS: Dict[str, str] = {
    f"tier3_{stem.replace('.', '_')}": name
    for name, jani in BENCHMARKS.items()
    for stem in [jani[: -len(".jani")]]
}


def is_collapsed(mdp_id: str) -> bool:
    """True for a MEC-quotient variant such as ``pacman__collapsed``."""
    return mdp_id.endswith(COLLAPSED_SUFFIX)


def base_name(mdp_id: str) -> str:
    """The benchmark a possibly-collapsed ``mdp_id`` belongs to."""
    return mdp_id[: -len(COLLAPSED_SUFFIX)] if is_collapsed(mdp_id) else mdp_id


def collapsed_id(name: str) -> str:
    """The MEC-quotient id of ``name``, whether or not it has been built."""
    return f"{base_name(name)}{COLLAPSED_SUFFIX}"


def training_id(name: str) -> str:
    """The model QUASAR trains on: the MEC quotient for the daggered
    benchmarks, the original otherwise. The staged-PAC baseline always trains
    on the original -- it collapses MECs internally -- so it does not go
    through here.
    """
    name = base_name(name)
    return collapsed_id(name) if name in DAGGERED else name


def jani_filename(name: str) -> str:
    """The JANI source under ``models/sources/`` for a benchmark."""
    return BENCHMARKS[base_name(name)]


def from_legacy_id(mdp_id: str) -> Optional[str]:
    """Translate a pre-tier-removal ``mdp_id`` to its paper name.

    ``tier3_csma_2-2_v1__collapsed`` -> ``csma__collapsed``. Returns ``None``
    for an id that names no benchmark in :data:`BENCHMARKS`.
    """
    stem = mdp_id[: -len(COLLAPSED_SUFFIX)] if is_collapsed(mdp_id) else mdp_id
    name = stem if stem in BENCHMARKS else LEGACY_IDS.get(stem)  # paper names pass through
    if name is None:
        return None
    return collapsed_id(name) if is_collapsed(mdp_id) else name
