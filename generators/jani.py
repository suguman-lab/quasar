"""Load the nine benchmark MDPs from their JANI sources.

Wraps the pinned benchmark environment's ``convert_jani_to_mdp`` (the ``env/``
submodule, put on ``sys.path`` by :mod:`generators`) and tags each model with
its paper name. The JANI sources themselves are committed under
``mdp_models/``; :mod:`quasar.benchmarks` owns the name -> filename mapping.

Three of the nine (``csma``, ``pacman``, ``zeroconf``) contain non-terminal end
components and so violate Assumption 1 in their original form. They are loaded
anyway -- their Q*/V* are still well defined, and QUASAR trains on the
MEC-quotient variant that :mod:`generators.collapse` derives from them. Pass
``require_no_mec=True`` to drop them instead.

The converter writes a good deal of progress detail to stdout. Wrap calls in
``contextlib.redirect_stdout`` when that would drown a notebook cell.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from mdp import MDP
from convert_jani_to_mdp import convert_jani_to_mdp

from generators.mec_detector import satisfies_no_mec_assumption
from quasar.benchmarks import BENCHMARKS, TABLE1_ORDER, jani_filename

REPO_ROOT = Path(__file__).resolve().parent.parent
JANI_DIR = REPO_ROOT / "mdp_models"


def load_jani(name: str) -> tuple[MDP, dict, str]:
    """Load one benchmark by its paper name, e.g. ``load_jani("ij.3")``.

    Returns ``(mdp, gen_config, mdp_id)``, where ``mdp_id`` is the paper name
    -- the directory this model is stored under in ``mdps/``.
    """
    if name not in BENCHMARKS:
        raise KeyError(f"unknown benchmark {name!r}; expected one of {TABLE1_ORDER}")
    path = JANI_DIR / jani_filename(name)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing -- run scripts/download_jani_benchmarks.sh"
        )
    mdp = convert_jani_to_mdp(str(path))
    gen_config = {
        "name": "jani",
        "benchmark": name,
        "jani_filename": path.name,
        "satisfies_no_mec_assumption": satisfies_no_mec_assumption(mdp),
        "n_states": len(mdp.states),
    }
    return mdp, gen_config, name


def all_benchmarks(
    names: Sequence[str] | None = None, require_no_mec: bool = False
) -> list[tuple[MDP, dict, str]]:
    """Load the nine benchmarks (or the subset named), in Table 1 order.

    With ``require_no_mec=True`` the three MEC-bearing models are dropped, which
    is what a caller wants when it needs Assumption 1 to hold on the original
    model rather than on its MEC quotient.
    """
    out = []
    for name in names if names is not None else TABLE1_ORDER:
        mdp, cfg, mdp_id = load_jani(name)
        if require_no_mec and not cfg["satisfies_no_mec_assumption"]:
            continue
        out.append((mdp, cfg, mdp_id))
    return out
