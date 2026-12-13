"""QUASAR — the Q-learning track for maximum-reachability in MDPs.

QUASAR is a model-free Q-learning algorithm that converges almost surely to
the optimal maximum-reachability values, with an asymptotic guarantee. It runs
against the upstream model-free reachability benchmark environment
(`asymptotic-ltl-reachability`; see the README citation) as its testbed.

The name is the single source of truth for this project's branding; import
``__project__`` / ``__tagline__`` rather than hard-coding the string elsewhere.
"""

from __future__ import annotations

# --- benchmark-env bootstrap -------------------------------------------------
# The upstream benchmark repo (the pinned `env/` git submodule) is a flat-layout
# project, so
# its modules import as top-level names (`mdp`, `mdp_simulator`,
# `ltl_reachability_learner`). Put `env/` on sys.path so `from mdp import MDP`
# resolves no matter which package is imported first. Idempotent.
import sys as _sys
from pathlib import Path as _Path

_ENV = _Path(__file__).resolve().parent.parent / "env"
if _ENV.is_dir() and str(_ENV) not in _sys.path:
    _sys.path.insert(0, str(_ENV))
# -----------------------------------------------------------------------------

# Q-learning Under Almost-Sure Asymptotics for Reachability
__project__ = "QUASAR"
__tagline__ = "Q-learning Under Almost-Sure Asymptotics for Reachability"
__subtitle__ = (
    "A model-free Q-learning algorithm that converges almost surely "
    "to optimal reachability values."
)
