"""Analysis & plotting for QUASAR runs (metrics, inspectors).

Self-bootstraps the pinned benchmark env so `from mdp import MDP` resolves even
when an analysis module is imported before the quasar package.
"""
import sys as _sys
from pathlib import Path as _Path

_ENV = _Path(__file__).resolve().parent.parent / "env"
if _ENV.is_dir() and str(_ENV) not in _sys.path:
    _sys.path.insert(0, str(_ENV))
