"""Pytest bootstrap.

Tests do `from mdp import MDP` / `from mdp_simulator import MDPSimulator`
directly, so put the pinned benchmark env (`env/` submodule) on sys.path before
collection. Mirrors the shim in quasar/__init__.py.
"""
import sys
from pathlib import Path

_ENV = Path(__file__).resolve().parent / "env"
if _ENV.is_dir() and str(_ENV) not in sys.path:
    sys.path.insert(0, str(_ENV))
