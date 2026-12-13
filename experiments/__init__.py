"""Self-contained studies that generate their own MDPs.

Unlike the analyses in :mod:`analysis`, which read stored results, a module here
constructs its own models in memory and runs the learner on them. That makes each
one reproducible from this repo alone, with no dependency on a run archive.

:mod:`experiments.schedule_ordering_scaling` is the study the paper draws on: it
sweeps random-walk chains of increasing goal depth to measure how
samples-to-convergence scales, which is the mechanism behind the update-ordering
result on the real benchmarks.

The broader hypothesis-driven experiment framework (declarative specs, the
enumerate -> dispatch -> verdict driver, and the end-component studies that
needed generated Assumption-1 violators) lives in the private lab repo, since it
depends on the cluster loop and on MDP families this repo no longer ships.
"""

from __future__ import annotations

# Mirror the env bootstrap done by quasar/generators so `from mdp import MDP`
# resolves no matter which package is imported first (idempotent).
import sys as _sys
from pathlib import Path as _Path

_ENV = _Path(__file__).resolve().parent.parent / "env"
if _ENV.is_dir() and str(_ENV) not in _sys.path:
    _sys.path.insert(0, str(_ENV))
