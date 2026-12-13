"""Filesystem layout for runs/ and models/built/, with environment overrides.

Deliberately dependency-free (stdlib only) so analysis code can
resolve run folders WITHOUT importing the simulation stack (mdp_simulator et
al.). The defaults are REPO_ROOT-relative for local dev; on the cluster the
dispatcher sets QUASAR_RUNS_ROOT / QUASAR_MDP_ROOT to persistent project storage
so that ephemeral per-commit code snapshots all share one durable data tree.
"""

from __future__ import annotations

import os
from pathlib import Path

from quasar.runs.nicknames import run_id_from_folder


REPO_ROOT = Path(__file__).resolve().parents[2]


def runs_dir() -> Path:
    """Root for run output bundles (override: QUASAR_RUNS_ROOT)."""
    override = os.environ.get("QUASAR_RUNS_ROOT")
    return Path(override) if override else REPO_ROOT / "runs"


def mdps_dir() -> Path:
    """Root for generated MDP artifacts (override: QUASAR_MDP_ROOT)."""
    override = os.environ.get("QUASAR_MDP_ROOT")
    return Path(override) if override else REPO_ROOT / "models" / "built"


def resolve_run_path(run_id: str) -> Path | None:
    """Find an existing run folder by hash. Supports both the legacy hash-only
    layout (`runs/{run_id}/`) and the nicknamed layout (`runs/{nickname}_{run_id}/`).

    Returns None if no folder matches. The hash is the source of truth; the
    nickname is purely cosmetic, so we match by suffix.
    """
    d = runs_dir()
    if not d.exists():
        return None
    for p in d.iterdir():
        if not p.is_dir():
            continue
        if run_id_from_folder(p.name) == run_id:
            return p
    return None
