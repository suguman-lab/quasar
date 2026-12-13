"""One interface over a run's artifacts: the run bundle.

``runs/<nickname>_<run_id>/`` holds everything one run produced:

    config.json         the RunConfig that content-addresses the run (ADR 0003)
    summary.json        headline outcome; written LAST, so existence == complete
    checkpoints.npz     t / Q / N / wall arrays (see KEY_*; ADR 0002)
    metrics.parquet     per-checkpoint derived metrics
    trajectory.parquet  opt-in per-step log (--raw-trajectory; legacy runs only)

Every consumer used to cross this seam raw: ``np.load`` with hardcoded key
names, ``load_mdp`` plus a locally rebuilt ``{state: i}`` dict, and a private
copy of the "prefer N, fall back to trajectory" coverage rule. :class:`RunBundle`
concentrates all of that behind one interface -- ask it for ``Q``, ``N``,
``qindex``, ``q_star``, ``summary`` -- so the file formats, the npz key names,
the index-ordering invariant, and the coverage fallback stay implementation.

The npz key names are module constants: the one writer (``quasar.runner``) and
this one reader import the same names, so the checkpoint schema cannot drift.

ADR 0002 named ``analysis/visits.py::load_visits`` as the single coverage
helper; that helper now lives here (behind the bundle's ``N`` property). Same
rule, one module earlier in the import graph so the runner can share the
schema constants without importing analysis code.
"""

from __future__ import annotations

import json
from functools import cached_property, lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from quasar.paths import mdps_dir, resolve_run_path
from quasar.qtable import QIndex

# --- bundle file names -----------------------------------------------------

CHECKPOINTS_FILE = "checkpoints.npz"
CONFIG_FILE = "config.json"
SUMMARY_FILE = "summary.json"
METRICS_FILE = "metrics.parquet"
TRAJECTORY_FILE = "trajectory.parquet"

# --- checkpoints.npz array names (written by quasar.runner, read here) ------

KEY_T = "t"  # (n_ckpt,) int64 sample counts
KEY_Q = "Q"  # (n_ckpt, |S|, |A|) float64, NaN for never-defined (s, a)
KEY_N = "N"  # (n_ckpt, |S|, |A|) int64 cumulative visit counts (ADR 0002)
KEY_WALL = "wall"  # (n_ckpt,) float64 wall-clock seconds; absent on old runs


def is_run_complete(run_id: str) -> bool:
    """True iff the run's bundle exists and is complete.

    ``summary.json`` is written last by the runner, so its existence is the
    idempotence marker every enumerator keys skip/resume on.
    """
    run_dir = resolve_run_path(run_id)
    return run_dir is not None and (run_dir / SUMMARY_FILE).exists()


@lru_cache(maxsize=8)
def _load_mdp_cached(mdp_dir: str):
    """Process-wide MDP cache: a run set's 30 seeds share one parsed MDP."""
    from quasar.mdp_io import load_mdp

    return load_mdp(Path(mdp_dir))


class RunBundle:
    """Lazy, cached view of one run plus the MDP it ran on.

    ``__init__`` reads nothing; each artifact loads on first access and is
    cached on the instance. The MDP side (states/actions/ground truth, shared
    by every seed of a run set) is additionally cached process-wide. Treat the
    returned MDP and arrays as read-only.

    ``mdp_dir`` is resolved from the run's own ``config.json`` (falling back to
    ``summary.json`` for hand-built fixtures); pass it explicitly to point a
    bundle at a non-standard MDP location.
    """

    def __init__(self, run_dir: Path, mdp_dir: Optional[Path] = None) -> None:
        self.run_dir = Path(run_dir)
        self._mdp_dir_override = Path(mdp_dir) if mdp_dir is not None else None

    # -- identity -------------------------------------------------------

    @cached_property
    def config(self) -> dict:
        with (self.run_dir / CONFIG_FILE).open() as f:
            return json.load(f)

    @cached_property
    def summary(self) -> dict:
        with (self.run_dir / SUMMARY_FILE).open() as f:
            return json.load(f)

    @property
    def is_complete(self) -> bool:
        return (self.run_dir / SUMMARY_FILE).exists()

    @cached_property
    def mdp_id(self) -> str:
        if (self.run_dir / CONFIG_FILE).exists():
            return self.config["mdp"]["id"]
        return self.summary["mdp_id"]

    @cached_property
    def mdp_dir(self) -> Path:
        if self._mdp_dir_override is not None:
            return self._mdp_dir_override
        return mdps_dir() / self.mdp_id

    # -- MDP side (shared across the run set's seeds) --------------------

    @cached_property
    def _mdp_triple(self):
        return _load_mdp_cached(str(self.mdp_dir))

    @property
    def mdp(self):
        return self._mdp_triple[0]

    @cached_property
    def qindex(self) -> QIndex:
        _, state_index, action_index = self._mdp_triple
        return QIndex(state_index, action_index)

    @property
    def state_index(self) -> List:
        return self.qindex.state_index

    @property
    def action_index(self) -> List:
        return self.qindex.action_index

    @cached_property
    def _ground_truth(self) -> Tuple[np.ndarray, np.ndarray]:
        from quasar.mdp_io import load_ground_truth

        return load_ground_truth(self.mdp_dir)

    @property
    def q_star(self) -> np.ndarray:
        """(|S|, |A|) float64, NaN for missing (s, a)."""
        return self._ground_truth[0]

    @property
    def v_star(self) -> np.ndarray:
        """(|S|,) float64."""
        return self._ground_truth[1]

    # -- run side ---------------------------------------------------------

    @cached_property
    def _checkpoints(self):
        return np.load(self.run_dir / CHECKPOINTS_FILE)

    @cached_property
    def t(self) -> np.ndarray:
        """(n_ckpt,) sample counts at which Q/N were snapshotted."""
        return self._checkpoints[KEY_T]

    @cached_property
    def Q(self) -> np.ndarray:
        """(n_ckpt, |S|, |A|) learned Q snapshots, axes ordered by qindex."""
        return self._checkpoints[KEY_Q]

    @cached_property
    def wall(self) -> Optional[np.ndarray]:
        """(n_ckpt,) wall-clock seconds per checkpoint, or None on old runs."""
        ck = self._checkpoints
        if KEY_WALL in ck.files and len(ck[KEY_WALL]) == len(self.t):
            return ck[KEY_WALL]
        return None

    @cached_property
    def N(self) -> np.ndarray:
        """(n_ckpt, |S|, |A|) cumulative visit counts -- the coverage source.

        ``N[k] > 0`` is the canonical "pair visited by checkpoint k" test
        (an unvisited pair reads the same init 0.0 in ``Q`` as one that
        converged to 0). Prefers the stored tensor; reconstructs from the
        legacy trajectory for pre-ADR-0002 runs; all-zeros if neither exists.
        """
        _, N = load_visits(self.run_dir, self.state_index, self.action_index)
        return N

    @cached_property
    def metrics(self):
        """metrics.parquet as a DataFrame, or None if absent."""
        path = self.run_dir / METRICS_FILE
        if not path.exists():
            return None
        import pandas as pd

        return pd.read_parquet(path)


# --- coverage loading (ADR 0002), shared by RunBundle.N and tests -----------


def load_visits(
    run_dir: Path, state_index: List, action_index: List
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(t_array, N)`` for a run, aligned to ``(state_index, action_index)``.

    ``N[k, i, j]`` is the cumulative number of times pair
    ``(state_index[i], action_index[j])`` had been sampled by checkpoint ``t_array[k]``.
    Coverage at checkpoint ``k`` is ``N[k] > 0``.

    Resolution order:
      1. the ``N`` array stored in ``checkpoints.npz`` (default for new runs);
      2. reconstructed from ``trajectory.parquet`` (legacy runs predating ``N``);
      3. all-zeros (neither present -- nothing known visited).

    Prefer :attr:`RunBundle.N`; this function exists for callers that hold
    indices but no full bundle (tests, hand-built fixtures).
    """
    run_dir = Path(run_dir)
    ckpt = np.load(run_dir / CHECKPOINTS_FILE)
    t_array = ckpt[KEY_T]

    if KEY_N in ckpt.files:
        return t_array, ckpt[KEY_N]

    traj_path = run_dir / TRAJECTORY_FILE
    if traj_path.exists():
        return t_array, _visits_from_trajectory(
            traj_path, t_array, state_index, action_index
        )

    n_s, n_a = len(state_index), len(action_index)
    return t_array, np.zeros((len(t_array), n_s, n_a), dtype=np.int64)


def _visits_from_trajectory(
    traj_path: Path,
    t_array: np.ndarray,
    state_index: List,
    action_index: List,
) -> np.ndarray:
    """Rebuild the visit-count tensor from a legacy per-step trajectory.

    Reproduces the exact semantics the old inspector used: a pair's count at
    checkpoint ``t_k`` is ``searchsorted(sample_times, t_k, side="right")`` -- the
    number of its samples with ``t <= t_k``. The trajectory stores ``s``/``a`` as
    ``str(...)`` (Arrow column uniformity), so we key the index by ``str``.
    """
    import pandas as pd

    traj = pd.read_parquet(traj_path, columns=["t", "s", "a"])
    s_to_i = {str(s): i for i, s in enumerate(state_index)}
    a_to_j = {str(a): j for j, a in enumerate(action_index)}
    n_s, n_a = len(state_index), len(action_index)
    N = np.zeros((len(t_array), n_s, n_a), dtype=np.int64)
    for (s, a), g in traj.groupby(["s", "a"]):
        i = s_to_i.get(str(s))
        j = a_to_j.get(str(a))
        if i is None or j is None:
            continue
        sample_times = g["t"].to_numpy()
        N[:, i, j] = np.searchsorted(sample_times, t_array, side="right")
    return N
