"""Indexed Q-table adapter: the one place that owns the sparse-dict <-> dense-array
bijection for a fixed (state_index, action_index) ordering.

The learner produces a sparse ``Dict[(state, action), float]`` Q-table; everything
downstream (checkpoints.npz, metric computation, greedy-policy extraction) works on a
dense ``(|S|, |A|)`` array with NaN marking (s, a) pairs that are absent from the dict.
That dict->array conversion, keyed off the *same* state/action ordering used on disk,
used to be reimplemented at every call site (runner, metrics). ``QIndex`` concentrates
it behind a tiny interface so the indexing invariant -- "array axis order matches the
stored index" -- lives and is tested in exactly one place.

Dependency-light (stdlib + numpy) on purpose, like :mod:`quasar.runs.paths`, so analysis
code can build dense arrays without importing the simulation stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class QIndex:
    """Bijection between (state, action) labels and dense array axes.

    ``state_index[i]`` is the state on axis 0 row ``i``; ``action_index[j]`` is the
    action on axis 1 column ``j``. The hash from these orderings is the source of
    truth for ``checkpoints.npz`` and ``q_star.npz`` -- pass the *same* orderings
    that :func:`quasar.models.mdp_io.load_mdp` returns.
    """

    state_index: List[Hashable]
    action_index: List[Hashable]

    def __post_init__(self) -> None:
        # Derived lookup maps. Not dataclass fields, so eq/repr stay keyed on the
        # two index lists; frozen=True requires object.__setattr__ to populate them.
        object.__setattr__(
            self, "_s_to_i", {s: i for i, s in enumerate(self.state_index)}
        )
        object.__setattr__(
            self, "_a_to_j", {a: j for j, a in enumerate(self.action_index)}
        )

    @property
    def shape(self) -> Tuple[int, int]:
        return (len(self.state_index), len(self.action_index))

    @property
    def s_to_i(self) -> Dict[Hashable, int]:
        """``{state: axis-0 row}`` lookup. Treat as read-only."""
        return self._s_to_i  # type: ignore[attr-defined]

    @property
    def a_to_j(self) -> Dict[Hashable, int]:
        """``{action: axis-1 column}`` lookup. Treat as read-only."""
        return self._a_to_j  # type: ignore[attr-defined]

    def to_array(self, q_dict: Dict[Tuple[Hashable, Hashable], float]) -> np.ndarray:
        """Dense ``(|S|, |A|)`` view of a sparse Q-table; NaN for missing (s, a)."""
        s_to_i = self._s_to_i  # type: ignore[attr-defined]
        a_to_j = self._a_to_j  # type: ignore[attr-defined]
        out = np.full(self.shape, np.nan, dtype=np.float64)
        for (s, a), q in q_dict.items():
            out[s_to_i[s], a_to_j[a]] = q
        return out

    def stack(
        self,
        snapshots: Sequence[Tuple[int, Dict[Tuple[Hashable, Hashable], float]]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stack ``[(t, q_dict), ...]`` checkpoints into ``(t_array, Q_array)``.

        ``t_array`` is ``(n_ckpt,)`` int64; ``Q_array`` is ``(n_ckpt, |S|, |A|)``
        float64 with NaN for missing (s, a). Empty input yields correctly-shaped
        empty arrays so downstream shape checks still pass.
        """
        n_s, n_a = self.shape
        if not snapshots:
            return (
                np.array([], dtype=np.int64),
                np.zeros((0, n_s, n_a), dtype=np.float64),
            )
        n_ck = len(snapshots)
        t_array = np.zeros(n_ck, dtype=np.int64)
        Q_array = np.full((n_ck, n_s, n_a), np.nan, dtype=np.float64)
        for k, (t, q_dict) in enumerate(snapshots):
            t_array[k] = t
            Q_array[k] = self.to_array(q_dict)
        return t_array, Q_array
