"""The MEC quotient of an episode model, on plain rows (no stormpy, no MDP class).

Given the non-terminal MECs Storm found, each is replaced by one state:

  - a pair of the component whose support stays inside it (an *internal* pair) is
    dropped;
  - every other pair of the component (an *exit* pair) becomes an action of the
    merged state; the mass it sends back into the component becomes a self-loop on
    the merged state, which is not an end component because the pair also leaves;
  - a component with no exit pair becomes a zero sink (one probability-1 self-loop).

A single-state component is the special case "drop its self-loop actions". ``V*`` is
unchanged at every surviving state; :mod:`quasar.models.build` re-checks that with Storm.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

Row = List[Tuple[int, float]]
Rows = List[List[Row]]


def mec_quotient(
    init: int, rows: Rows, target: np.ndarray, mecs: Sequence
) -> Tuple[int, Rows, np.ndarray, List[int]]:
    """Collapse ``mecs`` (objects with ``.states`` and ``.internal``).

    Returns ``(init, rows, target, representative)`` of the quotient, where
    ``representative[i]`` is the original index of quotient state ``i`` (the smallest
    member, for a merged component).
    """
    rep: Dict[int, int] = {}
    internal = set()
    for mec in mecs:
        for s in mec.states:
            assert s not in rep, f"state {s} is in two MECs"
            rep[s] = min(mec.states)
        internal.update(mec.internal)

    members: Dict[int, List[int]] = defaultdict(list)
    for s in range(len(rows)):
        members[rep.get(s, s)].append(s)
    kept = sorted(members)
    new = {r: i for i, r in enumerate(kept)}

    def image(t: int) -> int:
        return new[rep.get(t, t)]

    out: Rows = []
    for r in kept:
        state_rows: List[Row] = []
        for s in members[r]:
            for j, row in enumerate(rows[s]):
                if (s, j) in internal:
                    continue
                dist: Dict[int, float] = defaultdict(float)
                for t, p in row:
                    dist[image(t)] += p
                state_rows.append(sorted(dist.items()))
        out.append(state_rows or [[(new[r], 1.0)]])
    return image(init), out, np.asarray(target, dtype=bool)[kept], kept
