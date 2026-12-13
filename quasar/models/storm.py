"""Storm is the source of truth for the benchmark models. The only module that imports stormpy.

For one benchmark this module produces, with Storm (stormpy >= 2.0):

  1. the model built from its JANI (or PRISM) source and its target states;
  2. the *episode model*: targets made absorbing, cut to the states reachable from the
     initial state without passing through a target (a learner never acts at a target,
     so anything past one is never visited);
  3. ``V*`` = ``Pmax(F target)`` from Storm's sound solver at relative precision 1e-12;
  4. the maximal end components from Storm's decomposition.

Terminology (the paper's): a *terminal* state is a target or a *zero sink* -- a non-target
state whose every action is a probability-1 self-loop. A *non-terminal MEC* is a MEC that
is neither. Assumption 1 says there are none.

Nothing downstream needs stormpy: :mod:`quasar.models.build` writes the results to
``models/built/<id>/`` and everything else reads those files.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import stormpy
from stormpy.datastructures import SparseMatrixBuilder
from stormpy.models import SparseMdp, SparseModelComponents, StateLabeling

from quasar.models.benchmarks import BENCHMARKS, PROPERTIES, SMALL_MODELS

REPO_ROOT = Path(__file__).resolve().parents[2]
JANI_DIR = REPO_ROOT / "models" / "sources"
SMALL_DIR = JANI_DIR / "small"

#: A distribution: sorted ``(successor, probability)`` pairs.
Row = List[Tuple[int, float]]
#: Per state, the list of its actions' distributions.
Rows = List[List[Row]]

#: Relative precision of the sound solver.
PRECISION = "1/1000000000000"


@dataclass(frozen=True)
class Mec:
    """A non-terminal maximal end component of an episode model."""

    states: Tuple[int, ...]
    #: ``(state, local action index)`` pairs whose support stays inside ``states``.
    internal: Tuple[Tuple[int, int], ...]
    #: Number of ``(state, action)`` pairs of the component that can leave it.
    n_exits: int
    #: ``V*`` of the component (identical at all of its states).
    value: float


@dataclass(frozen=True)
class EpisodeModel:
    """What Storm says about one benchmark."""

    init: int
    rows: Rows
    target: np.ndarray  # (S,) bool
    sink: np.ndarray  # (S,) bool -- zero sinks
    v_star: np.ndarray  # (S,) float64
    mecs: Tuple[Mec, ...]  # non-terminal only

    @property
    def n_states(self) -> int:
        return len(self.rows)

    @property
    def n_pairs(self) -> int:
        return sum(len(r) for r in self.rows)


def full_model(name: str):
    """Build ``name`` with Storm; return ``(model, sorted target state indices)``."""
    if name in BENCHMARKS:
        prog, props = stormpy.parse_jani_model(str(JANI_DIR / BENCHMARKS[name]))
        prop = next(p for p in props if p.get_name() == PROPERTIES[name])
    elif name in SMALL_MODELS:
        prog = stormpy.parse_prism_program(str(SMALL_DIR / f"{name}.prism"))
        prop = stormpy.parse_properties('Pmax=? [F "target"]', prog)[0]
    else:
        raise KeyError(f"unknown model {name!r}")
    formula = prop.get_raw_formula()
    assert formula.is_probability_operator_formula and formula.subformula.is_eventually_formula, formula
    model = stormpy.build_model(prog, [prop])
    targets = sorted(stormpy.model_checking(model, formula.subformula.subformula).get_truth_values_vector())
    return model, targets


def restrict(model, targets: Sequence[int]) -> Tuple[int, Rows, np.ndarray]:
    """Keep states reachable from init without passing a target.

    Targets and deadlocks get one probability-1 self-loop. States are renumbered in
    increasing order of their Storm index. Returns ``(init, rows, target mask)``.
    """
    M = model.transition_matrix
    (init,) = model.initial_states
    is_target = set(targets)

    def choices(s):
        if s in is_target:
            return []
        return [
            [(e.column, e.value) for e in M.get_row(r) if e.value > 0]
            for r in range(M.get_row_group_start(s), M.get_row_group_end(s))
        ]

    seen, queue = {init}, deque([init])
    while queue:
        for row in choices(queue.popleft()):
            for t, _ in row:
                if t not in seen:
                    seen.add(t)
                    queue.append(t)
    old = sorted(seen)
    new = {s: i for i, s in enumerate(old)}
    rows = [
        [sorted((new[t], p) for t, p in row) for row in choices(s)] or [[(new[s], 1.0)]]
        for s in old
    ]
    return new[init], rows, np.array([s in is_target for s in old])


def storm_mdp(rows: Rows, target: np.ndarray) -> SparseMdp:
    """A Storm sparse MDP from per-state lists of distributions, labelled ``target``."""
    n_rows = sum(len(r) for r in rows)
    b = SparseMatrixBuilder[float](
        rows=n_rows, columns=len(rows), entries=0,
        force_dimensions=False, has_custom_row_grouping=True, row_groups=len(rows),
    )
    r = 0
    for state_rows in rows:
        b.new_row_group(r)
        for row in state_rows:
            for t, p in row:
                b.add_next_value(r, t, p)
            r += 1
    labeling = StateLabeling(len(rows))
    labeling.add_label("target")
    for s in np.flatnonzero(target):
        labeling.add_label_to_state("target", int(s))
    return SparseMdp(SparseModelComponents(transition_matrix=b.build(), state_labeling=labeling))


def end_components(successors: List[List[List[int]]]) -> List[dict]:
    """Maximal end components of a graph given as ``successors[state][choice]`` =
    list of successor states. Each is returned as {state: [its internal choices]}.

    A state may have no choice at all (a caller restricting to a subset drops the
    choices that leave it); Storm needs every state to have one, so such a state
    gets a single move to an extra absorbing state, which is then left out.
    """
    n = len(successors)
    rows: Rows = [
        [[(t, 1.0 / len(succ)) for t in sorted(set(succ))] for succ in choices] or [[(n, 1.0)]]
        for choices in successors
    ]
    rows.append([[(n, 1.0)]])
    mdp = storm_mdp(rows, np.zeros(n + 1, dtype=bool))
    state_ptr = np.cumsum([0] + [len(r) for r in rows])
    out = []
    for mec in stormpy.analysis.get_maximal_end_components(mdp):
        members = {int(s): sorted(int(c) - int(state_ptr[s]) for c in cs) for s, cs in mec}
        if n not in members:
            out.append(members)
    return out


def zero_sinks(rows: Rows, target: np.ndarray) -> np.ndarray:
    """Non-target states whose every action is a probability-1 self-loop."""
    return np.array([
        (not target[s]) and all(len(row) == 1 and row[0][0] == s for row in state_rows)
        for s, state_rows in enumerate(rows)
    ])


def analyse(init: int, rows: Rows, target: np.ndarray) -> EpisodeModel:
    """``V*`` and the non-terminal MECs of an episode model, both from Storm."""
    target = np.asarray(target, dtype=bool)
    mdp = storm_mdp(rows, target)
    formula = stormpy.parse_properties('Pmax=? [F "target"]')[0].get_raw_formula()
    env = stormpy.environments.sound()
    env.solver().min_max().precision = stormpy.Rational(PRECISION)
    v_star = np.array(
        stormpy.model_checking(mdp, formula, environment=env).get_value_vector(), dtype=np.float64
    )

    sink = zero_sinks(rows, target)
    state_ptr = np.cumsum([0] + [len(r) for r in rows])
    mecs: List[Mec] = []
    for mec in stormpy.analysis.get_maximal_end_components(mdp):
        members = {int(s): sorted(int(c) for c in cs) for s, cs in mec}
        states = tuple(sorted(members))
        if len(states) == 1 and (target[states[0]] or sink[states[0]]):
            continue  # terminal
        assert not target[list(states)].any(), "a target inside a multi-state MEC"
        internal = tuple((s, c - int(state_ptr[s])) for s in states for c in members[s])
        n_exits = sum(len(rows[s]) for s in states) - len(internal)
        values = v_star[list(states)]
        assert np.ptp(values) <= 1e-9, f"MEC {states} has non-constant value {values}"
        mecs.append(Mec(states, internal, n_exits, float(values[0])))
    mecs.sort(key=lambda m: m.states)
    return EpisodeModel(init, rows, target, sink, v_star, tuple(mecs))


def episode_model(name: str) -> EpisodeModel:
    """Storm's episode model of a benchmark, by paper name."""
    model, targets = full_model(name)
    return analyse(*restrict(model, targets))
