"""Structural path & MEC analyses for the benchmark MDPs.

A companion to ``analysis/mdp_stats.py`` (which reports *scalar* per-MDP stats).
This module computes the *structured* views the scalar table can't express,
all from the **true** ground-truth transition probabilities of a built
``mdps/{id}/`` artifact (``mdp.transition_probabilities`` -- not learned
estimates):

  actions_per_state    : how much real branching exists per state
  most_probable_path   : the max-product s0->T trajectory (Dijkstra in -log p)
  k_shortest_paths     : the top-K distinct *loopless* routes (Yen's algorithm)
  modal_path_under_policy : the likeliest trace once actions are fixed to a policy
  hitting_time_mc      : Monte-Carlo step distribution under a policy (handles the
                         defective case where T is not reached almost-surely)
  self_loop_prob       : per-(s,a) immediate self-transition mass P(s|s,a)
  mec_details          : per-MEC sizing -- internal pairs, distinct states, exit
                         pairs + escape mass (non-terminal), and time-to-target
                         via BFS hop distance + expected hitting time (terminal)

A "path" here treats the target set ``T`` as a single absorbing super-sink: the
trajectory stops at the *first* goal reached. The single most-probable path is
always simple -- every transition probability is <= 1, so a cycle can only shrink
the product; the loopless restriction only bites on the 2nd..Kth ranked paths.
See the ``CONTEXT.md`` glossary (``Most-probable path``, ``Self-loop
probability``, ``Escape probability``, ``Hitting time``).
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence, Set, Tuple

import numpy as np

from generators.mec_detector import find_mecs
from mdp_simulator import MDPSimulator

# A single hop along a path: (state, action, P(s'|s,a), next_state).
Hop = Tuple[Hashable, Hashable, float, Hashable]


@dataclass
class PathResult:
    """One s0->T trajectory through the max-product graph.

    ``hops`` are ordered ``(s, a, P(s'|s,a), s')`` tuples; ``total_prob`` is the
    product of their probabilities; ``target`` is the goal state actually hit
    (``None`` if the path does not end in ``T``).
    """

    hops: List[Hop] = field(default_factory=list)
    total_prob: float = 1.0
    target: Optional[Hashable] = None

    @property
    def length(self) -> int:
        """Number of transitions (hops) to reach the target."""
        return len(self.hops)

    @property
    def states(self) -> List[Hashable]:
        """The ordered state sequence s0, s1, ..., target."""
        if not self.hops:
            return []
        return [self.hops[0][0]] + [h[3] for h in self.hops]


# --------------------------------------------------------------------------- #
# Item 1 -- actions per state                                                 #
# --------------------------------------------------------------------------- #
def actions_per_state(mdp) -> np.ndarray:
    """1-D array of ``len(topology[s])`` over all states (order unspecified)."""
    return np.asarray([len(mdp.topology[s]) for s in mdp.states], dtype=int)


# --------------------------------------------------------------------------- #
# Item 3 -- self-loop probability                                             #
# --------------------------------------------------------------------------- #
def self_loop_prob(mdp, s: Hashable, a: Hashable) -> float:
    """Immediate self-transition mass ``P(s | s, a)`` (0.0 if no self-loop)."""
    return float(mdp.transition_probabilities.get((s, a), {}).get(s, 0.0))


# --------------------------------------------------------------------------- #
# Item 2 -- paths                                                             #
# --------------------------------------------------------------------------- #
def _build_succ(
    mdp, policy: Optional[Dict[Hashable, Hashable]] = None
) -> Dict[Hashable, Dict[Hashable, Tuple[float, Hashable]]]:
    """Collapsed max-product successor map.

    ``succ[s][s'] = (max_a P(s'|s,a), a*)`` -- the most-probable single action
    realizing the ``s->s'`` edge (so two distinct *routes* differ in states, not
    in which dominated action they took). Goal states are sinks (empty dict). If
    ``policy`` is given, only that state's policy action is considered (used for
    the optimal-policy modal path).
    """
    succ: Dict[Hashable, Dict[Hashable, Tuple[float, Hashable]]] = {}
    for s in mdp.states:
        if s in mdp.goal_states:
            succ[s] = {}
            continue
        if policy is not None and s in policy:
            actions: Sequence[Hashable] = [policy[s]]
        else:
            actions = list(mdp.topology[s])
        best: Dict[Hashable, Tuple[float, Hashable]] = {}
        for a in actions:
            for s2, p in mdp.transition_probabilities.get((s, a), {}).items():
                if p <= 0:
                    continue
                if s2 not in best or p > best[s2][0]:
                    best[s2] = (p, a)
        succ[s] = best
    return succ


def _dijkstra(
    succ: Dict[Hashable, Dict[Hashable, Tuple[float, Hashable]]],
    start: Hashable,
    targets: Set[Hashable],
    banned_nodes: Set[Hashable] = frozenset(),
    banned_edges: Set[Tuple[Hashable, Hashable]] = frozenset(),
) -> Optional[Tuple[float, List[Hashable]]]:
    """Shortest path in ``-log p`` space (= max-product) from ``start`` to any
    target. Returns ``(cost, [states])`` or ``None`` if no target is reachable.

    ``banned_nodes`` / ``banned_edges`` support Yen's spur computations; ``start``
    is never treated as banned.
    """
    if start in targets:
        return (0.0, [start])
    dist: Dict[Hashable, float] = {start: 0.0}
    prev: Dict[Hashable, Hashable] = {}
    pq: List[Tuple[float, int, Hashable]] = [(0.0, 0, start)]
    tiebreak = 1  # keeps heap comparisons off the (unorderable) state tuples
    visited: Set[Hashable] = set()
    while pq:
        d, _, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if u in targets:
            seq = [u]
            while seq[-1] in prev:
                seq.append(prev[seq[-1]])
            return (d, list(reversed(seq)))
        for v, (p, _a) in succ.get(u, {}).items():
            if v in banned_nodes or (u, v) in banned_edges:
                continue
            nd = d - math.log(p)
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, tiebreak, v))
                tiebreak += 1
    return None


def _seq_cost(
    succ: Dict[Hashable, Dict[Hashable, Tuple[float, Hashable]]],
    seq: Sequence[Hashable],
) -> float:
    """Total ``-log p`` cost of a state sequence in the collapsed graph."""
    return sum(-math.log(succ[u][v][0]) for u, v in zip(seq, seq[1:]))


def _path_from_states(
    succ: Dict[Hashable, Dict[Hashable, Tuple[float, Hashable]]],
    seq: Sequence[Hashable],
    targets: Set[Hashable],
) -> PathResult:
    """Materialize a :class:`PathResult` (hops + product) from a state sequence."""
    hops: List[Hop] = []
    prob = 1.0
    for u, v in zip(seq, seq[1:]):
        p, a = succ[u][v]
        hops.append((u, a, p, v))
        prob *= p
    target = seq[-1] if seq and seq[-1] in targets else None
    return PathResult(hops=hops, total_prob=prob, target=target)


def most_probable_path(mdp, targets: Optional[Set[Hashable]] = None) -> Optional[PathResult]:
    """Max-product s0->T trajectory. ``targets`` defaults to ``mdp.goal_states``."""
    tgt = set(mdp.goal_states) if targets is None else set(targets)
    succ = _build_succ(mdp)
    r = _dijkstra(succ, mdp.initial_state, tgt)
    return _path_from_states(succ, r[1], tgt) if r is not None else None


def k_shortest_paths(
    mdp, k: int = 20, targets: Optional[Set[Hashable]] = None
) -> List[PathResult]:
    """Top-``k`` *distinct loopless* routes s0->T by path probability (Yen's K-shortest
    over the ``-log p`` graph). Fewer than ``k`` if the graph has fewer simple routes.
    """
    tgt = set(mdp.goal_states) if targets is None else set(targets)
    succ = _build_succ(mdp)
    start = mdp.initial_state
    first = _dijkstra(succ, start, tgt)
    if first is None:
        return []

    A: List[List[Hashable]] = [first[1]]
    B: List[Tuple[float, List[Hashable]]] = []
    while len(A) < k:
        prev_seq = A[-1]
        for i in range(len(prev_seq) - 1):
            spur = prev_seq[i]
            root = prev_seq[: i + 1]
            banned_edges: Set[Tuple[Hashable, Hashable]] = set()
            for seq in A:
                if len(seq) > i and seq[: i + 1] == root:
                    banned_edges.add((seq[i], seq[i + 1]))
            banned_nodes = set(root[:-1])  # all root nodes except the spur node
            r = _dijkstra(succ, spur, tgt, banned_nodes, banned_edges)
            if r is None:
                continue
            total_seq = list(root[:-1]) + r[1]
            if total_seq in A or any(total_seq == s for _, s in B):
                continue
            B.append((_seq_cost(succ, total_seq), total_seq))
        if not B:
            break
        B.sort(key=lambda x: x[0])
        A.append(B.pop(0)[1])
    return [_path_from_states(succ, seq, tgt) for seq in A]


def modal_path_under_policy(
    mdp, policy: Dict[Hashable, Hashable], targets: Optional[Set[Hashable]] = None
) -> Optional[PathResult]:
    """Likeliest s0->T trace once actions are fixed to ``policy`` (the policy action
    may still branch stochastically). Use the V*-greedy policy for the
    optimal-policy modal path.
    """
    tgt = set(mdp.goal_states) if targets is None else set(targets)
    succ = _build_succ(mdp, policy=policy)
    r = _dijkstra(succ, mdp.initial_state, tgt)
    return _path_from_states(succ, r[1], tgt) if r is not None else None


def path_hops_table(mdp, path: PathResult) -> List[Dict[str, object]]:
    """Per-hop records (incl. self-loop prob + cumulative prob) for tabular display."""
    rows: List[Dict[str, object]] = []
    cum = 1.0
    for k, (s, a, p, s2) in enumerate(path.hops):
        cum *= p
        rows.append(
            {
                "hop": k,
                "state": s,
                "action": a,
                "prob": p,
                "self_loop": self_loop_prob(mdp, s, a),
                "cum_prob": cum,
                "next_state": s2,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Item 2 (cont.) -- hitting-time distribution via Monte Carlo                 #
# --------------------------------------------------------------------------- #
def hitting_time_mc(
    mdp,
    policy: Dict[Hashable, Hashable],
    n: int = 10_000,
    max_steps: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, object]:
    """Monte-Carlo hitting-time distribution under ``policy`` from ``s0``.

    Rolls out ``n`` trajectories through :class:`MDPSimulator`. Returns
    ``reach_rate`` (fraction that hit ``T`` within ``max_steps``) and
    ``steps_when_reached`` (the *conditional* step counts of the reaching
    trajectories) -- separating the two handles MDPs where ``T`` is not reached
    almost-surely (the distribution is defective, with mass at infinity).
    """
    if max_steps is None:
        max_steps = max(1_000, 5 * len(mdp.states))
    sim = MDPSimulator(mdp)
    np.random.seed(seed)
    goals = mdp.goal_states
    steps: List[int] = []
    reached = 0
    for _ in range(n):
        s = mdp.initial_state
        if s in goals:
            reached += 1
            steps.append(0)
            continue
        t = 0
        hit = False
        while t < max_steps:
            a = policy.get(s)
            if a is None:
                break
            s, _ = sim.step(s, a)
            t += 1
            if s in goals:
                hit = True
                break
        if hit:
            reached += 1
            steps.append(t)
    return {
        "reach_rate": reached / n if n else float("nan"),
        "steps_when_reached": np.asarray(steps, dtype=float),
        "n": n,
        "max_steps": max_steps,
    }


# --------------------------------------------------------------------------- #
# Item 4 (cont.) -- hitting-time graph metrics                                #
# --------------------------------------------------------------------------- #
def bfs_hop_distance(
    mdp, subset: Optional[Set[Hashable]] = None
) -> Dict[Hashable, int]:
    """Best-case #transitions from each state to the nearest target (ignoring
    probabilities), via reverse BFS from ``goal_states``. States that cannot
    reach ``T`` are omitted. Restricted to ``subset`` if given.
    """
    pred: Dict[Hashable, Set[Hashable]] = defaultdict(set)
    for (s, _a), dests in mdp.transition_probabilities.items():
        for s2 in dests:
            pred[s2].add(s)
    dist: Dict[Hashable, int] = {g: 0 for g in mdp.goal_states}
    dq: deque = deque(mdp.goal_states)
    while dq:
        u = dq.popleft()
        for p in pred.get(u, ()):
            if p not in dist:
                dist[p] = dist[u] + 1
                dq.append(p)
    if subset is not None:
        return {s: dist[s] for s in subset if s in dist}
    return dist


def goal_depth_counts(
    mdp, dist: Optional[Dict[Hashable, int]] = None
) -> Dict[int, int]:
    """How many states sit at each BFS goal depth (``{depth: n_states}``).

    The backward profile reachability value has to climb: depth 0 is ``T``
    itself, where truth is seeded, and every further rung is one more bootstrap
    hop the learner must propagate through. States that cannot reach ``T`` are
    absent (they never appear in :func:`bfs_hop_distance`); count them with
    :func:`goal_depth_summary`. Pass a precomputed ``dist`` to avoid a second BFS.
    """
    dist = bfs_hop_distance(mdp) if dist is None else dist
    counts: Dict[int, int] = defaultdict(int)
    for d in dist.values():
        counts[d] += 1
    return dict(sorted(counts.items()))


def goal_depth_summary(
    mdp, dist: Optional[Dict[Hashable, int]] = None
) -> Dict[str, float]:
    """Scalar BFS goal-depth summary of one MDP.

    ``depth_s0`` is the best-case number of transitions from the initial state
    to the nearest target -- the shortest chain any value estimate at ``s0``
    can be bootstrapped along; ``depth_max`` is the deepest state that can
    reach ``T`` at all; ``n_no_path`` counts the states from which ``T`` is
    structurally unreachable (necessarily ``V* = 0``). Both depths are NaN if
    ``s0`` / no state can reach ``T``.
    """
    dist = bfs_hop_distance(mdp) if dist is None else dist
    nan = float("nan")
    return {
        "depth_s0": float(dist.get(mdp.initial_state, nan)),
        "depth_max": float(max(dist.values())) if dist else nan,
        "n_no_path": int(len(mdp.states) - len(dist)),
    }


def expected_hitting_time(
    mdp, subset: Optional[Set[Hashable]] = None, tol: float = 1e-9, max_iter: int = 100_000
) -> Dict[Hashable, float]:
    """Min expected #transitions to reach ``T`` (stochastic-shortest-path value
    iteration: ``h(goal)=0``, ``h(s)=1+min_a sum_s' P(s'|s,a) h(s')``).

    Computed only over states that can reach ``T`` at all (the rest have infinite
    expected time and are omitted); an action counts only when its whole support
    can reach ``T``, so a partial leak to a dead region is correctly rejected.
    Inflated relative to :func:`bfs_hop_distance` exactly by self-looping/branching.
    """
    reachable = set(bfs_hop_distance(mdp).keys()) | set(mdp.goal_states)
    goals = set(mdp.goal_states)
    h: Dict[Hashable, float] = {s: 0.0 for s in reachable}
    # Pre-filter to actions whose entire support stays reachable.
    valid: Dict[Hashable, List[Tuple[Hashable, List[Tuple[Hashable, float]]]]] = {}
    for s in reachable:
        if s in goals:
            continue
        acts = []
        for a in mdp.topology[s]:
            dests = mdp.transition_probabilities.get((s, a), {})
            if dests and all(s2 in reachable for s2 in dests):
                acts.append((a, list(dests.items())))
        valid[s] = acts
    for _ in range(max_iter):
        delta = 0.0
        for s in reachable:
            if s in goals:
                continue
            best = math.inf
            for _a, dests in valid[s]:
                exp = 1.0 + sum(p * h[s2] for s2, p in dests)
                if exp < best:
                    best = exp
            if best is math.inf:
                continue
            delta = max(delta, abs(best - h[s]))
            h[s] = best
        if delta < tol:
            break
    if subset is not None:
        return {s: h[s] for s in subset if s in h}
    return h


# --------------------------------------------------------------------------- #
# Item 4 -- per-MEC detail                                                    #
# --------------------------------------------------------------------------- #
def _dist_stats(values: np.ndarray, prefix: str) -> Dict[str, float]:
    """min/median/max of ``values`` under ``{prefix}_min/median/max`` keys."""
    if values.size:
        return {
            f"{prefix}_min": float(values.min()),
            f"{prefix}_median": float(np.median(values)),
            f"{prefix}_max": float(values.max()),
        }
    nan = float("nan")
    return {f"{prefix}_min": nan, f"{prefix}_median": nan, f"{prefix}_max": nan}


def mec_details(mdp) -> List[Dict[str, object]]:
    """Per-MEC sizing for every Maximal End Component.

    Each record carries ``n_states`` (distinct states), ``n_internal_pairs``
    (sum of ``|D(s)|``), and ``terminal`` (``C`` intersects ``T``). For
    **non-terminal** MECs: ``n_exit_pairs`` + the escape-probability distribution
    (one-step mass leaving ``C`` per exit pair) + the raw ``exit_pairs`` list.
    For **terminal** MECs: BFS hop-distance and expected-hitting-time
    distributions over the MEC's states. The two hitting-time fields are computed
    once globally and sliced per terminal MEC.
    """
    mecs = find_mecs(mdp)
    hop_all: Optional[Dict[Hashable, int]] = None
    eh_all: Optional[Dict[Hashable, float]] = None
    out: List[Dict[str, object]] = []
    for idx, (C, D) in enumerate(mecs):
        terminal = not C.isdisjoint(mdp.goal_states)
        rec: Dict[str, object] = {
            "mec_id": idx,
            "terminal": terminal,
            "n_states": len(C),
            "n_internal_pairs": sum(len(D[s]) for s in C),
        }
        if not terminal:
            exits: List[Tuple[Hashable, Hashable, float]] = []
            for s in C:
                internal = set(D[s])
                for a in mdp.topology[s]:
                    if a in internal:
                        continue
                    dests = mdp.transition_probabilities.get((s, a), {})
                    escape = sum(p for s2, p in dests.items() if s2 not in C)
                    exits.append((s, a, float(escape)))
            rec["n_exit_pairs"] = len(exits)
            rec["exit_pairs"] = exits
            rec.update(_dist_stats(np.asarray([e for *_, e in exits], dtype=float), "escape"))
        else:
            if hop_all is None:
                hop_all = bfs_hop_distance(mdp)
                eh_all = expected_hitting_time(mdp)
            hops = np.asarray([hop_all[s] for s in C if s in hop_all], dtype=float)
            ehs = np.asarray([eh_all[s] for s in C if s in eh_all], dtype=float)
            rec.update(_dist_stats(hops, "bfs"))
            rec.update(_dist_stats(ehs, "exp_hit"))
        out.append(rec)
    return out


#: The three dispositions :mod:`generators.collapse` gives a non-terminal MEC,
#: in decreasing order of how much the MEC quotient actually rewrites.
COLLAPSE_DISPOSITIONS = ("merged", "dithering", "sink")


def classify_non_terminal_mecs(
    mdp, details: Optional[List[Dict[str, object]]] = None
) -> List[Dict[str, object]]:
    """Label every Assumption-1 violator by what the MEC quotient does to it.

    :mod:`generators.collapse` treats a non-terminal MEC ``(C, D)`` three ways,
    and which one applies is what decides whether ``<name>__collapsed`` is a
    genuinely different model or merely the same graph with different bookkeeping:

      ``merged``     ``|C| >= 2`` -- really merged into a super-state ``mec_k``.
      ``dithering``  ``|C| == 1`` with an exit -- one state that can waste time on
                     a pure self-loop while a real escape exists. The self-loop
                     action is dropped; the state and its label survive.
      ``sink``       ``|C| == 1`` with no exit -- an absorbing zero sink (``TRAP``,
                     ``fail``). Left in place and merely *marked* terminal-zero.

    Returns the :func:`mec_details` record of each non-terminal MEC with a
    ``disposition`` key added. Pass a precomputed ``details`` to reuse one
    :func:`mec_details` call.
    """
    details = mec_details(mdp) if details is None else details
    out: List[Dict[str, object]] = []
    for rec in details:
        if rec["terminal"]:
            continue
        if int(rec["n_states"]) >= 2:
            disposition = "merged"
        elif int(rec.get("n_exit_pairs", 0)) > 0:
            disposition = "dithering"
        else:
            disposition = "sink"
        out.append({**rec, "disposition": disposition})
    return out


def collapse_disposition_counts(
    mdp, details: Optional[List[Dict[str, object]]] = None
) -> Dict[str, int]:
    """``{disposition: count}`` over :func:`classify_non_terminal_mecs`, with
    every key in :data:`COLLAPSE_DISPOSITIONS` present (0 when absent)."""
    counts = {k: 0 for k in COLLAPSE_DISPOSITIONS}
    for rec in classify_non_terminal_mecs(mdp, details=details):
        counts[str(rec["disposition"])] += 1
    return counts
