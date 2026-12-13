"""Exact values of the greedy policies behind the saved Q-table checkpoints.

For checkpoint t of a run, the greedy policy is pi_t(s) = argmax_a Q_t(s, a). The
learner never takes that argmax itself (the reported configuration explores
uniformly), so ties have no algorithm-defined resolution -- and with a zero-initialised
table they are everywhere: unvisited states tie at 0, V* = 1 states tie at 1. Each
checkpoint therefore gets three exact numbers at the initial state:

  V_pi_lowest  the greedy policy that breaks ties by lowest action index (the stored
               action order, ``index.json["actions"]``) -- one concrete policy;
  V_pi_worst   min of V^pi(s0) over every deterministic greedy policy (any tie-break);
  V_pi_best    max over the same set.

A tie is exact float equality with the row maximum, which is what argmax means.

The same three numbers are also reported for an empirical switch rule, ``V_pi_switch_*``.
At each state the policy cycles through the tied actions in action-index order: it
takes the current one, and if the observed next state is the state itself it moves on
to the next tied action; leaving the state resets the cycle. The rule reacts only to
the observed successor -- it never reads the transition kernel, V*, Q* or the
evaluator's output. On philosophers.3 the plain greedy policy can pick a value-preserving
self-loop and score 0; the switch rule walks off it. ``lowest`` starts each cycle at the
lowest-index tie, ``worst``/``best`` let an adversary/ally choose the starting tie. The
rule is evaluated exactly on the chain over (state, current tie) -- see ``switch_model``.
It does not escape longer cycles (tests/test_greedy_values.py::test_switch_misses_two_cycle).

Everything here reads the stored arrays (``index.json`` / ``transitions.npz`` /
``q_star.npz`` / ``checkpoints.npz``) with numpy + scipy only -- no MDP class, no
simulator -- so it is independent of the code that produced the runs. Nothing here
feeds back into a learner.

Exactness. A fixed policy is evaluated by a direct sparse solve of (I - P_pi) x = b on
the states that reach the goal with positive probability under pi; every other state is
set to 0 by a graph pre-pass. The pre-pass makes the system nonsingular without
assuming the model is MEC-free (philosophers.3 is not: 397 non-goal states carry a
deterministic self-loop) and yields the least fixed point, i.e. the true reachability
probability. Worst/best over ties are min/max reachability on the model restricted to
the tied actions, solved by policy iteration whose evaluation step is that same solve;
every result is checked against the Bellman optimality operator (``bellman_res_*``).

Usage (from the repo root):

    python -m quasar.evaluation.greedy_values run --benchmarks pacman zeroconf csma --algorithms quasar-br
    python -m quasar.evaluation.greedy_values summarize
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "results" / "main" / "greedy_values.csv"

SOLVE_RESIDUAL_TOL = 1e-12  # ||(I - P) x - b||_inf required of every linear solve
IMPROVE_TOL = 1e-13         # policy iteration switches action only on a strict gain
MAX_PI_ITERS = 1_000
OPTIMAL_TOL = 1e-6          # "greedy policy is optimal": |V^pi(s0) - V*(s0)| <= this
STRICT_TOL = 1e-9           # secondary, stricter criterion (zeroconf has V* ~ 2e-5)

#: Table 1 row order.
BENCHMARK_ORDER = [
    "ij.3", "philosophers.3", "rabin.3", "ij.10", "consensus.2",
    "firewire", "pacman", "zeroconf", "csma",
]


# --- model -------------------------------------------------------------------

@dataclass(frozen=True)
class Model:
    """A stored MDP as flat arrays. (s, a) pairs are sorted by (state, action
    column), so the first pair of a state is its lowest-index action."""

    n_states: int
    actions: List[str]
    s0: int
    goal: np.ndarray         # (n,) bool
    sink: np.ndarray         # (n,) bool, absorbing non-goal sinks (terminal, value 0)
    pair_state: np.ndarray   # (P,) state of each pair
    pair_action: np.ndarray  # (P,) action column of each pair (axis -1 of Q arrays)
    pair_key: np.ndarray     # (P,) state * n_actions + action, sorted
    T: sp.csr_matrix         # (P, n) transition probabilities
    q_star: np.ndarray       # (n, n_actions), NaN where undefined
    v_star: np.ndarray       # (n,)

    @property
    def terminal(self) -> np.ndarray:
        return self.goal | self.sink


def load_model(mdp_dir: Path) -> Model:
    mdp_dir = Path(mdp_dir)
    with (mdp_dir / "index.json").open() as f:
        idx = json.load(f)
    z = np.load(mdp_dir / "transitions.npz")
    gt = np.load(mdp_dir / "q_star.npz")
    states, actions = idx["states"], idx["actions"]
    n, n_a = len(states), len(actions)
    s_to_i = {s: i for i, s in enumerate(states)}

    src = z["src"].astype(np.int64)
    act = z["act"].astype(np.int64)
    keys, inv = np.unique(src * n_a + act, return_inverse=True)
    T = sp.csr_matrix(
        (z["prob"].astype(np.float64), (inv, z["dst"].astype(np.int64))),
        shape=(keys.size, n),
    )
    T.eliminate_zeros()

    goal = np.zeros(n, dtype=bool)
    goal[[s_to_i[s] for s in idx["goal_states"]]] = True
    sink = np.zeros(n, dtype=bool)
    sink[[s_to_i[s] for s in idx.get("terminal_zero_states", [])]] = True

    pair_state = keys // n_a
    missing = ~(goal | sink) & ~np.isin(np.arange(n), pair_state)
    if missing.any():
        raise ValueError(f"{mdp_dir.name}: {int(missing.sum())} non-terminal states have no action")

    return Model(
        n_states=n,
        actions=list(actions),
        s0=s_to_i[idx["initial_state"]],
        goal=goal,
        sink=sink,
        pair_state=pair_state,
        pair_action=keys % n_a,
        pair_key=keys,
        T=T,
        q_star=gt["q_star"],
        v_star=gt["v_star"],
    )


def _seg_reduce(model: Model, values: np.ndarray, ufunc, fill: float) -> np.ndarray:
    """Per-state reduction of a per-pair array (pairs are grouped by state)."""
    out = np.full(model.n_states, fill, dtype=np.float64)
    states, starts = np.unique(model.pair_state, return_index=True)
    out[states] = ufunc.reduceat(values, starts)
    return out


def _first_pair(model: Model, mask: np.ndarray) -> np.ndarray:
    """(n,) index of each state's lowest-action pair within ``mask``; -1 if none."""
    out = np.full(model.n_states, -1, dtype=np.int64)
    idx = np.flatnonzero(mask)
    states, first = np.unique(model.pair_state[idx], return_index=True)
    out[states] = idx[first]
    return out


def policy_to_rows(model: Model, policy: np.ndarray) -> np.ndarray:
    """Action columns per state -> pair indices (-1 at terminal states)."""
    policy = np.asarray(policy, dtype=np.int64)
    rows = np.full(model.n_states, -1, dtype=np.int64)
    nt = np.flatnonzero(~model.terminal)
    keys = nt * len(model.actions) + policy[nt]
    pos = np.searchsorted(model.pair_key, keys)
    pos = np.minimum(pos, model.pair_key.size - 1)
    bad = model.pair_key[pos] != keys
    if bad.any():
        s = nt[np.flatnonzero(bad)[0]]
        raise ValueError(f"policy picks a disabled action {policy[s]} at state {s}")
    rows[nt] = pos
    return rows


def rows_to_policy(model: Model, rows: np.ndarray) -> np.ndarray:
    policy = np.full(model.n_states, -1, dtype=np.int64)
    ok = rows >= 0
    policy[ok] = model.pair_action[rows[ok]]
    return policy


# --- exact evaluation of one policy --------------------------------------------

def _evaluate_rows(model: Model, rows: np.ndarray) -> Tuple[np.ndarray, float]:
    """V^pi for the policy given as pair indices, and the linear-solve residual."""
    nt = np.flatnonzero(~model.terminal)
    if (rows[nt] < 0).any():
        raise ValueError("policy is undefined at a non-terminal state")
    P = model.T[rows[nt]]  # (n_nt, n)

    # Graph pre-pass: states that reach the goal with positive probability under pi.
    # The rest have value 0, and removing them is what makes I - P nonsingular.
    good = model.goal.copy()
    while True:
        new = ((P @ good.astype(np.float64)) > 0) & ~good[nt]
        if not new.any():
            break
        good[nt[new]] = True

    V = model.goal.astype(np.float64)
    local = np.flatnonzero(good[nt])
    if local.size == 0:
        return V, 0.0
    R = nt[local]
    PR = P[local]
    A = (sp.identity(R.size, format="csr") - PR[:, R]).tocsc()
    b = np.asarray(PR[:, np.flatnonzero(model.goal)].sum(axis=1)).ravel()

    x = spla.spsolve(A, b)
    res = float(np.abs(A @ x - b).max())
    for _ in range(3):  # iterative refinement, rarely needed
        if res <= SOLVE_RESIDUAL_TOL:
            break
        x = x + spla.spsolve(A, b - A @ x)
        res = float(np.abs(A @ x - b).max())
    if res > SOLVE_RESIDUAL_TOL:  # fallback: Krylov solve warm-started at x
        x, _info = spla.bicgstab(A, b, x0=x, rtol=1e-15, atol=1e-15, maxiter=10_000)
        res = float(np.abs(A @ x - b).max())
    if res > SOLVE_RESIDUAL_TOL:
        raise RuntimeError(f"linear solve residual {res:.2e} > {SOLVE_RESIDUAL_TOL:.0e}")
    V[R] = x
    return V, res


def evaluate_policy(model: Model, policy: np.ndarray) -> np.ndarray:
    """Exact P_pi(reach goal | s) for every state, under a memoryless deterministic
    policy given as one action column per state (ignored at terminal states).
    Goal states get 1, non-goal terminal states 0."""
    V, _res = _evaluate_rows(model, policy_to_rows(model, policy))
    return V


# --- min / max reachability over a restricted action set -----------------------

def _attractor(model: Model, allowed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """States that can reach the goal using ``allowed`` pairs, and for each such
    state an allowed pair one BFS layer closer to the goal (lowest action first)."""
    good = model.goal.copy()
    rows = np.full(model.n_states, -1, dtype=np.int64)
    usable = allowed & ~model.terminal[model.pair_state]
    while True:
        hit = usable & ((model.T @ good.astype(np.float64)) > 0) & ~good[model.pair_state]
        if not hit.any():
            break
        first = _first_pair(model, hit)
        new = first >= 0
        rows[new] = first[new]
        good |= new
    return good & ~model.terminal, rows


def _avoid_set(model: Model, allowed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """States from which some ``allowed`` policy avoids the goal surely
    (P_min = 0), and for each an allowed pair that stays inside that set."""
    Z = ~model.goal
    while True:
        leave = model.T @ (~Z).astype(np.float64)
        stay = allowed & (leave == 0) & Z[model.pair_state]
        keep = (_seg_reduce(model, stay.astype(np.float64), np.maximum, 0.0) > 0) | model.sink
        newZ = Z & keep
        if np.array_equal(newZ, Z):
            return Z, _first_pair(model, stay)
        Z = newZ


def solve_restricted(
    model: Model, allowed: np.ndarray, sense: str
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """min (``sense="min"``) or max reachability over deterministic policies that
    use only ``allowed`` pairs. Returns (V, rows, diagnostics)."""
    nt = ~model.terminal
    first = _first_pair(model, allowed)
    if (first[nt] < 0).any():
        raise ValueError("a non-terminal state has no allowed action")
    rows = first.copy()
    if sense == "max":
        frozen, attr = _attractor(model, allowed)
        rows[frozen] = attr[frozen]
        frozen = nt & ~frozen          # cannot reach the goal: value 0 whatever we do
        pick, fill, better = np.maximum, -np.inf, np.greater
        gain = IMPROVE_TOL
    elif sense == "min":
        Z, stay = _avoid_set(model, allowed)
        frozen = Z & nt                # value 0 by staying put
        rows[frozen] = stay[frozen]
        pick, fill, better = np.minimum, np.inf, np.less
        gain = -IMPROVE_TOL
    else:
        raise ValueError(sense)

    for it in range(1, MAX_PI_ITERS + 1):
        V, solve_res = _evaluate_rows(model, rows)
        qv = model.T @ V
        cand = np.where(allowed, qv, fill)
        opt = _seg_reduce(model, cand, pick, fill)
        cur = np.where(nt, qv[np.maximum(rows, 0)], 0.0)
        improve = nt & ~frozen & better(opt, cur + gain)
        if not improve.any():
            break
        best_rows = _first_pair(model, allowed & (cand == opt[model.pair_state]))
        rows[improve] = best_rows[improve]
    else:
        raise RuntimeError(f"policy iteration ({sense}) did not settle in {MAX_PI_ITERS} iterations")

    bellman_res = float(np.abs(np.where(nt, opt - V, 0.0)).max())
    return V, rows, {"pi_iters": it, "solve_res": solve_res, "bellman_res": bellman_res}


def greedy_ties(model: Model, Q_t: np.ndarray) -> np.ndarray:
    """(P,) mask of the pairs that attain max_a Q_t(s, a) exactly. A state with no
    defined Q value yet counts every action as greedy."""
    qp = Q_t[model.pair_state, model.pair_action]
    defined = ~np.isnan(qp)
    rowmax = _seg_reduce(model, np.where(defined, qp, -np.inf), np.maximum, -np.inf)
    ties = defined & (qp == rowmax[model.pair_state])
    return ties | np.isneginf(rowmax)[model.pair_state]


def switch_model(model: Model, ties: np.ndarray) -> Model:
    """The switch rule over ``ties`` as an MDP whose only choice is the starting tie.

    States 0..n-1 are the original states, entered fresh; state n + i is "at
    pair_state[p_i], about to take tied pair p_i" for the i-th tied pair p_i of a
    non-terminal state. A fresh state has one action per tie, moving to that tie's
    chain state. A chain state has one action, p_i's transition row, except that the
    mass returning to the state itself goes to the chain state of the next tie
    (cyclically, in action-index order). Reachability values of fresh states under
    min / max / first-pair choices are the switch rule's worst / best / lowest values.
    """
    n = model.n_states
    tied = np.flatnonzero(ties & ~model.terminal[model.pair_state])
    m = tied.size
    st = model.pair_state[tied]
    states, start, k = np.unique(st, return_index=True, return_counts=True)
    first = np.repeat(start, k)            # position of the state's first tie in `tied`
    j = np.arange(m) - first               # position among the state's ties
    nxt = first + (j + 1) % np.repeat(k, k)
    chain = n + np.arange(m)

    enter = sp.csr_matrix((np.ones(m), (np.arange(m), chain)), shape=(m, n + m))
    rows = model.T[tied].tocoo()
    back = rows.col == st[rows.row]
    cols = np.where(back, chain[nxt[rows.row]], rows.col)
    step = sp.csr_matrix((rows.data, (rows.row, cols)), shape=(m, n + m))

    pair_state = np.concatenate([st, chain])
    pair_action = np.concatenate([j, np.zeros(m, dtype=np.int64)])
    width = int(k.max()) if m else 1
    no = np.zeros(m, dtype=bool)
    return Model(
        n_states=n + m, actions=[], s0=model.s0,
        goal=np.concatenate([model.goal, no]), sink=np.concatenate([model.sink, no]),
        pair_state=pair_state, pair_action=pair_action,
        pair_key=pair_state * width + pair_action,
        T=sp.vstack([enter, step], format="csr"),
        q_star=np.empty((0, 0)), v_star=np.empty(0),
    )


def switch_values(model: Model, ties: np.ndarray):
    """(V_lowest, V_worst, V_best) of the switch rule on the original states, plus
    the max solve residual and the worst/best diagnostics."""
    aug = switch_model(model, ties)
    every = np.ones(aug.pair_state.size, dtype=bool)
    V_low, res_low = _evaluate_rows(aug, _first_pair(aug, every))
    V_min, _, d_min = solve_restricted(aug, every, "min")
    V_max, _, d_max = solve_restricted(aug, every, "max")
    n = model.n_states
    res = max(res_low, d_min["solve_res"], d_max["solve_res"])
    return V_low[:n], V_min[:n], V_max[:n], res, d_min, d_max


def optimal_argmax_policy(model: Model, tol: float = 1e-9) -> np.ndarray:
    """An optimal policy built from argmax Q*: among the actions within ``tol`` of
    V*(s), one that makes progress toward the goal (plain argmax can pick a
    value-preserving self-loop, see module docstring). Action columns per state."""
    qp = model.q_star[model.pair_state, model.pair_action]
    allowed = qp >= model.v_star[model.pair_state] - tol
    _V, rows, _diag = solve_restricted(model, allowed, "max")
    return rows_to_policy(model, rows)


# --- per-run driver --------------------------------------------------------------

def greedy_values_for_run(run_dir: Path, model: Model, meta: Dict[str, object]) -> List[dict]:
    ck = np.load(Path(run_dir) / "checkpoints.npz")
    t, Q = ck["t"], ck["Q"]
    wall = ck["wall"] if "wall" in ck.files else np.full(t.size, np.nan)
    if Q.shape[1:] != model.q_star.shape:
        raise ValueError(f"checkpoint Q shape {Q.shape[1:]} != model {model.q_star.shape}")
    metrics = pd.read_parquet(Path(run_dir) / "metrics.parquet")
    if not np.array_equal(metrics["t"].to_numpy(), t):
        raise ValueError("metrics.parquet and checkpoints.npz disagree on the checkpoint grid")

    s0, v_star_s0 = model.s0, float(model.v_star[model.s0])
    nt = ~model.terminal
    out = []
    for k in range(t.size):
        ties = greedy_ties(model, Q[k])
        n_ties = _seg_reduce(model, ties.astype(np.float64), np.add, 0.0)
        V_low, res_low = _evaluate_rows(model, _first_pair(model, ties))
        V_min, _, d_min = solve_restricted(model, ties, "min")
        V_max, _, d_max = solve_restricted(model, ties, "max")
        sw_low, sw_min, sw_max, sw_res, sw_d_min, sw_d_max = switch_values(model, ties)
        out.append({
            **meta,
            "checkpoint_index": k,
            "samples": int(t[k]),
            "wall_s": float(wall[k]),
            "maxQ_i0": float(np.nanmax(Q[k, s0])),
            "fig1_v_t_s0": v_star_s0 - float(metrics["v_error_s0"].iloc[k]),
            "V_pi_lowest_i0": float(V_low[s0]),
            "V_pi_worst_i0": float(V_min[s0]),
            "V_pi_best_i0": float(V_max[s0]),
            "V_pi_switch_lowest_i0": float(sw_low[s0]),
            "V_pi_switch_worst_i0": float(sw_min[s0]),
            "V_pi_switch_best_i0": float(sw_max[s0]),
            "V_star_i0": v_star_s0,
            "q_error_max": float(metrics["q_error_max"].iloc[k]),
            "n_tied_states": int((nt & (n_ties > 1)).sum()),
            "solve_res_max": max(res_low, d_min["solve_res"], d_max["solve_res"], sw_res),
            "bellman_res_worst": max(d_min["bellman_res"], sw_d_min["bellman_res"]),
            "bellman_res_best": max(d_max["bellman_res"], sw_d_max["bellman_res"]),
            "pi_iters_worst": d_min["pi_iters"],
            "pi_iters_best": d_max["pi_iters"],
        })
    return out


def _manifest_cells(manifest: Path, benchmarks, algorithms) -> pd.DataFrame:
    cells = pd.read_csv(manifest, dtype={"seed": int})
    cells = cells[cells["benchmark"].isin(benchmarks) & cells["algorithm"].isin(algorithms)]
    order = {b: i for i, b in enumerate(BENCHMARK_ORDER)}
    return cells.sort_values(["benchmark", "algorithm", "seed"], key=lambda c: c.map(order) if c.name == "benchmark" else c)


def _run_dir_cells(run_dirs) -> pd.DataFrame:
    """Cells for run bundles outside the paper's MANIFEST (e.g. reruns), with the
    algorithm read from the config and the benchmark from the model id."""
    from quasar.models.benchmarks import from_legacy_id
    rows = []
    for d in map(Path, run_dirs):
        cfg = json.loads((d / "config.json").read_text())
        ordering = cfg["algo"].get("update_ordering", "forward")
        rows.append({
            "benchmark": from_legacy_id(cfg["mdp"]["id"]) or cfg["mdp"]["id"],
            "algorithm": {"backward_replay": "quasar-br", "forward": "quasar-naive"}[ordering],
            "seed": int(cfg["experiment"]["seed"]),
            "source_run_id": d.name,
        })
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> None:
    if args.run_dirs:
        cells = _run_dir_cells(args.run_dirs)
        args.runs_root = Path(args.run_dirs[0]).resolve().parent
    else:
        cells = _manifest_cells(args.manifest, args.benchmarks, args.algorithms)
    models: Dict[str, Model] = {}
    rows: List[dict] = []
    for cell in cells.itertuples():
        run_dir = args.runs_root / cell.source_run_id
        mdp_id = json.loads((run_dir / "config.json").read_text())["mdp"]["id"]
        if mdp_id not in models:
            models[mdp_id] = load_model(args.mdps_root / mdp_id)
        meta = {"algorithm": cell.algorithm, "benchmark": cell.benchmark, "seed": cell.seed,
                "source_run_id": cell.source_run_id, "mdp_id": mdp_id}
        run_rows = greedy_values_for_run(run_dir, models[mdp_id], meta)
        last = run_rows[-1]
        print(f"{cell.benchmark:15s} {cell.algorithm:13s} seed {cell.seed}: {len(run_rows)} ckpts  "
              f"final maxQ={last['maxQ_i0']:.10g}  V_pi[worst,lowest,best]="
              f"[{last['V_pi_worst_i0']:.10g}, {last['V_pi_lowest_i0']:.10g}, {last['V_pi_best_i0']:.10g}]  "
              f"switch worst={last['V_pi_switch_worst_i0']:.10g}  "
              f"V*={last['V_star_i0']:.10g}", flush=True)
        rows.extend(run_rows)

    new = pd.DataFrame(rows)
    key = ["algorithm", "benchmark", "seed"]
    if args.out.exists():  # merge: replace only the cells recomputed now
        old = pd.read_csv(args.out)
        done = new[key].drop_duplicates()
        old = old.merge(done, on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    order = {b: i for i, b in enumerate(BENCHMARK_ORDER)}
    new = new.sort_values(key + ["checkpoint_index"],
                          key=lambda c: c.map(order) if c.name == "benchmark" else c)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(args.out, index=False, float_format="%.17g")
    print(f"wrote {len(new)} rows -> {args.out}")


# --- summaries -----------------------------------------------------------------------

VARIANTS = {"worst": "V_pi_worst_i0", "lowest": "V_pi_lowest_i0", "best": "V_pi_best_i0",
            "switch_worst": "V_pi_switch_worst_i0", "switch_lowest": "V_pi_switch_lowest_i0",
            "switch_best": "V_pi_switch_best_i0"}


def samples_until_sustained(df_run: pd.DataFrame, col: str, tol: float) -> float:
    """First sample count from which |V^pi(s0) - V*(s0)| <= tol holds at every
    remaining checkpoint of the run; NaN if the final checkpoint violates it."""
    ok = (df_run[col] - df_run["V_star_i0"]).abs().to_numpy() <= tol
    if not ok[-1]:
        return float("nan")
    bad = np.flatnonzero(~ok)
    start = bad[-1] + 1 if bad.size else 0
    return float(df_run["samples"].to_numpy()[start])


def per_run_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (alg, bench, seed), g in df.groupby(["algorithm", "benchmark", "seed"], sort=False):
        g = g.sort_values("checkpoint_index")
        last = g.iloc[-1]
        r = {"algorithm": alg, "benchmark": bench, "seed": seed,
             "final_samples": int(last["samples"]), "final_maxQ_i0": last["maxQ_i0"],
             "V_star_i0": last["V_star_i0"]}
        for name, col in VARIANTS.items():
            v = g[col].to_numpy()
            r[f"final_V_{name}"] = v[-1]
            r[f"opt_{name}"] = abs(v[-1] - last["V_star_i0"]) <= OPTIMAL_TOL
            r[f"samples_to_opt_{name}"] = samples_until_sustained(g, col, OPTIMAL_TOL)
            r[f"samples_to_opt1e-9_{name}"] = samples_until_sustained(g, col, STRICT_TOL)
            # largest later drop below an earlier value: flags late decreases
            r[f"max_drop_{name}"] = float(np.max(np.maximum.accumulate(v) - v))
        r["max_solve_res"] = g["solve_res_max"].max()
        r["max_bellman_res"] = max(g["bellman_res_worst"].max(), g["bellman_res_best"].max())
        rows.append(r)
    return pd.DataFrame(rows)


def summary_table(per_run: pd.DataFrame) -> pd.DataFrame:
    def ms(x):
        return f"{np.mean(x):.6g} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.2g}"

    rows = []
    for (bench, alg), g in per_run.groupby(["benchmark", "algorithm"], sort=False):
        r = {"benchmark": bench, "algorithm": alg, "n_seeds": len(g),
             "final_maxQ_i0": ms(g["final_maxQ_i0"]), "V_star_i0": f"{g['V_star_i0'].iloc[0]:.10g}"}
        for name in VARIANTS:
            r[f"final_V_{name}"] = ms(g[f"final_V_{name}"])
            r[f"seeds_opt_{name}"] = int(g[f"opt_{name}"].sum())
            s = g[f"samples_to_opt_{name}"].dropna()
            r[f"median_samples_to_opt_{name}"] = float(np.median(s)) if len(s) else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.out)
    per_run = per_run_table(df)
    summary = summary_table(per_run)
    per_run_path = args.out.with_name(f"{args.out.stem}_per_run.csv")
    summary_path = args.out.with_name(f"{args.out.stem}_summary.csv")
    per_run.to_csv(per_run_path, index=False, float_format="%.17g")
    summary.to_csv(summary_path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(summary.to_string(index=False))
    print(f"wrote {summary_path} and {per_run_path.name}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summarize"):
        q = sub.add_parser(name)
        q.add_argument("--out", type=Path, default=DEFAULT_OUT)
        if name == "run":
            q.add_argument("--benchmarks", nargs="+", default=BENCHMARK_ORDER)
            q.add_argument("--algorithms", nargs="+", default=["quasar-br", "quasar-naive"])
            q.add_argument("--manifest", type=Path, default=REPO_ROOT / "results" / "main" / "MANIFEST.csv")
            q.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
            q.add_argument("--mdps-root", type=Path, default=REPO_ROOT / "models" / "built")
            q.add_argument("--run-dirs", nargs="+", type=Path,
                           help="evaluate these run bundles instead of the MANIFEST cells")
    args = p.parse_args(argv)
    {"run": run, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
