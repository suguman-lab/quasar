"""Build the benchmark MDPs to disk: Storm model, Storm V*, Storm MECs -> models/built/.

A one-time step that runs before any Q-learning; all downstream runs reference the
stored MDPs by id. For each benchmark this writes ``models/built/<name>/`` -- the *episode
model* (targets absorbing, cut to what an episode can reach; see
:mod:`quasar.models.storm`) -- and, for a benchmark with non-terminal end components,
the MEC quotient at ``models/built/<name>__collapsed/``, the model QUASAR trains on.

Ground truth and end components both come from Storm. This is the only entry point
that needs ``stormpy`` (``pip install -e ".[build]"``); the built ``models/built/`` tree is
committed, so running and plotting need no Storm.

Usage (from repo root):
    python -m quasar.models.build              # all nine + ec_toy, plus quotients
    python -m quasar.models.build ij.3 csma    # just these
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from quasar.evaluation.value_iteration import compute_q_star, compute_v_star
from quasar.models.benchmarks import BENCHMARKS, PROPERTIES, SMALL_MODELS, TABLE1_ORDER, collapsed_id
from quasar.models.mdp_io import save_mdp
from quasar.runs.paths import mdps_dir


def build_one(
    mdp,
    gen_config: dict,
    mdp_id: str,
    force: bool = False,
    terminal_zero_states=None,
) -> Path:
    """Save a hand-built ``MDP`` object with in-house value iteration as ground truth.

    For test fixtures and synthetic chains only -- the benchmarks go through
    :func:`build_from_storm`.
    """
    out_dir = mdps_dir() / mdp_id
    if out_dir.exists() and (out_dir / "q_star.npz").exists() and not force:
        print(f"  [skip] {mdp_id}  (already built)")
        return out_dir

    q_star = compute_q_star(mdp)
    v_star = compute_v_star(q_star, mdp)
    save_mdp(mdp, out_dir, gen_config, q_star, v_star, terminal_zero_states)
    print(f"  [ok]   {mdp_id}  |S|={len(mdp.states)} goals={len(mdp.goal_states)}")
    return out_dir


def write_episode_model(em, out_dir: Path, gen_config: dict) -> Path:
    """Write a :class:`quasar.models.storm.EpisodeModel` in the ``models/built/<id>/`` format.

    States are ``0..S-1`` and a state's actions are ``0..k-1``, both in Storm's order.
    Zero sinks are recorded as ``terminal_zero_states`` so the learner ends the
    episode there, as it does at a target.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = em.n_states
    n_actions = max(len(r) for r in em.rows)
    with (out_dir / "index.json").open("w") as f:
        json.dump(
            {
                "states": list(range(S)),
                "actions": list(range(n_actions)),
                "initial_state": int(em.init),
                "goal_states": [int(s) for s in np.flatnonzero(em.target)],
                "terminal_zero_states": [int(s) for s in np.flatnonzero(em.sink)],
            },
            f,
        )
    src, act, dst, prob = [], [], [], []
    q_star = np.full((S, n_actions), np.nan, dtype=np.float64)
    for s, state_rows in enumerate(em.rows):
        for j, row in enumerate(state_rows):
            q_star[s, j] = sum(p * em.v_star[t] for t, p in row)
            for t, p in row:
                src.append(s); act.append(j); dst.append(t); prob.append(p)
    q_star[em.target, 0] = 1.0
    np.savez_compressed(
        out_dir / "transitions.npz",
        src=np.array(src, dtype=np.int32), act=np.array(act, dtype=np.int32),
        dst=np.array(dst, dtype=np.int32), prob=np.array(prob, dtype=np.float64),
    )
    np.savez_compressed(out_dir / "q_star.npz", q_star=q_star, v_star=em.v_star)
    with (out_dir / "config.json").open("w") as f:
        json.dump(gen_config, f, indent=2)
    return out_dir


def _describe(em) -> dict:
    """The structural facts of an episode model that Table 1 and the tests read."""
    return {
        "n_states": em.n_states,
        "n_pairs": em.n_pairs,
        "n_targets": int(em.target.sum()),
        "n_zero_sinks": int(em.sink.sum()),
        "n_nonterminal_states": int((~em.target & ~em.sink).sum()),
        "n_nonterminal_pairs": sum(
            len(r) for s, r in enumerate(em.rows) if not (em.target[s] or em.sink[s])
        ),
        "v_star_s0": float(em.v_star[em.init]),
        "n_nonterminal_mecs": len(em.mecs),
        "mecs": [
            {"states": list(m.states), "n_exits": m.n_exits, "value": m.value} for m in em.mecs
        ],
    }


def build_from_storm(name: str, force: bool = False) -> list[Path]:
    """Build ``models/built/<name>/`` and, if Storm finds a non-terminal MEC, its quotient."""
    import stormpy

    from quasar.models import storm
    from quasar.models.quotient import mec_quotient

    base_dir = mdps_dir() / name
    quot_dir = mdps_dir() / collapsed_id(name)
    if (base_dir / "q_star.npz").exists() and not force:
        print(f"  [skip] {name}  (already built)")
        return [base_dir] + ([quot_dir] if quot_dir.exists() else [])

    em = storm.episode_model(name)
    source = BENCHMARKS.get(name, f"small/{name}.prism")
    provenance = {
        "name": "storm",
        "benchmark": name,
        "source": source,
        "property": PROPERTIES.get(name, 'Pmax=? [F "target"]'),
        "stormpy": stormpy.__version__,
        "precision": storm.PRECISION,
    }
    out = [write_episode_model(em, base_dir, {**provenance, **_describe(em)})]
    print(f"  [ok]   {name}  |S|={em.n_states} pairs={em.n_pairs} "
          f"V*(s0)={em.v_star[em.init]:.6g} non-terminal MECs={len(em.mecs)}")
    if not em.mecs:
        return out

    q_init, q_rows, q_target, rep = mec_quotient(em.init, em.rows, em.target, em.mecs)
    quot = storm.analyse(q_init, q_rows, q_target)
    assert not quot.mecs, f"{name}: the quotient still has {len(quot.mecs)} non-terminal MEC(s)"
    drift = float(np.max(np.abs(quot.v_star - em.v_star[rep])))
    assert drift <= 1e-9, f"{name}: the quotient moved V* by {drift}"
    out.append(write_episode_model(
        quot, quot_dir,
        {**provenance, "name": "storm-quotient", "derived_from": name,
         "representative": [int(r) for r in rep], **_describe(quot)},
    ))
    print(f"  [ok]   {collapsed_id(name)}  |S|={quot.n_states} pairs={quot.n_pairs}")
    return out


def build(names: list[str] | None = None, force: bool = False) -> int:
    """Build the named models (default: the nine benchmarks and the small models)."""
    names = list(names) if names else [*TABLE1_ORDER, *SMALL_MODELS]
    print(f"=== building {len(names)} model(s) with Storm ===")
    for name in names:
        build_from_storm(name, force=force)
    return len(names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the benchmark MDPs to disk.")
    parser.add_argument(
        "names", nargs="*", help=f"models to build (default: all of {[*TABLE1_ORDER, *SMALL_MODELS]})"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    build(args.names or None, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
