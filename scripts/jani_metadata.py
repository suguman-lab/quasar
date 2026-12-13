#!/usr/bin/env python3
"""Tabulate metadata for the JANI benchmark MDPs and write it into the README.

For each of the 9 models in ``mdp_models/`` (the set the PAC learner runs, see
``env/mdp_benchmark_dispatcher.py``), this loads the model through the PAC learner's own
``convert_jani_to_mdp`` — so the numbers match exactly what that pipeline sees —
and records states, actions, transitions, the initial state, and the reachability
target. The result is rendered as a Markdown table written into the
``## Benchmark MDPs`` section of ``README.md`` (between idempotent markers) and a
``metadata.csv`` for programmatic use.

Run from the repo root:  ``python scripts/jani_metadata.py``
Paths default to the script's own repo but can be overridden (useful when data
and docs live in different working trees):
    --repo-root DIR   root used to derive the defaults below
    --models-dir DIR  where the *.v*.jani files live      (default REPO/mdp_models)
    --env-dir DIR     the PAC learner's converter package           (default REPO/env)
    --readme FILE     README to update                    (default REPO/README.md)
    --csv FILE        CSV output                          (default MODELS/metadata.csv)
"""
from __future__ import annotations

import argparse
import csv as csvmod
import json
from pathlib import Path
import sys

# The 9 benchmarks, in env/mdp_benchmark_dispatcher.py order.
MODELS = [
    "consensus.2.v1.jani",
    "csma.2-2.v1.jani",
    "firewire_abst.v1.jani",
    "ij.3.v1.jani",
    "ij.10.v1.jani",
    "pacman.v2.jani",
    "philosophers-mdp.3.v1.jani",
    "rabin.3.v1.jani",
    "zeroconf.v1.jani",
]

START = "<!-- BENCHMARK_TABLE_START -->"
END = "<!-- BENCHMARK_TABLE_END -->"


def expr_to_str(expr) -> str:
    """Render a JANI expression tree (as produced by the converter) compactly."""
    if expr is None:
        return "—"
    if isinstance(expr, bool):
        return "true" if expr else "false"
    if isinstance(expr, (int, float)):
        return str(expr)
    if isinstance(expr, str):
        return expr  # a bare string is a variable reference
    if isinstance(expr, dict):
        op = expr.get("op")
        if "exp" in expr and "left" not in expr:  # unary (e.g. negation)
            return f"{op}({expr_to_str(expr['exp'])})"
        if "left" in expr and "right" in expr:
            return f"({expr_to_str(expr['left'])} {op} {expr_to_str(expr['right'])})"
        return op or json.dumps(expr)
    return str(expr)


def fmt_state(state) -> str:
    """Render an MDP state (a sorted tuple of (var, value) pairs) as var=val list."""
    if not state:
        return "—"
    try:
        return ", ".join(f"{k}={v}" for k, v in state)
    except (TypeError, ValueError):
        return str(state)


def min_transition_prob(mdp) -> float:
    """Smallest positive lower-bound transition probability in the model."""
    best = None
    for dests in mdp.transition_probabilities.values():
        for p in dests.values():
            if p > 0 and (best is None or p < best):
                best = p
    return best if best is not None else float("nan")


def collect(model_path: Path, convert, extract_goal, no_mec):
    jani = json.loads(model_path.read_text())
    mdp = convert(str(model_path))

    actions = {a for (_s, a) in mdp.state_action_pairs}
    transitions = sum(len(d) for d in mdp.transition_probabilities.values())
    props = jani.get("properties", [])
    prop_name = props[0].get("name") if props else None
    goal_expr = extract_goal(jani)

    asm1 = None
    if no_mec is not None:
        try:
            asm1 = bool(no_mec(mdp))
        except Exception as exc:  # noqa: BLE001 - best-effort annotation
            print(f"  (no-MEC check failed: {exc})", file=sys.stderr)

    return {
        "model": model_path.stem,
        "states": len(mdp.states),
        "actions": len(actions),
        "state_action_pairs": len(mdp.state_action_pairs),
        "transitions": transitions,
        "target_states": len(mdp.goal_states),
        "p_min": min_transition_prob(mdp),
        "no_mec": asm1,
        "initial_state": fmt_state(mdp.initial_state),
        "target_property": prop_name or "",
        "target_predicate": expr_to_str(goal_expr),
    }


def load_stats(stats_csv: Path) -> Dict[str, Dict[str, str]]:
    """``mdps/stats.csv`` keyed by ``mdp_id`` — the source for collapsed rows,
    which have no ``.jani`` file to convert live."""
    if not stats_csv.exists():
        print(f"  (stats.csv not found at {stats_csv}; collapsed rows skipped)", file=sys.stderr)
        return {}
    with stats_csv.open(newline="") as fh:
        return {row["mdp_id"]: row for row in csvmod.DictReader(fh)}


def collapsed_row_from_stats(stats, stem: str):
    """Structural row for ``{stem}__collapsed`` pulled from stats.csv, or None.

    ``stem`` is the dotted base (e.g. ``csma.2-2.v1``); stats.csv keys with
    underscores. Same shape ``render_markdown`` expects for the table columns.
    ``no_mec`` is the raw Assumption-1 flag (collapse leaves it ``no`` — they are
    MEC-free only *modulo* zero-sinks; ``mec_free_modulo_sinks`` carries that)."""
    r = stats.get(f"{stem.replace('.', '_')}__collapsed")
    if r is None:
        return None

    def _i(key):
        v = r.get(key, "")
        return int(v) if v not in ("", None) else 0

    raw_pmin = r.get("p_min", "")
    return {
        "model": f"{stem}__collapsed",
        "states": _i("states"),
        "actions": _i("actions"),
        "state_action_pairs": _i("state_action_pairs"),
        "transitions": _i("transitions"),
        "target_states": _i("target_states"),
        "p_min": float(raw_pmin) if raw_pmin not in ("", None) else float("nan"),
        "no_mec": r.get("no_mec", "").strip().lower() == "true",
    }


def render_markdown(rows) -> str:
    def yn(v):
        return "—" if v is None else ("yes" if v else "no")

    def pmin(v):
        return f"{v:.3g}" if v == v else "—"  # NaN-safe

    lines = [
        START,
        "",
        "_Generated by `scripts/jani_metadata.py` from models fetched with "
        "`scripts/download_jani_benchmarks.sh`. Source: the Quantitative "
        "Verification Benchmark Set ([qcomp](https://github.com/ahartmanns/qcomp)). "
        "**Counts are the explicit state enumeration produced by the PAC learner's "
        "`convert_jani_to_mdp` — exactly what the experiment pipeline sees.** Most "
        "match qcomp's canonical state count to the integer; a few (e.g. `rabin.3`, "
        "`philosophers-mdp.3`, `firewire_abst`) enumerate more because the converter "
        "stores some transient / random-draw variables (e.g. Rabin's per-round draws) "
        "that symbolic model checkers like mcsta/Storm keep out of the state vector._",
        "",
        "| Model | States | Actions | State–action pairs | Transitions | "
        "Target states | p_min | No-MEC (Asm. 1) |",
        "|---|---:|---:|---:|---:|---:|---:|:--:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model']}` | {r['states']} | {r['actions']} | "
            f"{r['state_action_pairs']} | {r['transitions']} | "
            f"{r['target_states']} | {pmin(r['p_min'])} | {yn(r['no_mec'])} |"
        )
    if any(r["model"].endswith("__collapsed") for r in rows):
        lines += [
            "",
            "Each base MDP that violates Assumption 1 is followed by its derived "
            "**`__collapsed`** variant (counts from `mdps/stats.csv`; "
            "[ADR 0005](docs/adr/0005-collapsed-mdp-variants.md)). Collapse reduces "
            "the non-terminal-MEC count and leaves the MDP **MEC-free modulo "
            "zero-sinks** (`mec_free_modulo_sinks`) — the raw `No-MEC (Asm. 1)` "
            "flag still reads `no` because the absorbing zero-sinks are themselves "
            "trivial MECs. The collapsed variants share each base's initial/target "
            "states (states are quotiented, not relabelled), so they are omitted "
            "from the list below.",
        ]
    lines += ["", "**Initial & target states**", ""]
    for r in rows:
        if r["model"].endswith("__collapsed"):
            continue  # collapsed rows carry no JANI initial/target predicate
        prop = f" (`{r['target_property']}`)" if r["target_property"] else ""
        lines.append(
            f"- **`{r['model']}`** — initial: `{r['initial_state']}`; "
            f"target{prop}: `{r['target_predicate']}` "
            f"({r['target_states']} state(s))"
        )
    lines += ["", END]
    return "\n".join(lines)


def write_readme(readme: Path, block: str) -> None:
    text = readme.read_text() if readme.exists() else ""
    if START in text and END in text:
        pre = text[: text.index(START)]
        post = text[text.index(END) + len(END):]
        new = f"{pre}{block}{post}"
    else:
        section = f"\n## Benchmark MDPs\n\n{block}\n"
        new = text.rstrip() + "\n" + section if text else section
    readme.write_text(new)


def write_csv(path: Path, rows) -> None:
    fields = [
        "model", "states", "actions", "state_action_pairs", "transitions",
        "target_states", "p_min", "no_mec", "initial_state",
        "target_property", "target_predicate",
    ]
    with path.open("w", newline="") as fh:
        w = csvmod.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    repo_default = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=repo_default)
    ap.add_argument("--models-dir", type=Path)
    ap.add_argument("--env-dir", type=Path)
    ap.add_argument("--readme", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--stats-csv", type=Path)
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    models_dir = (args.models_dir or repo / "mdp_models").resolve()
    env_dir = (args.env_dir or repo / "env").resolve()
    readme = (args.readme or repo / "README.md").resolve()
    csv_path = (args.csv or models_dir / "metadata.csv").resolve()
    stats_csv = (args.stats_csv or repo / "mdps" / "stats.csv").resolve()

    # Reuse the PAC learner's converter + the Tier-3 MEC check rather than reimplementing.
    sys.path.insert(0, str(env_dir))
    sys.path.insert(0, str(repo))
    from convert_jani_to_mdp import convert_jani_to_mdp, _extract_goal_condition
    try:
        from generators.mec_detector import satisfies_no_mec_assumption as no_mec
    except Exception as exc:  # noqa: BLE001
        print(f"no-MEC check unavailable ({exc}); column will show '—'", file=sys.stderr)
        no_mec = None

    stats = load_stats(stats_csv)

    rows = []          # base-only: drives metadata.csv + the initial/target list
    table_rows = []    # interleaved base + __collapsed: drives the README table
    for name in MODELS:
        path = models_dir / name
        if not path.exists():
            print(f"!! missing {path} — run scripts/download_jani_benchmarks.sh", file=sys.stderr)
            continue
        print(f">> {name}", file=sys.stderr)
        try:
            base = collect(path, convert_jani_to_mdp, _extract_goal_condition, no_mec)
        except Exception as exc:  # noqa: BLE001 - keep going so one bad model can't sink the table
            print(f"!! {name} failed to convert: {exc}", file=sys.stderr)
            continue
        rows.append(base)
        table_rows.append(base)
        collapsed = collapsed_row_from_stats(stats, path.stem)
        if collapsed is not None:
            table_rows.append(collapsed)

    if not rows:
        print("No models found; nothing written.", file=sys.stderr)
        return 1

    block = render_markdown(table_rows)
    write_readme(readme, block)
    write_csv(csv_path, rows)
    print(f"\nWrote table for {len(rows)} model(s) to {readme}", file=sys.stderr)
    print(f"Wrote {csv_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
