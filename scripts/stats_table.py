#!/usr/bin/env python3
"""Render the **MDP statistics** section of the README (the richer companion to
``## Benchmark MDPs``).

Two inputs, two outputs, mirroring ``scripts/jani_metadata.py``'s marker pattern:

  * **Scalar table** — read straight from the committed ``mdps/stats.csv``
    (produced by ``analysis/mdp_stats.py`` over the *built* ``mdps/{id}/``
    artifacts). No rebuild needed: the CSV is the durable record, so the table
    regenerates even when the heavy artifacts are absent. Columns are the value /
    MEC / action-gap *adds* over the structural table — no duplicated
    states/actions/p_min (those live in ``## Benchmark MDPs``).

  * **Best-path subsection** — computed *live* from the JANI sources in
    ``mdp_models/`` via the PAC learner's ``convert_jani_to_mdp`` (the same converter the
    structural table uses). For each MDP it finds the most-probable s0->T path
    (``analysis.mdp_structure.most_probable_path``) and, at every hop, the **full
    next-state distribution** ``P(. | s, a)`` of the action taken — so you can see
    where the optimal route can get diverted. Short paths (<= ``SMALL_MAX_HOPS``
    hops) get a full hop table; long ones (firewire, csma, zeroconf) get a
    one-line summary, with the full hop table deferred to ``notebooks/mdp_stats.ipynb``.
    This needs only ``mdp.transition_probabilities`` -- no ground truth.

Output is written into ``README.md`` between ``<!-- STATS_TABLE_START -->`` /
``<!-- STATS_TABLE_END -->`` (created under a ``## MDP statistics`` heading if the
markers are absent). Run from the repo root::

    python scripts/stats_table.py

Paths can be overridden (data and docs sometimes live in different work trees)::

    --repo-root DIR   root used to derive the defaults below
    --stats-csv FILE  scalar stats CSV     (default REPO/mdps/stats.csv)
    --models-dir DIR  the *.jani sources   (default REPO/mdp_models)
    --env-dir DIR     the PAC learner's converter    (default REPO/env)
    --readme FILE     README to update     (default REPO/README.md)
"""
from __future__ import annotations

import argparse
import contextlib
import csv as csvmod
import io
import math
from pathlib import Path
import sys
from typing import Dict, Hashable, List, Optional

START = "<!-- STATS_TABLE_START -->"
END = "<!-- STATS_TABLE_END -->"

# Built mdp_id (stats.csv) <-> JANI stem differ only by '_' vs '.'; the README
# keys both tables by the dotted stem so rows line up across sections.
# JANI files, in env/mdp_benchmark_dispatcher.py order (matches the README).
MODELS = [
    "consensus.2.v1",
    "csma.2-2.v1",
    "firewire_abst.v1",
    "ij.3.v1",
    "ij.10.v1",
    "pacman.v2",
    "philosophers-mdp.3.v1",
    "rabin.3.v1",
    "zeroconf.v1",
]

# A path with more hops than this gets a summary line, not a full hop table:
# keeps the README readable (firewire alone is 76 hops). ij.3..consensus.2 (<=12)
# get the full table; zeroconf(19)/csma(47)/firewire(76) get the summary.
SMALL_MAX_HOPS = 12


# --------------------------------------------------------------------------- #
# Scalar table (from stats.csv)                                               #
# --------------------------------------------------------------------------- #
def _fmt_v0(v: float) -> str:
    """Format V*(s0): near-1 collapses to '1.000' (VI residual), tiny stays
    scientific so zeroconf's ~2e-5 doesn't read as a flat 0."""
    if v != v:  # NaN
        return "—"
    if v >= 0.9995:
        return "1.000"
    if 0 < v < 1e-3:
        return f"{v:.2e}"
    return f"{v:.3f}"


def _fmt_gap(v: float) -> str:
    """Action-gap min: blank (—) when the MDP has no decision states."""
    return "—" if (v != v) else f"{v:.3f}"


def _f(row: Dict[str, str], key: str) -> float:
    raw = row.get(key, "")
    return float(raw) if raw not in ("", None) else float("nan")


def _scalar_row(label: str, r: Dict[str, str]) -> str:
    """One markdown table row for ``label`` from its stats.csv record."""
    return (
        f"| `{label}` | {_fmt_v0(_f(r, 'v_star_s0'))} | "
        f"{int(_f(r, 'n_v_zero'))} | {int(_f(r, 'n_v_one'))} | "
        f"{int(_f(r, 'n_v_frac'))} | {int(_f(r, 'n_mecs'))} | "
        f"{int(_f(r, 'n_non_terminal_mecs'))} | {int(_f(r, 'largest_mec'))} | "
        f"{int(_f(r, 'n_decision_states'))} | {_fmt_gap(_f(r, 'action_gap_min'))} |"
    )


def render_scalar_table(stats: Dict[str, Dict[str, str]]) -> List[str]:
    lines = [
        "### Value & end-component structure",
        "",
        "_From `mdps/stats.csv` (computed by `analysis/mdp_stats.py` over the built "
        "ground truth). These are the value / MEC / action-gap **adds** over the "
        "[structural table](#benchmark-mdps) above — basic counts (states, actions, "
        "`p_min`) are not repeated here. See the [Appendix](#appendix--how-the-stats-"
        "are-computed) for how each column is computed._",
        "",
        "| Model | V\\*(s₀) | V\\*=0 | V\\*=1 | 0<V\\*<1 | MECs | non-term. MECs | "
        "largest MEC | decision states | action gap (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stem in MODELS:
        mid = stem.replace(".", "_")
        r = stats.get(mid)
        if r is None:
            continue
        lines.append(_scalar_row(stem, r))
        # Interleave the derived __collapsed variant (if any) directly beneath
        # its base, so base-vs-collapsed reads off in one glance.
        collapsed = stats.get(f"{mid}__collapsed")
        if collapsed is not None:
            lines.append(_scalar_row(f"{stem}__collapsed", collapsed))
    lines += [
        "",
        "**Reading it.** `V\\*=1` states are almost-surely winning; `V\\*=0` are dead "
        "(target unreachable); the `0<V\\*<1` column is where the control problem "
        "actually lives. A **non-terminal MEC** violates Assumption 1 of the "
        "convergence proof (`find_non_terminal_mecs`). **Decision states** are the "
        "only states with a strictly-suboptimal action — note that 8 of 9 MDPs have "
        "*none* (they are ~1 action/state, all forced moves), so the **action gap** "
        "is blank there by construction, not omitted; only `zeroconf` exposes a "
        "value-separation a learner must resolve. Each base MDP that violates "
        "Assumption 1 is followed by its **`__collapsed`** variant: the value "
        "distribution is identical by construction (collapse preserves reachability "
        "values), so only the **MEC columns** move — `pacman` collapses hardest "
        "(105→65 MECs, 102→62 non-terminal), `zeroconf` mildly (23→21, 3→1), and "
        "`csma` barely at all.",
    ]
    return lines


# --------------------------------------------------------------------------- #
# Best-path subsection (live from JANI)                                       #
# --------------------------------------------------------------------------- #
class _Labeler:
    """Assigns compact, deterministic ``s<k>`` labels in encounter order, with the
    initial state pinned to ``s0`` (full state vectors live in ``## Benchmark MDPs``)."""

    def __init__(self, initial: Hashable):
        self._map: Dict[Hashable, str] = {}
        self.label(initial)  # initial -> s0

    def label(self, s: Hashable) -> str:
        if s not in self._map:
            self._map[s] = f"s{len(self._map)}"
        return self._map[s]


def _fmt_dist(mdp, labeler: "_Labeler", s, a, on_path) -> str:
    """`P(. | s, a)` over all successors, the on-path one **bolded**, others plain;
    sorted by descending probability."""
    dist = mdp.transition_probabilities.get((s, a), {})
    items = sorted(dist.items(), key=lambda kv: (-kv[1], labeler.label(kv[0])))
    cells = []
    for s2, p in items:
        lab = labeler.label(s2)
        cell = f"{lab}: {p:.3g}"
        cells.append(f"**{cell}**" if s2 == on_path else cell)
    return ", ".join(cells) if cells else "—"


def render_path_block(mdp, stem: str) -> List[str]:
    from analysis.mdp_structure import most_probable_path

    path = most_probable_path(mdp)
    if path is None or not path.hops:
        return [f"- **`{stem}`** — no s₀→T path found.", ""]

    n_hops = path.length
    prod = path.total_prob
    min_p = min(p for (_s, _a, p, _s2) in path.hops)

    # Long path: one-line summary, full hops deferred to the notebook.
    if n_hops > SMALL_MAX_HOPS:
        return [
            f"- **`{stem}`** — best path: **{n_hops} hops**, ∏P = {prod:.3g}, "
            f"min step prob = {min_p:.3g}. _(full hop table in "
            f"`notebooks/mdp_stats.ipynb`.)_",
            "",
        ]

    # Short path: full hop table with branching at each step.
    lab = _Labeler(mdp.initial_state)
    rows = [
        f"#### `{stem}` — best path ({n_hops} hops, ∏P = {prod:.3g})",
        "",
        "| Hop | From | Action | Next-state distribution `P(·\\|s,a)` (taken **bold**) |",
        "|----:|:-----|:-------|:--------------------------------------------------|",
    ]
    for k, (s, a, _p, s2) in enumerate(path.hops, start=1):
        frm = lab.label(s)
        dist = _fmt_dist(mdp, lab, s, a, on_path=s2)
        rows.append(f"| {k} | {frm} | `{a}` | {dist} |")
    rows.append("")
    return rows


def render_paths_section(mdps: Dict[str, object]) -> List[str]:
    lines = [
        "### Best path to the target — and where it can branch",
        "",
        "_The most-probable s₀→T trajectory (max-product, Dijkstra in `−log p`; "
        "see the [Appendix](#appendix--how-the-stats-are-computed)). At each hop we "
        "show the **full** next-state distribution `P(·|s,a)` of the action taken — "
        "the **bold** entry is the step on the path, the rest are where the optimal "
        "route can get diverted. States are relabelled `s0`(=initial)`,s1,…` in "
        "encounter order; full state vectors are in [Benchmark MDPs](#benchmark-mdps). "
        f"Paths longer than {SMALL_MAX_HOPS} hops get a one-line summary._",
        "",
    ]
    short: List[str] = []
    summary: List[str] = []
    for stem in MODELS:
        mdp = mdps.get(stem)
        if mdp is None:
            continue
        block = render_path_block(mdp, stem)
        (summary if block[0].startswith("- ") else short).extend(block)
    lines += short
    if summary:
        lines += ["**Long-path MDPs (summary):**", ""] + summary
    return lines


# --------------------------------------------------------------------------- #
# Assembly + README rewrite                                                   #
# --------------------------------------------------------------------------- #
def load_stats(csv_path: Path) -> Dict[str, Dict[str, str]]:
    with csv_path.open(newline="") as fh:
        return {row["mdp_id"]: row for row in csvmod.DictReader(fh)}


def load_mdps(models_dir: Path, env_dir: Path) -> Dict[str, object]:
    sys.path.insert(0, str(env_dir))
    sys.path.insert(0, str(env_dir.parent))
    from convert_jani_to_mdp import convert_jani_to_mdp

    mdps: Dict[str, object] = {}
    for stem in MODELS:
        path = models_dir / f"{stem}.jani"
        if not path.exists():
            print(f"!! missing {path} — run scripts/download_jani_benchmarks.sh", file=sys.stderr)
            continue
        print(f">> converting {stem}", file=sys.stderr)
        with contextlib.redirect_stdout(io.StringIO()):  # converter is chatty
            mdps[stem] = convert_jani_to_mdp(str(path))
    return mdps


def render_block(stats: Dict[str, Dict[str, str]], mdps: Dict[str, object]) -> str:
    lines = [START, ""]
    lines += render_scalar_table(stats)
    lines += [""]
    lines += render_paths_section(mdps)
    lines += [END]
    return "\n".join(lines)


def write_readme(readme: Path, block: str) -> None:
    text = readme.read_text() if readme.exists() else ""
    if START in text and END in text:
        pre = text[: text.index(START)]
        post = text[text.index(END) + len(END):]
        new = f"{pre}{block}{post}"
    else:
        section = f"\n## MDP statistics\n\n{block}\n"
        new = (text.rstrip() + "\n" + section) if text else section
    readme.write_text(new)


def main() -> int:
    repo_default = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=repo_default)
    ap.add_argument("--stats-csv", type=Path)
    ap.add_argument("--models-dir", type=Path)
    ap.add_argument("--env-dir", type=Path)
    ap.add_argument("--readme", type=Path)
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    stats_csv = (args.stats_csv or repo / "mdps" / "stats.csv").resolve()
    models_dir = (args.models_dir or repo / "mdp_models").resolve()
    env_dir = (args.env_dir or repo / "env").resolve()
    readme = (args.readme or repo / "README.md").resolve()

    if not stats_csv.exists():
        print(f"!! missing {stats_csv} — build the MDPs + rerun the mdp_stats notebook", file=sys.stderr)
        return 1

    sys.path.insert(0, str(repo))
    stats = load_stats(stats_csv)
    mdps = load_mdps(models_dir, env_dir)

    block = render_block(stats, mdps)
    write_readme(readme, block)
    print(f"\nWrote MDP statistics section ({len(stats)} stat rows, "
          f"{len(mdps)} paths) to {readme}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
