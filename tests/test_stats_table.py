"""Tests for scripts/stats_table.py — the README *MDP statistics* renderer.

Covers the pure rendering logic (no JANI conversion, no disk): scalar-cell
formatting, the scalar-table row mapping from a stats.csv-shaped dict, and
``render_path_block``'s two branches — full hop table (with the on-path successor
**bolded**) for short paths, one-line summary past ``SMALL_MAX_HOPS``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from mdp import MDP

# scripts/ is not a package; load the module straight from its file.
_SPEC = importlib.util.spec_from_file_location(
    "stats_table",
    Path(__file__).resolve().parent.parent / "scripts" / "stats_table.py",
)
stats_table = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stats_table)


def test_fmt_v0_collapses_near_one_keeps_tiny_scientific():
    assert stats_table._fmt_v0(0.99999999) == "1.000"   # VI residual -> 1
    assert stats_table._fmt_v0(2.01e-05) == "2.01e-05"   # rare event stays visible
    assert stats_table._fmt_v0(0.5) == "0.500"
    assert stats_table._fmt_v0(float("nan")) == "—"


def test_fmt_gap_blank_when_no_decision_state():
    assert stats_table._fmt_gap(float("nan")) == "—"
    assert stats_table._fmt_gap(0.171) == "0.171"


def test_scalar_table_row_maps_csv_dict():
    # one stats.csv-shaped row, keyed by the underscore mdp_id.
    stats = {
        "ij_3_v1": {
            "mdp_id": "ij_3_v1", "v_star_s0": "1.0", "n_v_zero": "0",
            "n_v_one": "7", "n_v_frac": "0", "n_mecs": "1",
            "n_non_terminal_mecs": "0", "largest_mec": "3",
            "n_decision_states": "0", "action_gap_min": "",
        }
    }
    lines = stats_table.render_scalar_table(stats)
    row = next(l for l in lines if l.startswith("| `ij.3.v1`"))
    # dotted stem in the table, value buckets passed through, blank gap -> —
    assert "| `ij.3.v1` |" in row
    assert "| 7 |" in row and "| 3 |" in row
    assert row.rstrip().endswith("| — |")


def _two_hop_branching_mdp() -> MDP:
    """s0 --a--> s1 (forced); s1 --b--> {g:0.5, dead:0.5}. Best path: s0,s1,g."""
    m = MDP()
    for name in ("s0", "s1", "dead"):
        m.add_state(name)
    m.add_state("g", is_goal=True)
    m.set_initial_state("s0")
    m.add_action_to_state("s0", "a")
    m.add_transition("s0", "a", "s1", 1.0)
    m.add_action_to_state("s1", "b")
    m.add_transition("s1", "b", "g", 0.5)
    m.add_transition("s1", "b", "dead", 0.5)
    return m


def test_path_block_short_renders_full_table_with_bold_onpath():
    m = _two_hop_branching_mdp()
    block = stats_table.render_path_block(m, "toy")
    text = "\n".join(block)
    assert "#### `toy` — best path (2 hops" in text
    # initial state pinned to s0; the first hop is forced (one successor).
    assert "| s0 | `a` | **s1: 1** |" in text
    # the branching hop shows BOTH 0.5 successors (relabelled), exactly one
    # bolded (the step taken on the path), the other a plain diversion.
    hop2 = next(l for l in block if l.startswith("| 2 |"))
    assert hop2.count("0.5") == 2
    assert hop2.count("**") == 2  # one bolded cell = one pair of ** markers


def test_path_block_long_renders_summary():
    # a forced chain of N+1 states needs N hops; N > SMALL_MAX_HOPS -> summary.
    n = stats_table.SMALL_MAX_HOPS + 3
    m = MDP()
    names = [f"n{i}" for i in range(n)]
    for nm in names:
        m.add_state(nm)
    m.add_state("g", is_goal=True)
    m.set_initial_state("n0")
    chain = names + ["g"]
    for src, dst in zip(chain, chain[1:]):
        m.add_action_to_state(src, "step")
        m.add_transition(src, "step", dst, 1.0)
    block = stats_table.render_path_block(m, "longchain")
    assert len(block) == 2  # summary line + trailing blank, no table
    assert block[0].startswith("- **`longchain`** — best path: **")
    assert f"**{n} hops**" in block[0]
