#!/usr/bin/env python3
"""Export the public ``results/`` tree from the private run archive.

The archive under ``runs/`` is a research working set, not a publication: ~400
content-addressed bundles under nickname directories (``ada-lovelace_0b7ae676…``),
carrying every exploratory sweep we ever ran, a 1.2 MB ``checkpoints.npz`` each,
and pre-rename identifiers (``tier3_csma_2-2_v1``, ``behavior="amogh"``). None of
that is legible to a reader of the paper.

This script projects that archive onto the 135 cells the paper actually reports
-- 9 benchmarks x 5 seeds x 3 algorithms -- and writes them under paper names::

    results/csma/quasar-br_seed0/{metrics.parquet,summary.json,config.json}
    results/MANIFEST.csv

Only the *light tier* is copied (``metrics.parquet`` plus the two JSON records,
~5 KB per run); ``checkpoints.npz`` stays private, which is what keeps the whole
export around 1 MB instead of 160 MB.

Which runs are reported
-----------------------
:func:`quasar.registry.classify` maps a ``summary.json`` onto one of the three
reported algorithms, and :func:`quasar.registry.on_protocol` drops runs that
used the wrong model for their algorithm. That second filter matters: the
archive contains staged-PAC runs against ``csma__collapsed`` /
``pacman__collapsed`` / ``zeroconf__collapsed`` (seeds 0-2), which were
exploratory. The published baseline always runs the *original* model because it
collapses MECs internally, whereas QUASAR trains on the MEC quotient of those
three daggered benchmarks. Both live in ``results/csma/`` -- the directory is
keyed by benchmark, and the model each run actually trained on is recorded in
``mdp_id_trained_on``.

Choosing among re-runs
----------------------
Most cells were run more than once, because the 8 h sweeps were later re-run
with a 36 h wall budget. The longer budget supersedes the shorter one -- a run
that stopped at 8 h only tells you it had not converged by 8 h -- so candidates
are ranked by ``max_wall_seconds`` first and modification time second. Every
cell with more than one candidate is reported in the ``n_candidates`` column of
the manifest and, in full, on stdout. Nothing is ever picked silently.

Run from the repo root. The archive lives in the main checkout, so point at it
explicitly when running from a worktree::

    python -m scripts.export_results --runs-root ../../runs --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from quasar.benchmarks import DAGGERED, TABLE1_ORDER, base_name, from_legacy_id
from quasar.paths import runs_dir
from quasar.registry import REPORTED, SEEDS, Algorithm, classify, on_protocol

#: Files copied or rewritten into each exported cell. ``checkpoints.npz`` and
#: the PAC learner's analysis PNGs are deliberately left behind.
LIGHT_TIER = ("metrics.parquet", "summary.json", "config.json")

MANIFEST_COLUMNS = (
    "benchmark",
    "algorithm",
    "seed",
    "source_run_id",
    "mdp_id_trained_on",
    "stop_reason",
    "total_samples",
    "wallclock_s",
    "n_candidates",
)

#: Sort weight for a run with no ``max_wall_seconds``. Such runs predate the
#: wall-stop protocol, so they rank below every budgeted run rather than
#: reading as "unlimited".
NO_WALL_BUDGET = -1.0

#: (benchmark, algorithm key, seed) -- one exported directory.
Cell = Tuple[str, str, int]


@dataclass(frozen=True)
class Candidate:
    """One archived run that could fill a cell."""

    run_dir: Path
    summary: dict
    #: Paper-name model this run trained on, e.g. ``csma__collapsed``.
    mdp_id: str

    @property
    def source_run_id(self) -> str:
        """The archive directory name, kept as the provenance handle."""
        return self.run_dir.name

    @property
    def rank(self) -> Tuple[float, float]:
        """Sort key: longest wall budget wins, most recent breaks the tie."""
        budget = self.summary.get("max_wall_seconds")
        return (
            NO_WALL_BUDGET if budget is None else float(budget),
            self.run_dir.stat().st_mtime,
        )


def read_summary(run_dir: Path) -> Optional[dict]:
    """The run's ``summary.json``, or None if it never finished writing one.

    A crashed or in-flight run leaves a directory with checkpoints but no
    summary; there are 39 such directories in the archive.
    """
    path = run_dir / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


#: Set by ``--plain``: export QUASAR-BR on the *original* daggered models (the
#: no-quotient appendix experiment) instead of the reported protocol.
PLAIN = False
#: Set by ``--min-wall``: ignore runs with a smaller wall budget (pilots, probes).
MIN_WALL = 0.0


def cell_of(summary: dict) -> Optional[Tuple[Cell, str]]:
    """The cell a run belongs to, plus the paper-name model it trained on.

    Returns None when the run is not part of the reported set: a different
    algorithm, a benchmark outside the nine, or an off-protocol model choice.
    """
    algo: Optional[Algorithm] = classify(summary)
    if algo is None:
        return None
    mdp_id = from_legacy_id(summary["mdp_id"])
    if mdp_id is None:  # a tier-1 toy chain, or some other non-benchmark model
        return None
    if float(summary.get("max_wall_seconds") or 0.0) < MIN_WALL:
        return None
    if PLAIN:
        if algo.key != "quasar-br" or mdp_id not in DAGGERED:
            return None
    elif not on_protocol(algo, mdp_id):
        return None
    seed = summary.get("seed")
    if seed not in SEEDS:
        return None
    return (base_name(mdp_id), algo.key, seed), mdp_id


def collect_candidates(runs_root: Path) -> Dict[Cell, List[Candidate]]:
    """Group every reported run in the archive by the cell it fills."""
    candidates: Dict[Cell, List[Candidate]] = {}
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        summary = read_summary(run_dir)
        if summary is None:
            continue
        found = cell_of(summary)
        if found is None:
            continue
        cell, mdp_id = found
        candidates.setdefault(cell, []).append(Candidate(run_dir, summary, mdp_id))
    return candidates


def expected_cells() -> List[Cell]:
    """All 135 cells, in the order Table 1 lists them."""
    return [
        (benchmark, algo_key, seed)
        for benchmark in TABLE1_ORDER
        for algo_key in REPORTED
        for seed in SEEDS
    ]


def public_summary(summary: dict, mdp_id: str, source_run_id: str) -> dict:
    """``summary.json`` as published: paper model name, no tier, provenance."""
    out = {key: value for key, value in summary.items() if key != "tier"}
    out["mdp_id"] = mdp_id  # keeps its original position in the record
    out["source_run_id"] = source_run_id
    return out


def public_config(config: dict, mdp_id: str, source_run_id: str) -> dict:
    """``config.json`` as published. The tier lives under ``mdp`` here."""
    out = dict(config)
    out["mdp"] = {key: value for key, value in out.get("mdp", {}).items() if key != "tier"}
    out["mdp"]["id"] = mdp_id
    out["source_run_id"] = source_run_id
    return out


def total_samples(candidate: Candidate) -> Optional[int]:
    """Samples drawn over the whole run.

    QUASAR summaries record this directly. Staged-PAC summaries do not -- the
    learner counts per stage -- so it is read from the last checkpoint row of
    the metrics table, whose ``total_samples`` column is cumulative.
    """
    if "total_samples" in candidate.summary:
        return candidate.summary["total_samples"]

    import pandas as pd  # only the PAC rows need it; keep the import local

    metrics = pd.read_parquet(candidate.run_dir / "metrics.parquet")
    if "total_samples" not in metrics.columns or metrics.empty:
        return None
    return int(metrics["total_samples"].iloc[-1])


def write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n")


def export_cell(cell: Cell, candidate: Candidate, out_root: Path) -> Path:
    """Write one cell's directory. Overwrites, so re-running is a no-op."""
    benchmark, algo_key, seed = cell
    cell_dir = out_root / benchmark / f"{algo_key}_seed{seed}"
    cell_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(candidate.run_dir / "metrics.parquet", cell_dir / "metrics.parquet")
    write_json(
        cell_dir / "summary.json",
        public_summary(candidate.summary, candidate.mdp_id, candidate.source_run_id),
    )
    write_json(
        cell_dir / "config.json",
        public_config(
            json.loads((candidate.run_dir / "config.json").read_text()),
            candidate.mdp_id,
            candidate.source_run_id,
        ),
    )
    return cell_dir


def manifest_row(cell: Cell, candidate: Candidate, n_candidates: int) -> dict:
    benchmark, algo_key, seed = cell
    return {
        "benchmark": benchmark,
        "algorithm": algo_key,
        "seed": seed,
        "source_run_id": candidate.source_run_id,
        "mdp_id_trained_on": candidate.mdp_id,
        "stop_reason": candidate.summary.get("stop_reason"),
        "total_samples": total_samples(candidate),
        "wallclock_s": candidate.summary.get("wallclock_s"),
        "n_candidates": n_candidates,
    }


def write_manifest(rows: List[dict], out_root: Path) -> Path:
    path = out_root / "MANIFEST.csv"
    with path.open("w", newline="") as handle:
        # Unix line endings: csv defaults to CRLF, which git would rewrite.
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def describe_choice(cell: Cell, chosen: Candidate, others: List[Candidate]) -> str:
    """One line explaining why ``chosen`` beat the other candidates."""
    def budget(candidate: Candidate) -> str:
        seconds = candidate.summary.get("max_wall_seconds")
        return "no wall budget" if seconds is None else f"{seconds / 3600:g}h"

    rejected = ", ".join(f"{c.source_run_id} ({budget(c)})" for c in others)
    return (
        f"  {cell[0]}/{cell[1]}_seed{cell[2]}: kept {chosen.source_run_id} "
        f"({budget(chosen)}, {chosen.summary.get('stop_reason')}) over {rejected}"
    )


def export(runs_root: Path, out_root: Path) -> int:
    """Export every reported cell found under ``runs_root``. Returns an exit code."""
    candidates = collect_candidates(runs_root)
    cells = expected_cells()

    out_root.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    missing: List[Cell] = []
    contested: List[str] = []
    written: set[Path] = set()

    for cell in cells:
        available = candidates.get(cell, [])
        if not available:
            missing.append(cell)
            continue
        ranked = sorted(available, key=lambda c: c.rank, reverse=True)
        chosen, rest = ranked[0], ranked[1:]
        if rest:
            contested.append(describe_choice(cell, chosen, rest))
        written.add(export_cell(cell, chosen, out_root))
        rows.append(manifest_row(cell, chosen, len(available)))

    write_manifest(rows, out_root)

    print(f"exported {len(rows)}/{len(cells)} cells to {out_root}")
    if contested:
        print(f"{len(contested)} cells had more than one candidate:")
        print("\n".join(contested))
    if missing:
        print(f"MISSING {len(missing)} cells (no run in the archive):")
        for benchmark, algo_key, seed in missing:
            print(f"  {benchmark}/{algo_key}_seed{seed}")

    unexpected = sorted(
        d for d in out_root.glob("*/*") if d.is_dir() and d not in written
    )
    if unexpected:
        print(f"stale directories from an earlier export ({len(unexpected)}):")
        for path in unexpected:
            print(f"  {path.relative_to(out_root)}")

    return 1 if missing else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=runs_dir(),
        help="archive of raw run bundles (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="destination tree (default: %(default)s)",
    )
    parser.add_argument("--min-wall", type=float, default=0.0,
                        help="ignore runs whose wall budget (seconds) is below this, e.g. pilots")
    parser.add_argument("--plain", action="store_true",
                        help="export QUASAR-BR on the original daggered models (no MEC quotient)")
    args = parser.parse_args(argv)
    global PLAIN, MIN_WALL
    PLAIN, MIN_WALL = args.plain, args.min_wall

    if not args.runs_root.is_dir():
        parser.error(f"no such runs root: {args.runs_root}")
    return export(args.runs_root.resolve(), args.out)


if __name__ == "__main__":
    raise SystemExit(main())
