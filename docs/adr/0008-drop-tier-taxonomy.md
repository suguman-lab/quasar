# 8. Drop the tier taxonomy; publish results as an export

Date: 2026-07-24

## Status

Accepted. Amends [ADR 0003](0003-run-id-boundary.md).

## Context

MDPs were organised into four *tiers*: hand-crafted micro-models (1), synthetic
layered DAGs (2), JANI/PRISM benchmarks (3), and deliberate Assumption-1
violators (4). The tier was a field of `MDPRef`, an argument to the sweep
enumerator, a key in a per-tier sample-budget table, and a prefix on every
`mdp_id` (`tier3_rabin_3_v1`).

Two things made it dead weight:

1. **The research settled on the nine JANI benchmarks.** Tiers 1, 2 and 4 were
   scaffolding for claims that are no longer being pursued. Their generators
   survived mainly as convenient test fixtures.
2. **The taxonomy is unreadable to a newcomer.** `tier3_csma_2-2_v1__collapsed`
   names a model the paper calls `csma`. A reader must learn a private
   vocabulary before they can match code to paper.

The blocker was ADR 0003: `tier` participates in `canonical_json`, so removing
it re-hashes every `run_id` in a 403-run archive. ADR 0003 had, four times over,
chosen backward-compatible encodings specifically to avoid that.

## Decision

**Remove the tier taxonomy entirely, and accept the re-hash**, because the
archive that hash stability protected is no longer read in place.

- `MDPRef` is now `MDPRef(id)`. `RunConfig.from_dict` reads and discards a
  legacy `tier` key, so archived configs still parse.
- `mdp_id` is the paper name verbatim: `rabin.3`, `csma`, `csma__collapsed`.
  [`quasar/benchmarks.py`](../../quasar/benchmarks.py) is the single registry,
  and `from_legacy_id()` translates archived ids.
- The tier-1/2/4 generators are deleted; `tier3_jani.py` becomes `jani.py`.
- Per-tier sample budgets collapse to one `MAX_SAMPLES`.
- Published results are an **export**, not a copy of `runs/`:
  `scripts/export_results.py` selects the reported runs, resolves supersession
  (the 36 h re-run beats its 8 h prefix), and writes a flat, human-readable
  `results/<benchmark>/<algorithm>_seed<n>/`, recording each cell's
  `source_run_id` for provenance.

That last point is what makes the re-hash affordable: `run_id` stability was
load-bearing for *resolving* runs inside a growing corpus. Once selection is
performed once and frozen into an export, downstream readers never resolve a
hash at all.

## Consequences

**Positive**

- A reader meets `results/rabin.3/quasar-br_seed0/` instead of
  `runs/ada-lovelace_0b7ae67634fc279d/`, and never learns the word "tier".
- Benchmark identity lives in one module rather than being duplicated in
  per-MDP stats, the head-to-head overlay, and the reviewer artifact — three
  copies in three conventions, which is how three spellings of `firewire` arose.
- ~600 lines of unused generators and 5.4 MB of dead sweep configs are gone.

**Negative / costs**

- **Every `run_id` changes.** A re-enumerated old sweep will not match its
  archived bundle, so `is_run_complete()` will not skip it and a re-dispatch
  would re-run completed work. Accepted: the published corpus is closed, and
  the cost falls only on the private lab repo.
- The `tier` key survives in archived `config.json` / `summary.json` files
  forever. It is read and discarded, never written.
- Test golden hashes in `test_config_hash.py` were recomputed. Their value is
  now "the hash is stable going forward", not "the hash matches 2026-06".

## Alternatives considered

- **Freeze `tier = 3` as a vestigial default** — preserves every hash, costs one
  field a reader never sees. Rejected by the repo owner in favour of removing the
  concept outright.
- **Keep tiers, rename only for display** — a `benchmarks.py` display map with
  the data untouched. Rejected for the same reason: the vocabulary would survive
  in `mdps/`, in configs, and in every path a contributor types.
