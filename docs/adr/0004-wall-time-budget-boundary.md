# 4. Wall-time budget: a scientific stop in `run_id`, distinct from the SLURM ceiling

Date: 2026-06-08

## Status

Accepted (extends [ADR 0003](0003-run-id-boundary.md))

## Context

We want to run a Q-learner under a **wall-clock budget** (e.g. "stop after 2 hours")
with early-stop on convergence, to measure how long the hard Tier-3 MDPs take to
converge (if at all) given far more compute than the 10M-sample cap allowed.

Two "time limits" are now in play and it is tempting to conflate them:

1. **SLURM `--time`** — the scheduler's walltime ceiling. If a job exceeds it, SLURM
   *kills* it. It is set per-MDP/tier in the dispatcher `Policy` and, per ADR 0003's
   logic, is a pure *operational* knob: it does not change a run's output, so it has
   always been **out** of `run_id`.
2. **`max_wall_seconds`** (new) — the learner voluntarily stops the training loop once
   this much wall-time has elapsed. This **changes scientific output**: the run ends
   with fewer samples, fewer checkpoints, and a different final `Q` — exactly like
   `convergence_eps` (ADR 0003).

If a time budget were expressed *only* as SLURM `--time`, then three budgets (30 min /
1 h / 2 h) of the same `RunConfig` would share one `run_id` and collide in `runs/`
(idempotent skip would keep just one). And a SLURM kill produces a truncated/`FAILED`
bundle, not a clean summary — useless for measuring convergence time.

## Decision

Apply ADR 0003's boundary — *does the knob change scientific output?* — to time:

- **`max_wall_seconds` goes IN `run_id`**, as an `ExperimentConfig` field, added
  backward-compatibly: `canonical_json` (`_canonical_dict`) **omits it when `None`**,
  so every pre-existing run hashes byte-identically; a run that sets it forks a new
  `run_id`. Three budgets are three distinct, reproducible identities.
- **SLURM `--time` stays OUT of `run_id`** and is *derived from* `max_wall_seconds`:
  the dispatcher sets `--time = max_wall_seconds + margin` (≥5 min or 10%). The
  scheduler ceiling thus sits **above** the scientific cap and acts only as a safety
  kill if the in-loop stop somehow doesn't fire — it never pre-empts the science.
- The learner enforces `max_wall_seconds` itself (checked on a coarse sample cadence)
  and records `stop_reason ∈ {converged, walltime, max_samples}`, `wall_stopped`, and a
  per-checkpoint `wall` array, so a single long run's curve can be read at any earlier
  wall-mark — making separate shorter-budget runs unnecessary.

## Consequences

**Positive**

- A wall-budgeted run produces a clean `summary.json` (`status=completed`,
  `stop_reason`), not a SLURM-killed `FAILED` bundle; when `stop_reason=converged`,
  `wallclock_s` is the time-to-converge.
- One 2 h early-stopping run subsumes the 30 min / 1 h marks (per-checkpoint `wall`),
  so we pay for one run, not three, and a converging run stops (and bills) early.
- Existing `run_id`s preserved (same omit-when-`None` mechanism as ADR 0003).

**Negative / costs**

- `_canonical_dict` now omits two independent knobs (`convergence_eps`,
  `max_wall_seconds`); the load-bearing canonicalizer grows. Guarded by the same
  back-compat hash test.
- `checkpoints.npz` gains an optional `wall` array and `metrics.parquet` a `wall_s`
  column; the post-hoc recompute (`analysis.metrics.load_and_compute`) re-attaches them
  so live and recomputed metrics stay byte-identical (the ADR-0003 invariant).
- Wall-time is machine-dependent: the same `run_id` on a slower node reaches fewer
  samples. Accepted — the budget *is* the experiment; provenance (`code_sha`, node) and
  the recorded `total_samples`/`wall` make it interpretable.

## Alternatives considered

- **Time budget as SLURM `--time` only (out of hash)** — rejected: budget variants
  collide on one `run_id`, and a SLURM kill yields no clean summary.
- **A sample budget as a proxy for time** — rejected: per-sample speed varies by MDP
  and node, so a fixed sample count is not a fixed wall-time; the question asked is
  explicitly about wall-time-to-converge.
