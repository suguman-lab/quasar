# 1. Experiments are post-hoc analyses, not runner instrumentation

Date: 2026-06-05

## Status

Accepted

## Context

We need a reusable way to turn a research conjecture into a runnable, refutable
experiment (the first being "do an end component's internal Q-estimates agree on
one value?"). Each conjecture needs its own metric — per-EC spread, per-state
value error, escape-time distributions, etc. — that the standard run does not
compute.

The obvious place to put a new metric is the runner: `quasar/runner.py` already
computes `q_error_max`, `v_error_s0`, and `policy_loss` per checkpoint and writes
them to `metrics.parquet`. Adding per-experiment metrics there would make them
available without re-deriving anything.

But the runner already saves the *raw* state needed to reconstruct almost any
metric after the fact:

- `checkpoints.npz` — full `Q_t` snapshots `(n_ckpt, |S|, |A|)` at log-spaced `t`.
- `trajectory.parquet` — every `(t, s, a, s_next, r, alpha, N_sa)` step.

And runs are content-addressed and idempotent: the expensive thing is *running*
the sweep, not analyzing it.

## Decision

Experiments are **post-hoc analyses layered on the existing run loop**. A new
conjecture adds an `experiments/<name>.py` module (an `ExperimentSpec`, an
`extract` over the saved artifacts, and a cross-seed `verdict`) plus, if needed,
a generator and analysis helpers. The generic `experiments/run_experiment.py`
driver reuses enumerate → dispatch → fetch and never touches the runner.

We do **not** add per-experiment metrics to the runner or to `analysis/metrics.py`.

## Consequences

**Positive**

- The runner stays generic; it has no knowledge of any specific hypothesis.
- A metric can be changed or fixed and re-applied to existing runs in seconds
  (`--analyze-only`) with **no re-running** — the costly sweep is reused.
- Experiments compose: several can analyze the same runs differently.

**Negative / costs**

- Metrics must be reconstructable from `checkpoints.npz` + `trajectory.parquet`.
  A metric that needs per-step `Q` (finer than log-spaced checkpoints) is not
  expressible post-hoc and would force a runner change — a deliberate boundary.
- Coverage/visit information must come from `trajectory.parquet`, because an
  unvisited `(s,a)` is stored in the checkpoint as its init value `0.0`,
  indistinguishable from a pair that converged to 0 (see
  `experiments/ec_value_agreement.py::_first_visit_times`). This subtlety is
  easy to get wrong and is the main hazard of the post-hoc approach.

## Alternatives considered

- **Inline metrics in the runner** — rejected: couples the generic runner to
  each hypothesis, and any metric change forces a full re-run of the sweep.
- **A declarative, code-free experiment spec (YAML)** — rejected: novel metrics
  (e.g. per-EC spread) are real code; a purely declarative format would leak a
  plugin mechanism anyway.
