# 6. The QUASAR-vs-PAC comparison is value-error- and samples-based

Date: 2026-06-11

## Status

Accepted

## Context

We overlay the staged-PAC reachability learner (`env/`) on QUASAR's two
regimes in `notebooks/quasar_vs_pac_convergence.ipynb` (built by
`scripts/_gen_comparison_notebook.py`, normalized by `comparison/overlay.py`).
The instinct is to put the PAC learner on QUASAR's headline convergence plot — the
full-table sup-norm `q_error_max = ‖Q_t − Q*‖∞` from the nomec sweep. Two
properties of the staged-PAC learner make that impossible, and a third forces the
benchmark-alignment choice:

- **No Q-table.** The staged-PAC method maintains per-state value *bounds* `[L(s),U(s)]`
  and runs bounded value iteration on a discovered partial model. There is no
  `Q_t(s,a)` to take a sup-norm over — `q_error_max` is structurally undefined
  for it (`NaN` in its unified-schema metrics).
- **No per-checkpoint wall.** Its runs record only total wallclock in
  `summary.json`, not a wall time per stage, so its curve cannot be placed on a
  wall-clock x-axis at all.
- **Different MDP id for the three fractional benchmarks.** QUASAR's nomec sweep
  trains on the value-exact `__collapsed` variant of `csma/pacman/zeroconf`
  (ADR 0005); the PAC learner runs the original. They are different ids in `runs/`.

## Decision

- **Compare on the initial-state value error**, the one metric both algorithms
  expose against the same ground truth: QUASAR's `v_error_s0 = |V_t(s₀)−V*(s₀)|`
  and the PAC learner's `err_s0 = |½(L+U)−V*(s₀)|`. The sup-norm panel stays **QUASAR-only**
  and serves as context (it is `q_error_max ≥ v_error_s0` — see `CONTEXT.md` —
  so it is the stricter, Q-shaped sibling of the shared metric).
- **Plot every overlay vs samples**, never wall, because the PAC learner has no
  per-checkpoint wall. The value trajectory `V_t(s₀)` is shown with the PAC learner's
  `[L,U]` epistemic band; QUASAR is the point estimate `V*(s₀) − v_error_s0`.
- **Align the two schemas by base id** — strip `tier3_` and `__collapsed`
  (`overlay.base_id`). `V*(s₀)` is identical for a base MDP and its collapse
  (collapse is value-exact), so `err_s0` is directly comparable; and collapse is
  precisely what the staged-PAC method does internally before BVI, so collapsed-QUASAR
  vs original-input PAC learner is apples-to-apples in spirit, not a handicap.

## Consequences

- A future reader who expects the PAC learner on the sup-norm or wall-clock plots finds it
  absent by design; this ADR is the answer to "why?". The comparison answers
  "how fast does each learner pin down the value *at the start state*", not "how
  fast does the whole table settle" (only QUASAR can answer the latter).
- Cross-seed aggregation differs per series and is deliberate: QUASAR seeds share
  a deterministic log-spaced checkpoint grid (aggregate on `t`), the PAC learner seeds land
  at different `total_samples` per stage (aggregate on `checkpoint_index`, report
  mean samples as x) — see `comparison/overlay.py` and `comparison/viz.py`.
- If a future PAC-learner run emits per-stage wall, a wall-axis overlay becomes
  possible without revisiting the value-error decision; the two are independent.

## Addendum (2026-06-11): faithful vs speed-emphasis presentation

The notebook presents the same `v_error_s0` two ways, deliberately kept apart:

- **Faithful (§1–§3).** Union x-axis; every series ends where its data ends
  (the PAC learner is never trimmed to QUASAR's range). A ★ marks where a curve first
  reaches `0.01`.
- **Speed-emphasis (§4).** To answer "how much faster than the PAC learner", QUASAR's
  early-**converged** curves are **flat-extrapolated** (dashed, with an endpoint
  dot) out to the PAC learner's longer reach, so "we floor in ~10² samples, it is still
  climbing at ~10⁸" reads off one panel. Only converged QUASAR series are
  extended (their last value is the settled value); the PAC learner is never extrapolated.
  The headline number is **samples to reach the PAC learner's *final* error** (speedup =
  `pac_samples / quasar_samples`), which stays meaningful where a fixed `0.01`
  threshold is degenerate (`zeroconf`, `V*(s₀)≈2e-5`); fixed-threshold budgets
  are shown alongside as censored-aware support.

The three MDPs where QUASAR trains the `__collapsed` variant and the PAC learner the
original (`csma`, `pacman`, `zeroconf`) are marked with a **†** on every panel
(`overlay.COLLAPSED_PANELS`) so the alignment is never silently assumed.
