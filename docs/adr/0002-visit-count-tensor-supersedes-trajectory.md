# 2. Visit-count tensor supersedes the per-step trajectory

Date: 2026-06-08

## Status

Accepted. Amends the "Negative / costs" section of
[0001](0001-experiments-are-posthoc-analyses.md).

Amended 2026-06-09: the single coverage helper moved from
`analysis/visits.py::load_visits` to `quasar/run_bundle.py` (behind
`RunBundle.N`), so the checkpoint schema constants are shared with the one
writer (`quasar.runner`). The prefer-N-else-trajectory rule is unchanged.

## Context

`run_quasar` accumulated one dict per step (`t, episode, s, a, s_next, r, alpha,
N_sa`) in an in-RAM `List[dict]`, flushed to `trajectory.parquet` only at the end.
At tier-3 (`max_samples = 10_000_000`) that list is ~550 MB of Python objects held
for the whole run — a real OOM / RSS risk on the cluster.

But the trajectory's *only* consumers — `experiments/ec_value_agreement.py` and
`analysis/inspector.py::pair_sample_curves` — both read only `t, s, a`, and both ask
only one kind of question: **"how many times (or whether) was pair `(s, a)` sampled
by checkpoint `t_k`?"** That is answered exactly by a per-checkpoint visit-count
tensor `N` of shape `(n_ckpt, |S|, |A|)` — the same shape as the `Q` snapshot array
already in `checkpoints.npz`, and the visit dict `N[(s,a)]` already exists in the
learner loop. Columns `s_next, r, alpha, episode` were written but read by nothing.

ADR 0001 named exactly this as the post-hoc approach's main hazard: coverage "must
come from `trajectory.parquet`" because an unvisited `(s,a)` is indistinguishable in
`Q` from one converged to 0. The visit tensor removes the hazard by recording
coverage directly.

## Decision

Snapshot the visit counts `N` at each checkpoint (via `copy.copy(N)`, exactly as `Q`
is snapshotted) and store the stacked `(n_ckpt, |S|, |A|)` tensor in
`checkpoints.npz`. **Stop building the per-step trajectory by default.** Coverage for
all downstream analysis comes from `N` through the single helper
`analysis/visits.py::load_visits` (`visited at k ⇔ N[k] > 0`; `N_sa at k = N[k,i,j]`).

The raw per-step trajectory is still capturable behind an opt-in runtime flag
(`--raw-trajectory` / `QUASAR_RAW_TRAJECTORY`) for debugging; it is a logging knob,
not part of `run_id` (see ADR 0003).

## Consequences

**Positive**

- Learner RAM drops from `O(max_samples)` to `O(n_ckpt·|S|·|A|)` — the tier-3 OOM
  risk is gone, and the heavy disk tier shrinks as a free bonus.
- Coverage is now read directly and unambiguously from `N > 0`, eliminating the
  unvisited-vs-converged-to-0 hazard that ADR 0001 flagged.
- Less per-step work in the hot loop (no dict build, no `_to_serializable` per step).

**Negative / costs**

- The default run no longer preserves raw sub-checkpoint timing, episode boundaries,
  rewards, or the exact sampled `(s,a)` sequence. A *future* experiment needing those
  must run with `--raw-trajectory`. This narrows what is reconstructable post-hoc — a
  deliberate boundary, in the spirit of ADR 0001's checkpoint-resolution limit.
- Hard to reverse for already-completed runs: a run recorded without the trajectory
  cannot have it back without re-running.

**Migration**

- `load_visits` prefers the stored `N`; for legacy runs that have
  `trajectory.parquet` but no `N`, it reconstructs the tensor from the trajectory
  (`searchsorted(sample_times, t_k)`), so existing runs keep working unchanged.

## Alternatives considered

- **Stream the full trajectory to disk in batches** (flush + clear the list) —
  rejected: fixes RAM but keeps the heavy disk artifact, the per-step CPU overhead,
  and adds streaming-writer + partial-file-on-crash complexity, all to preserve
  columns nothing reads.
- **Drop unused columns only** — rejected: a ~3× shrink that still leaves RAM growing
  as `O(max_samples)`; does not solve the OOM at tier-3.
