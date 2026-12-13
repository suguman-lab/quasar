# 3. The `run_id` boundary: logging knobs out, output-changing knobs in

Date: 2026-06-08

## Status

Accepted. **Amended by [ADR 0008](0008-drop-tier-taxonomy.md) (2026-07-24)**, which
removes `MDPRef.tier` and so deliberately re-hashes every `run_id`. The boundary
rule below still holds for every *remaining* field; what changed is that hash
stability is no longer treated as inviolable, because the archive it protected is
now closed and published through an export rather than read in place.

## Context

`run_id = sha256(canonical_json(RunConfig))[:16]` is the directory name in `runs/`
and the basis for idempotent skip/resume. Until now `canonical_json` was a plain
`asdict` dump, so **every** field of `RunConfig` participated in the hash: "the
config fully determines the bundle."

Two new knobs landed at once and pull in opposite directions:

1. **`--raw-trajectory`** (ADR 0002) — whether to persist the per-step trajectory.
   This is pure logging: the Q-learning result, the `Q` checkpoints, and the visit
   tensor are byte-identical whether or not raw rows are written.
2. **`convergence_eps`** — opt-in early-stop on reachability error. This **changes
   scientific output**: an early-stopped run has fewer checkpoints, a smaller
   `total_samples`, and a different final `Q`.

Naively adding either as a `RunConfig` field would re-hash every existing run,
orphaning the runs already on Phoenix under the 60-day purge clock.

## Decision

Draw the boundary by **whether the knob changes scientific output**, not by whether
it is "configuration":

- **Logging knobs stay out of `run_id`.** `--raw-trajectory` is a runtime argument
  (CLI flag + `QUASAR_RAW_TRAJECTORY` env), like the existing `--force` / `--verbose`
  and the `QUASAR_CODE_SHA` env. It never enters `RunConfig`.
- **Output-changing knobs stay in `run_id`** — but added *backward-compatibly*.
  `convergence_eps` / `convergence_patience` are `ExperimentConfig` fields, and
  `canonical_json` **omits them when `convergence_eps is None`**. A run that does not
  opt into early-stop hashes byte-identically to before this feature; a run that sets
  `convergence_eps` is genuinely different and correctly forks a new `run_id`.

`canonical_json` is therefore no longer a plain `asdict` dump: it routes through
`_canonical_dict`, which drops the convergence keys at their inert default.

## Consequences

**Positive**

- Existing Phoenix `run_id`s are preserved — no re-hash, no orphaned bundles.
- Content-addressed integrity holds where it matters: two runs with the same
  `run_id` still have identical *scientific* output (raw-trajectory only affects
  which debug file exists, not the Q/visit/metric data).
- Opt-in early-stop runs are first-class, distinct, reproducible run identities.

**Negative / costs**

- The invariant weakens from "config determines the whole bundle" to "config
  determines the *scientific* bundle": with `--raw-trajectory`, two runs sharing a
  `run_id` may differ by the presence of `trajectory.parquet`. Accepted, because that
  file is debug-only.
- `canonical_json` now carries default-omitting logic, and it is load-bearing
  (any drift silently changes every `run_id`). Guarded by a test asserting a
  `convergence_eps=None` config hashes to its pre-feature `run_id` for a fixture.

## Alternatives considered

- **Add the fields plainly (accept the re-hash)** — rejected: cleanest canonicalizer,
  but breaks resume/idempotency for every run already on the cluster.
- **Make early-stop a runtime flag too** — rejected: it changes scientific output, so
  two runs with the same `run_id` could hold different data — exactly the integrity
  violation content-addressing exists to prevent.
