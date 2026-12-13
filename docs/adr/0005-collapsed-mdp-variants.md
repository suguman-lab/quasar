# 5. MEC-collapse + zero-sink termination as derived first-class MDP variants

Date: 2026-06-10

## Status

Accepted

## Context

QUASAR's convergence guarantee assumes no non-terminal end component (Assumption 1).
Tier-3 benchmarks `csma/zeroconf/pacman` and all of Tier-4 violate it. Two distinct
structures cause the violation, and a census (`find_non_terminal_mecs` over the built
set) shows they are cleanly separated:

- **Single-state absorbing non-goal sinks** — every action self-loops w.p. 1
  (`TRAP`, `fail`, and pacman's 102 "game-over-without-crash" dead states). The
  learner today wanders `H = episode_cap_multiplier · |S∖T|` steps inside one before
  truncating, every time it enters.
- **Multi-state non-terminal MECs** — the small Tier-4 cycles (`{1,2}`, `{c1,c2,c3}`).
  Tier-3 has *none*.

We want a learner-ready form of these MDPs (MEC-free, dead-ends terminal) to run
QUASAR honestly and to compare head-to-head against the PAC learner (which collapses MECs as a
preprocessing step).

## Decision

Produce a **collapsed variant** as a *new, first-class MDP*, leaving the original
byte-identical:

- **Zero sink** — a non-goal state whose every action self-loops w.p. 1. Stored as a
  new `terminal_zero_states` array in `index.json` (defaults `[]` for existing MDPs,
  attached to the loaded MDP object; `env/mdp.py` is untouched). The learner ends the
  episode on entering one (mirroring the goal branch) and counts `sink_hits`. This is a
  **pure sampling change**: the bootstrap target from a self-looping sink is already
  `0`, so `V*`, fixed points, and the convergence target are unchanged — only episode
  length is.

- **MEC-quotient** (`generators/collapse.py`) — each size-≥2 non-terminal MEC `(C,D)`
  becomes one super-state `c̄`: inbound mass is redirected onto `c̄`; each exit pair
  becomes an action of `c̄` keeping its out-of-`C` successors, with re-entry mass turned
  into a **self-loop** on `c̄` (the *self-loop convention*); internal pairs are dropped.
  Value-exact (`p_exitᶦⁿ + p_exitᵒᵘᵗ = 1` makes the retry series telescope to the
  normalized exit value). A Trap EC has no exit pairs, so `c̄` self-loops only — i.e. it
  collapses to a zero sink, handled by the rule above.

- **Build & routing** — `generators.build` auto-emits `{id}__collapsed` whenever
  `find_non_terminal_mecs` is non-empty (all tiers), keeping the parent's `tier` and
  recording provenance (`derived_from`, `transform`, `collapsed_mecs`,
  `terminal_zero_states`) in `gen_config`. It lands in `mdps/` as an ordinary sibling,
  so `discover_mdps` finds it and the runner loads it with **no routing change** — the
  variant is just another `mdp_id`. Re-running `enumerate_configs` emits new `run_id`s
  for the variants while every original-MDP `run_id` stays byte-identical.

- **Verification (load-bearing)** — tests assert each collapsed MDP's only remaining
  non-terminal MECs are single marked zero sinks (no size-≥2 MEC survives) and that
  `V*` is preserved at every surviving original state.

## Consequences

- Original MDPs and their existing Phoenix `run_id`s are untouched; the "frozen in the
  trap" Tier-4 results remain the uncollapsed baseline. The collapsed variants are
  purely additive new identities.
- Default sweeps (`--all` / `--tiers`) now also run the collapsed variants — accepted
  deliberately: they are treated as different MDPs, so the original-vs-collapsed
  comparison needs no opt-in flag.
- `terminal_zero_states` is a property of the *stored MDP*, not of `RunConfig`, so it
  does not enter `run_id` (consistent with ADR 0003): a variant's termination behavior
  rides on its `mdp_id`.

## Alternatives considered

- **In-place learner change (always terminate at sinks for every MDP)** — rejected: it
  silently changes results for existing trap `mdp_id`s (same `run_id`, different
  numbers), breaking reproducibility. The variant approach keeps originals frozen.
- **Renormalize exit distributions instead of the self-loop convention** — same `V*`,
  but discards the re-entry mass, compressing hitting-time / self-loop statistics that
  the stats notebook reports. Rejected for dishonest dynamics.
- **Reuse the friend's `MDP.collapse()`** — rejected: it targets the online
  sample-count model and leaves ground-truth `transition_probabilities` (inbound edges)
  stale, producing a broken quotient on a fully-specified MDP.
- **Opt-in variants (filtered out of default sweeps)** — rejected by choice: treating
  them as first-class MDPs avoids any enumerator/experiment plumbing.
