# 7. The baseline is named "the (staged-)PAC learner"; legacy wire values stay

Date: 2026-07-13

## Status

Accepted

## Context

The head-to-head baseline — the staged PAC reachability learner of the pinned
`env/` submodule ([`amoghp214/asymptotic-ltl-reachability`](https://github.com/amoghp214/asymptotic-ltl-reachability),
cited in the README) — was referred to throughout the codebase by its author's
first name ("Amogh"). Code, docs, and figures should name the *algorithm*, not
the person; the citation in the README credits the work.

## Decision

Human-facing names use the algorithm: modules `comparison/pac_runner.py` /
`comparison/pac_adapter.py` / `dispatch/enumerate_pac_configs.py`, series key
`"pac"`, display label "Staged PAC", prose "the (staged-)PAC learner".

Persisted wire values are **not** rewritten, because they are content-addressed
(ADR 0003) or already on disk in completed bundles:

- `algo.behavior = "amogh"` — hashed into the run_ids of the 2026-06
  paper-reproduction sweep (27 completed runs; `configs/pac_paper9.jsonl` is
  kept byte-identical so re-dispatch keeps skipping them). New configs use
  `PAC_BEHAVIOR = "pac"`; `dispatch.learners.PAC_BEHAVIORS` carries both, and
  every reader (learner registry, `assemble_from_runs.classify`,
  `overlay.load`) accepts both.
- `amogh_native.json` — the native-dump filename inside completed run bundles.
  New runs write `pac_native.json`; `quasar/bundle.py` lists both as light-tier
  artifacts so old runs stay fetchable.
- `algorithm = "amogh"` in previously assembled `comparison/<mdp_id>/*.parquet`
  tables — normalized to `"pac"` at load time (`comparison.viz.load_unified` /
  `load_run_summary`).

## Consequences

- One algorithm, two behavior strings in the wild. The knowledge lives in
  `dispatch.learners.PAC_BEHAVIORS`; match against that, never the literals.
- Never emit new configs under `"amogh"`, and never rewrite
  `configs/pac_paper9.jsonl` — either would fork or orphan the completed
  run_ids.
- The `env/` submodule path, its GitHub URL, and the README citation keep the
  author's handle: that is the attribution, which this rename deliberately
  preserves.
