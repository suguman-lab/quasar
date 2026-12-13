# QUASAR

**Q**-learning **U**nder **A**lmost-**S**ure **A**symptotics for **R**eachability

> A model-free Q-learning algorithm that converges almost surely to the optimal
> maximum-reachability values in Markov Decision Processes, with an asymptotic
> convergence guarantee.

QUASAR is the Q-learning track in this repository (everything under `q_learning/`,
plus the run dispatcher routing and the experiment notebooks in `notebooks/`). It
implements and empirically validates the theoretical convergence result.

## What's QUASAR vs. what's the benchmark

This repo is a fork of [`amoghp214/asymptotic-ltl-reachability`](https://github.com/amoghp214/asymptotic-ltl-reachability),
whose **model-free reachability** method (a non-Q-learning approach) and MDP
benchmark suite QUASAR uses as its **testbed**. The upstream code — `mdp.py`,
`ltl_reachability_learner.py`, the JANI conversion, the SLURM benchmark
dispatcher, and the top-level `README.md` — belongs to that project and is left
untouched. QUASAR is the Q-learning contribution layered on top.

## Layout

| Path | Role |
|------|------|
| `q_learning/learner.py` | The Q-learning algorithm |
| `q_learning/runner.py`  | Single-run entry point; writes the `runs/{run_id}/` bundle |
| `q_learning/config.py`  | `RunConfig` + content-addressed `run_id` hashing |
| `q_learning/mdp_io.py`  | Load MDPs / ground truth from the benchmark suite |
| `q_learning/nicknames.py` | Human-readable per-run folder nicknames |
| `notebooks/`            | Sanity-check + trap-escape experiments |

Each run's `runs/{run_id}/summary.json` carries a `"project": "QUASAR"` tag so
results and figures are attributable at a glance. The `run_id` itself hashes only
the experiment config, so the project tag never affects run identity.
