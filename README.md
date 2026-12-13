# QUASAR

**Q**-learning **U**nder **A**lmost-**S**ure **A**symptotics for **R**eachability

[![CI](https://github.com/suguman-lab/quasar/actions/workflows/ci.yml/badge.svg)](https://github.com/suguman-lab/quasar/actions/workflows/ci.yml)

<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/3/38/Artist%27s_rendering_ULAS_J1120%2B0641.jpg" alt="Artist's rendering of quasar ULAS J1120+0641" width="700"/>
  <br/>
  <sub><i>Artist's impression of ULAS J1120+0641 — a quasar powered by a two-billion-solar-mass black hole. Credit: ESO/M. Kornmesser, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></i></sub>
</p>

> A model-free Q-learning algorithm that converges almost surely to the optimal
> **maximum-reachability** values `V*(s) = max_π P_π(◇T | s)` in Markov Decision
> Processes.

This repo holds the algorithm, the nine benchmark MDPs it is evaluated on (built and
solved with [Storm](https://www.stormchecker.org)), the measurements behind the reported
results, and scripts that take you from one run to every figure and table. Domain
vocabulary is in [CONTEXT.md](CONTEXT.md); design decisions are in [docs/adr/](docs/adr/).

> **You need the `env/` submodule.** The MDP container class and the simulator come
> from a pinned upstream repo, not from this one, which is why
> [quasar/learner.py](quasar/learner.py) says `from mdp import MDP` for a module you
> will not find in this tree. Each package puts `env/` on `sys.path` at import time.
> Clone with `--recurse-submodules`, or nothing will import.

## Setup

```bash
git clone --recurse-submodules https://github.com/suguman-lab/quasar.git && cd quasar
pip install -e ".[test]"
python -m pytest -q
```

## Start here

One script runs QUASAR end to end on a benchmark and takes a few seconds:

```bash
python examples/quickstart.py
```

It loads `consensus.2` with its exact optimal values, runs QUASAR-BR and QUASAR-Naive,
prints the estimate `V_t(s0)` and the exact value `V^pi_t(s0)` of the greedy policy at
each checkpoint, and saves the curves to `quickstart.png`. Read
[examples/quickstart.py](examples/quickstart.py) top to bottom: it is the shortest path
through the code. Other things to try:

```bash
python examples/quickstart.py pacman --samples 2000000   # optimum below 1, MEC quotient
python examples/quickstart.py ec_toy --plain             # an end component: QUASAR overestimates
```

| Script | What it does |
|---|---|
| [examples/quickstart.py](examples/quickstart.py) | One benchmark, both QUASAR variants, estimate and greedy-policy value, one plot. |
| [scripts/reproduce_paper.py](scripts/reproduce_paper.py) | The head-to-head table and overview figures, from the committed `results/`. Runs no learner. |
| `python -m analysis.paper_figures` | The paper's figure panels (main figure with the greedy-policy value, per-seed grids, no-quotient runs), into `results/figures/`. |
| [experiments/ec_toy.py](experiments/ec_toy.py) | The end-component counterexample of the appendix: why Assumption 1 is needed. |
| [experiments/schedule_ordering_scaling.py](experiments/schedule_ordering_scaling.py) | How samples-to-convergence scales with goal depth for each update ordering. |

## The benchmarks and their ground truth

`mdps/<name>/` holds each model as Storm built it: the *episode model* (targets
absorbing, cut to the states reachable from the initial state without passing a
target), `V*` from Storm's sound solver at relative precision 1e-12, and Storm's maximal
end components. Three benchmarks contain non-terminal end components, all single states
with a self-loop: `philosophers.3` (172), `pacman` (33) and `zeroconf` (2). QUASAR trains
on their MEC quotient, stored next to them as `<name>__collapsed`.

The built models are committed, so nothing above needs Storm. To rebuild them:

```bash
pip install -e ".[build]"        # stormpy >= 2.0
python -m generators.build       # JANI -> episode model -> V*, MECs -> quotient
```

## The three reported configurations

| key | what it is |
|---|---|
| `quasar-br` | QUASAR: backward replay, α = 1/N — **the reported configuration** |
| `quasar-naive` | QUASAR: forward ordering, α = 1/N — identical except for the update ordering |
| `staged-pac` | the staged PAC reachability learner, the prior state of the art |

Defined once in [quasar/registry.py](quasar/registry.py); the nine benchmarks are
defined once in [quasar/benchmarks.py](quasar/benchmarks.py).

## Layout

Every file, and what it does.

### `quasar/` — the algorithm and its run format · 2,221 L

| | |
|---|---|
| `learner.py` | tabular asynchronous Q-learning for reachability; the step-size schedules and both update orderings |
| `runner.py` | one run end to end: read a config, learn, checkpoint, write a bundle |
| `config.py` | `RunConfig` and canonical-JSON `run_id` hashing — same config ⇒ same id ⇒ idempotent re-runs |
| `benchmarks.py` | the nine benchmarks: paper names, JANI sources, `__collapsed` pairing, legacy-id translation |
| `registry.py` | the algorithm vocabulary: behaviors, step sizes, orderings, and the three reported configurations |
| `run_bundle.py` | one interface over a finished run's artifacts |
| `qtable.py` | the sparse-dict ↔ dense-array boundary for Q |
| `mdp_io.py` | the on-disk MDP format (`mdps/<id>/`) |
| `paths.py` | filesystem layout, with `QUASAR_*_ROOT` env overrides |
| `nicknames.py` | human-readable aliases for `run_id` hashes |

### `generators/` — building the benchmark MDPs

| | |
|---|---|
| `storm.py` | the only module that imports `stormpy`: build a model, cut it to the episode model, `V*`, maximal end components |
| `quotient.py` | the MEC quotient, given Storm's end components |
| `build.py` | the driver: write `mdps/<id>/` and, where needed, `mdps/<id>__collapsed/` |
| `mec_detector.py` | end components of a simulator `MDP`; a thin wrapper over Storm's decomposition, no algorithm of its own |
| `collapse.py` · `jani.py` | the earlier in-house quotient and JANI converter, kept as a cross-check against Storm |

### `ground_truth/` — exact answers to compare against · 217 L

`value_iteration.py` (exact Q\*/V\* for reachability) · `policy_evaluation.py`

### `analysis/` — reading and plotting results · 2,248 L

| | |
|---|---|
| `results.py` | the loader over `results/`; unifies the two learners' different metric schemas |
| `report.py` | the figures and tables `scripts/reproduce_paper.py` renders |
| `greedy_values.py` | exact value of the greedy policy behind a Q-table checkpoint |
| `metrics.py` | derived per-checkpoint metrics, computed post-hoc |
| `mdp_stats.py` | per-MDP structural, value, and end-component statistics |
| `mdp_structure.py` | path, goal-depth, and MEC-disposition analyses |
| `value_front.py` | how far back from the goal truth has propagated |
| `viz.py` | shared plotting helpers and stable per-algorithm colours |
| `plotstyle.py` | the house figure style — see [CLAUDE.md](CLAUDE.md) |

### `experiments/` — the synthetic scaling study · 276 L

`schedule_ordering_scaling.py` runs QUASAR on generated random-walk chains to
measure how samples-to-convergence scales with goal depth. Self-contained;
committed output in `schedule_ordering_scaling/results.csv`.

### Data, scripts, docs

| | |
|---|---|
| `mdp_models/*.jani` | the nine benchmark sources, provenance-pinned from the QVBS |
| `results/` | **the published measurements** — see below |
| `mdps/<id>/` | the Storm-built models and their ground truth; `config.json` lists sizes and end components |
| `mdp_models/small/ec_toy.prism` | the hand-written counterexample model |
| `configs/default.yaml` | default run configuration |
| `scripts/download_jani_benchmarks.sh` | fetch the JANI sources from the QVBS (already committed) |
| `scripts/export_results.py` | how `results/` was produced from the raw run archive |
| `scripts/stats_table.py` · `jani_metadata.py` | small utilities |
| `docs/adr/` | eight architectural decision records — read these before re-deciding something |
| `tests/` | 20 suites, 200 tests |

## `results/` — the published measurements

135 cells: 9 benchmarks × 3 algorithms × 5 seeds, 1.8 MB total.

```
results/MANIFEST.csv                    one row per cell, with provenance
results/<benchmark>/<algorithm>_seed<n>/
    metrics.parquet   per-checkpoint measurements
    summary.json      headline numbers + source_run_id
    config.json       the RunConfig that produced it
```

This is an **export**, not the raw archive. Run selection and supersession (a
36 h re-run beating its 8 h prefix) were resolved once by
[scripts/export_results.py](scripts/export_results.py), which records each cell's
originating `source_run_id`. Read it with `analysis.results.load_curves()`.

## Honest limits

- **The reported threshold can be satisfied at initialization on two
  benchmarks.** `|V_t(s₀) − V*(s₀)| ≤ 0.01` holds before any sample is drawn on
  `zeroconf` (V\*(s₀) ≈ 2e-05, and QUASAR starts from Q ≡ 0), and for
  `staged-pac` on `csma` (its point estimate is the midpoint of an uninformative
  [0, 1], which equals V\*(s₀) = 0.5 exactly). Neither number says anything about
  the algorithm.
- **Convergence is demonstrated for V(s₀), not for the whole table.** On four
  benchmarks `‖Q_t − Q*‖_∞` stays pinned at 1.0 — unvisited (s, a) pairs whose
  true value is 1 remain at their 0 initialization — even where the s₀ error
  reaches the ground-truth floor within tens of samples. Several 36-hour
  wall-clock stops are that criterion failing to fire, not the learner failing.
- **The MEC quotient does not merge states on these nine.** Every non-terminal
  end component here is a single state, so the quotient only drops self-loop
  actions. Every one of them also has value exactly 0 or 1; `ec_toy` is the
  smallest model where that fails and QUASAR overestimates.
- **`results/` holds the camera-ready sweep**: 9 benchmarks x 3 algorithms x 15 seeds,
  36 h wall, on the Storm-built models. `results_plain/` holds QUASAR-BR on the three
  models with end components, without the quotient. `results_submission/` keeps the
  5-seed measurements of the submitted version, which used the earlier model build.
- **QUASAR-BR does not meet its full-table stopping rule everywhere.** It does on all
  15 seeds of seven benchmarks, on 6 of 15 seeds of `csma`, and on no seed of `zeroconf`.
- **The greedy policy is a weak test on these benchmarks.** On eight of the nine training
  models the minimum and maximum reachability probability at the initial state coincide,
  so every policy is optimal; only `zeroconf` separates policies.

- **`results/` ships the light tier only.** Q-table checkpoints (~1.2 MB/run) are
  excluded, so value-front figures cannot be regenerated from this repo alone.
- Test coverage is real for the learner, the generators, and the ground truth.
  The cluster dispatch and baseline-adapter layers live in a separate private
  repo and are not covered here.

## Citing

Paper under review; citation to follow. The `env/` submodule points at the
staged-PAC baseline's own repository, which QUASAR is compared against.

## License

MIT — see [LICENSE](LICENSE).
