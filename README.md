# Quasar

Model-free Q-learning for reachability in Markov decision processes.

This repository holds the code, the benchmark models and the measurements for the
AAAI-27 paper *Q-Learning for Reachability in MEC-Free MDPs*.

[![CI](https://github.com/suguman-lab/quasar/actions/workflows/ci.yml/badge.svg)](https://github.com/suguman-lab/quasar/actions/workflows/ci.yml)

## Install

```bash
git clone --recurse-submodules https://github.com/suguman-lab/quasar.git
cd quasar
pip install -e .
```

Python 3.11 or newer.

## Try it

```bash
python scripts/quickstart.py
```

Runs both variants of Quasar on `consensus.2` for 200,000 samples (a few seconds),
prints the value estimate at the initial state next to the value of the greedy
policy, and saves a plot. Pass another benchmark name, `--samples` or `--seed` to
vary it; `python scripts/quickstart.py ec_toy --plain` shows the overestimate on a
model with an end component.

## Reproduce the paper

```bash
python scripts/reproduce_paper.py
```

Prints Table 1 and redraws every figure panel into `results/figures/` from the
measurements in `results/`. It does not rerun the experiments: the sweep is 405
runs of up to 36 hours each (9 benchmarks × 3 algorithms × 15 seeds) and was run on
a cluster.

| In the paper | Where it comes from |
|---|---|
| Table 1, Figure 1, per-seed figures | `scripts/reproduce_paper.py`, data in `results/main/` |
| Quasar-BR without the MEC quotient | same script, data in `results/no_quotient/` |
| Toy model with an end component | `python scripts/toy_experiment.py` (about 3 minutes), data in `results/toy/` |

## Layout

| Folder | Contents |
|---|---|
| `quasar/` | the Python package; see below |
| `models/sources/` | the nine benchmark models (JANI) and the toy model (PRISM) |
| `models/built/` | the models as the learner reads them, with optimal values and end components |
| `scripts/` | the three entry points above |
| `results/` | the measurements behind every number in the paper |
| `tests/` | `pytest` |
| `env/` | the simulator shared with the Staged-PAC baseline (git submodule) |

The files of `quasar/` worth knowing:

| File | What it does |
|---|---|
| `learner.py` | Algorithm 1: Quasar-Naive (forward updates) and Quasar-BR (backward replay) |
| `runner.py`, `config.py` | run one configuration and save its checkpoints |
| `storm.py` | everything computed by Storm: the model, the optimal values, the maximal end components |
| `quotient.py`, `build.py` | the MEC quotient and the script that writes `models/built/` |
| `greedy_values.py`, `metrics.py` | the errors and the exact value of the greedy policy |
| `figures.py`, `report.py` | the paper's figures and tables |

## Benchmark models

The nine models come from the
[Quantitative Verification Benchmark Set](https://qcomp.org/benchmarks/). Each is
built with the [Storm](https://www.stormchecker.org/) model checker, which also
computes the optimal reachability values and the maximal end components. Three
models (`philosophers.3`, `pacman`, `zeroconf`) contain non-terminal end components;
Quasar is trained on their MEC quotient, stored as `<name>__collapsed`.

The built models are committed, so Storm is needed only to rebuild them:

```bash
pip install -e ".[build]"
python -m quasar.build
```

## Baseline

Staged-PAC is run from its authors' implementation,
[asymptotic-ltl-reachability](https://github.com/amoghp214/asymptotic-ltl-reachability),
which `env/` pins as a submodule. Its measurements are in `results/main/` next to
Quasar's.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
