# The `quasar` package

Five subfolders, one per job. If you are here to read the algorithm, `core/` is
all you need.

## `core/` — the algorithm

Start here.

- `learner.py` is Algorithm 1 of the paper. `run_quasar` implements both
  variants: Quasar-Naive updates the table after every step; Quasar-BR buffers an
  episode and applies the same updates in reverse order when it ends. The variant
  is chosen by `update_ordering` in the configuration.
- `config.py` holds the settings of one run: step size, update order, exploration,
  sample budget, wall-clock limit, seed.
- `qtable.py` converts the Q-table between the dictionary the learner uses and the
  array that is saved.

## `models/` — the benchmark models

Look here for how the models, the optimal values and the end components are
obtained.

- `storm.py` is the only file that calls the Storm model checker. It builds a
  model from its JANI or PRISM source, cuts it down to the states an episode can
  visit, and asks Storm for the optimal reachability values and the maximal end
  components.
- `quotient.py` forms the MEC quotient from the end components Storm returns.
- `build.py` writes the result to `models/built/` (`python -m quasar.models.build`).
- `benchmarks.py` lists the nine benchmarks, their source files and which ones are
  trained on their quotient.
- `mdp_io.py` reads and writes a built model.

## `runs/` — running an experiment

Look here for what a saved run contains.

- `runner.py` runs one configuration: it loads the model, seeds the simulator,
  calls the learner, applies the stopping rule, and saves the checkpoints (the
  Q-table and the visit counts on a log-spaced grid) with the error at each one.
- `run_bundle.py` reads a saved run back.
- `registry.py` names the algorithms and seeds the paper reports.
- `paths.py` and `nicknames.py` decide where a run is stored and what its folder
  is called.

## `evaluation/` — comparing a run with the truth

Look here for how the numbers in Table 1 are defined.

- `metrics.py` computes the error of a Q-table against the optimal values and the
  number of samples needed to keep that error below a threshold.
- `greedy_values.py` computes the exact value of the greedy policy at every
  checkpoint, the dashed curves of Figure 1.
- `policy_evaluation.py` and `value_iteration.py` are a small exact solver of our
  own, used for the greedy-policy value and to cross-check Storm.

## `paper/` — tables and figures

Look here to change how something in the paper is drawn or tabulated.

- `results.py` loads the measurements stored in `results/`.
- `report.py` produces Table 1 and the benchmark table.
- `figures.py` draws every figure panel (`python -m quasar.paper.figures`).
- `plotstyle.py` sets the colours and fonts.
