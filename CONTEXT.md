# QUASAR — domain context

QUASAR (Q-learning Under Almost-Sure Asymptotics for Reachability) is a
model-free Q-learning algorithm with an almost-sure asymptotic convergence
guarantee for **maximum-reachability** values in MDPs. This file is the shared
glossary for the concepts domain experts reason about — not an implementation
guide. Architectural decisions live in [docs/adr/](docs/adr/).

## Glossary

- **Maximum reachability value** — `V*(s) = max_π P_π(◇T | s)`: the best
  achievable probability of eventually reaching the target set `T` from state
  `s`. `Q*(s, a)` is the same, conditioned on taking action `a` first. Ground
  truth is computed by exact value iteration (`ground_truth/value_iteration.py`).

- **Target set `T` / goal states** — the absorbing states the agent tries to
  reach; reaching one yields reward 1 (the only reward). `V*(goal) = 1`.

- **Policy-level `ε_diff`** — the paper's value-separation parameter (Thm 3.2):
  `J*(s0) − max{ J_π(s0) : π memoryless-deterministic, J_π(s0) < J*(s0) }` — the
  gap at the initial state between the optimal policy and the best *strictly
  suboptimal* deterministic policy. Bounds the convergence threshold `K_opt`.
  Exact computation enumerates deterministic policies (`|A|^|S|`), so it is only
  tractable for tiny MDPs (e.g. `ij.3`); **not** computable from `Q*` alone.

- **Action gap** — a tractable *proxy* for `ε_diff`, computed directly from `Q*`:
  per state, `gap(s) = V*(s) − max{ Q*(s, a) : Q*(s, a) < V*(s) }` (the best
  *suboptimal* action's deficit); the MDP-level stat is the `min` over states
  with a suboptimal action, plus its distribution. A *local* sub-optimality gap
  — **related to but not equal to** policy-level `ε_diff` (do not conflate the
  two). This is what the [[stats notebook]] reports.

- **End Component (EC) / Maximal End Component (MEC)** — a pair `(C, D)` where
  `C` is a set of states and `D(s)` restricts the actions at each `s ∈ C` such
  that (i) **closure**: every `a ∈ D(s)` has successor support inside `C`, and
  (ii) the induced graph is **strongly connected**. Inside an EC the agent can
  stay forever and move freely between its states. Computed by
  `find_mecs()` (`generators/mec_detector.py`).

- **Non-terminal EC** — an EC with `C ∩ T = ∅`. **Assumption 1** of the
  convergence proof says no such EC exists; `find_non_terminal_mecs()` finds the
  violators.

- **MEC-quotient / collapsed MDP** — the MDP obtained by replacing each
  non-terminal MEC `(C, D)` with a single **super-state** `c̄`: inbound mass from
  external pairs is redirected onto `c̄`; each **exit pair** becomes an action of
  `c̄` keeping its out-of-`C` successors, with the re-entry mass turned into a
  **self-loop** on `c̄` (the *self-loop convention* — re-entry mass is kept, not
  renormalized away); **internal pairs** are dropped. Value-exact (`V*`
  unchanged at every surviving state, since `p_exitᶦⁿ + p_exitᵒᵘᵗ = 1` makes the
  retry series telescope to the normalized exit value) and provably free of
  non-terminal MECs. A **Trap EC** has no exit pairs, so its super-state self-loops
  only — i.e. collapses to a [[zero sink]]. Built by `generators/collapse.py`;
  distinct from the friend's `MDP.collapse()` (which targets the online
  sample-count model and leaves `transition_probabilities` stale).

- **Exit pair** — `(s, a)` with `s ∈ C` but `a ∉ D(s)`: the action can leave the
  component. Exit pairs legitimately carry different values and are *excluded*
  from claims about internal-pair agreement.

- **`v_C`** — the common optimal value of an EC. Because the agent can a.s.
  reach any state of `C` and then take the best exit, `V*(s)` is constant over
  `s ∈ C`, and `Q*(s, a) = v_C` for every internal pair.

- **Trap EC** — a non-terminal EC with `v_C = 0` (the target is unreachable once
  inside). Contrast **escapable EC**: a non-terminal EC with a beneficial exit,
  so `v_C > 0` (the non-degenerate testbed; see
  `generators/tier4_escapable_ec.py`, where `v_C = p/(p+q)`).

- **Zero sink** (terminal-zero state) — a **non-goal** state `s` for which
  *every* action self-loops with probability 1 (`supp(P(·|s,a)) = {s}` for all
  `a ∈ A(s)`): an absorbing non-target state, so `V*(s) = 0`. Purely structural
  (no `V*` needed to identify). The value-0 mirror of a goal state: reaching one
  ends the episode with reward 0 and its value is pinned to 0, never updated.
  Only *single-state* sinks qualify directly; a multi-state Trap EC becomes a
  zero sink **after collapse** (its super-state self-loops). Distinct from a
  state that merely *has* a self-loop action alongside a real escape — that is
  not a sink.

- **Most-probable path** — the s₀→T trajectory maximizing the product of true
  transition probabilities `∏ P(sₖ₊₁ | sₖ, aₖ)`, with the edge `s→s'` weighted by
  `max_a P(s'|s,a)`. Solved as a shortest path in `−log(prob)` space (Dijkstra);
  the top-K *loopless* variants come from Yen's K-shortest. Always simple — a cycle
  can only shrink the product. Distinct from the **optimal-policy modal path**: the
  likeliest trace once actions are fixed to the `V*`-greedy policy (the two coincide
  except at decision states; only `zeroconf` has any). Reported by the [[stats notebook]].

- **Self-loop probability** — per pair `(s,a)`, the immediate self-transition mass
  `P(s | s, a)`; explains why a path short in *hops* can be slow in *time*. Distinct
  from eventual return probability (a recursive solve, not computed).

- **Escape probability** (of an **exit pair**) — the one-step mass leaving the
  component, `Σ_{s'∉C} P(s'|s,a)`. Distinct from the policy-dependent *eventual*
  escape probability.

- **Hitting time** — steps to reach `T`. Two senses: the **BFS hop distance** (best-case
  count, ignoring probabilities) and the **expected hitting time** (stochastic-shortest-path
  value iteration; inflated by self-loops/branching). For MDPs that don't reach `T`
  almost-surely (`zeroconf`, `pacman`, `csma`), the step distribution is *defective*
  (positive mass at ∞); reported as a Monte-Carlo reach-rate + the conditional
  step histogram (steps | reached).

- **Regime** — a `(behavior, step_size, update_ordering)` cell of an experiment
  sweep. Behavior ∈ {`uniform`, `eps_greedy`}; step size is a **schedule** (see
  below); update ordering ∈ {`forward`, `backward_replay`}.

- **Step-size schedule** — the rule mapping per-pair visit count `N(s,a)` to the
  learning rate `α`. Families: `one_over_N` (`α = 1/N`, Robbins–Monro but
  propagation time exponential in goal depth), `polynomial` (`α = 1/N^ω`,
  `ω ∈ (½,1)`, Robbins–Monro with polynomial-in-depth propagation), `constant`
  (`α` fixed; converges only to an ε-ball — mean bias `O(α)`, jitter `O(√α)·σ`).

- **Update ordering** — *when* the Eq.-4 update is applied, orthogonal to the
  schedule. `forward`: each transition updated as it is sampled (online).
  `backward_replay`: the episode is buffered and the identical updates are applied
  in reverse chronological order at episode end, so the goal's value crosses the
  whole episode depth in one episode. Fixed points and the a.s. guarantee are
  unchanged (asynchronous SA is order-indifferent); only the propagation schedule
  differs. Same samples, same update count — `total_samples` semantics untouched.

- **Goal depth** — BFS hop distance s₀→T in the transition graph; the length of
  the bootstrap chain truth must traverse. The decisive structural covariate for
  schedule comparisons (consensus.2 = 12, firewire = 76).

- **Spread / consensus / bias / coverage** (experiment metrics) — for an EC at
  learning step `t`: **spread** `= max − min` of the learned `Q_t` over *visited*
  internal pairs (agreement ⇔ spread → 0); **consensus** = their median;
  **bias** `= consensus − v_C`; **coverage** = fraction of internal pairs ever
  visited. See `experiments/ec_value_agreement.py`.

- **Experiment** — a hypothesis turned into a runnable, refutable test: an MDP
  selection predicate + a sweep + a custom metric extractor + a cross-seed
  verdict. One module per conjecture under `experiments/`; see
  `experiments/SKILL.md`. (Not to be confused with a single **run** — when a UI
  says "select an experiment" to plot Q-values, it means a run set.)

- **run** — one fully-specified execution: a single `(MDP, regime, seed)`.
  Content-addressed by `run_id`; its `checkpoints.npz` holds the log-spaced learned
  `Q_t` snapshots **and** the per-checkpoint visit-count tensor `N`. (The legacy
  per-step `trajectory.parquet` is opt-in now — see *visit-count tensor*.)

- **run set** — all seeds of one `(MDP × regime)`. The unit the notebook viewers
  select and aggregate over (mean ± variance across seeds).

- **Visit-count tensor `N`** — the per-checkpoint coverage record stored in
  `checkpoints.npz` alongside `Q`: `N[k, i, j]` is how many times internal pair
  `(state_index[i], action_index[j])` had been sampled by checkpoint `t_k`. It is the
  honest source of *coverage* — an unvisited pair (`N = 0`) reads the same init `0.0`
  in `Q` as a pair that converged to 0, so `N > 0` is the canonical "visited" test.
  Snapshotting `N` (size `O(n_ckpt·|S|·|A|)`) replaces accumulating a per-step log
  (size `O(max_samples)`), which is what kept the learner from holding hundreds of MB
  of trajectory in RAM. The raw per-step trajectory remains available behind
  `--raw-trajectory` for debugging. See `quasar/run_bundle.py` and ADR 0002.

- **run bundle** — the on-disk artifact set of one **run** (`config.json`,
  `summary.json`, `checkpoints.npz`, `metrics.parquet`, opt-in
  `trajectory.parquet`) plus the MDP it ran on. Read through one interface —
  `quasar/run_bundle.py::RunBundle` (the `Q_t` stack, visit tensor `N`, index
  bijection, ground truth, summary) — so npz key names, index ordering, and the
  coverage fallback stay implementation. `summary.json` is written last; its
  existence is the run-complete marker (`is_run_complete`) that idempotent
  skip/resume keys on. "The config fully determines the bundle" (ADR 0003).

- **Convergence (reachability)** — a run is *converged* at the first checkpoint that
  begins `K` (the **patience**, default 2) consecutive checkpoints with the
  convergence error below a threshold `ε`. The error is measured against one of two
  targets: **initial-state reachability** `v_error_s0 = |V_t(s0) − V*(s0)|` (the
  default — the headline reach probability), or the **full-table sup-norm**
  `q_error_max = ‖Q_t − Q*‖_∞` over all `(s,a)` pairs (the whole value function has
  settled, not just s0). Because `q_error_max ≥ v_error_s0` always, sup-norm
  convergence implies — and so post-hoc records — the earlier s0 convergence on the
  same run. Always recorded post-hoc as `converged` / `samples_to_converge` in
  `summary.json`; when a run sets `convergence_eps`, the same criterion also
  **early-stops** the learner. Patience guards against the non-monotonic dips of the
  error. See ADR 0003.
