"""MEC-collapse + zero-sink termination (ADR 0005).

Covers the quotient construction (`generators/collapse.py`), the structural
zero-sink rule, value preservation, the MEC-free post-condition, and the
learner's episode termination on entering a sink.

The MDPs are built inline: each is a few states wide so its end-component
structure is legible at a glance, which is the point of a unit test for
collapse. The nine JANI benchmarks are far too large to reason about here.
"""

from mdp import MDP
from mdp_simulator import MDPSimulator

from generators.collapse import (
    assert_mec_free_modulo_sinks,
    collapse_mdp,
    find_zero_sinks,
)
from generators.mec_detector import find_non_terminal_mecs
from ground_truth.value_iteration import compute_q_star, compute_v_star

from quasar.config import AlgoConfig, ExperimentConfig, MDPRef, RunConfig, StepSizeConfig
from quasar.learner import run_quasar


# --------------------------------------------------------------------------- #
# MEC-bearing fixtures
# --------------------------------------------------------------------------- #


def chain_with_trap(length: int = 5, p_trap_entry: float = 0.3) -> MDP:
    """Chain 0 -> ... -> goal with an irrecoverable self-looping TRAP.

    Every state advances via 'fwd'; state 0 additionally offers 'risky', which
    falls into TRAP w.p. ``p_trap_entry``. TRAP has only a self-loop, so it is
    a size-1 non-terminal MEC and the MDP's one zero sink.
    """
    mdp = MDP()
    for i in range(length):
        mdp.add_state(i, is_goal=(i == length - 1))
    mdp.add_state("TRAP")
    mdp.set_initial_state(0)

    for i in range(length - 1):
        mdp.add_action_to_state(i, "fwd")
        mdp.add_transition(i, "fwd", i + 1, 1.0)

    mdp.add_action_to_state(0, "risky")
    mdp.add_transition(0, "risky", "TRAP", p_trap_entry)
    mdp.add_transition(0, "risky", 1, 1.0 - p_trap_entry)

    mdp.add_action_to_state("TRAP", "stay")
    mdp.add_transition("TRAP", "stay", "TRAP", 1.0)
    mdp.add_action_to_state(length - 1, "stay")
    mdp.add_transition(length - 1, "stay", length - 1, 1.0)
    return mdp


def two_cycle_trap() -> MDP:
    """States {1, 2} form a two-state cycle with no way out.

    0 --safe--> goal w.p. 0.5 / 1 w.p. 0.5;  0 --risky--> 1.
    1 --a--> 2 and 2 --a--> 1, so {1, 2} is a closed, strongly connected,
    goal-free component: a size-2 non-terminal MEC with no exit pair (a trap).
    """
    mdp = MDP()
    for i in range(4):
        mdp.add_state(i, is_goal=(i == 3))
    mdp.set_initial_state(0)

    mdp.add_action_to_state(0, "safe")
    mdp.add_transition(0, "safe", 3, 0.5)
    mdp.add_transition(0, "safe", 1, 0.5)
    mdp.add_action_to_state(0, "risky")
    mdp.add_transition(0, "risky", 1, 1.0)

    mdp.add_action_to_state(1, "a")
    mdp.add_transition(1, "a", 2, 1.0)
    mdp.add_action_to_state(2, "a")
    mdp.add_transition(2, "a", 1, 1.0)

    mdp.add_action_to_state(3, "stay")
    mdp.add_transition(3, "stay", 3, 1.0)
    return mdp


def two_cycle_trap_with_escape(p_escape: float = 0.7) -> MDP:
    """`two_cycle_trap` where state 1 also has a retryable escape to the goal.

    The cycle {1, 2} is still a non-terminal MEC (the policy that always picks
    'a' stays inside), but the component now has an *exit* pair, so collapsing
    it yields a super-state that is not a sink. Retrying forever succeeds w.p.
    1, so ``V* == 1`` on every transient state.
    """
    mdp = two_cycle_trap()
    mdp.add_action_to_state(1, "escape")
    mdp.add_transition(1, "escape", 3, p_escape)
    mdp.add_transition(1, "escape", 1, 1.0 - p_escape)
    return mdp


def escapable_ec(k: int = 2, p: float = 0.3, q: float = 0.3) -> MDP:
    """A ``k``-state cycle whose single exit gambles between goal and a dead sink.

    States c1..ck rotate under the internal action 'a' (a non-terminal MEC).
    At c1 only, 'escape' reaches ``goal`` w.p. ``p``, the absorbing ``fail``
    sink w.p. ``q``, and otherwise falls back into c1 to be retried. The
    resulting common value of every cycle state is ``v_C = p / (p + q)``,
    strictly between 0 and 1 — so value preservation under collapse is a real
    assertion here rather than an artifact of everything sitting at 0 or 1.
    """
    cycle = [f"c{i}" for i in range(1, k + 1)]

    mdp = MDP()
    mdp.add_state("goal", is_goal=True)
    mdp.add_state("fail")  # non-goal dead sink, value 0
    for c in cycle:
        mdp.add_state(c)
    mdp.set_initial_state(cycle[0])

    for i, c in enumerate(cycle):
        mdp.add_action_to_state(c, "a")
        mdp.add_transition(c, "a", cycle[(i + 1) % k], 1.0)

    mdp.add_action_to_state(cycle[0], "escape")
    mdp.add_transition(cycle[0], "escape", "goal", p)
    mdp.add_transition(cycle[0], "escape", "fail", q)
    mdp.add_transition(cycle[0], "escape", cycle[0], 1.0 - p - q)

    mdp.add_action_to_state("goal", "stay")
    mdp.add_transition("goal", "stay", "goal", 1.0)
    mdp.add_action_to_state("fail", "stay")
    mdp.add_transition("fail", "stay", "fail", 1.0)
    return mdp


def mec_bearing_mdps() -> list[tuple[str, MDP]]:
    """Every shape of non-terminal MEC the collapse has to handle.

    Trap sink, size-2 trap cycle, cycle with a retryable exit, and gambling
    exits at two cycle sizes / two component values.
    """
    return [
        ("chain_with_trap", chain_with_trap(length=5, p_trap_entry=0.3)),
        ("two_cycle_trap", two_cycle_trap()),
        ("two_cycle_trap_escape", two_cycle_trap_with_escape(p_escape=0.7)),
        ("escapable_ec_k2_v0.50", escapable_ec(k=2, p=0.30, q=0.30)),
        ("escapable_ec_k3_v0.25", escapable_ec(k=3, p=0.20, q=0.60)),
    ]


# --------------------------------------------------------------------------- #
# find_zero_sinks
# --------------------------------------------------------------------------- #


def test_find_zero_sinks_picks_pure_sink_only():
    mdp = chain_with_trap(length=5, p_trap_entry=0.3)
    sinks = find_zero_sinks(mdp)
    assert sinks == ["TRAP"]  # goal (also self-loops) is excluded; only TRAP


def test_state_with_escape_is_not_a_sink():
    """A self-loop action alongside a real escape does NOT make a sink."""
    mdp = MDP()
    mdp.add_state(0)
    mdp.add_state(1, is_goal=True)
    mdp.set_initial_state(0)
    mdp.add_action_to_state(0, "dither")
    mdp.add_transition(0, "dither", 0, 1.0)  # pure self-loop action
    mdp.add_action_to_state(0, "go")
    mdp.add_transition(0, "go", 1, 1.0)  # escape
    mdp.add_action_to_state(1, "stay")
    mdp.add_transition(1, "stay", 1, 1.0)
    assert find_zero_sinks(mdp) == []


# --------------------------------------------------------------------------- #
# collapse: structure + post-condition
# --------------------------------------------------------------------------- #


def test_trap_mec_collapses_to_zero_sink():
    mdp = two_cycle_trap()
    collapsed, sinks, prov = collapse_mdp(mdp)
    # {1,2} merged into one super-state, which (no exit) is a marked zero sink.
    assert len(prov["collapsed_mecs"]) == 1
    (label,) = prov["collapsed_mecs"]
    assert sorted(prov["collapsed_mecs"][label]) == ["1", "2"]
    assert sinks == [label]
    assert label in find_zero_sinks(collapsed)


def test_escapable_mec_keeps_exit_and_marks_fail_sink():
    mdp = escapable_ec(k=2, p=0.3, q=0.3)
    collapsed, sinks, prov = collapse_mdp(mdp)
    # The cycle collapses to a super-state that is NOT a sink (escape leaves);
    # the separate `fail` dead state is the marked sink.
    assert "fail" in sinks
    (label,) = prov["collapsed_mecs"]
    assert label not in sinks


def test_dithering_singleton_keeps_label_drops_selfloop():
    """A size-1 MEC with an escape keeps its state label; only the self-loop
    action is dropped (no relabel to a super-state)."""
    mdp = MDP()
    mdp.add_state("s")
    mdp.add_state("g", is_goal=True)
    mdp.set_initial_state("s")
    mdp.add_action_to_state("s", "dither")
    mdp.add_transition("s", "dither", "s", 1.0)  # self-loop -> size-1 MEC
    mdp.add_action_to_state("s", "go")
    mdp.add_transition("s", "go", "g", 1.0)
    mdp.add_action_to_state("g", "stay")
    mdp.add_transition("g", "stay", "g", 1.0)

    assert find_non_terminal_mecs(mdp)  # {s} under 'dither' is a non-terminal MEC
    collapsed, sinks, prov = collapse_mdp(mdp)
    assert prov["collapsed_mecs"] == {}  # no super-state created
    assert prov["n_singleton_selfloops_dropped"] == 1
    assert "s" in collapsed.states  # label preserved
    assert collapsed.topology["s"] == {"go"}  # self-loop action gone
    assert_mec_free_modulo_sinks(collapsed, sinks)


def test_every_collapse_is_mec_free_modulo_sinks():
    for mdp_id, mdp in mec_bearing_mdps():
        assert find_non_terminal_mecs(mdp), f"{mdp_id}: fixture has no MEC to collapse"
        collapsed, sinks, _prov = collapse_mdp(mdp)
        # Raises if any size->=2 non-terminal MEC survives, or a residual size-1
        # MEC is not a marked sink.
        assert_mec_free_modulo_sinks(collapsed, sinks)


# --------------------------------------------------------------------------- #
# collapse: value preservation
# --------------------------------------------------------------------------- #


def test_collapse_preserves_v_star():
    for mdp_id, mdp in mec_bearing_mdps():
        v_orig = compute_v_star(compute_q_star(mdp), mdp)
        collapsed, _sinks, prov = collapse_mdp(mdp)
        v_coll = compute_v_star(compute_q_star(collapsed), collapsed)

        members = {s for ms in prov["collapsed_mecs"].values() for s in ms}
        # Surviving (non-collapsed) original states keep their value.
        for s in mdp.states:
            if str(s) in members:
                continue
            assert abs(v_orig[s] - v_coll[s]) < 1e-9, f"{mdp_id}: V*({s}) changed"
        # Each super-state's value equals the common value of its members (v_C).
        for label, ms in prov["collapsed_mecs"].items():
            for s in mdp.states:
                if str(s) in ms:
                    assert abs(v_orig[s] - v_coll[label]) < 1e-9


def test_collapsed_transitions_are_stochastic():
    mdp = escapable_ec(k=3, p=0.2, q=0.6)
    collapsed, _sinks, _prov = collapse_mdp(mdp)
    for (s, a), dist in collapsed.transition_probabilities.items():
        assert abs(sum(dist.values()) - 1.0) < 1e-9


def test_collapse_does_not_mutate_original():
    mdp = two_cycle_trap()
    n_states_before = len(mdp.states)
    n_pairs_before = len(mdp.state_action_pairs)
    collapse_mdp(mdp)
    assert len(mdp.states) == n_states_before
    assert len(mdp.state_action_pairs) == n_pairs_before


# --------------------------------------------------------------------------- #
# learner: episode termination on a zero sink
# --------------------------------------------------------------------------- #


def _sink_sim() -> MDPSimulator:
    """s0 -> goal w.p. 0.5, -> sink w.p. 0.5; sink absorbs (zero sink)."""
    mdp = MDP()
    mdp.add_state(0)
    mdp.add_state("G", is_goal=True)
    mdp.add_state("SINK")
    mdp.set_initial_state(0)
    mdp.add_action_to_state(0, "a")
    mdp.add_transition(0, "a", "G", 0.5)
    mdp.add_transition(0, "a", "SINK", 0.5)
    mdp.add_action_to_state("G", "stay")
    mdp.add_transition("G", "stay", "G", 1.0)
    mdp.add_action_to_state("SINK", "stay")
    mdp.add_transition("SINK", "stay", "SINK", 1.0)
    return MDPSimulator(mdp=mdp)


def _cfg(max_samples=5000):
    return RunConfig(
        mdp=MDPRef(id="dummy"),
        algo=AlgoConfig(
            behavior="uniform",
            step_size=StepSizeConfig(type="one_over_N", value=None),
            eps_schedule=None,
        ),
        experiment=ExperimentConfig(max_samples=max_samples, seed=0),
    )


def test_learner_truncates_in_unmarked_sink():
    """Without marking, entering SINK wanders to the H-step truncation cap."""
    sim = _sink_sim()  # no terminal_zero_states attribute
    result = run_quasar(sim, _cfg())
    assert result["sink_hits"] == 0
    assert result["truncations"] > 0


def test_learner_terminates_on_marked_sink():
    """Marking SINK ends the episode immediately -> sink_hits, no truncation."""
    sim = _sink_sim()
    sim.gt_mdp.terminal_zero_states = {"SINK"}
    result = run_quasar(sim, _cfg())
    assert result["sink_hits"] > 0
    assert result["truncations"] == 0
    # Episode accounting balances (last episode may be cut by max_samples).
    acct = result["goal_hits"] + result["sink_hits"] + result["truncations"]
    assert acct in (result["total_episodes"], result["total_episodes"] + 1)


def test_marked_sink_does_not_change_value():
    """Sink marking changes sampling, not values: V(0) -> 0.5 either way."""
    sim = _sink_sim()
    sim.gt_mdp.terminal_zero_states = {"SINK"}
    result = run_quasar(sim, _cfg(max_samples=50_000))
    final_Q = result["checkpoints"][-1][1]
    assert abs(final_Q[(0, "a")] - 0.5) < 0.05
