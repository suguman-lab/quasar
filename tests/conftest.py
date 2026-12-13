"""pytest config: make the repo importable and share the end-component fixture."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def escapable_ec_mdp(k: int = 2, p: float = 0.3, q: float = 0.3):
    """A ``k``-state cycle whose single exit gambles between goal and a dead sink.

    States c1..ck rotate under the internal action 'a', so the cycle is a closed,
    strongly connected, goal-free component: a non-terminal MEC. At c1 only,
    'escape' reaches ``goal`` w.p. ``p``, the absorbing ``fail`` sink w.p. ``q``,
    and otherwise falls back into c1 to be retried. Every cycle state therefore
    shares the value ``v_C = p / (p + q)``, strictly between 0 and 1 -- so a
    claim about the component's common value is a real assertion here rather
    than an artifact of everything sitting at 0 or 1.

    Returns ``(mdp, gen_config, mdp_id)``, the triple ``quasar.models.build.build_one``
    consumes. This shape used to be a generator module; the nine JANI benchmarks
    are the only models the repo builds now (ADR 0008), so it lives here as a
    test fixture -- small enough that its end-component structure is legible at
    a glance, which is the point of a unit test.
    """
    if k < 2:
        raise ValueError("escapable EC needs k >= 2 cycle states")
    if not (p > 0.0 and q > 0.0 and p + q < 1.0):
        raise ValueError("need p > 0, q > 0, and p + q < 1 (escape must be retryable)")

    from mdp import MDP

    cycle = [f"c{i}" for i in range(1, k + 1)]

    mdp = MDP()
    mdp.add_state("goal", is_goal=True)
    mdp.add_state("fail")  # non-goal dead sink, value 0
    for c in cycle:
        mdp.add_state(c)
    mdp.set_initial_state(cycle[0])

    # Internal rotation c_i -> c_{i+1} (wraps): support stays inside the cycle,
    # which is what makes {c1..ck} an end component.
    for i, c in enumerate(cycle):
        mdp.add_action_to_state(c, "a")
        mdp.add_transition(c, "a", cycle[(i + 1) % k], 1.0)

    # Exit at c1 only: gamble to goal / fail, else stay and retry.
    mdp.add_action_to_state(cycle[0], "escape")
    mdp.add_transition(cycle[0], "escape", "goal", p)
    mdp.add_transition(cycle[0], "escape", "fail", q)
    mdp.add_transition(cycle[0], "escape", cycle[0], 1.0 - p - q)

    mdp.add_action_to_state("goal", "stay")
    mdp.add_transition("goal", "stay", "goal", 1.0)
    mdp.add_action_to_state("fail", "stay")
    mdp.add_transition("fail", "stay", "fail", 1.0)

    v_c = p / (p + q)
    gen_config = {
        "name": "escapable_ec",
        "k": k,
        "p": p,
        "q": q,
        "v_C": v_c,
        # Marker the ec_value_agreement spec's mdp_filter keys on.
        "escapable_ec": True,
        "satisfies_no_mec_assumption": False,
    }
    return mdp, gen_config, f"escapable_ec_k{k}_v{v_c:.2f}"


@pytest.fixture
def built_escapable_ec(tmp_path, monkeypatch):
    """`escapable_ec_mdp` built into an isolated mdps/ root; yields its mdp_id.

    Also points QUASAR_RUNS_ROOT at the same tmp_path, so a test may run the
    learner against the fixture without touching the real corpus.
    """
    monkeypatch.setenv("QUASAR_MDP_ROOT", str(tmp_path / "mdps"))
    monkeypatch.setenv("QUASAR_RUNS_ROOT", str(tmp_path / "runs"))

    from quasar.models.build import build_one

    mdp, gen_config, mdp_id = escapable_ec_mdp(k=2, p=0.3, q=0.3)
    build_one(mdp, gen_config, mdp_id)
    return mdp_id
