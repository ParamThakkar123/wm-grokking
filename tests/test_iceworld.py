"""Ice-world: Push-world with sliding boxes."""

import numpy as np
import pytest

from wm_grokking.data import generate as G
from wm_grokking.data.dataset import env_info
from wm_grokking.envs import iceworld as I
from wm_grokking.envs import pushworld as P
from wm_grokking.envs import make, rules
from wm_grokking.eval import metrics as M
from wm_grokking.eval import planning as PL
from wm_grokking.eval import plan_diag as D
from wm_grokking.eval import transitions as TR


def grid(*rows: str) -> np.ndarray:
    return P.parse_level(rows)


def test_pushed_box_slides_to_the_wall_over_targets():
    s = grid("#######",
             "#@$ . #",
             "#######")
    assert P.format_level(I.transition(s, P.RIGHT)) == "#######\n# @ .$#\n#######"


def test_pushed_box_stops_at_another_box():
    s = grid("########",
             "#@$ .$.#",
             "########")
    assert P.format_level(I.transition(s, P.RIGHT)) == "########\n# @ *$.#\n########"


def test_slide_ends_on_a_target_against_the_wall():
    s = grid("######",
             "#@$ .#",
             "######")
    assert P.format_level(I.transition(s, P.RIGHT)) == "######\n# @ *#\n######"


def test_walks_and_blocked_moves_are_push_worlds():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = P.sample_layout(rng)
        for a in range(4):
            cls = TR.classify(s[None], np.array([a]))[0]
            ice, push = I.transition(s, a), P.transition(s, a)
            if cls != TR.PUSH:
                assert np.array_equal(ice, push)
            else:
                assert not np.array_equal(ice, s)
                agent = (ice == P.AGENT) | (ice == P.AGENT_T)
                assert np.array_equal(agent, (push == P.AGENT) | (push == P.AGENT_T))


def test_batched_equals_single():
    rng = np.random.default_rng(1)
    s = np.stack([P.sample_layout(rng) for _ in range(64)])
    a = rng.integers(0, 4, 64)
    batched = I.transition(s, a)
    for i in range(64):
        assert np.array_equal(batched[i], I.transition(s[i], int(a[i])))


def test_registry_and_env():
    assert rules("iceworld") is I and rules("pushworld") is P
    with pytest.raises(ValueError):
        rules("life")
    env = make("iceworld")
    obs, _ = env.reset(seed=0)
    state = obs["grid"]
    for a in [0, 1, 2, 3] * 4:
        obs, *_ = env.step(a)
        assert np.array_equal(obs["grid"], I.transition(state, a))
        state = obs["grid"]


def test_planning_levels_are_solved_optimally_by_the_exact_rule():
    ps = PL.make_planning_set(6, "iceworld", seed=0)
    assert ((ps.optimal >= 4) & (ps.optimal <= 12)).all()
    for g in ps.levels:
        P.validate_state(g)
        assert not P.is_solved(g)
    assert PL.evaluate_planning(PL.exact_step("iceworld"), ps, "iceworld")["plan_success"] == 1.0
    # Push-world's rule does not solve them all: the levels need slides
    assert PL.evaluate_planning(PL.exact_step("pushworld"), ps, "iceworld")["plan_success"] < 1.0


def test_audit_with_the_exact_rule_has_no_errors():
    ps = PL.make_planning_set(3, "iceworld", seed=1)
    r = D.diagnose(PL.exact_step("iceworld"), ps, "iceworld")
    assert r["plan_success"] == 1.0
    assert all(r[f"q_{c}/err"] in (0.0,) or r[f"q_{c}/n"] == 0 for c in TR.CLASSES)


def test_habit_data_and_swaps_follow_the_ice_rule(tmp_path):
    spec = G.IceSpec(policy="habit", p_repeat=0.9, p_bump=0.5, probe_per_config=2)
    sizes = G.SplitSizes(n_train_layouts=12, seqs_per_layout=2, n_test_same=4,
                         n_test_new_layouts=8, n_replay=4)
    out = G.write_splits(spec, G.build_splits(spec, sizes, seed=0), tmp_path / "ice")
    from wm_grokking.data.dataset import load_info, load_split, read_manifest

    assert load_info(out).name == "iceworld"
    back = G.spec_from_manifest(read_manifest(out))
    assert isinstance(back, G.IceSpec) and back.p_repeat == 0.9
    train = load_split(out, "train")
    s, a = train.states[:, :-1].reshape(-1, 10, 10), train.actions.reshape(-1)
    assert np.array_equal(I.transition(s, a), train.states[:, 1:].reshape(-1, 10, 10))
    info = env_info("iceworld", 10, 10)
    h = M.Hist(4, info.n_actions)
    ss = M.make_swap_set(load_split(out, "test_new"), back, h, info.n_actions)
    assert len(ss.action) > 0
    r = M.swap_probe(ss, M.exact_predictor(info), h)
    assert r["swap_acc"] == 1.0


def test_ice_spec_needs_the_habit_collector():
    with pytest.raises(ValueError):
        G.IceSpec()
