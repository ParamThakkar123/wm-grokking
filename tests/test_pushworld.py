import numpy as np
import pytest

from wm_grokking.envs import pushworld as P
from wm_grokking.envs.pushworld import PushWorldEnv


def lvl(*rows):
    return P.parse_level(list(rows))


def after(grid, action):
    return P.format_level(P.transition(grid, action)).splitlines()


def test_walk_onto_target_and_off_again():
    g = lvl("#####", "#@. #", "#$  #", "#####")
    assert after(g, P.RIGHT)[1] == "# + #"
    g1 = P.transition(g, P.RIGHT)
    assert after(g1, P.RIGHT)[1] == "# .@#"  # target is left behind
    assert after(g1, P.LEFT)[1] == "#@. #"


def test_walls_block():
    g = lvl("#####", "#@$.#", "#####")
    for a in (P.UP, P.DOWN, P.LEFT):
        assert np.array_equal(P.transition(g, a), g)


def test_push_box_onto_target_and_off():
    g = lvl("######", "#@$. #", "######")
    g1 = P.transition(g, P.RIGHT)
    assert P.format_level(g1).splitlines()[1] == "# @* #"
    assert P.is_solved(g1)
    g2 = P.transition(g1, P.RIGHT)
    assert P.format_level(g2).splitlines()[1] == "#  +$#"
    assert not P.is_solved(g2)


def test_push_from_target_and_vertical():
    g = lvl("####", "# .#", "# *#", "#$+#", "#$ #", "####")
    # agent on a target pushes a box-on-target up onto another target
    assert P.format_level(P.transition(g, P.UP)).splitlines()[1:4] == ["# *#", "# +#", "#$.#"]


def test_box_blocked_by_box_or_wall():
    g = lvl("#####", "#@$$#", "#..##", "#####")
    assert np.array_equal(P.transition(g, P.RIGHT), g)
    g = lvl("####", "#@$#", "#. #", "####")
    assert np.array_equal(P.transition(g, P.RIGHT), g)


def test_off_grid_counts_as_wall():
    g = np.array([[P.AGENT, P.FLOOR], [P.BOX, P.TARGET]], np.uint8)
    assert np.array_equal(P.transition(g, P.UP), g)
    assert np.array_equal(P.transition(g, P.LEFT), g)
    assert np.array_equal(P.transition(g, P.DOWN), g)  # box can't leave the grid


def test_local_config():
    g = lvl("######", "#@$. #", "######")
    assert P.local_config(g, P.RIGHT)[0].tolist() == [P.RIGHT, P.FLOOR, P.BOX, P.TARGET]
    assert P.local_config(g, P.UP)[0].tolist() == [P.UP, P.FLOOR, P.WALL, P.ANY]


def test_transition_is_a_function_of_local_config():
    """Same local config => same change in the 3-cell line, whatever else is in the grid."""
    rng = np.random.default_rng(0)
    seen: dict[tuple, tuple] = {}
    for _ in range(300):
        g = P.sample_layout(rng)
        for a in range(4):
            cfg = tuple(P.local_config(g, a)[0].tolist())
            r, c = np.argwhere((g == P.AGENT) | (g == P.AGENT_T))[0]
            dr, dc = P.DIRS[a]
            nxt = P.transition(g, a)
            line = []
            for j in range(3):
                rr, cc = r + j * dr, c + j * dc
                inside = 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]
                line.append(int(nxt[rr, cc]) if inside else -9)
            changed = np.argwhere(nxt != g)
            for rr, cc in changed:  # nothing outside the line changes
                assert any((rr, cc) == (r + j * dr, c + j * dc) for j in range(3))
            if cfg[3] == P.ANY:
                line[2] = -1
            assert seen.setdefault(cfg, tuple(line)) == tuple(line)


def test_batched_rule_equals_env_step():
    env = PushWorldEnv(terminate_on_solve=False)
    rng = np.random.default_rng(0)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        states, actions = [obs["grid"]], []
        for _ in range(32):
            a = int(rng.integers(4))
            obs, *_ = env.step(a)
            states.append(obs["grid"])
            actions.append(a)
        S, A = np.stack(states), np.array(actions)
        assert np.array_equal(P.transition(S[:-1], A), S[1:])
        for s in S:
            P.validate_state(s)


def test_rewards_and_termination():
    g = lvl("######", "#@$. #", "######")
    env = PushWorldEnv(size=(3, 6))
    env.reset(options={"init_state": g})
    _, r, term, _, info = env.step(P.RIGHT)
    assert r == pytest.approx(-0.1 + 1 + 10) and term and info["solved"]

    env2 = PushWorldEnv(size=(3, 6), terminate_on_solve=False)
    env2.reset(options={"init_state": g})
    env2.step(P.RIGHT)
    _, r, term, _, _ = env2.step(P.LEFT)  # still solved: no second +10
    assert r == pytest.approx(-0.1) and not term


def test_layouts_valid_and_seeded():
    env = PushWorldEnv()
    for k in range(30):
        o1, _ = env.reset(options={"layout_seed": k})
        P.validate_state(o1["grid"])
        o2, _ = env.reset(seed=999, options={"layout_seed": k})
        assert np.array_equal(o1["grid"], o2["grid"])


def test_image_decode_round_trip():
    env = PushWorldEnv()
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        img = env.render()
        assert img.shape == (60, 60, 3)
        assert np.array_equal(env.decode_image(img, strict=True), obs["grid"])
        obs, *_ = env.step(env.action_space.sample())
    every_code = np.arange(7, dtype=np.uint8).reshape(1, 7)
    assert np.array_equal(P.decode_image(P.encode_image(every_code), strict=True), every_code)


def test_boxoban_file_parsing(tmp_path):
    a = ["#####", "#@$.#", "#####"]
    b = ["#####", "#+*$#", "#####"]
    f = tmp_path / "000.txt"
    f.write_text("; 0\n" + "\n".join(a) + "\n\n; 1\n" + "\n".join(b) + "\n")
    levels = P.load_boxoban_levels(tmp_path)
    assert [P.format_level(x) for x in levels] == ["\n".join(a), "\n".join(b)]


def test_invalid_states_rejected():
    with pytest.raises(ValueError):
        lvl("#####", "#@$ #", "#####")  # box without target
    with pytest.raises(ValueError):
        lvl("#####", "#  .#", "#$  #", "#####")  # no agent


def test_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(PushWorldEnv())


# --------------------------------------------------------------------------
# Box-to-target steering of the data-generation policy
# --------------------------------------------------------------------------

def test_steering_pushes_when_behind_box():
    from wm_grokking.data.generate import PushSpec

    g = lvl("#######", "#@$  .#", "#######")
    assert PushSpec()._steer(g) == [P.RIGHT]


def test_steering_walks_round_to_the_pushing_side():
    from wm_grokking.data.generate import PushSpec

    # box must go left to the target; the agent is on its left and must walk round
    g = lvl("#######", "#.@$  #", "#     #", "#######")
    spec = PushSpec()
    s = g
    for _ in range(12):
        s = P.transition(s, spec._steer(s)[0])
        if P.is_solved(s):
            break
    assert P.is_solved(s)


def test_steering_raises_box_onto_target_rate():
    from wm_grokking.data import generate as G

    rng = np.random.default_rng(0)
    lay = G.PushSpec().sample_layouts(rng, 64)

    def onto(p_goal):
        spec = G.PushSpec(p_goal=p_goal)
        r, _ = spec.rollout(lay, np.random.default_rng(1))
        return spec.data_stats(r, spec.local_keys(r))["box_onto_target_steps"]

    assert onto(0.7) > 2 * onto(0.0)
