import numpy as np
import pytest

from wm_grokking.envs import life as L
from wm_grokking.envs.life import InteractiveLifeEnv

N = 16
NOOP = N * N


def empty():
    return np.zeros((N, N), np.uint8)


def test_blinker_oscillates():
    g = empty()
    g[5, 4:7] = 1
    g1 = L.transition(g, NOOP)
    v = empty()
    v[4:7, 5] = 1
    assert np.array_equal(g1, v)
    assert np.array_equal(L.transition(g1, NOOP), g)


@pytest.mark.parametrize(
    "cells",
    [
        [(4, 4), (4, 5), (5, 4), (5, 5)],  # block
        [(3, 4), (3, 5), (4, 3), (4, 6), (5, 4), (5, 5)],  # beehive
        [(3, 3), (3, 4), (4, 3), (4, 5), (5, 4)],  # boat
    ],
)
def test_still_lifes(cells):
    g = empty()
    for r, c in cells:
        g[r, c] = 1
    assert np.array_equal(L.transition(g, NOOP), g)


def test_still_life_across_the_wrap():
    g = empty()
    for r, c in [(0, 0), (0, N - 1), (N - 1, 0), (N - 1, N - 1)]:  # a block split over all corners
        g[r, c] = 1
    assert np.array_equal(L.transition(g, NOOP), g)


def test_glider_translates_and_wraps():
    g = empty()
    for r, c in [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]:
        g[r, c] = 1
    s = g
    for _ in range(4):
        s = L.transition(s, NOOP)
    assert np.array_equal(s, np.roll(g, (1, 1), axis=(0, 1)))
    s = g
    for _ in range(4 * N):  # all the way round the torus
        s = L.transition(s, NOOP)
    assert np.array_equal(s, g)


def test_action_flips_before_rule():
    g = empty()
    g[5, 4] = g[5, 6] = 1  # two isolated cells die
    assert L.transition(g, NOOP).sum() == 0
    out = L.transition(g, 5 * N + 5)  # flipping (5,5) on makes a blinker
    assert out[4:7, 5].tolist() == [1, 1, 1] and out.sum() == 3
    # flipping a live cell turns it off
    assert L.apply_action(g, 5 * N + 4)[5, 4] == 0


def test_rule_lut_matches_grid_rule():
    rng = np.random.default_rng(0)
    G = (rng.random((32, N, N)) < 0.35).astype(np.uint8)
    lut = np.array([L.rule_on_code(c) for c in range(512)])
    assert np.array_equal(lut[L.window_codes(G)], L.life_rule(G))
    assert np.array_equal(L.window_codes_k(G, 3).astype(np.uint16), L.window_codes(G))


def test_d4_orbits_partition_codes():
    orbits = {L.d4_orbit(c) for c in range(512)}
    assert sum(len(o) for o in orbits) == 512
    assert len(orbits) == 102
    # the rule is symmetric, so it is constant on each orbit
    for o in orbits:
        assert len({L.rule_on_code(c) for c in o}) == 1


def test_batched_rule_equals_env_step():
    env = InteractiveLifeEnv()
    rng = np.random.default_rng(1)
    obs, _ = env.reset(seed=3)
    states, actions = [obs["grid"]], []
    trunc = term = False
    for _ in range(32):
        a = int(rng.integers(NOOP + 1))
        obs, _, term, trunc, _ = env.step(a)
        states.append(obs["grid"])
        actions.append(a)
    S, A = np.stack(states), np.array(actions)
    assert trunc and not term
    assert np.array_equal(L.transition(S[:-1], A), S[1:])


def test_determinism_and_options():
    a, b = InteractiveLifeEnv(), InteractiveLifeEnv()
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    assert np.array_equal(oa["grid"], ob["grid"])
    for act in [0, 17, NOOP, 200]:
        assert np.array_equal(a.step(act)[0]["grid"], b.step(act)[0]["grid"])
    l1, _ = a.reset(seed=1, options={"layout_seed": 42})
    l2, _ = b.reset(seed=2, options={"layout_seed": 42})
    assert np.array_equal(l1["grid"], l2["grid"])  # independent of the env seed
    init = empty()
    init[0, 0] = 1
    o, _ = a.reset(options={"init_state": init})
    assert np.array_equal(o["grid"], init)


def test_image_decode_round_trip():
    env = InteractiveLifeEnv()
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        img = env.render()
        assert img.shape == (64, 64, 3) and img.dtype == np.uint8
        assert np.array_equal(obs["image"], img)
        assert np.array_equal(env.decode_image(img, strict=True), obs["grid"])
        obs, *_ = env.step(env.action_space.sample())
    rng = np.random.default_rng(0)
    G = (rng.random((10, N, N)) < 0.5).astype(np.uint8)
    assert np.array_equal(L.decode_image(L.encode_image(G), strict=True), G)


def test_strict_decode_rejects_non_block_images():
    img = L.encode_image(empty())
    img[1, 1] = 255  # one off-block pixel
    with pytest.raises(ValueError):
        L.decode_image(img, strict=True)


def test_invalid_action_raises():
    env = InteractiveLifeEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(NOOP + 1)


def test_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(InteractiveLifeEnv())
