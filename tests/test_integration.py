"""torchwm (simulusion) integration; skipped when simulusion is not importable."""

import numpy as np
import pytest

simulusion = pytest.importorskip("simulusion")

from wm_grokking.envs import life as L  # noqa: E402
from wm_grokking.envs import pushworld as P  # noqa: E402
from wm_grokking.integration import register  # noqa: E402


@pytest.mark.parametrize("env_id,mod,shape", [("life", L, (64, 64)), ("pushworld", P, (60, 60))])
def test_make_env_via_registry(env_id, mod, shape):
    register()
    env = simulusion.make_env(env_id, backend="wm-grokking", seed=0)
    obs = env.reset()
    assert obs["image"].shape == (3, *shape)
    # images are passed through at native size, so they still decode exactly
    grid = mod.decode_image(obs["image"].transpose(1, 2, 0), strict=True)
    assert grid.shape == env._env.state.shape and np.array_equal(grid, env._env.state)
    n = env.action_space.shape[0]
    a = -np.ones(n, np.float32)
    a[0] = 1.0
    obs, reward, done, info = env.step(a)
    assert info["executed_action"] == 0
