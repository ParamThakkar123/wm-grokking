"""Plug the environments into torchwm (``simulusion``) without changing it.

    from wm_grokking.integration import register
    register()                                   # once, from research code
    env = simulusion.make_env("life", backend="wm-grokking")   # GymImageEnv

For Dreamer baselines pass a raw env as ``env_instance``; Dreamer wraps it in
``GymImageEnv`` itself. ``GymImageEnv`` bilinearly resizes frames to ``size``,
so we default ``size`` to the env's native image size to keep images exact
(Life 16x16 @ 4px = 64x64; Push-world 10x10 @ 6px = 60x60).
"""

from __future__ import annotations

from typing import Any

from wm_grokking.envs import make as make_raw_env

BACKEND = "wm-grokking"

_WRAPPER_KEYS = ("seed", "size", "render_mode", "include_state")


def make_simulusion_env(env_id: str, **kwargs: Any) -> Any:
    """Factory for ``simulusion.make_env(env_id, backend="wm-grokking", ...)``.

    Wrapper options (``seed``, ``size``, ``include_state``) go to
    ``GymImageEnv``; everything else goes to the raw env constructor.
    """
    from simulusion.envs.gym_env import GymImageEnv

    wrap_kw = {k: kwargs.pop(k) for k in _WRAPPER_KEYS if k in kwargs}
    wrap_kw.pop("render_mode", None)
    raw = make_raw_env(env_id, render_mode="rgb_array", **kwargs)
    img_shape = raw.observation_space["image"].shape
    wrap_kw.setdefault("size", (img_shape[0], img_shape[1]))
    return GymImageEnv(raw, **wrap_kw)


def register(override: bool = True) -> None:
    """Register the ``wm-grokking`` env backend with simulusion's registry."""
    from simulusion.registry import register_env_backend

    register_env_backend(
        BACKEND,
        factory_path="wm_grokking.integration:make_simulusion_env",
        description="Exact-rule grid worlds: Interactive Life, Push-world (wm-grokking)",
        aliases=("wm_grokking",),
        override=override,
    )
