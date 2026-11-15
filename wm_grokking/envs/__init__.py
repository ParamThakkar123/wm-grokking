"""Exact-rule grid environments (plain Gymnasium; no torchwm dependency)."""

from .life import InteractiveLifeEnv
from .pushworld import PushWorldEnv

ENVS = {"life": InteractiveLifeEnv, "pushworld": PushWorldEnv}


def make(name: str, **kwargs):
    """Build a raw env by name: ``life`` or ``pushworld``."""
    key = name.split("/")[-1].strip().lower().replace("_", "-").replace("-", "")
    aliases = {"life": "life", "interactivelife": "life", "pushworld": "pushworld",
               "sokoban": "pushworld"}
    if key not in aliases:
        raise ValueError(f"Unknown env {name!r}; choose from {sorted(ENVS)}.")
    return ENVS[aliases[key]](**kwargs)


__all__ = ["InteractiveLifeEnv", "PushWorldEnv", "ENVS", "make"]
