"""Exact-rule grid environments (plain Gymnasium; no torchwm dependency)."""

from types import ModuleType

from . import iceworld, pushworld
from .iceworld import IceWorldEnv
from .life import InteractiveLifeEnv
from .pushworld import PushWorldEnv

ENVS = {"life": InteractiveLifeEnv, "pushworld": PushWorldEnv, "iceworld": IceWorldEnv}

# Box worlds share cell codes, moves and rendering; their modules differ in ``transition``.
BOX_WORLDS = {"pushworld": pushworld, "iceworld": iceworld}


def rules(name: str) -> ModuleType:
    """The rule module (``transition`` and the shared cell codes) of a box world."""
    if name not in BOX_WORLDS:
        raise ValueError(f"{name!r} is not a box world; choose from {sorted(BOX_WORLDS)}.")
    return BOX_WORLDS[name]


def make(name: str, **kwargs):
    """Build a raw env by name: ``life``, ``pushworld`` or ``iceworld``."""
    key = name.split("/")[-1].strip().lower().replace("_", "-").replace("-", "")
    aliases = {"life": "life", "interactivelife": "life", "pushworld": "pushworld",
               "sokoban": "pushworld", "iceworld": "iceworld"}
    if key not in aliases:
        raise ValueError(f"Unknown env {name!r}; choose from {sorted(ENVS)}.")
    return ENVS[aliases[key]](**kwargs)


__all__ = ["InteractiveLifeEnv", "PushWorldEnv", "IceWorldEnv", "ENVS", "BOX_WORLDS", "rules", "make"]
