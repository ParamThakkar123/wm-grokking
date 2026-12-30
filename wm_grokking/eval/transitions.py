"""Box-world transition classes, from the local configuration ahead of the agent.

    walk          floor or target ahead: the agent moves
    push          box ahead with floor or target behind it: box and agent move
                  (in Ice-world the box slides on)
    blocked_wall  wall or the grid edge ahead: nothing changes
    blocked_box   box ahead with no free cell behind it: nothing changes
    invalid       the grid does not have exactly one agent (an imagined grid
                  that is no real state); it has no legal move, so its true
                  next state is itself
"""

from __future__ import annotations

import numpy as np

from wm_grokking.envs import pushworld as P
from wm_grokking.envs import rules

CLASSES = ("walk", "push", "blocked_wall", "blocked_box", "invalid")
WALK, PUSH, BLOCKED_WALL, BLOCKED_BOX, INVALID = range(len(CLASSES))


def valid(s: np.ndarray) -> np.ndarray:
    """(N,) True where the grid has exactly one agent and only known cell codes."""
    agents = ((s == P.AGENT) | (s == P.AGENT_T)).sum((1, 2))
    return (agents == 1) & (s.max((1, 2), initial=0) <= P.AGENT_T)


def classify(s: np.ndarray, a: np.ndarray) -> np.ndarray:
    """(N, H, W) grids and (N,) actions -> (N,) int8 index into CLASSES."""
    s = np.asarray(s, dtype=np.uint8)
    a = np.asarray(a, dtype=np.int64).reshape(-1)
    out = np.full(len(s), INVALID, np.int8)
    if not len(s):
        return out
    cfg = P.local_config(s, a)
    c1, c2 = cfg[:, 2], cfg[:, 3]
    box = (c1 == P.BOX) | (c1 == P.BOX_T)
    free2 = (c2 == P.FLOOR) | (c2 == P.TARGET)
    cls = np.select([(c1 == P.FLOOR) | (c1 == P.TARGET), box & free2, box, c1 == P.WALL],
                    [WALK, PUSH, BLOCKED_BOX, BLOCKED_WALL], INVALID)
    ok = valid(s)
    out[ok] = cls[ok]
    return out


def true_next(s: np.ndarray, a: np.ndarray, env: str, cls: np.ndarray | None = None) -> np.ndarray:
    """The exact rule of box world ``env``; invalid grids map to themselves."""
    s = np.asarray(s, dtype=np.uint8)
    a = np.asarray(a, dtype=np.int64).reshape(-1)
    cls = classify(s, a) if cls is None else cls
    out = s.copy()
    ok = cls != INVALID
    if ok.any():
        out[ok] = rules(env).transition(s[ok], a[ok])
    return out
