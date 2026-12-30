"""E3: Ice-world. Push-world's cells and moves, with boxes that slide.

The grid, cell codes, actions, rendering, rewards and goal are Push-world's
(see ``pushworld``). Only a push differs:

* into floor or a target: the agent moves one cell;
* into a box whose far side is floor or a target: the box slides in the push
  direction until the next cell is a wall, a box or the grid edge, and the
  agent steps into the cell the box left;
* anything else (wall, box against wall/box, off-grid): nothing changes.

Targets do not stop a sliding box. Whether a move walks, pushes or is blocked
still depends only on the local configuration ``(direction, under_agent, c1,
c2)``; where a pushed box stops depends on the whole row or column ahead.
"""

from __future__ import annotations

import numpy as np

from .pushworld import (  # noqa: F401  (re-exported: Ice-world shares Push-world's cells)
    ACTION_NAMES,
    AGENT,
    AGENT_T,
    ANY,
    BOX,
    BOX_T,
    CELL_NAMES,
    DEFAULT_SIZE,
    DIRS,
    DOWN,
    FLOOR,
    LEFT,
    PALETTE,
    RIGHT,
    TARGET,
    UP,
    WALL,
    PushWorldEnv,
    _gather,
    agent_positions,
    decode_image,
    encode_image,
    is_solved,
    local_config,
    sample_layout,
    step_reward,
    validate_state,
)


def transition(state: np.ndarray, action: np.ndarray | int) -> np.ndarray:
    """Exact batched Ice-world rule: ``(B, H, W), (B,) -> (B, H, W)``."""
    state = np.asarray(state, dtype=np.uint8)
    single = state.ndim == 2
    s = (state[None] if single else state).copy()
    b, h, w = s.shape
    a = np.broadcast_to(np.asarray(action, dtype=np.int64).reshape(-1), (b,))
    if np.any((a < 0) | (a > 3)):
        raise ValueError(f"Ice-world actions must be in [0, 3]; got {a}.")
    r0, c0 = agent_positions(s)
    dr, dc = DIRS[a, 0], DIRS[a, 1]
    t0 = s[np.arange(b), r0, c0]
    t1 = _gather(s, r0 + dr, c0 + dc)
    t2 = _gather(s, r0 + 2 * dr, c0 + 2 * dc)
    free = lambda t: (t == FLOOR) | (t == TARGET)  # noqa: E731

    walk = free(t1)
    push = ((t1 == BOX) | (t1 == BOX_T)) & free(t2)
    # A pushed box ends at the last free cell of the run ahead: k = 2, 3, ...
    stop = np.full(b, 2, np.int64)
    sliding = push.copy()
    for k in range(3, max(h, w) + 1):
        sliding &= free(_gather(s, r0 + k * dr, c0 + k * dc))
        stop[sliding] = k
    pidx = np.nonzero(push)[0]
    br, bc = r0[pidx] + stop[pidx] * dr[pidx], c0[pidx] + stop[pidx] * dc[pidx]
    s[pidx, br, bc] = np.where(s[pidx, br, bc] == TARGET, BOX_T, BOX)
    idx = np.nonzero(walk | push)[0]
    r1, c1 = r0[idx] + dr[idx], c0[idx] + dc[idx]
    on_target = (t1[idx] == TARGET) | (t1[idx] == BOX_T)
    s[idx, r1, c1] = np.where(on_target, AGENT_T, AGENT)
    s[idx, r0[idx], c0[idx]] = np.where(t0[idx] == AGENT_T, TARGET, FLOOR)
    return s[0] if single else s


class IceWorldEnv(PushWorldEnv):
    """Gymnasium env for E3: :class:`PushWorldEnv` with the Ice-world rule."""

    def step(self, action: int):
        if self.state is None:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Invalid action {action}.")
        prev = self.state
        self.state = transition(self.state, int(action))
        self.t += 1
        reward = float(step_reward(prev, self.state))
        solved = bool(is_solved(self.state))
        terminated = solved and self.terminate_on_solve
        truncated = (not terminated) and self.t >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, {"solved": solved}
