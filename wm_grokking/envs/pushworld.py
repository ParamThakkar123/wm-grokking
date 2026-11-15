"""E2: Push-world (standard Sokoban rules).

The state is a single integer grid of cell codes (see ``FLOOR`` ... ``AGENT_T``).
Actions 0..3 move the agent up, down, left, right:

* into floor or a target: the agent moves;
* into a box (on floor or target) whose far side is floor or a target: the box
  is pushed one cell and the agent follows;
* anything else (wall, box against wall/box, off-grid): nothing changes.

Each transition depends only on the *local configuration*
``(direction, under_agent, c1, c2)`` -- what the agent stands on and the two
cells ahead of it (``c2`` only matters when ``c1`` holds a box, otherwise it
is recorded as ``ANY``). The rule-probe split holds out some of these.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import gymnasium as gym
import numpy as np

from ._render import decode_grid, render_grid

FLOOR, WALL, TARGET, BOX, BOX_T, AGENT, AGENT_T = range(7)
CELL_NAMES = ["floor", "wall", "target", "box", "box_on_target", "agent", "agent_on_target"]
UP, DOWN, LEFT, RIGHT = range(4)
ACTION_NAMES = ["up", "down", "left", "right"]
DIRS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)
ANY = -1  # c2 placeholder when c1 is not a box

PALETTE = np.array(
    [
        [0, 0, 0],  # floor
        [128, 128, 128],  # wall
        [0, 160, 0],  # target
        [200, 120, 0],  # box
        [255, 220, 0],  # box on target
        [0, 90, 255],  # agent
        [0, 230, 255],  # agent on target
    ],
    dtype=np.uint8,
)

DEFAULT_SIZE = (10, 10)  # Boxoban's level size

# Boxoban / standard Sokoban text characters.
_CHARS = {"#": WALL, " ": FLOOR, ".": TARGET, "$": BOX, "*": BOX_T, "@": AGENT, "+": AGENT_T}
_INV_CHARS = {v: k for k, v in _CHARS.items()}


# --------------------------------------------------------------------------
# Exact rule
# --------------------------------------------------------------------------


def agent_positions(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row/col of the (single) agent in each ``(B, H, W)`` grid."""
    b, h, w = state.shape
    flat = state.reshape(b, h * w)
    is_agent = (flat == AGENT) | (flat == AGENT_T)
    pos = is_agent.argmax(1)
    return pos // w, pos % w


def _gather(state: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Cell codes at (r, c) per batch element; off-grid reads as WALL."""
    b, h, w = state.shape
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    vals = state[np.arange(b), np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)]
    return np.where(inside, vals, WALL).astype(state.dtype)


def local_config(state: np.ndarray, action: np.ndarray | int) -> np.ndarray:
    """``(B, 4)`` array of ``(direction, under_agent, c1, c2)`` per element."""
    state = np.asarray(state, dtype=np.uint8)
    s = state[None] if state.ndim == 2 else state
    b = s.shape[0]
    a = np.broadcast_to(np.asarray(action, dtype=np.int64).reshape(-1), (b,))
    r, c = agent_positions(s)
    dr, dc = DIRS[a, 0], DIRS[a, 1]
    t0 = s[np.arange(b), r, c]
    t1 = _gather(s, r + dr, c + dc).astype(np.int64)
    t2 = _gather(s, r + 2 * dr, c + 2 * dc).astype(np.int64)
    under = np.where(t0 == AGENT_T, TARGET, FLOOR)
    c2 = np.where((t1 == BOX) | (t1 == BOX_T), t2, ANY)
    return np.stack([a, under, t1, c2], axis=1)


def transition(state: np.ndarray, action: np.ndarray | int) -> np.ndarray:
    """Exact batched Sokoban rule: ``(B, H, W), (B,) -> (B, H, W)``."""
    state = np.asarray(state, dtype=np.uint8)
    single = state.ndim == 2
    s = (state[None] if single else state).copy()
    b = s.shape[0]
    a = np.broadcast_to(np.asarray(action, dtype=np.int64).reshape(-1), (b,))
    if np.any((a < 0) | (a > 3)):
        raise ValueError(f"Push-world actions must be in [0, 3]; got {a}.")
    r0, c0 = agent_positions(s)
    dr, dc = DIRS[a, 0], DIRS[a, 1]
    r1, c1, r2, c2 = r0 + dr, c0 + dc, r0 + 2 * dr, c0 + 2 * dc
    t0 = s[np.arange(b), r0, c0]
    t1 = _gather(s, r1, c1)
    t2 = _gather(s, r2, c2)

    walk = (t1 == FLOOR) | (t1 == TARGET)
    push = ((t1 == BOX) | (t1 == BOX_T)) & ((t2 == FLOOR) | (t2 == TARGET))
    move = walk | push
    idx = np.nonzero(move)[0]
    # Order matters: write the far cell first, then the agent's new and old cells.
    pidx = np.nonzero(push)[0]
    s[pidx, r2[pidx], c2[pidx]] = np.where(t2[pidx] == TARGET, BOX_T, BOX)
    on_target = (t1[idx] == TARGET) | (t1[idx] == BOX_T)
    s[idx, r1[idx], c1[idx]] = np.where(on_target, AGENT_T, AGENT)
    s[idx, r0[idx], c0[idx]] = np.where(t0[idx] == AGENT_T, TARGET, FLOOR)
    return s[0] if single else s


def is_solved(state: np.ndarray) -> np.ndarray:
    """True where no box is off-target (and at least one box exists)."""
    s = np.asarray(state)
    axes = (-2, -1)
    return ~np.any(s == BOX, axis=axes) & np.any(s == BOX_T, axis=axes)


def step_reward(prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """gym-sokoban reward: -0.1 per step, +/-1 per box on/off a target,
    +10 on the step that solves the level."""
    prev, nxt = np.asarray(prev), np.asarray(nxt)
    axes = (-2, -1)
    delta = (nxt == BOX_T).sum(axes) - (prev == BOX_T).sum(axes)
    newly = is_solved(nxt) & ~is_solved(prev)
    return (-0.1 + delta + 10.0 * newly).astype(np.float32)


def validate_state(state: np.ndarray) -> None:
    s = np.asarray(state)
    if s.ndim != 2:
        raise ValueError("Expected a single (H, W) grid.")
    if s.min() < 0 or s.max() > AGENT_T:
        raise ValueError("Cell codes must be in [0, 6].")
    n_agents = int(((s == AGENT) | (s == AGENT_T)).sum())
    if n_agents != 1:
        raise ValueError(f"Expected exactly one agent, found {n_agents}.")
    n_box = int(((s == BOX) | (s == BOX_T)).sum())
    n_tgt = int(((s == TARGET) | (s == BOX_T) | (s == AGENT_T)).sum())
    if n_box != n_tgt:
        raise ValueError(f"{n_box} boxes but {n_tgt} targets.")


# --------------------------------------------------------------------------
# Layouts
# --------------------------------------------------------------------------


def _largest_component(free: np.ndarray) -> np.ndarray:
    h, w = free.shape
    seen = np.zeros_like(free, dtype=bool)
    best: list[tuple[int, int]] = []
    for sr in range(h):
        for sc in range(w):
            if not free[sr, sc] or seen[sr, sc]:
                continue
            comp, stack = [], [(sr, sc)]
            seen[sr, sc] = True
            while stack:
                r, c = stack.pop()
                comp.append((r, c))
                for dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and free[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        stack.append((nr, nc))
            if len(comp) > len(best):
                best = comp
    mask = np.zeros_like(free, dtype=bool)
    for r, c in best:
        mask[r, c] = True
    return mask


def sample_layout(
    rng: np.random.Generator,
    size: tuple[int, int] = DEFAULT_SIZE,
    n_boxes: int = 2,
    wall_density: float = 0.12,
) -> np.ndarray:
    """Random walled room: interior walls, one connected floor region,
    ``n_boxes`` boxes and as many targets, and the agent. Not guaranteed
    solvable -- the world model only needs valid dynamics."""
    h, w = size
    need = 2 * n_boxes + 1
    for _ in range(1000):
        grid = np.full((h, w), WALL, dtype=np.uint8)
        interior = rng.random((h - 2, w - 2)) >= wall_density
        grid[1:-1, 1:-1] = np.where(interior, FLOOR, WALL)
        free = _largest_component(grid == FLOOR)
        if free.sum() < need + 2:
            continue
        grid[(grid == FLOOR) & ~free] = WALL
        cells = np.argwhere(free)
        # Prefer box cells that are not dead corners, so pushes actually happen.
        def open_sides(rc: np.ndarray) -> tuple[bool, bool]:
            r, c = rc
            vert = grid[r - 1, c] != WALL and grid[r + 1, c] != WALL
            horiz = grid[r, c - 1] != WALL and grid[r, c + 1] != WALL
            return vert, horiz

        pushable = np.array([any(open_sides(rc)) for rc in cells])
        if pushable.sum() < n_boxes:
            continue
        box_cells = cells[rng.choice(np.nonzero(pushable)[0], n_boxes, replace=False)]
        tgt_cells = cells[rng.choice(len(cells), n_boxes, replace=False)]
        for r, c in tgt_cells:
            grid[r, c] = TARGET
        for r, c in box_cells:
            grid[r, c] = BOX_T if grid[r, c] == TARGET else BOX
        empty = np.argwhere((grid == FLOOR) | (grid == TARGET))
        if len(empty) == 0:
            continue
        ar, ac = empty[rng.integers(len(empty))]
        grid[ar, ac] = AGENT_T if grid[ar, ac] == TARGET else AGENT
        return grid
    raise RuntimeError("Could not sample a push-world layout; lower wall_density.")


def parse_level(lines: Sequence[str]) -> np.ndarray:
    """Parse one Sokoban/Boxoban text level ('#', ' ', '.', '$', '*', '@', '+')."""
    rows = [line.rstrip("\n") for line in lines if line.strip("\n")]
    w = max(len(r) for r in rows)
    grid = np.full((len(rows), w), WALL, dtype=np.uint8)
    for i, row in enumerate(rows):
        for j, ch in enumerate(row):
            if ch not in _CHARS:
                raise ValueError(f"Unknown level character {ch!r}.")
            grid[i, j] = _CHARS[ch]
    validate_state(grid)
    return grid


def format_level(grid: np.ndarray) -> str:
    return "\n".join("".join(_INV_CHARS[int(v)] for v in row) for row in grid)


def load_boxoban_levels(paths: str | Path | Iterable[str | Path]) -> list[np.ndarray]:
    """Load levels from Boxoban ``.txt`` files (``; <id>`` headers between levels)."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        paths = sorted(p.glob("*.txt")) if p.is_dir() else [p]
    levels: list[np.ndarray] = []
    for path in paths:
        block: list[str] = []
        for line in Path(path).read_text().splitlines() + [";"]:
            if line.startswith(";"):
                if block:
                    levels.append(parse_level(block))
                block = []
            elif line.strip():
                block.append(line)
    return levels


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def encode_image(grid: np.ndarray, cell_px: int = 6) -> np.ndarray:
    return render_grid(grid, PALETTE, cell_px)


def decode_image(image: np.ndarray, cell_px: int = 6, strict: bool = False) -> np.ndarray:
    """Exact inverse of :meth:`PushWorldEnv.render`."""
    return decode_grid(image, PALETTE, cell_px, strict=strict)


# --------------------------------------------------------------------------
# Gymnasium env
# --------------------------------------------------------------------------


class PushWorldEnv(gym.Env):
    """Gymnasium env for E2. Observations are ``{"image", "grid"}``.

    Rewards follow gym-sokoban: -0.1 per step, +1 for a box onto a target,
    -1 for a box off one, +10 on solving. ``terminate_on_solve=False`` keeps
    the episode going after a solve (used for fixed-length world-model data).

    ``reset`` options:
        init_state: an ``(H, W)`` grid of cell codes.
        layout_seed: seed for a random layout (independent of ``seed``).
        level_index: index into ``levels`` (e.g. loaded Boxoban levels).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        size: int | tuple[int, int] = DEFAULT_SIZE,
        n_boxes: int = 2,
        wall_density: float = 0.12,
        max_steps: int = 32,
        cell_px: int = 6,
        terminate_on_solve: bool = True,
        levels: Sequence[np.ndarray] | None = None,
        render_mode: str | None = "rgb_array",
    ) -> None:
        self.size: tuple[int, int] = (
            (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        )
        self.n_boxes = int(n_boxes)
        self.wall_density = float(wall_density)
        self.max_steps = int(max_steps)
        self.cell_px = int(cell_px)
        self.terminate_on_solve = bool(terminate_on_solve)
        self.levels = list(levels) if levels is not None else None
        self.render_mode = render_mode
        h, w = self.size
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (h * cell_px, w * cell_px, 3), np.uint8),
                "grid": gym.spaces.Box(0, AGENT_T, (h, w), np.uint8),
            }
        )
        self.state: np.ndarray | None = None
        self.t = 0

    def _obs(self) -> dict[str, np.ndarray]:
        assert self.state is not None
        return {"image": self.render(), "grid": self.state.copy()}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        if options.get("init_state") is not None:
            state = np.asarray(options["init_state"], dtype=np.uint8)
        elif options.get("level_index") is not None:
            if not self.levels:
                raise ValueError("level_index given but the env has no levels.")
            state = self.levels[int(options["level_index"])]
        elif options.get("layout_seed") is not None:
            rng = np.random.default_rng(int(options["layout_seed"]))
            state = sample_layout(rng, self.size, self.n_boxes, self.wall_density)
        elif self.levels:
            state = self.levels[int(self.np_random.integers(len(self.levels)))]
        else:
            state = sample_layout(self.np_random, self.size, self.n_boxes, self.wall_density)
        validate_state(state)
        if state.shape != self.size:
            raise ValueError(f"Layout shape {state.shape} != env size {self.size}.")
        self.state = np.array(state, dtype=np.uint8)
        self.t = 0
        return self._obs(), {"solved": bool(is_solved(self.state))}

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

    def render(self, mode: str | None = None) -> np.ndarray:
        mode = mode or self.render_mode or "rgb_array"
        if mode != "rgb_array":
            raise NotImplementedError(f"Unsupported render mode {mode!r}.")
        if self.state is None:
            raise RuntimeError("Call reset() before render().")
        return encode_image(self.state, self.cell_px)

    def decode_image(self, image: np.ndarray, strict: bool = False) -> np.ndarray:
        return decode_image(image, self.cell_px, strict=strict)
