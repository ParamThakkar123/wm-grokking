"""E1: Interactive Life.

Conway's Game of Life on a wrapping (toroidal) grid, made action-conditioned:
each step the agent flips one cell (actions ``0 .. H*W-1``, row-major) or does
nothing (action ``H*W``), then the B3/S23 rule runs on the whole grid.

    next = life(flip(state, action))

Everything the transition depends on is the 3x3 neighbourhood of each cell
in the *post-flip* grid, which is what the rule-probe split holds out.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from ._render import decode_grid, render_grid

DEFAULT_SIZE = 16
PALETTE = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)  # dead, alive

# 3x3 window offsets in row-major order; bit k of a window code is the cell at
# OFFSETS[k]. The centre cell is bit 4.
OFFSETS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
CENTRE_BIT = 4


def noop_action(size: int | tuple[int, int] = DEFAULT_SIZE) -> int:
    h, w = (size, size) if isinstance(size, int) else size
    return h * w


def life_rule(grid: np.ndarray) -> np.ndarray:
    """One B3/S23 step on ``(..., H, W)`` 0/1 grids with wrap-around."""
    g = np.asarray(grid, dtype=np.uint8)
    n = np.zeros(g.shape, dtype=np.uint8)
    for dr, dc in OFFSETS:
        if dr or dc:
            n += np.roll(g, (dr, dc), axis=(-2, -1))
    return ((n == 3) | ((g == 1) & (n == 2))).astype(np.uint8)


def apply_action(state: np.ndarray, action: np.ndarray | int) -> np.ndarray:
    """Flip the chosen cell of each grid (``action == H*W`` is a no-op)."""
    state = np.asarray(state, dtype=np.uint8)
    single = state.ndim == 2
    s = state[None] if single else state
    b, h, w = s.shape
    a = np.broadcast_to(np.asarray(action, dtype=np.int64).reshape(-1), (b,))
    if np.any((a < 0) | (a > h * w)):
        raise ValueError(f"Life actions must be in [0, {h * w}]; got {a}.")
    flat = s.reshape(b, h * w).copy()
    act = a < h * w
    rows = np.nonzero(act)[0]
    flat[rows, a[act]] ^= 1
    out = flat.reshape(b, h, w)
    return out[0] if single else out


def transition(state: np.ndarray, action: np.ndarray | int) -> np.ndarray:
    """Exact batched rule: ``(B, H, W), (B,) -> (B, H, W)`` (or unbatched)."""
    return life_rule(apply_action(state, action))


def window_codes(grid: np.ndarray) -> np.ndarray:
    """9-bit code of every cell's wrapped 3x3 neighbourhood, ``(..., H, W)``."""
    g = np.asarray(grid, dtype=np.uint16)
    code = np.zeros(g.shape, dtype=np.uint16)
    for k, (dr, dc) in enumerate(OFFSETS):
        # roll by (-dr, -dc) puts cell (i+dr, j+dc) at (i, j)
        code |= np.roll(g, (-dr, -dc), axis=(-2, -1)) << k
    return code


def window_codes_k(grid: np.ndarray, k: int) -> np.ndarray:
    """Code of every cell's wrapped ``k x k`` neighbourhood (k odd, k <= 7).

    Bit ``i * k + j`` is the cell at offset ``(i - k//2, j - k//2)``; for
    ``k == 3`` this equals :func:`window_codes`.
    """
    if k % 2 == 0 or k > 7:
        raise ValueError("k must be odd and at most 7.")
    g = np.asarray(grid, dtype=np.uint64)
    code = np.zeros(g.shape, dtype=np.uint64)
    r = k // 2
    for i in range(k):
        for j in range(k):
            shifted = np.roll(g, (-(i - r), -(j - r)), axis=(-2, -1))
            code |= shifted << np.uint64(i * k + j)
    return code


def code_to_patch(code: int) -> np.ndarray:
    return np.array([(code >> k) & 1 for k in range(9)], dtype=np.uint8).reshape(3, 3)


def patch_to_code(patch: np.ndarray) -> int:
    bits = np.asarray(patch, dtype=np.int64).reshape(9)
    return int((bits << np.arange(9)).sum())


def rule_on_code(code: int) -> int:
    """Next value of the centre cell for a 3x3 window code."""
    centre = (code >> CENTRE_BIT) & 1
    n = bin(code).count("1") - centre
    return int(n == 3 or (centre == 1 and n == 2))


def d4_orbit(code: int) -> frozenset[int]:
    """All codes reachable from ``code`` by rotations and reflections."""
    p = code_to_patch(code)
    out = set()
    for k in range(4):
        r = np.rot90(p, k)
        out.add(patch_to_code(r))
        out.add(patch_to_code(r[:, ::-1]))
    return frozenset(out)


def sample_layout(
    rng: np.random.Generator, size: tuple[int, int], density: float
) -> np.ndarray:
    return (rng.random(size) < density).astype(np.uint8)


def decode_image(image: np.ndarray, cell_px: int = 4, strict: bool = False) -> np.ndarray:
    """Exact inverse of :meth:`InteractiveLifeEnv.render`."""
    return decode_grid(image, PALETTE, cell_px, strict=strict)


def encode_image(grid: np.ndarray, cell_px: int = 4) -> np.ndarray:
    return render_grid(grid, PALETTE, cell_px)


class InteractiveLifeEnv(gym.Env):
    """Gymnasium env for E1. Observations are ``{"image", "grid"}``.

    ``reset`` options:
        init_state: an ``(H, W)`` 0/1 grid to start from.
        layout_seed: seed for the random initial soup (independent of ``seed``).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        size: int | tuple[int, int] = DEFAULT_SIZE,
        density: float = 0.3,
        max_steps: int = 32,
        cell_px: int = 4,
        render_mode: str | None = "rgb_array",
    ) -> None:
        self.size: tuple[int, int] = (
            (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        )
        self.density = float(density)
        self.max_steps = int(max_steps)
        self.cell_px = int(cell_px)
        self.render_mode = render_mode
        h, w = self.size
        self.noop = h * w
        self.action_space = gym.spaces.Discrete(h * w + 1)
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (h * cell_px, w * cell_px, 3), np.uint8),
                "grid": gym.spaces.Box(0, 1, (h, w), np.uint8),
            }
        )
        self.state: np.ndarray | None = None
        self.t = 0

    def _obs(self) -> dict[str, np.ndarray]:
        assert self.state is not None
        return {"image": self.render(), "grid": self.state.copy()}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if options.get("init_state") is not None:
            state = np.asarray(options["init_state"], dtype=np.uint8)
            if state.shape != self.size or state.max(initial=0) > 1:
                raise ValueError(f"init_state must be a 0/1 grid of shape {self.size}.")
        elif options.get("layout_seed") is not None:
            rng = np.random.default_rng(int(options["layout_seed"]))
            state = sample_layout(rng, self.size, self.density)
        else:
            state = sample_layout(self.np_random, self.size, self.density)
        self.state = state.copy()
        self.t = 0
        return self._obs(), {"alive": int(self.state.sum())}

    def step(self, action: int):
        if self.state is None:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Invalid action {action}.")
        self.state = transition(self.state, int(action))
        self.t += 1
        truncated = self.t >= self.max_steps
        return self._obs(), 0.0, False, truncated, {"alive": int(self.state.sum())}

    def render(self, mode: str | None = None) -> np.ndarray:
        mode = mode or self.render_mode or "rgb_array"
        if mode != "rgb_array":
            raise NotImplementedError(f"Unsupported render mode {mode!r}.")
        if self.state is None:
            raise RuntimeError("Call reset() before render().")
        return encode_image(self.state, self.cell_px)

    def decode_image(self, image: np.ndarray, strict: bool = False) -> np.ndarray:
        return decode_image(image, self.cell_px, strict=strict)
