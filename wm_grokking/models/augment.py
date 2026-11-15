"""D4 data augmentation (rotations and flips of the square grid).

Both rules are equivariant under the 8 symmetries of the square: Life on a
square torus, and Sokoban once the movement direction is rotated with the
grid. A transform maps (s, a, s') to (T s, T a, T s'), which is again a valid
transition.

Caveat for the rule probe: Push-world's held-out configurations are seen in
other directions in training, so augmentation turns them into rotated copies
of seen ones. With ``--augment`` the Push-world probe no longer tests unseen
configurations; report it as an intervention, not as a probe result.
"""

from __future__ import annotations

import numpy as np
import torch

from wm_grokking.data.dataset import EnvInfo
from wm_grokking.envs import pushworld as P


def _apply(x: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """Rotate the last two axes by k*90 degrees, then optionally flip columns."""
    y = np.rot90(x, k, axes=(-2, -1))
    return np.flip(y, -1) if flip else y


class D4:
    """Precomputed action maps for the 8 grid symmetries of one environment."""

    def __init__(self, info: EnvInfo) -> None:
        if info.height != info.width:
            raise ValueError("D4 augmentation needs a square grid")
        self.info = info
        n = info.height
        self.transforms = [(k, f) for f in (False, True) for k in range(4)]
        maps = []
        for k, f in self.transforms:
            if info.name == "life":
                idx = _apply(np.arange(n * n).reshape(n, n), k, f).reshape(-1)
                m = np.empty(n * n + 1, np.int64)
                m[idx] = np.arange(n * n)  # the cell with old index idx[j] is now at j
                m[n * n] = n * n  # the no-op stays a no-op
            else:
                m = np.empty(4, np.int64)
                for d in range(4):
                    g = np.zeros((3, 3), np.int64)
                    g[1 + P.DIRS[d, 0], 1 + P.DIRS[d, 1]] = 1
                    r, c = np.argwhere(_apply(g, k, f))[0]
                    m[d] = next(e for e in range(4)
                                if (P.DIRS[e, 0], P.DIRS[e, 1]) == (r - 1, c - 1))
            maps.append(m)
        self.maps = np.stack(maps)
        self._maps_t: dict[torch.device, torch.Tensor] = {}

    def apply_np(self, t: int, s: np.ndarray, a: np.ndarray, s1: np.ndarray):
        k, f = self.transforms[t]
        return _apply(s, k, f).copy(), self.maps[t][a], _apply(s1, k, f).copy()

    def batch(self, s: torch.Tensor, a: torch.Tensor, s1: torch.Tensor,
              gen: torch.Generator, past: torch.Tensor | None = None):
        """Apply a random symmetry per sample (grouped by transform).
        ``s`` may carry history frames (B, K, H, W); ``past`` (B, K-1) previous
        actions are mapped too, "none" (index n_actions) staying "none".
        Returns (s, a, s1) or (s, a, s1, past) when ``past`` is given."""
        dev = s.device
        if dev not in self._maps_t:
            none = torch.full((len(self.maps), 1), self.info.n_actions, dtype=torch.long)
            self._maps_t[dev] = torch.cat([torch.as_tensor(self.maps), none], 1).to(dev)
        maps = self._maps_t[dev]
        t = torch.randint(0, 8, (len(s),), device=dev, generator=gen)
        s, s1, a = s.clone(), s1.clone(), a.clone()
        past = None if past is None else past.clone()
        for j, (k, f) in enumerate(self.transforms):
            sel = t == j
            if not bool(sel.any()) or (k == 0 and not f):
                continue
            for x in (s, s1):
                y = torch.rot90(x[sel], k, dims=(-2, -1))
                x[sel] = torch.flip(y, dims=(-1,)) if f else y
            a[sel] = maps[j][a[sel]]
            if past is not None:
                past[sel] = maps[j][past[sel]]
        return (s, a, s1) if past is None else (s, a, s1, past)
