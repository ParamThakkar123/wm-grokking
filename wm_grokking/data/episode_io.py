"""Write trajectories with simulusion's ``Episode`` (``.npz`` format)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from simulusion.data.episode import Episode


def make_episode(
    frames: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    observations: dict[str, np.ndarray],
) -> Any:
    return Episode(
        frames=frames,
        actions=actions,
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        observations=observations,
    )


def load_arrays(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
