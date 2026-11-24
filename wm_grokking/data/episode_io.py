"""Write trajectories in torchwm's ``Episode`` ``.npz`` format.

When ``simulusion`` (torchwm) is importable its own ``Episode`` class is used.
Otherwise a minimal mirror writes byte-for-byte the same layout
(``frames``, ``actions``, ``rewards``, ``terminated``, ``truncated``,
``obs.<name>``), so files load with ``simulusion.data.episode.Episode`` later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

try:  # pragma: no cover - depends on the environment
    from simulusion.data.episode import Episode as _TorchwmEpisode
except Exception:  # noqa: BLE001
    _TorchwmEpisode = None

USING_TORCHWM = _TorchwmEpisode is not None


@dataclass
class _FallbackEpisode:
    frames: np.ndarray
    actions: Optional[np.ndarray] = None
    rewards: Optional[np.ndarray] = None
    terminated: Optional[np.ndarray] = None
    truncated: Optional[np.ndarray] = None
    observations: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        T = len(self.frames)
        for name in ("actions", "rewards", "terminated", "truncated"):
            v = getattr(self, name)
            if v is not None and len(v) != T - 1:
                raise ValueError(f"{name} needs T-1={T - 1} entries, got {len(v)}.")
        for k, v in self.observations.items():
            if len(v) != T:
                raise ValueError(f"obs.{k} needs T={T} entries, got {len(v)}.")

    def to_arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {"frames": np.asarray(self.frames, np.uint8)}
        if self.actions is not None:
            out["actions"] = np.asarray(self.actions)
        if self.rewards is not None:
            out["rewards"] = np.asarray(self.rewards, np.float32)
        for name in ("terminated", "truncated"):
            v = getattr(self, name)
            if v is not None:
                out[name] = np.asarray(v, bool)
        for k, v in self.observations.items():
            out["obs." + k] = np.asarray(v)
        return out

    def save(self, path: str | Path, *, compress: bool = True) -> Path:
        out = Path(path)
        if out.suffix != ".npz":
            out = out.with_suffix(".npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as fh:
            (np.savez_compressed if compress else np.savez)(fh, **self.to_arrays())  # type: ignore[arg-type]
        tmp.replace(out)
        return out


def make_episode(
    frames: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    observations: dict[str, np.ndarray],
) -> Any:
    cls = _TorchwmEpisode or _FallbackEpisode
    return cls(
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
