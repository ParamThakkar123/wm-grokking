"""Load written splits back into arrays for training and evaluation.

A split directory (see ``generate.py``) holds torchwm ``Episode`` ``.npz``
files. Models work on the raw grid in ``obs.grid``; the rendered ``frames``
are only for pixel models (IRIS, DreamerV3) and are not loaded here.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wm_grokking.data.episode_io import load_arrays
from wm_grokking.envs import pushworld as P


@dataclass(frozen=True)
class EnvInfo:
    """What a model needs to know about an environment."""

    name: str
    height: int
    width: int
    n_values: int  # distinct cell codes
    n_actions: int
    wrap: bool  # toroidal grid (Life) or bounded (Push-world, off-grid = wall)
    pad_value: int  # cell code that stands for "outside the grid"
    has_heads: bool  # reward and episode-end heads (Push-world only)

    @property
    def n_cells(self) -> int:
        return self.height * self.width


def env_info(name: str, height: int, width: int) -> EnvInfo:
    if name == "life":
        return EnvInfo("life", height, width, n_values=2, n_actions=height * width + 1,
                       wrap=True, pad_value=0, has_heads=False)
    if name == "pushworld":
        return EnvInfo("pushworld", height, width, n_values=7, n_actions=4,
                       wrap=False, pad_value=P.WALL, has_heads=True)
    raise ValueError(f"Unknown env {name!r}")


@dataclass
class Split:
    """Episodes of one split. ``T`` is the number of steps (frames - 1)."""

    name: str
    states: np.ndarray  # (N, T+1, H, W) uint8
    actions: np.ndarray  # (N, T) int64
    rewards: np.ndarray  # (N, T) float32
    solved: np.ndarray | None  # (N, T+1) bool, Push-world only
    probe_mask: np.ndarray | None  # (N, T+1, H, W) bool, rule_probe only
    files: list[str]
    kinds: list[str] | None = None  # rule_probe: probe kind per episode
    keys: list[int] | None = None  # rule_probe: held-out key per episode
    layouts: list[str] | None = None  # layout hash per episode (rollout splits)

    def __len__(self) -> int:
        return len(self.states)

    def take(self, idx: np.ndarray | list[int]) -> "Split":
        idx = np.asarray(idx)
        pick = lambda x: None if x is None else x[idx]  # noqa: E731
        lst = lambda x: None if x is None else [x[i] for i in idx]  # noqa: E731
        return Split(self.name, self.states[idx], self.actions[idx], self.rewards[idx],
                     pick(self.solved), pick(self.probe_mask), [self.files[i] for i in idx],
                     lst(self.kinds), lst(self.keys), lst(self.layouts))


def read_manifest(root: str | Path) -> dict:
    return json.loads((Path(root) / "manifest.json").read_text())


def load_info(root: str | Path) -> EnvInfo:
    root = Path(root)
    m = read_manifest(root)
    first = sorted((root / "train").glob("*.npz"))[0]
    h, w = load_arrays(first)["obs.grid"].shape[1:]
    return env_info(m["env"], int(h), int(w))


def _cache_path(root: Path, split: str) -> Path:
    return root / f".cache_{split}.npz"


def load_split(root: str | Path, split: str, limit: int | None = None) -> Split:
    """Load ``split`` in manifest order (the first ``limit`` episodes if given).

    The arrays of a whole split are cached in ``<root>/.cache_<split>.npz``
    (written atomically, invalidated when manifest.json is newer), so later
    loads read one file instead of thousands."""
    root = Path(root)
    cache = _cache_path(root, split)
    if cache.exists() and cache.stat().st_mtime >= (root / "manifest.json").stat().st_mtime:
        full = _from_cache(cache, split, read_manifest(root)["index"][split])
        return full if limit is None else full.take(np.arange(min(limit, len(full))))
    sp = _load_files(root, split, None)
    try:
        arrays = {k: v for k, v in (("states", sp.states), ("actions", sp.actions),
                                    ("rewards", sp.rewards), ("solved", sp.solved),
                                    ("probe_mask", sp.probe_mask)) if v is not None}
        tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        tmp.replace(cache)
    except OSError:
        pass  # read-only data directory: just don't cache
    return sp if limit is None else sp.take(np.arange(min(limit, len(sp))))


def _from_cache(cache: Path, split: str, rows: list[dict]) -> Split:
    with np.load(cache) as z:
        arr = {k: z[k] for k in z.files}
    return Split(
        name=split, states=arr["states"], actions=arr["actions"], rewards=arr["rewards"],
        solved=arr.get("solved"), probe_mask=arr.get("probe_mask"),
        files=[r["file"] for r in rows],
        kinds=[r["kind"] for r in rows] if split == "rule_probe" else None,
        keys=[int(r["key"]) for r in rows] if split == "rule_probe" else None,
        layouts=[r["layout"] for r in rows] if rows and "layout" in rows[0] else None,
    )


def _load_files(root: Path, split: str, limit: int | None) -> Split:
    rows = read_manifest(root)["index"][split]
    if limit is not None:
        rows = rows[:limit]
    states, actions, rewards, solved, masks = [], [], [], [], []
    for row in rows:
        z = load_arrays(root / split / row["file"])
        states.append(z["obs.grid"].astype(np.uint8))
        actions.append(z["actions"].astype(np.int64))
        rewards.append(z["rewards"].astype(np.float32))
        if "obs.solved" in z:
            solved.append(z["obs.solved"].astype(bool))
        if "obs.probe_mask" in z:
            masks.append(z["obs.probe_mask"].astype(bool))
    return Split(
        name=split,
        states=np.stack(states),
        actions=np.stack(actions),
        rewards=np.stack(rewards),
        solved=np.stack(solved) if solved else None,
        probe_mask=np.stack(masks) if masks else None,
        files=[r["file"] for r in rows],
        kinds=[r["kind"] for r in rows] if split == "rule_probe" else None,
        keys=[int(r["key"]) for r in rows] if split == "rule_probe" else None,
        layouts=[r["layout"] for r in rows] if rows and "layout" in rows[0] else None,
    )


def transitions(split: Split) -> dict[str, np.ndarray]:
    """Flatten episodes into one-step transitions (s, a) -> (s1, r, solved1)."""
    h, w = split.states.shape[2:]
    out = {
        "s": split.states[:, :-1].reshape(-1, h, w),
        "a": split.actions.reshape(-1),
        "s1": split.states[:, 1:].reshape(-1, h, w),
        "r": split.rewards.reshape(-1),
    }
    if split.solved is not None:
        out["solved1"] = split.solved[:, 1:].reshape(-1)
    return out
