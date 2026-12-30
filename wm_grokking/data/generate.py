"""Generate train / test / probe splits for the grid environments.

Splits (each a directory of torchwm ``Episode`` ``.npz`` files, raw grid in
``obs.grid``):

``train``         layouts L_train, ``seqs_per_layout`` action sequences each.
``test_same``     layouts drawn from L_train with *new* action sequences
                  (no (layout, action-sequence) pair occurs in train).
``test_new``      entirely new layouts (none occurs in L_train).
``rule_probe``    one-step episodes built around local configurations that
                  never occur in train (or in test_same / test_new); the cells
                  to score are in ``obs.probe_mask`` (row 1, the target frame).
``replay``        exact copies of some training episodes (memorisation probe).

Held-out local configurations
-----------------------------
Life (``probe_kind`` in the mask's ``obs.probe_kind``):
  * ``window3``: whole D4 orbits of 3x3 post-flip neighbourhoods (default: the
    X and the ring) are removed from every non-probe split by rejecting
    trajectories that contain them. Only rare patterns can be held out this
    way, and all of them die next step -- read this probe with that in mind.
  * ``window5``: 5x5 post-flip neighbourhoods that never occur in train. Both
    outcomes occur; the 3x3 rule inside them has been seen.
Push-world: ``(direction, under_agent, c1, c2)`` configurations; the training
policy never takes an action that would produce one.

Every split is checked for zero overlap before the manifest is written; the
checks raise on any violation.

Usage::

    python -m wm_grokking.data.generate --env life --out data/life
    python -m wm_grokking.data.generate --env pushworld --out data/pushworld
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wm_grokking.envs import life as L
from wm_grokking.envs import iceworld as I
from wm_grokking.envs import pushworld as P

from .episode_io import make_episode

SPLITS = ("train", "test_same", "test_new", "rule_probe", "replay")


def grid_hash(grid: np.ndarray) -> str:
    g = np.ascontiguousarray(grid, dtype=np.uint8)
    return hashlib.sha1(str(g.shape).encode() + g.tobytes()).hexdigest()[:16]


def seq_hash(layout: np.ndarray, actions: np.ndarray) -> str:
    a = np.ascontiguousarray(actions, dtype=np.int64)
    return grid_hash(layout) + ":" + hashlib.sha1(a.tobytes()).hexdigest()[:16]


@dataclass
class Rollouts:
    """A batch of trajectories: ``states (B, T+1, H, W)``, ``actions (B, T)``."""

    states: np.ndarray
    actions: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)

    def take(self, idx: Any) -> "Rollouts":
        return Rollouts(self.states[idx], self.actions[idx])

    @staticmethod
    def cat(parts: list["Rollouts"], like: "Rollouts | None" = None) -> "Rollouts":
        if not parts:
            assert like is not None
            return like.take(slice(0, 0))
        return Rollouts(
            np.concatenate([p.states for p in parts]),
            np.concatenate([p.actions for p in parts]),
        )


# ==========================================================================
# Environment specs
# ==========================================================================


@dataclass
class LifeSpec:
    size: int = 16
    density: float = 0.3
    steps: int = 32
    p_flip: float = 0.5
    p_local: float = 0.5  # of flips, fraction placed next to live cells
    cell_px: int = 4
    # Optional 3x3 hold-out (codes, expanded to D4 orbits), e.g. (341, 495) for
    # the X and the ring. Off by default: at 16x16 x 32 steps only rare,
    # always-dying patterns can be held out, and filtering them rejects ~90%
    # of rollouts. The main Life rule probe is window5.
    holdout3: tuple[int, ...] = ()
    probe3_per_code: int = 64  # per held-out code (only if holdout3 is set)
    probe3_all_per_code: int = 2  # sanity probe: every one of the 512 3x3 patterns
    probe5_count: int = 512

    name = "life"

    def __post_init__(self) -> None:
        codes: set[int] = set()
        for c in self.holdout3:
            codes |= L.d4_orbit(int(c))
        self.holdout_codes = np.array(sorted(codes), dtype=np.uint16)
        self.noop = self.size * self.size

    # -- layouts / rollouts --------------------------------------------------
    def sample_layouts(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return (rng.random((n, self.size, self.size)) < self.density).astype(np.uint8)

    def _policy(self, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        b, h, w = s.shape
        near = np.zeros_like(s, dtype=bool)
        for dr, dc in L.OFFSETS:
            near |= np.roll(s, (dr, dc), axis=(1, 2)).astype(bool)
        near = near.reshape(b, h * w)
        scores = rng.random((b, h * w))
        uniform = scores.argmax(1)
        local = np.where(near, scores, -1.0).argmax(1)
        use_local = (rng.random(b) < self.p_local) & near.any(1)
        cell = np.where(use_local, local, uniform)
        return np.where(rng.random(b) < self.p_flip, cell, self.noop).astype(np.int64)

    def rollout(self, layouts: np.ndarray, rng: np.random.Generator) -> tuple[Rollouts, np.ndarray]:
        b = len(layouts)
        states = np.empty((b, self.steps + 1, self.size, self.size), np.uint8)
        actions = np.empty((b, self.steps), np.int64)
        ok = np.ones(b, bool)
        s = layouts.astype(np.uint8)
        states[:, 0] = s
        for t in range(self.steps):
            a = self._policy(s, rng)
            post = L.apply_action(s, a)
            ok &= ~np.isin(L.window_codes(post), self.holdout_codes).any((1, 2))
            s = L.life_rule(post)
            actions[:, t], states[:, t + 1] = a, s
        return Rollouts(states, actions), ok

    def transition(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return L.transition(s, a)

    # -- episode content -------------------------------------------------------
    def frames(self, states: np.ndarray) -> np.ndarray:
        return L.encode_image(states, self.cell_px)

    def rewards(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return np.zeros(actions.shape, np.float32)

    def extra_obs(self, states: np.ndarray) -> dict[str, np.ndarray]:
        return {}

    # -- local configurations ----------------------------------------------------
    def local_keys(self, r: Rollouts) -> dict[str, np.ndarray]:
        b, t = r.actions.shape
        pre = r.states[:, :-1].reshape(b * t, self.size, self.size)
        post = L.apply_action(pre, r.actions.reshape(-1)) if len(pre) else pre
        return {
            "window3": np.unique(L.window_codes(post)).astype(np.uint64),
            "window5": np.unique(L.window_codes_k(post, 5)),
        }

    def check_holdout(self, keys: dict[str, np.ndarray]) -> list[str]:
        bad = np.intersect1d(keys["window3"], self.holdout_codes.astype(np.uint64))
        return [f"held-out 3x3 codes present: {bad.tolist()}"] if len(bad) else []

    def make_probes(self, rng: np.random.Generator, train_keys: dict[str, np.ndarray]) -> list[dict]:
        probes: list[dict] = []
        h = w = self.size
        hold = self.holdout_codes

        def stamp(code: int) -> tuple[np.ndarray, int, int]:
            g = (rng.random((h, w)) < 0.15).astype(np.uint8)
            r0, c0 = int(rng.integers(h)), int(rng.integers(w))
            rows = (np.arange(3) - 1 + r0) % h
            cols = (np.arange(3) - 1 + c0) % w
            g[np.ix_(rows, cols)] = L.code_to_patch(code)
            return g, r0, c0

        # window3_all (sanity): every 3x3 pattern, scored at the stamp centre only.
        for code in range(512):
            for _ in range(self.probe3_all_per_code):
                g, r0, c0 = stamp(code)
                mask = np.zeros((h, w), bool)
                mask[r0, c0] = True
                probes.append(dict(state=g, action=self.noop, mask=mask,
                                   kind="window3_all", key=code))
        # window3_heldout (optional): held-out patterns, every matching cell scored.
        for code in hold:
            for _ in range(self.probe3_per_code):
                g, _, _ = stamp(int(code))
                mask = np.isin(L.window_codes(g), hold)
                probes.append(dict(state=g, action=self.noop, mask=mask,
                                   kind="window3_heldout", key=int(code)))
        # window5: random grids; score cells whose 5x5 window is unseen in train
        # (and whose 3x3 window is not a held-out one).
        seen5 = train_keys["window5"]
        made = 0
        while made < self.probe5_count:
            d = rng.uniform(0.1, 0.5)
            g = (rng.random((h, w)) < d).astype(np.uint8)
            c5 = L.window_codes_k(g, 5)
            mask = ~np.isin(c5, seen5) & ~np.isin(L.window_codes(g), hold)
            if not mask.any():
                continue
            probes.append(dict(state=g, action=self.noop, mask=mask, kind="window5", key=-1))
            made += 1
        return probes

    def check_probes(self, probes: list[dict], train_keys: dict[str, np.ndarray]) -> list[str]:
        errs = []
        for i, p in enumerate(probes):
            post = L.apply_action(p["state"], p["action"])
            if p["kind"] == "window3_all":
                continue  # sanity probe: these patterns are meant to be seen
            if p["kind"] == "window3_heldout":
                codes = L.window_codes(post)[p["mask"]].astype(np.uint64)
                if np.isin(codes, train_keys["window3"]).any():
                    errs.append(f"probe {i}: 3x3 window seen in train")
            else:
                codes = L.window_codes_k(post, 5)[p["mask"]]
                if np.isin(codes, train_keys["window5"]).any():
                    errs.append(f"probe {i}: 5x5 window seen in train")
        return errs

    def data_stats(self, train: Rollouts, train_keys: dict[str, np.ndarray]) -> dict:
        return {"window3_patterns_seen_in_train": int(len(train_keys["window3"])),
                "window3_patterns_total": 512,
                "window5_patterns_seen_in_train": int(len(train_keys["window5"]))}

    def describe_holdout(self) -> dict:
        return {
            "main_probe": "window5",
            "window3_codes": self.holdout_codes.tolist(),
            "window3_patches": [L.code_to_patch(int(c)).tolist() for c in self.holdout_codes],
            "window3_next_centre": [L.rule_on_code(int(c)) for c in self.holdout_codes],
        }


def effective_repeat(r: Rollouts, transition) -> dict:
    """P(a_t == a_{t-1}) over moving steps t >= 1 not right after a bump: overall,
    and where the heading move a_{t-1} is still free."""
    s, a = r.states, r.actions
    b, t = a.shape
    moved = (s[:, 1:] != s[:, :-1]).any(axis=(2, 3))
    cur = s[:, 1:-1].reshape(-1, *s.shape[2:])
    free = (transition(cur, a[:, :-1].reshape(-1)) != cur).any(axis=(1, 2)).reshape(b, t - 1)
    ok = moved[:, 1:] & moved[:, :-1]  # a_t moves; step t-1 was not a bump
    same = a[:, 1:] == a[:, :-1]
    return {"all": round(float(same[ok].mean()), 4), "heading_free": round(float(same[ok & free].mean()), 4)}


@dataclass
class PushSpec:
    size: int = 10
    n_boxes: int = 2
    wall_density: float = 0.12
    steps: int = 32
    p_goal: float = 0.7  # chance per step of following box-to-target steering
    cell_px: int = 6
    # "steer": box-to-target steering with probability p_goal, else random.
    # "habit": momentum. Repeat the previous move with probability p_repeat
    # while it still moves the agent, else turn to a different move that does
    # (a predictable behaviour policy; the habit experiments).
    policy: str = "steer"
    p_repeat: float = 0.97
    # habit: when the previous move has just become blocked, the chance of
    # repeating it anyway (bumping once, nothing changes) before turning. This
    # shows the model blocked moves without breaking the habit, since the bump
    # repeats the previous move. 0 = never bump (the first habit datasets).
    p_bump: float = 0.0
    # habit: what a bump is. "repeat": repeat the previous, now blocked, move
    # (keeps the habit). "turn": walk into a *different* blocked move instead,
    # so blocked moves occur only off-habit (a_t != a_{t-1}); no bump when no
    # other move is blocked. Tests whether blocked moves are learned late
    # because the data shows them only as repeats.
    # "side": as "turn", and also, while the heading move still moves the agent,
    # walk into another blocked move with probability p_bump and keep the
    # heading (the next step resumes it with probability p_repeat), so blocked moves also occur with the
    # heading free, as in the swap probe. Caveat: with a strong habit almost every
    # departure from a free heading is a bump (P(blocked | leaves heading) 0.974 at
    # p_repeat 0.997, p_bump 0.19; 0.216 at 0.5, p_bump 0.26), so action history can
    # predict "nothing happens" without the rule; read blocked gains with moving acc.
    bump_mode: str = "repeat"
    # (direction, under_agent, c1, c2); c2 = ANY when c1 is not a box.
    holdout: tuple[tuple[int, int, int, int], ...] = (
        (P.LEFT, P.FLOOR, P.BOX, P.TARGET),  # push a box onto a target, leftwards
        (P.UP, P.TARGET, P.BOX_T, P.FLOOR),  # from a target, push a box off one, upwards
        (P.RIGHT, P.FLOOR, P.BOX, P.BOX),  # push blocked by a second box, rightwards
        (P.DOWN, P.TARGET, P.WALL, P.ANY),  # from a target, walk into a wall, downwards
    )
    probe_per_config: int = 128
    levels: list[np.ndarray] | None = field(default=None, repr=False)

    name = "pushworld"

    def __post_init__(self) -> None:
        if self.bump_mode not in ("repeat", "turn", "side"):
            raise ValueError(f"bump_mode must be 'repeat', 'turn' or 'side', got {self.bump_mode!r}")
        self.holdout_enc = np.array([self.encode(np.array(c)) for c in self.holdout], np.int64)

    @staticmethod
    def encode(cfg: np.ndarray) -> np.ndarray:
        cfg = np.asarray(cfg, dtype=np.int64)
        return cfg[..., 0] * 1000 + cfg[..., 1] * 100 + cfg[..., 2] * 10 + (cfg[..., 3] + 1)

    # -- layouts / rollouts --------------------------------------------------
    def sample_layouts(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.levels:
            idx = rng.integers(len(self.levels), size=n)
            return np.stack([self.levels[i] for i in idx]).astype(np.uint8)
        size = (self.size, self.size)
        return np.stack([P.sample_layout(rng, size, self.n_boxes, self.wall_density)
                         for _ in range(n)])

    @staticmethod
    def _bfs(s: np.ndarray, start: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Walking distance from ``start`` (boxes and walls block) and the
        first move of a shortest path to each cell (-1 if unreachable)."""
        h, w = s.shape
        passable = (s == P.FLOOR) | (s == P.TARGET) | (s == P.AGENT) | (s == P.AGENT_T)
        dist = np.full((h, w), -1, np.int64)
        first = np.full((h, w), -1, np.int64)
        dist[start] = 0
        queue = [start]
        for r, c in queue:
            for d in range(4):
                nr, nc = r + int(P.DIRS[d, 0]), c + int(P.DIRS[d, 1])
                if 0 <= nr < h and 0 <= nc < w and passable[nr, nc] and dist[nr, nc] < 0:
                    dist[nr, nc] = dist[r, c] + 1
                    first[nr, nc] = d if (r, c) == start else first[r, c]
                    queue.append((nr, nc))
        return dist, first

    def _steer(self, s: np.ndarray) -> list[int]:
        """Box-to-target steering. Pick the cheapest (box, target, push
        direction) that moves an off-target box closer to a free target, and
        return the next move: the push itself if the agent already stands
        behind the box, else the first step of a shortest walk to that spot.
        Returns [] (random move) when no push brings a box closer, e.g. when
        every off-target box is jammed against a wall."""
        h, w = s.shape
        ar, ac = (int(v) for v in np.argwhere((s == P.AGENT) | (s == P.AGENT_T))[0])
        boxes = np.argwhere(s == P.BOX)
        targets = np.argwhere((s == P.TARGET) | (s == P.AGENT_T))
        if len(boxes) == 0 or len(targets) == 0:
            return []
        dist, first = self._bfs(s, (ar, ac))
        best: tuple[int, int, tuple[int, int]] | None = None
        for br, bc in boxes:
            for tr, tc in targets:
                for d in range(4):
                    dr, dc = int(P.DIRS[d, 0]), int(P.DIRS[d, 1])
                    if not ((dr and np.sign(tr - br) == dr) or (dc and np.sign(tc - bc) == dc)):
                        continue  # this push does not bring the box closer
                    fr, fc = br + dr, bc + dc  # where the box goes
                    sr, sc = br - dr, bc - dc  # where the agent must stand
                    if not (0 <= fr < h and 0 <= fc < w and 0 <= sr < h and 0 <= sc < w):
                        continue
                    # the box may move into the agent's current cell: it will have left
                    if s[fr, fc] not in (P.FLOOR, P.TARGET, P.AGENT, P.AGENT_T):
                        continue
                    if dist[sr, sc] < 0:
                        continue
                    cost = int(dist[sr, sc]) + abs(int(tr - br)) + abs(int(tc - bc))
                    if best is None or cost < best[0]:
                        best = (cost, d, (int(sr), int(sc)))
        if best is None:
            return []
        _, d, stand = best
        return [d] if stand == (ar, ac) else [int(first[stand])]

    def rollout(self, layouts: np.ndarray, rng: np.random.Generator) -> tuple[Rollouts, np.ndarray]:
        b = len(layouts)
        h, w = layouts.shape[1:]
        states = np.empty((b, self.steps + 1, h, w), np.uint8)
        actions = np.empty((b, self.steps), np.int64)
        ok = np.ones(b, bool)
        all_a = np.arange(4)
        for i in range(b):
            s = layouts[i].astype(np.uint8)
            states[i, 0] = s
            prev = -1
            bumped = False  # the last move was a bump: turn now
            for t in range(self.steps):
                keep_heading = False
                cfg = P.local_config(np.repeat(s[None], 4, 0), all_a)
                allowed = all_a[~np.isin(self.encode(cfg), self.holdout_enc)]
                if len(allowed) == 0:
                    ok[i] = False
                    allowed = all_a
                if self.policy == "habit":
                    # momentum: keep the previous move while it still moves the
                    # agent (prob. p_repeat); otherwise turn to another move that
                    # changes the state (bumping into walls is not a habit)
                    nxt = self.transition(np.repeat(s[None], 4, 0), all_a)
                    moving = allowed[(nxt[allowed] != s).any(axis=(1, 2))]
                    pool = moving if len(moving) else allowed
                    others = pool[pool != prev]
                    can_bump = (self.p_bump > 0 and not bumped and prev in allowed
                                and prev not in moving)
                    side = allowed[~np.isin(allowed, moving) & (allowed != prev)]
                    free = (self.bump_mode == "side" and self.p_bump > 0 and not bumped
                            and prev in moving)  # heading free: a side bump keeps it
                    can_bump = can_bump or free
                    if self.bump_mode != "repeat" and len(side) == 0:
                        can_bump = False  # no other blocked move to walk into
                    bumped = bool(can_bump and rng.random() < self.p_bump)
                    if bumped:
                        a = int(prev) if self.bump_mode == "repeat" else int(rng.choice(side))
                        keep_heading = free
                    elif prev in pool and (rng.random() < self.p_repeat or len(others) == 0):
                        a = int(prev)
                    else:
                        a = int(rng.choice(others if len(others) else pool))
                else:
                    goal = [d for d in self._steer(s) if d in allowed]
                    if goal and rng.random() < self.p_goal:
                        a = int(rng.choice(goal))
                    else:
                        a = int(rng.choice(allowed))
                if not keep_heading:
                    prev = a
                s = self.transition(s, a)
                actions[i, t], states[i, t + 1] = a, s
        return Rollouts(states, actions), ok

    def transition(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return P.transition(s, a)

    # -- episode content -------------------------------------------------------
    def frames(self, states: np.ndarray) -> np.ndarray:
        return P.encode_image(states, self.cell_px)

    def rewards(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return P.step_reward(states[..., :-1, :, :], states[..., 1:, :, :])

    def extra_obs(self, states: np.ndarray) -> dict[str, np.ndarray]:
        return {"solved": P.is_solved(states)}

    # -- local configurations ----------------------------------------------------
    def local_keys(self, r: Rollouts) -> dict[str, np.ndarray]:
        b, t = r.actions.shape
        if b == 0:
            return {"config": np.zeros(0, np.int64)}
        pre = r.states[:, :-1].reshape(b * t, *r.states.shape[2:])
        cfg = P.local_config(pre, r.actions.reshape(-1))
        return {"config": np.unique(self.encode(cfg))}

    def data_stats(self, train: Rollouts, train_keys: dict[str, np.ndarray]) -> dict:
        pre, post = train.states[:, :-1], train.states[:, 1:]
        is_box = lambda g: (g == P.BOX) | (g == P.BOX_T)  # noqa: E731
        pushed = (is_box(pre) != is_box(post)).any((-2, -1))
        onto = (post == P.BOX_T).sum((-2, -1)) > (pre == P.BOX_T).sum((-2, -1))
        return {
            "steps": int(pushed.size),
            "moved_fraction": round(float((pre != post).any((-2, -1)).mean()), 4),
            "push_fraction": round(float(pushed.mean()), 4),
            "box_onto_target_steps": int(onto.sum()),
            "episodes_solved": int(P.is_solved(train.states).any(1).sum()),
            "distinct_local_configs": int(len(train_keys["config"])),
            **({"effective_repeat": effective_repeat(train, self.transition)} if self.policy == "habit" else {}),
        }

    def check_holdout(self, keys: dict[str, np.ndarray]) -> list[str]:
        bad = np.intersect1d(keys["config"], self.holdout_enc)
        return [f"held-out configs present: {bad.tolist()}"] if len(bad) else []

    def _stamp(self, rng: np.random.Generator, cfg: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        d, under, c1, c2 = cfg
        h = w = self.size
        dr, dc = P.DIRS[d]
        for _ in range(1000):
            g = self.sample_layouts(rng, 1)[0].copy()
            g[g == P.AGENT] = P.FLOOR
            g[g == P.AGENT_T] = P.TARGET
            r0, col0 = int(rng.integers(1, h - 1)), int(rng.integers(1, w - 1))
            cells = [(r0 + k * dr, col0 + k * dc) for k in range(3)]
            v2 = c2 if c2 != P.ANY else int(rng.choice([P.FLOOR, P.WALL, P.TARGET, P.BOX]))
            vals = [P.AGENT_T if under == P.TARGET else P.AGENT, c1, v2]
            interior_ok = True
            for (r, c), v in zip(cells, vals):
                inside = 0 <= r < h and 0 <= c < w
                interior = 1 <= r < h - 1 and 1 <= c < w - 1
                if not inside or (v != P.WALL and not interior):
                    interior_ok = False
            if not interior_ok:
                continue
            for (r, c), v in zip(cells, vals):
                g[r, c] = v
            protected = np.zeros_like(g, bool)
            for r, c in cells:
                protected[r, c] = True
            if not self._rebalance(g, protected, rng):
                continue
            try:
                P.validate_state(g)
            except ValueError:
                continue
            got = P.local_config(g, d)[0]
            if self.encode(got) != self.encode(np.array(cfg)):
                continue
            return g, protected
        raise RuntimeError(f"Could not build a probe for config {cfg}.")

    @staticmethod
    def _rebalance(g: np.ndarray, protected: np.ndarray, rng: np.random.Generator) -> bool:
        for _ in range(64):
            n_box = int(((g == P.BOX) | (g == P.BOX_T)).sum())
            n_tgt = int(((g == P.TARGET) | (g == P.BOX_T) | (g == P.AGENT_T)).sum())
            if n_box == n_tgt:
                return n_box > 0
            free = lambda v: np.argwhere((g == v) & ~protected)  # noqa: E731
            if n_box > n_tgt:
                opts, new = free(P.FLOOR), P.TARGET
                if len(opts) == 0:
                    opts, new = free(P.BOX), P.FLOOR
            else:
                opts, new = free(P.TARGET), P.FLOOR
                if len(opts) == 0:
                    opts, new = free(P.FLOOR), P.BOX
            if len(opts) == 0:
                return False
            r, c = opts[rng.integers(len(opts))]
            g[r, c] = new
        return False

    def make_probes(self, rng: np.random.Generator, train_keys: dict[str, np.ndarray]) -> list[dict]:
        probes = []
        for cfg in self.holdout:
            for _ in range(self.probe_per_config):
                g, mask = self._stamp(rng, cfg)
                probes.append(dict(state=g, action=int(cfg[0]), mask=mask, kind="config",
                                   key=int(self.encode(np.array(cfg)))))
        return probes

    def check_probes(self, probes: list[dict], train_keys: dict[str, np.ndarray]) -> list[str]:
        errs = []
        for i, p in enumerate(probes):
            k = self.encode(P.local_config(p["state"], p["action"])[0])
            if np.isin(k, train_keys["config"]):
                errs.append(f"probe {i}: config {int(k)} seen in train")
        return errs

    def describe_holdout(self) -> dict:
        def name(v: int) -> str:
            return "any" if v == P.ANY else P.CELL_NAMES[v]

        return {
            "configs": [
                {"direction": P.ACTION_NAMES[d], "under_agent": name(u), "c1": name(a), "c2": name(b)}
                for d, u, a, b in self.holdout
            ],
            "encoded": self.holdout_enc.tolist(),
        }


@dataclass
class IceSpec(PushSpec):
    """Push-world's layouts, collector and hold-out with the Ice-world rule
    (pushed boxes slide). Only the habit collector: steering plans single-cell pushes."""

    name = "iceworld"

    def __post_init__(self) -> None:
        if self.policy != "habit":
            raise ValueError(f"Ice-world data uses the habit collector, got policy {self.policy!r}")
        super().__post_init__()

    def transition(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return I.transition(s, a)


Spec = LifeSpec | PushSpec | IceSpec


# ==========================================================================
# Split construction
# ==========================================================================


@dataclass
class SplitSizes:
    n_train_layouts: int = 1000
    seqs_per_layout: int = 4
    n_test_same: int = 256
    n_test_new_layouts: int = 256
    seqs_per_new_layout: int = 1
    n_replay: int = 256
    max_tries: int = 50


def collect(
    spec: Spec,
    rng: np.random.Generator,
    *,
    n_layouts: int,
    seqs_per_layout: int,
    layouts: np.ndarray | None = None,
    forbid_layouts: set[str] = frozenset(),  # type: ignore[assignment]
    forbid_seqs: set[str] = frozenset(),  # type: ignore[assignment]
    max_tries: int = 50,
) -> tuple[Rollouts, dict]:
    """Collect ``seqs_per_layout`` accepted trajectories for ``n_layouts``
    distinct layouts. With ``layouts`` given, use those (in order) instead of
    sampling; otherwise sample fresh layouts not in ``forbid_layouts``.

    Rollouts are batched across layouts and oversampled by the running
    rejection rate, then the first accepted, previously unseen sequences are
    kept per layout. Layouts that cannot be filled in ``max_tries`` rounds
    are dropped (counted in the stats)."""
    stats: dict[str, float] = {"rollouts": 0, "rejected_holdout": 0,
                               "rejected_overlap": 0, "layouts_dropped": 0}
    chosen: list[Rollouts] = []
    used_layouts: set[str] = set()
    seen_seqs = set(forbid_seqs)
    pool_i = 0
    accept_est = 1.0
    while len(chosen) < n_layouts:
        want = n_layouts - len(chosen)
        if layouts is not None:
            if pool_i >= len(layouts):
                raise RuntimeError(f"Ran out of given layouts: {len(chosen)}/{n_layouts} filled.")
            raw = layouts[pool_i: pool_i + want]
            pool_i += len(raw)
        else:
            raw = spec.sample_layouts(rng, max(want, 16))
        cand, hashes = [], []
        for lay in raw:
            h = grid_hash(lay)
            if h in used_layouts or h in hashes or (layouts is None and h in forbid_layouts):
                continue
            cand.append(lay)
            hashes.append(h)
        cand = cand[:want]
        hashes = hashes[:want]
        got: list[list[Rollouts]] = [[] for _ in cand]
        need = np.full(len(cand), seqs_per_layout)
        for _ in range(max_tries):
            if not need.any():
                break
            factor = int(min(16, np.ceil(1.0 / max(accept_est, 1 / 16))))
            reps = need * factor
            owner = np.repeat(np.arange(len(cand)), reps)
            r, ok = spec.rollout(np.stack(cand)[owner], rng)
            stats["rollouts"] += len(owner)
            stats["rejected_holdout"] += int((~ok).sum())
            accept_est = 0.5 * accept_est + 0.5 * max(ok.mean(), 1e-3)
            for j in np.nonzero(ok)[0]:
                i = owner[j]
                if need[i] == 0:
                    continue
                sh = seq_hash(cand[i], r.actions[j])
                if sh in seen_seqs:
                    stats["rejected_overlap"] += 1
                    continue
                seen_seqs.add(sh)
                got[i].append(r.take(np.array([j])))
                need[i] -= 1
        for i in range(len(cand)):
            if need[i] > 0:
                stats["layouts_dropped"] += 1
                continue
            used_layouts.add(hashes[i])
            chosen.append(Rollouts.cat(got[i]))
    out = Rollouts.cat(chosen)
    n = max(stats["rollouts"], 1)
    stats["holdout_pass_rate"] = round(1 - stats["rejected_holdout"] / n, 4)
    stats["kept_fraction"] = round(len(out) / n, 4)  # oversampled surplus is discarded
    return out, stats


def transition_set(r: Rollouts) -> set[bytes]:
    b, t = r.actions.shape
    pre = r.states[:, :-1].reshape(b * t, -1)
    acts = r.actions.reshape(-1)
    return {pre[i].tobytes() + int(acts[i]).to_bytes(4, "little") for i in range(len(acts))}


def build_splits(spec: Spec, sizes: SplitSizes, seed: int = 0) -> dict[str, Any]:
    """Build every split in memory and verify zero overlap. Returns a dict
    with the rollouts, probes and a report; raises if any check fails."""
    ss = np.random.SeedSequence(seed)
    r_train, r_same, r_new, r_probe, r_replay = (np.random.default_rng(s) for s in ss.spawn(5))
    t0 = time.time()

    train, st_train = collect(spec, r_train, n_layouts=sizes.n_train_layouts,
                              seqs_per_layout=sizes.seqs_per_layout, max_tries=sizes.max_tries)
    train_layouts = {grid_hash(s) for s in train.states[:, 0]}
    train_seqs = {seq_hash(s[0], a) for s, a in zip(train.states, train.actions)}

    # test_same: layouts reused from train, new action sequences.
    uniq_idx = np.unique([grid_hash(s) for s in train.states[:, 0]], return_index=True)[1]
    pick = r_same.permutation(np.sort(uniq_idx))
    same, st_same = collect(spec, r_same, n_layouts=min(sizes.n_test_same, len(pick)),
                            seqs_per_layout=1, layouts=train.states[pick, 0],
                            forbid_seqs=train_seqs, max_tries=sizes.max_tries)

    new, st_new = collect(spec, r_new, n_layouts=sizes.n_test_new_layouts,
                          seqs_per_layout=sizes.seqs_per_new_layout,
                          forbid_layouts=train_layouts, max_tries=sizes.max_tries)

    train_keys = spec.local_keys(train)
    probes = spec.make_probes(r_probe, train_keys)

    replay_idx = np.sort(r_replay.choice(len(train), min(sizes.n_replay, len(train)), replace=False))
    replay = train.take(replay_idx)

    # ---------------------------------------------------------------- checks
    errors: list[str] = []
    new_layouts = {grid_hash(s) for s in new.states[:, 0]}
    if new_layouts & train_layouts:
        errors.append(f"test_new shares {len(new_layouts & train_layouts)} layouts with train")
    same_layouts = {grid_hash(s) for s in same.states[:, 0]}
    if not same_layouts <= train_layouts:
        errors.append("test_same uses layouts not in train")
    same_seqs = {seq_hash(s[0], a) for s, a in zip(same.states, same.actions)}
    if same_seqs & train_seqs:
        errors.append(f"test_same repeats {len(same_seqs & train_seqs)} train sequences")
    for name, r in (("train", train), ("test_same", same), ("test_new", new)):
        errors += [f"{name}: {e}" for e in spec.check_holdout(spec.local_keys(r))]
    errors += spec.check_probes(probes, train_keys)
    train_states = {s.tobytes() for s in train.states.reshape(-1, *train.states.shape[2:])}
    n_probe_state_overlap = sum(p["state"].tobytes() in train_states for p in probes)
    if n_probe_state_overlap:
        errors.append(f"{n_probe_state_overlap} probe states occur in train")
    # replay must be exact train episodes
    if not all(seq_hash(s[0], a) in train_seqs for s, a in zip(replay.states, replay.actions)):
        errors.append("replay contains non-train episodes")
    # every recorded transition must match the exact rule
    for name, r in (("train", train), ("test_same", same), ("test_new", new)):
        b, t = r.actions.shape
        pre = r.states[:, :-1].reshape(b * t, *r.states.shape[2:])
        nxt = r.states[:, 1:].reshape(b * t, *r.states.shape[2:])
        if not np.array_equal(spec.transition(pre, r.actions.reshape(-1)), nxt):
            errors.append(f"{name}: transitions disagree with the rule")
    if errors:
        raise AssertionError("Split checks failed:\n  " + "\n  ".join(errors))

    # Informational: exact (state, action) transitions shared with train.
    tr_set = transition_set(train)

    def shared(r: Rollouts) -> float:
        s = transition_set(r)
        return round(len(s & tr_set) / max(len(s), 1), 4)

    report = {
        "seed": seed,
        "spec": {k: v for k, v in asdict(spec).items() if k != "levels"},
        "sizes": asdict(sizes),
        "holdout": spec.describe_holdout(),
        "train_stats": spec.data_stats(train, train_keys),
        "collection": {"train": st_train, "test_same": st_same, "test_new": st_new},
        "counts": {"train": len(train), "test_same": len(same), "test_new": len(new),
                   "rule_probe": len(probes), "replay": len(replay)},
        "probe_kinds": {k: sum(p["kind"] == k for p in probes)
                        for k in sorted({p["kind"] for p in probes})},
        "checks": "passed",
        "info_shared_transitions_with_train": {
            "test_same": shared(same), "test_new": shared(new)},
        "build_seconds": round(time.time() - t0, 1),
    }
    return {"train": train, "test_same": same, "test_new": new, "replay": replay,
            "replay_idx": replay_idx, "probes": probes, "report": report}


# ==========================================================================
# Writing
# ==========================================================================


def _write_rollouts(spec: Spec, r: Rollouts, out: Path, ids: list[str]) -> list[dict]:
    rows = []
    for i in range(len(r)):
        s, a = r.states[i], r.actions[i]
        T = len(a)
        trunc = np.zeros(T, bool)
        trunc[-1] = True
        ep = make_episode(
            frames=spec.frames(s),
            actions=a,
            rewards=spec.rewards(s, a),
            terminated=np.zeros(T, bool),
            truncated=trunc,
            observations={"grid": s, **spec.extra_obs(s)},
        )
        path = ep.save(out / f"{ids[i]}.npz")
        rows.append({"file": path.name, "layout": grid_hash(s[0]), "actions": seq_hash(s[0], a)})
    return rows


def _write_probes(spec: Spec, probes: list[dict], out: Path) -> list[dict]:
    rows = []
    for i, p in enumerate(probes):
        s0 = p["state"]
        s1 = spec.transition(s0, np.array(p["action"]))
        states = np.stack([s0, s1])
        mask = np.stack([np.zeros_like(p["mask"]), p["mask"]]).astype(bool)
        ep = make_episode(
            frames=spec.frames(states),
            actions=np.array([p["action"]], np.int64),
            rewards=spec.rewards(states, np.array([p["action"]])),
            terminated=np.zeros(1, bool),
            truncated=np.ones(1, bool),
            observations={"grid": states, "probe_mask": mask, **spec.extra_obs(states)},
        )
        path = ep.save(out / f"probe_{i:06d}.npz")
        rows.append({"file": path.name, "kind": p["kind"], "key": p["key"],
                     "n_cells": int(p["mask"].sum())})
    return rows


def write_splits(spec: Spec, built: dict[str, Any], out_dir: str | Path, overwrite: bool = False) -> Path:
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty; pass overwrite=True / --overwrite.")
        for sub in SPLITS:
            if (out / sub).exists():
                shutil.rmtree(out / sub)
    out.mkdir(parents=True, exist_ok=True)
    index: dict[str, list[dict]] = {}
    index["train"] = _write_rollouts(spec, built["train"], out / "train",
                                     [f"ep_{i:06d}" for i in range(len(built["train"]))])
    index["test_same"] = _write_rollouts(spec, built["test_same"], out / "test_same",
                                         [f"ep_{i:06d}" for i in range(len(built["test_same"]))])
    index["test_new"] = _write_rollouts(spec, built["test_new"], out / "test_new",
                                        [f"ep_{i:06d}" for i in range(len(built["test_new"]))])
    # replay files keep their training ids so they can be matched back.
    index["replay"] = _write_rollouts(spec, built["replay"], out / "replay",
                                      [f"ep_{i:06d}" for i in built["replay_idx"]])
    index["rule_probe"] = _write_probes(spec, built["probes"], out / "rule_probe")
    manifest = {
        "env": spec.name,
        "episode_writer": "simulusion.data.episode.Episode",
        **built["report"],
        "index": index,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=_json_default))
    return out


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ==========================================================================
# CLI
# ==========================================================================


def spec_from_manifest(manifest: dict) -> Spec:
    """Rebuild the generating spec (policy, sizes, hold-out) from a manifest."""
    cfg = dict(manifest["spec"])
    if manifest["env"] == "life":
        cfg["holdout3"] = tuple(cfg.get("holdout3", ()))
        return LifeSpec(**cfg)
    cfg["holdout"] = tuple(tuple(int(v) for v in c) for c in cfg["holdout"])
    if manifest["env"] == "iceworld":
        return IceSpec(**cfg)
    return PushSpec(**cfg)


def make_spec(env: str, args: argparse.Namespace | None = None) -> Spec:
    if env == "life":
        hold = ()
        if args is not None and args.life_holdout3:
            hold = tuple(int(c) for c in args.life_holdout3.split(","))
        return LifeSpec(steps=getattr(args, "steps", 32) or 32, holdout3=hold)
    if env in ("pushworld", "iceworld"):
        levels = None
        if args is not None and args.boxoban:
            levels = P.load_boxoban_levels(args.boxoban)
        return (IceSpec if env == "iceworld" else PushSpec)(steps=getattr(args, "steps", 32) or 32, levels=levels,
                        policy=getattr(args, "policy", "steer") or "steer",
                        p_repeat=getattr(args, "p_repeat", 0.97),
                        p_bump=getattr(args, "p_bump", 0.0),
                        bump_mode=getattr(args, "bump_mode", "repeat") or "repeat")
    raise ValueError(f"Unknown env {env!r}; choose life, pushworld or iceworld.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=["life", "pushworld", "iceworld"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--n-train-layouts", type=int, default=SplitSizes.n_train_layouts)
    ap.add_argument("--seqs-per-layout", type=int, default=SplitSizes.seqs_per_layout)
    ap.add_argument("--n-test-same", type=int, default=SplitSizes.n_test_same)
    ap.add_argument("--n-test-new-layouts", type=int, default=SplitSizes.n_test_new_layouts)
    ap.add_argument("--n-replay", type=int, default=SplitSizes.n_replay)
    ap.add_argument("--boxoban", default=None, help="Boxoban .txt file or directory (pushworld)")
    ap.add_argument("--life-holdout3", default="",
                    help="comma-separated 3x3 codes to hold out of Life training, e.g. 341,495 "
                         "(off by default; rejects most rollouts)")
    ap.add_argument("--policy", choices=["steer", "habit"], default="steer",
                    help="pushworld behaviour policy (habit: repeat the last move)")
    ap.add_argument("--p-repeat", type=float, default=0.97,
                    help="habit policy: probability of repeating the previous move")
    ap.add_argument("--p-bump", type=float, default=0.0,
                    help="habit policy: chance of bumping once into an obstacle ahead before turning")
    ap.add_argument("--bump-mode", choices=["repeat", "turn", "side"], default="repeat",
                    help="habit policy: bump by repeating the blocked previous move (repeat), "
                         "by walking into a different blocked move (turn), or as turn plus "
                         "bumps into other blocked moves while the heading is free (side)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    spec = make_spec(args.env, args)
    sizes = SplitSizes(
        n_train_layouts=args.n_train_layouts,
        seqs_per_layout=args.seqs_per_layout,
        n_test_same=args.n_test_same,
        n_test_new_layouts=args.n_test_new_layouts,
        n_replay=args.n_replay,
    )
    built = build_splits(spec, sizes, seed=args.seed)
    out = write_splits(spec, built, args.out, overwrite=args.overwrite)
    rep = built["report"]
    print(json.dumps({k: rep[k] for k in ("counts", "probe_kinds", "train_stats", "collection",
                                          "info_shared_transitions_with_train",
                                          "build_seconds")}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
