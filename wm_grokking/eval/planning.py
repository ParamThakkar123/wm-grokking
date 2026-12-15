"""Step 6: planning with the world model on new Push-world layouts.

Levels: a fresh random layout is solved by construction (every box on a
target), then played backwards with random *pulls* (the agent steps away and
drags a box behind it along). Every pull is undone by a push, so the level is
solvable; its optimal solution length is then found by exact BFS. Layouts are
fresh random draws, checked against the training layouts.

Planner: breadth-first search over *imagined* transitions. Each depth expands
every frontier state with all 4 actions in one batched model call; states are
deduplicated; the goal test reads the imagined grid (all boxes on targets).
The plan is then executed in the real environment. Success = the real level is
solved when the plan has been executed. Planning with the exact rule as the
model solves every level in its optimal number of moves (tested).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wm_grokking.envs import pushworld as P

StepFn = "callable (states (N,H,W) uint8, actions (N,)) -> next states (N,H,W)"


def _move_in(code: int, agent: bool) -> int:
    if agent:
        return P.AGENT_T if code in (P.TARGET, P.BOX_T, P.AGENT_T) else P.AGENT
    return P.BOX_T if code in (P.TARGET, P.AGENT_T, P.BOX_T) else P.BOX


def _leave(code: int) -> int:
    return P.TARGET if code in (P.AGENT_T, P.BOX_T, P.TARGET) else P.FLOOR


def pull(s: np.ndarray, d: int) -> np.ndarray | None:
    """Reverse move: the agent steps in direction d and drags the box behind it
    (if any). None if the step is blocked."""
    h, w = s.shape
    r, c = (int(v) for v in np.argwhere((s == P.AGENT) | (s == P.AGENT_T))[0])
    dr, dc = int(P.DIRS[d, 0]), int(P.DIRS[d, 1])
    nr, nc = r + dr, c + dc
    if not (0 <= nr < h and 0 <= nc < w) or s[nr, nc] not in (P.FLOOR, P.TARGET):
        return None
    out = s.copy()
    out[nr, nc] = _move_in(int(s[nr, nc]), agent=True)
    br, bc = r - dr, c - dc
    if 0 <= br < h and 0 <= bc < w and s[br, bc] in (P.BOX, P.BOX_T):
        out[r, c] = _move_in(_leave(int(s[r, c])), agent=False)
        out[br, bc] = _leave(int(s[br, bc]))
    else:
        out[r, c] = _leave(int(s[r, c]))
    return out


def solved_layout(rng: np.random.Generator, size: int = 10, n_boxes: int = 2,
                  wall_density: float = 0.12) -> np.ndarray:
    while True:
        g = P.sample_layout(rng, (size, size), n_boxes, wall_density)
        if (g == P.AGENT_T).any():
            continue
        g = g.copy()
        g[g == P.BOX] = P.FLOOR
        g[g == P.TARGET] = P.BOX_T
        return g


def bfs_plan(step, s0: np.ndarray, max_depth: int, max_nodes: int = 50_000,
             history: int = 1) -> list[int] | None:
    """Shortest action sequence that reaches a solved state under ``step``.

    With ``history=K > 1`` every search node keeps the last K imagined frames of
    the path that reached it (the start frame repeated at first), and ``step``
    gets (N, K, H, W) contexts: a model that reads the agent's heading sees the
    heading the path has built up, as it would when the plan is replayed. States
    are deduplicated on the last frame, so each keeps its shortest path's frames."""
    if P.is_solved(s0):
        return []
    seen = {s0.tobytes()}
    frontier = [np.repeat(s0[None], history, 0)]  # (K, H, W) per node
    paths: list[list[int]] = [[]]
    for _ in range(max_depth):
        f = np.stack(frontier)
        n = len(f)
        ctx = np.repeat(f, 4, axis=0)
        nxt = step(ctx[:, -1] if history == 1 else ctx, np.tile(np.arange(4), n))
        new_frontier, new_paths = [], []
        solved = P.is_solved(nxt)
        for j in range(4 * n):
            key = nxt[j].tobytes()
            if key in seen:
                continue
            path = paths[j // 4] + [j % 4]
            if solved[j]:
                return path
            seen.add(key)
            new_frontier.append(np.concatenate([ctx[j, 1:], nxt[j][None]]))
            new_paths.append(path)
            if len(seen) >= max_nodes:
                return None
        if not new_frontier:
            return None
        frontier, paths = new_frontier, new_paths
    return None


def exact_step(s: np.ndarray, a: np.ndarray) -> np.ndarray:
    return P.transition(s, a)


@dataclass
class PlanningSet:
    levels: np.ndarray  # (N, H, W)
    optimal: np.ndarray  # (N,) optimal number of moves


def make_planning_set(n: int, seed: int = 0, min_len: int = 4, max_len: int = 12,
                      pulls: int = 30, size: int = 10, n_boxes: int = 2,
                      wall_density: float = 0.12,
                      exclude_layouts: set[bytes] | None = None) -> PlanningSet:
    """Levels with optimal solutions of ``min_len``..``max_len`` moves."""
    rng = np.random.default_rng(seed)
    levels, optimal = [], []
    walls_seen: set[bytes] = set()
    while len(levels) < n:
        g = solved_layout(rng, size, n_boxes, wall_density)
        walls = (g == P.WALL).tobytes()
        if walls in walls_seen or (exclude_layouts and walls in exclude_layouts):
            continue
        for _ in range(pulls):
            moves = [m for m in (pull(g, d) for d in rng.permutation(4)) if m is not None]
            if not moves:
                break
            dragging = [m for m in moves if (m != g).sum() == 3]  # agent + box moved
            g = dragging[0] if dragging and rng.random() < 0.8 else moves[0]
        plan = bfs_plan(exact_step, g, max_len, max_nodes=200_000)
        if plan is None or len(plan) < min_len:
            continue
        walls_seen.add(walls)
        levels.append(g)
        optimal.append(len(plan))
    return PlanningSet(np.stack(levels), np.array(optimal))


def evaluate_planning(step, ps: PlanningSet, max_depth: int | None = None,
                      max_nodes: int = 50_000, history: int = 1) -> dict[str, float]:
    """Plan with ``step`` (the model), execute in the real env. ``history``: see bfs_plan."""
    found, success, ratio = [], [], []
    for g, opt in zip(ps.levels, ps.optimal):
        plan = bfs_plan(step, g, max_depth or int(opt) + 4, max_nodes, history)
        found.append(plan is not None)
        ok = False
        if plan is not None:
            s = g
            for a in plan:
                s = P.transition(s, a)
                if P.is_solved(s):
                    ok = True
                    break
        success.append(ok)
        if ok and plan is not None:
            ratio.append(len(plan) / opt)
    return {
        "plan_found": float(np.mean(found)),
        "plan_success": float(np.mean(success)),
        "plan_length_ratio": float(np.mean(ratio)) if ratio else float("nan"),
    }
