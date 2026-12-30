"""Step 6: planning with the world model on new box-world layouts.

Push-world levels: a fresh random layout is solved by construction (every box
on a target), then played backwards with random *pulls* (the agent steps away
and drags a box behind it along). Every pull is undone by a push, so the level
is solvable. Ice-world levels (a slide has no single-step inverse) are built
forwards: exact BFS from a random layout without targets, then the targets go
under the boxes of a reachable state in which every box has moved. Either way
the optimal solution length is then found by exact BFS. Layouts are fresh
random draws, checked against the training layouts.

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
from wm_grokking.envs import rules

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


def exact_step(env: str):
    """The exact rule of box world ``env`` as a planner step."""
    return rules(env).transition


def reachable(transition, s0: np.ndarray, max_depth: int, max_nodes: int) -> list[list[np.ndarray]]:
    """States first reached at each depth 0..max_depth under ``transition``
    (breadth-first, at most ``max_nodes`` states in all)."""
    seen = {s0.tobytes()}
    layers = [[s0]]
    for _ in range(max_depth):
        f = np.stack(layers[-1])
        nxt = transition(np.repeat(f, 4, axis=0), np.tile(np.arange(4), len(f)))
        new = []
        for g in nxt:
            k = g.tobytes()
            if k not in seen and len(seen) < max_nodes:
                seen.add(k)
                new.append(g)
        if not new:
            break
        layers.append(new)
    return layers


def ice_level(rng: np.random.Generator, size: int, n_boxes: int, wall_density: float,
              min_len: int, max_len: int) -> np.ndarray | None:
    """An Ice-world level whose targets lie under the boxes of a state reached in
    ``min_len``..``max_len`` moves where every box has left its start cell; None
    if the drawn layout has no such state."""
    g = P.sample_layout(rng, (size, size), n_boxes, wall_density)
    g = np.where(g == P.TARGET, P.FLOOR, g)
    g = np.where(g == P.BOX_T, P.BOX, g)
    g = np.where(g == P.AGENT_T, P.AGENT, g).astype(np.uint8)
    start = g == P.BOX
    layers = reachable(rules("iceworld").transition, g, max_len, 200_000)
    goals = [s for d in range(min_len, len(layers)) for s in layers[d]
             if not ((s == P.BOX) & start).any()]
    if not goals:
        return None
    end = goals[int(rng.integers(len(goals)))] == P.BOX
    level = g.copy()
    level[end & (g == P.FLOOR)] = P.TARGET
    level[end & (g == P.AGENT)] = P.AGENT_T
    return level


@dataclass
class PlanningSet:
    levels: np.ndarray  # (N, H, W)
    optimal: np.ndarray  # (N,) optimal number of moves


def make_planning_set(n: int, env: str, seed: int = 0, min_len: int = 4, max_len: int = 12,
                      pulls: int = 30, size: int = 10, n_boxes: int = 2,
                      wall_density: float = 0.12,
                      exclude_layouts: set[bytes] | None = None) -> PlanningSet:
    """Levels of box world ``env`` with optimal solutions of ``min_len``..``max_len`` moves."""
    rng = np.random.default_rng(seed)
    levels, optimal = [], []
    walls_seen: set[bytes] = set()
    while len(levels) < n:
        if env == "iceworld":
            g = ice_level(rng, size, n_boxes, wall_density, min_len, max_len)
            if g is None:
                continue
        else:
            g = solved_layout(rng, size, n_boxes, wall_density)
        walls = (g == P.WALL).tobytes()
        if walls in walls_seen or (exclude_layouts and walls in exclude_layouts):
            continue
        if env == "pushworld":
            for _ in range(pulls):
                moves = [m for m in (pull(g, d) for d in rng.permutation(4)) if m is not None]
                if not moves:
                    break
                dragging = [m for m in moves if (m != g).sum() == 3]  # agent + box moved
                g = dragging[0] if dragging and rng.random() < 0.8 else moves[0]
        plan = bfs_plan(exact_step(env), g, max_len, max_nodes=200_000)
        if plan is None or len(plan) < min_len:
            continue
        walls_seen.add(walls)
        levels.append(g)
        optimal.append(len(plan))
    return PlanningSet(np.stack(levels), np.array(optimal))


def evaluate_planning(step, ps: PlanningSet, env: str, max_depth: int | None = None,
                      max_nodes: int = 50_000, history: int = 1) -> dict[str, float]:
    """Plan with ``step`` (the model), execute in box world ``env``. ``history``: see bfs_plan."""
    transition = rules(env).transition
    found, success, ratio = [], [], []
    for g, opt in zip(ps.levels, ps.optimal):
        plan = bfs_plan(step, g, max_depth or int(opt) + 4, max_nodes, history)
        found.append(plan is not None)
        ok = False
        if plan is not None:
            s = g
            for a in plan:
                s = transition(s, a)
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
