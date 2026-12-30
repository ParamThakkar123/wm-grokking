"""Planning with the exact rule made wrong on a class of transitions.

    python -m wm_grokking.false_path --levels 200 --exclude-data data/habit/push_r0.5_b0.5 \\
        --q 0 0.001 0.003 0.01 0.03 0.1 0.3 1 --seeds 0 1 2 --workers 4 --out results/false_path

No learned model: BFS plans with ``P.transition``, except that a transition of
the targeted class is predicted wrongly when a hash of (state, action, seed)
falls below q, so a query always gets the same answer. Kinds:

  through_wall  a move blocked by an on-grid wall: the agent walks into the wall
                cell (the wall is gone from the imagined grid);
  stall         any move that changes the state is predicted as no change;
  stall_push    pushes only are predicted as no change;
  push_blocked  a push blocked by an on-grid wall is predicted as a push: the
                box moves into the wall cell (overwriting it), the agent follows.
                A box pushed against a box stays correct (no box is lost).

Levels are the paper's (``make_planning_set(n, seed=0)`` without the training
layouts of ``--exclude-data``). Writes ``<out>/rows.jsonl`` (one row per kind, q,
seed and level; finished (kind, q, seed) groups are skipped on rerun), then
``<paper>/false_path.tex`` (macros, prefix FP) and ``<paper>/fig_false_path``.
``n_targeted`` counts the targeted-class (state, action) queries BFS makes; at
q = 0 it is the M of the rough law success ~ (1 - q)^M, a lower bound here: if no
query among those of the exact search errs, the faulty search is the exact one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wm_grokking.envs import pushworld as P
from wm_grokking.eval.planning import bfs_plan, make_planning_set

KINDS = ("through_wall", "stall", "stall_push", "push_blocked")
WALK, PUSH, WALL, EDGE, BOX_BLOCKED, INVALID, BOX_EDGE, BOX_WALL = range(8)
CLASS_NAMES = ("walk", "push", "wall", "edge", "box_blocked", "invalid", "box_edge", "box_wall")
_TARGET = {
    "through_wall": lambda c: c == WALL,
    "stall": lambda c: (c == WALK) | (c == PUSH),
    "stall_push": lambda c: c == PUSH,
    "push_blocked": lambda c: c == BOX_WALL,
}
DEFAULT_Q = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1)
SHORT_MAX = 7  # optimal length 4-7 vs 8-12


def _batch(state, action) -> tuple[np.ndarray, np.ndarray, bool]:
    s = np.asarray(state, dtype=np.uint8)
    single = s.ndim == 2
    s = s[None] if single else s
    a = np.broadcast_to(np.asarray(action, dtype=np.int64).reshape(-1), (len(s),))
    return s, a, single


def transition_class(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Class code (``CLASS_NAMES``) of each true transition; grids without exactly
    one agent are ``INVALID``."""
    s, a, _ = _batch(state, action)
    if len(s) == 0:
        return np.zeros(0, dtype=np.int64)
    h, w = s.shape[1:]
    n_agents = ((s == P.AGENT) | (s == P.AGENT_T)).sum((1, 2))
    r, c = P.agent_positions(s)
    r1, c1 = r + P.DIRS[a, 0], c + P.DIRS[a, 1]
    inside = (r1 >= 0) & (r1 < h) & (c1 >= 0) & (c1 < w)
    cfg = P.local_config(s, a)
    t1, t2 = cfg[:, 2], cfg[:, 3]
    free2 = (t2 == P.FLOOR) | (t2 == P.TARGET)
    box1 = (t1 == P.BOX) | (t1 == P.BOX_T)
    r2, c2 = r + 2 * P.DIRS[a, 0], c + 2 * P.DIRS[a, 1]
    inside2 = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
    cls = np.full(len(s), BOX_BLOCKED, dtype=np.int64)
    cls[box1 & (t2 == P.WALL) & inside2] = BOX_WALL
    cls[~inside2] = BOX_EDGE
    cls[box1 & free2] = PUSH
    cls[(t1 == P.FLOOR) | (t1 == P.TARGET)] = WALK
    cls[(t1 == P.WALL) & inside] = WALL
    cls[~inside] = EDGE
    cls[n_agents != 1] = INVALID
    return cls


def _uniform(state_bytes: bytes, action: int, seed: int) -> float:
    key = int(seed).to_bytes(8, "little", signed=True)
    digest = hashlib.blake2b(state_bytes + bytes([action]), digest_size=8, key=key).digest()
    return int.from_bytes(digest, "big") / 2.0**64


def faulty_step(kind: str, q: float, seed: int):
    """The exact rule, wrong with probability q on the targeted class (see module doc)."""
    if kind not in _TARGET:
        raise ValueError(f"kind must be one of {KINDS}; got {kind!r}")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1]; got {q}")

    def step(state, action):
        s, a, single = _batch(state, action)
        out = P.transition(s, a)
        if q > 0 and len(s):
            hit = np.nonzero(_TARGET[kind](transition_class(s, a)))[0]
            if q < 1 and len(hit):
                keep = [_uniform(s[i].tobytes(), int(a[i]), seed) < q for i in hit]
                hit = hit[np.array(keep, dtype=bool)]
            if kind == "through_wall":
                for i in hit:
                    r0, c0 = (int(v[0]) for v in P.agent_positions(s[i : i + 1]))
                    r1, c1 = r0 + int(P.DIRS[a[i], 0]), c0 + int(P.DIRS[a[i], 1])
                    out[i, r1, c1] = P.AGENT
                    out[i, r0, c0] = P.TARGET if s[i, r0, c0] == P.AGENT_T else P.FLOOR
            elif kind == "push_blocked":
                for i in hit:
                    r0, c0 = (int(v[0]) for v in P.agent_positions(s[i : i + 1]))
                    dr, dc = int(P.DIRS[a[i], 0]), int(P.DIRS[a[i], 1])
                    box = int(s[i, r0 + dr, c0 + dc])
                    out[i, r0 + 2 * dr, c0 + 2 * dc] = P.BOX
                    out[i, r0 + dr, c0 + dc] = P.AGENT_T if box == P.BOX_T else P.AGENT
                    out[i, r0, c0] = P.TARGET if s[i, r0, c0] == P.AGENT_T else P.FLOOR
            else:
                out[hit] = s[hit]
        return out[0] if single else out

    return step


@dataclass
class Queries:
    total: int = 0
    targeted: int = 0


def count_queries(step, kind: str):
    """Wrap ``step``; the returned ``Queries`` counts all queries and those of class ``kind``."""
    counts = Queries()

    def wrapped(state, action):
        s, a, _ = _batch(state, action)
        counts.total += len(s)
        if len(s):
            counts.targeted += int(_TARGET[kind](transition_class(s, a)).sum())
        return step(state, action)

    return wrapped, counts


def plan_level(kind: str, q: float, seed: int, level: np.ndarray, optimal: int,
               max_nodes: int = 50_000) -> dict:
    """BFS on one level with the faulty rule, then execute the plan in the real one.
    No plan (node cap, depth cap, empty frontier) is a failure row."""
    step, counts = count_queries(faulty_step(kind, q, seed), kind)
    plan = bfs_plan(step, level, optimal + 4, max_nodes)
    ok = False
    if plan is not None:
        s = level
        for a in plan:
            s = P.transition(s, a)
            if P.is_solved(s):
                ok = True
                break
    return {"kind": kind, "q": q, "seed": seed, "optimal": optimal, "found": plan is not None,
            "success": ok, "plan_len": None if plan is None else len(plan),
            "n_targeted": counts.targeted}


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

_LEVELS: np.ndarray
_OPTIMAL: np.ndarray


def _init(levels, optimal):
    global _LEVELS, _OPTIMAL
    _LEVELS, _OPTIMAL = levels, optimal


def _group(task):
    kind, q, seed, max_nodes = task
    rows = []
    for i, (g, o) in enumerate(zip(_LEVELS, _OPTIMAL)):
        rows.append({**plan_level(kind, q, seed, g, int(o), max_nodes), "level": i})
    return task, rows


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _dedupe(rows: list[dict]) -> list[dict]:
    return list({(r["kind"], r["q"], r["seed"], r["level"]): r for r in rows}.values())


# --------------------------------------------------------------------------
# Summary, macros, figure
# --------------------------------------------------------------------------


def summarise(rows: list[dict]) -> dict:
    out = {}
    for kind in KINDS:
        rk = [r for r in _dedupe(rows) if r["kind"] == kind]
        if not rk:
            continue
        qs = sorted({r["q"] for r in rk})
        exact = {r["level"]: r for r in rk if r["q"] == 0}
        m = {lv: r["n_targeted"] for lv, r in exact.items()}

        def mean(sel, key="success"):
            return float(np.mean([r[key] for r in sel])) if sel else float("nan")

        d = {"success": {}, "found": {}, "seed_range": {}, "predicted": {},
             "by_length": {"short": {}, "long": {}}, "by_length_predicted": {"short": {}, "long": {}},
             "mean_queries": float(np.mean(list(m.values()))) if m else float("nan")}
        for q in qs:
            sel = [r for r in rk if r["q"] == q]
            d["success"][q] = mean(sel)
            d["found"][q] = mean(sel, "found")
            per_seed = [mean([r for r in sel if r["seed"] == s]) for s in sorted({r["seed"] for r in sel})]
            d["seed_range"][q] = (min(per_seed), max(per_seed))
            d["predicted"][q] = float(np.mean([(1 - q) ** m[lv] for lv in m])) if m else float("nan")
            for name, pick in (("short", lambda o: o <= SHORT_MAX), ("long", lambda o: o > SHORT_MAX)):
                sub = [r for r in sel if pick(r["optimal"])]
                d["by_length"][name][q] = mean(sub)
                lv = [x for x in m if pick(exact[x]["optimal"])]
                d["by_length_predicted"][name][q] = float(np.mean([(1 - q) ** m[x] for x in lv])) if lv else float("nan")
        d["n_short"] = sum(1 for r in exact.values() if r["optimal"] <= SHORT_MAX)
        d["n_long"] = len(exact) - d["n_short"]
        gaps = [abs(d["success"][q] - d["predicted"][q]) for q in qs if m]
        d["max_gap"] = max(gaps) if gaps else float("nan")
        # c: fraction of the queries that matter, success ~ mean over levels of (1-q)^(c M)
        if m:
            cs = np.logspace(-6, 0, 241)
            loss = [sum((d["success"][q] - np.mean([(1 - q) ** (c * m[lv]) for lv in m])) ** 2 for q in qs) for c in cs]
            d["scale"] = float(cs[int(np.argmin(loss))])
        else:
            d["scale"] = float("nan")
        out[kind] = d
    return out


_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def q_word(q: float) -> str:
    """Letters-only name of q: 0 -> Zero, 1 -> One, 0.003 -> PointZeroZeroThree."""
    text = f"{q:.6f}".rstrip("0").rstrip(".")
    if text.startswith("0."):
        text = text[1:]
    return "".join("Point" if ch == "." else _DIGITS[int(ch)] for ch in text)


def _camel(kind: str) -> str:
    return "".join(p.capitalize() for p in kind.split("_"))


def _pct(x: float) -> str:
    return "--" if x != x else f"{100 * x:.0f}"


def _num(x: float) -> str:
    return "--" if x != x else f"{x:,.0f}".replace(",", "{,}")


def write_macros(summ: dict, path: Path, levels: int, seeds: list[int], max_nodes: int) -> None:
    lines = [f"\\newcommand{{\\FPLevels}}{{{levels}}}", f"\\newcommand{{\\FPSeeds}}{{{len(seeds)}}}",
             f"\\newcommand{{\\FPMaxNodes}}{{{_num(max_nodes)}}}"]
    for kind, d in summ.items():
        k = _camel(kind)
        lines += [f"\\newcommand{{\\FP{k}Queries}}{{{_num(d['mean_queries'])}}}",
                  f"\\newcommand{{\\FP{k}MaxGap}}{{{_pct(d['max_gap'])}}}",
                  f"\\newcommand{{\\FP{k}Scale}}{{{d['scale']:.1g}}}"]
        for q in d["success"]:
            w = q_word(q)
            lines += [f"\\newcommand{{\\FP{k}{w}}}{{{_pct(d['success'][q])}}}",
                      f"\\newcommand{{\\FP{k}Found{w}}}{{{_pct(d['found'][q])}}}",
                      f"\\newcommand{{\\FP{k}Pred{w}}}{{{_pct(d['predicted'][q])}}}",
                      f"\\newcommand{{\\FP{k}Min{w}}}{{{_pct(d['seed_range'][q][0])}}}",
                      f"\\newcommand{{\\FP{k}Max{w}}}{{{_pct(d['seed_range'][q][1])}}}"]
        if kind == "through_wall":
            lines += [f"\\newcommand{{\\FPNShort}}{{{d['n_short']}}}", f"\\newcommand{{\\FPNLong}}{{{d['n_long']}}}"]
            for name in ("short", "long"):
                for q in d["success"]:
                    lines.append(f"\\newcommand{{\\FP{k}{name.capitalize()}{q_word(q)}}}{{{_pct(d['by_length'][name][q])}}}")
    path.write_text("\n".join(lines) + "\n")


COLOR = {"through_wall": "#d94801", "stall": "#2171b5", "stall_push": "#6a51a3", "push_blocked": "#238b45"}
LABEL = {"through_wall": "through wall", "stall": "stall (any move)", "stall_push": "stall (pushes)",
         "push_blocked": "blocked push goes through"}


def fig_false_path(summ: dict, out: Path) -> None:
    from wm_grokking.paper_results import _plt, _save

    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)

    def style(ax):
        ax.set_xscale("symlog", linthresh=1e-3, linscale=0.4)
        ax.set_xticks([0, 1e-3, 1e-2, 1e-1, 1])
        ax.set_xticklabels(["0", "0.001", "0.01", "0.1", "1"])
        ax.set_xlim(-2e-4, 1.2)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("error rate $q$ on the targeted class")

    for kind, d in summ.items():
        qs = sorted(d["success"])
        ax = axes[0]
        ax.plot(qs, [d["success"][q] for q in qs], "o-", ms=3, color=COLOR[kind], label=LABEL[kind])
        ax.fill_between(qs, [d["seed_range"][q][0] for q in qs], [d["seed_range"][q][1] for q in qs],
                        color=COLOR[kind], alpha=0.18, lw=0)
        ax.plot(qs, [d["predicted"][q] for q in qs], "--", color=COLOR[kind], lw=0.9)
    style(axes[0])
    axes[0].set_ylabel("planning success")
    axes[0].set_title(r"success; dashed: mean $(1-q)^M$")
    axes[0].legend(fontsize=6.5, loc="lower left")
    d = summ.get("through_wall")
    if d:
        qs = sorted(d["success"])
        for name, ls, lab in (("short", "-", f"optimal 4\u2013{SHORT_MAX} moves"), ("long", ":", f"optimal {SHORT_MAX + 1}\u201312 moves")):
            shade = "#fdae6b" if name == "short" else "#d94801"
            axes[1].plot(qs, [d["by_length"][name][q] for q in qs], "o", ls=ls, ms=3, color=shade, label=lab)
            axes[1].plot(qs, [d["by_length_predicted"][name][q] for q in qs], "--", color=shade, lw=0.9)
        style(axes[1])
        axes[1].set_title("through wall, by optimal length")
        axes[1].legend(fontsize=6.5, loc="lower left")
    _save(fig, out, "fig_false_path")
    plt.close(fig)


# --------------------------------------------------------------------------


PLANNING_SET = {"seed": 0}  # other make_planning_set parameters are its defaults


def check_meta(out: Path, meta: dict, fresh: bool) -> None:
    """Rows are only valid for the settings that made them: record these in
    meta.json and refuse a rerun with different ones unless ``fresh``."""
    path, rows = out / "meta.json", out / "rows.jsonl"
    if fresh:
        rows.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
    if rows.exists() and rows.stat().st_size:
        old = json.loads(path.read_text()) if path.exists() else None
        if old != meta:
            raise SystemExit(f"{rows} was made with settings {old}, not {meta}; rerun with --fresh to discard it")
    path.write_text(json.dumps(meta, indent=1) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, default=200)
    ap.add_argument("--exclude-data", default=None, help="dataset whose training layouts the levels avoid")
    ap.add_argument("--q", type=float, nargs="+", default=list(DEFAULT_Q))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    ap.add_argument("--max-nodes", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/false_path")
    ap.add_argument("--paper", default="results/paper")
    ap.add_argument("--fresh", action="store_true", help="discard rows made with other settings")
    args = ap.parse_args(argv)
    out, paper = Path(args.out), Path(args.paper)
    out.mkdir(parents=True, exist_ok=True)
    paper.mkdir(parents=True, exist_ok=True)

    walls = None
    if args.exclude_data:
        from wm_grokking.data.dataset import load_split

        walls = {(st[0] == P.WALL).tobytes() for st in load_split(args.exclude_data, "train").states}
    ps = make_planning_set(args.levels, "pushworld", **PLANNING_SET, exclude_layouts=walls)

    qs = sorted({float(q) for q in args.q} | {0.0})  # q = 0 gives M
    rows_path = out / "rows.jsonl"
    check_meta(out, {"levels": args.levels, "exclude_data": args.exclude_data, "max_nodes": args.max_nodes,
                     "planning_set": PLANNING_SET}, args.fresh)
    have = _dedupe(read_rows(rows_path))
    done = {}
    for r in have:
        done.setdefault((r["kind"], r["q"], r["seed"]), set()).add(r["level"])
    full = set(range(args.levels))
    # q = 0 and q = 1 do not depend on the seed: run and stored once (first seed)
    tasks = []
    for kind in args.kinds:
        for q in qs:
            for seed in (args.seeds[:1] if q in (0.0, 1.0) else args.seeds):
                if done.get((kind, q, seed)) != full:
                    tasks.append((kind, q, seed, args.max_nodes))
    tasks.sort(key=lambda t: -t[1])  # the slow ones first

    def save(task, rows):
        kind, q, seed, _ = task
        with open(rows_path, "a") as fh:
            for r in rows:
                fh.write(json.dumps({**r, "seed": seed}) + "\n")
        print(f"{kind} q={q} seed={seed}: success {np.mean([r['success'] for r in rows]):.2f}", flush=True)

    if args.workers <= 1:
        _init(ps.levels, ps.optimal)
        for task in tasks:
            save(*_group(task))
    else:
        with Pool(args.workers, _init, (ps.levels, ps.optimal)) as pool:
            for task, rows in pool.imap_unordered(_group, tasks):
                save(task, rows)

    grid = {(k, q, s) for k in args.kinds for q in qs for s in args.seeds}
    rows = [r for r in _dedupe(read_rows(rows_path))
            if (r["kind"], r["q"], r["seed"]) in grid and r["level"] < args.levels]
    summ = summarise(rows)
    write_macros(summ, paper / "false_path.tex", args.levels, args.seeds, args.max_nodes)
    fig_false_path(summ, paper)


if __name__ == "__main__":
    main()
