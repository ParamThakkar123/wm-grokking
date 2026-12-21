"""What do models predict when a swapped-in move is blocked?

    python -m wm_grokking.blocked_diag runs/<a> runs/<b> --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5
    python -m wm_grokking.blocked_diag --audit data/habit/*

Same swap sets as common_swap.py (same ``--sets``, same layout filtering).
Over the blocked swaps (truth: nothing changes) each prediction is exactly one
of: ``acc`` (right), ``habit`` (the effect of repeating the previous move),
``through`` (the agent steps into the blocked cell) or ``other``, checked in
that order so the four shares sum to 1. Each is scored with the real context
and with a still context (every frame = the current one, past actions none).
``blocked_acc_reverse`` / ``blocked_acc_turn`` split the blocked swaps by the
swapped move relative to the previous one; ``moving_acc_still`` is the control.

Two counterfactual contexts keep the real current frame but change the
heading: ``_free`` (the last move was a free step from the previous agent cell,
the previous frame shows it; items with no such move are dropped and counted)
and ``_bump`` (the real context followed by a bump: the older real frames and
actions, then the current frame again with a blocked move as the last action). ``_still`` is the episode-start context, where the collector
never bumps, so it confounds "no heading" with "start of episode". At K = 1 the
counterfactual contexts equal the real one. ``blocked_acc_2b`` restricts the
blocked swaps to states with at least two blocked moves (always true of the
heading-blocked swaps), to compare like with like.

``hb_blocked_acc`` scores swaps at steps whose heading move (a_{t-1}) is itself
blocked, swapped for another blocked move. The collector bumps only then
(generate.py), so a model that sees the heading can learn "heading blocked =>
nothing happens" without learning blocked moves in general.

``--audit`` prints, for each dataset's train split, how blocked transitions
relate to the heading, and writes ``results/blocked_audit.json``. Scoring
overwrites ``<run>/blocked_diag.jsonl``: one row per checkpoint,
``<set name>/<metric>``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wm_grokking.analyze import load_model
from wm_grokking.common_swap import wall_keys
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import Split, load_info, load_split, read_manifest
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M


def through(s: np.ndarray, a: np.ndarray | int) -> np.ndarray:
    """The agent steps one cell in direction ``a``, overwriting what is there
    (unchanged if that cell is off the grid): the "ignore the wall" prediction."""
    state = np.asarray(s, np.uint8)
    single = state.ndim == 2
    g = (state[None] if single else state).copy()
    b, h, w = g.shape
    a = np.broadcast_to(np.asarray(a, np.int64).reshape(-1), (b,))
    r0, c0 = P.agent_positions(g)
    r1, c1 = r0 + P.DIRS[a, 0], c0 + P.DIRS[a, 1]
    idx = np.nonzero((r1 >= 0) & (r1 < h) & (c1 >= 0) & (c1 < w))[0]
    dst, here = g[idx, r1[idx], c1[idx]], g[idx, r0[idx], c0[idx]]
    g[idx, r1[idx], c1[idx]] = np.where((dst == P.TARGET) | (dst == P.BOX_T), P.AGENT_T, P.AGENT)
    g[idx, r0[idx], c0[idx]] = np.where(here == P.AGENT_T, P.TARGET, P.FLOOR)
    return g[0] if single else g


def still_context(frames: np.ndarray, h: M.Hist) -> tuple[np.ndarray, np.ndarray]:
    """Every frame the current one; no past actions."""
    cur = frames[:, -1]
    return np.repeat(cur[:, None], h.k, axis=1), np.full((len(cur), h.k - 1), h.none, np.int64)


def _none_past(n: int, h: M.Hist, last: np.ndarray) -> np.ndarray:
    p = np.full((n, h.k - 1), h.none, np.int64)
    p[:, -1] = last
    return p


def free_heading_context(frames: np.ndarray, h: M.Hist, seed: int = 0):
    """Keep the current frame; the last move is a free step into the agent's cell.

    The previous frame has the agent one step back along that move (its cell
    must be floor or target); earlier frames repeat it, earlier past actions are
    none. Returns ``(frames, past, keep)``; items with no such move have
    ``keep`` False (their context stays the real one). K = 1: unchanged."""
    n = len(frames)
    cur = frames[:, -1]
    if h.k == 1 or n == 0:
        return frames, np.zeros((n, h.k - 1), np.int64), np.ones(n, bool)
    height, width = cur.shape[1:]
    r, c = P.agent_positions(cur)
    idx = np.arange(n)
    prevs, valid = [], []
    for m in range(len(P.DIRS)):
        qr, qc = r - P.DIRS[m, 0], c - P.DIRS[m, 1]
        inside = (qr >= 0) & (qr < height) & (qc >= 0) & (qc < width)
        qr, qc = np.clip(qr, 0, height - 1), np.clip(qc, 0, width - 1)
        there = cur[idx, qr, qc]
        ok = inside & ((there == P.FLOOR) | (there == P.TARGET))
        pv = cur.copy()
        pv[idx, r, c] = np.where(cur[idx, r, c] == P.AGENT_T, P.TARGET, P.FLOOR)
        pv[idx, qr, qc] = np.where(there == P.TARGET, P.AGENT_T, P.AGENT)
        ok &= (P.transition(pv, m) == cur).all((1, 2))
        prevs.append(pv)
        valid.append(ok)
    valid = np.stack(valid)
    pick = np.where(valid, np.random.default_rng(seed).random(valid.shape), -1.0).argmax(0)
    keep = valid.any(0)
    prev = np.stack(prevs)[pick, idx]
    f = frames.copy()
    f[keep, :-1] = prev[keep][:, None]
    p = _none_past(n, h, pick)
    p[~keep] = h.none
    return np.where(keep[:, None, None, None], f, frames), p, keep


def bump_heading_context(frames: np.ndarray, past: np.ndarray, h: M.Hist, seed: int = 0):
    """The real context followed by a bump: the real older frames and actions are
    kept (oldest dropped), then the current frame again with a blocked move as
    the last action, as after a bump in training. Items whose state has no
    blocked move are dropped. K = 1: unchanged."""
    n = len(frames)
    cur = frames[:, -1]
    if h.k == 1 or n == 0:
        return frames, np.zeros((n, h.k - 1), np.int64), np.ones(n, bool)
    blocked = np.stack([(P.transition(cur, m) == cur).all((1, 2)) for m in range(len(P.DIRS))])
    pick = np.where(blocked, np.random.default_rng(seed).random(blocked.shape), -1.0).argmax(0)
    keep = blocked.any(0)
    f = np.concatenate([frames[:, 1:], cur[:, None]], axis=1)
    p = np.concatenate([past[:, 1:], pick[:, None]], axis=1).astype(np.int64)
    return np.where(keep[:, None, None, None], f, frames), np.where(keep[:, None], p, past), keep


@dataclass
class BlockedSets:
    swaps: M.SwapSet  # the shared swaps (as common_swap), real context of h.k frames
    prev: np.ndarray  # (M,) the previous move a_{t-1} of each swap
    hb: M.SwapSet  # heading-blocked swaps


def _blocked_tables(states: np.ndarray, spec: Any, n_actions: int):
    """Per step (flattened N*T) and action: is the move blocked, is it held out."""
    pre = states[:, :-1].reshape(-1, *states.shape[2:])
    blocked = np.stack([(spec.transition(pre, np.full(len(pre), a)) == pre).all((1, 2))
                        for a in range(n_actions)])
    held = np.stack([np.isin(spec.encode(P.local_config(pre, np.full(len(pre), a))), spec.holdout_enc)
                     for a in range(n_actions)])
    return blocked, held


def heading_blocked_swaps(split: Split, spec: Any, h: M.Hist, n_actions: int, seed: int = 0,
                          max_items: int = 2048) -> M.SwapSet:
    """Steps t >= 1 where the heading move a_{t-1} is blocked, with a swapped-in
    blocked move a' != a_{t-1} (truth = nothing changes). Real context."""
    rng = np.random.default_rng(seed)
    n, steps = split.actions.shape
    blocked, held = _blocked_tables(split.states, spec, n_actions)
    frames_all, past_all = M.episode_contexts(split.states, split.actions, h)
    keep = {"f": [], "p": [], "a": [], "t": []}
    cand = [(i, t) for i in range(n) for t in range(1, steps)
            if blocked[int(split.actions[i, t - 1]), i * steps + t]]
    for j in rng.permutation(len(cand)):
        if len(keep["a"]) >= max_items:
            break
        i, t = cand[j]
        k, prev = i * steps + t, int(split.actions[i, t - 1])
        opts = [a for a in range(n_actions) if a != prev and blocked[a, k] and not held[a, k]]
        if not opts:
            continue
        keep["f"].append(frames_all[k])
        keep["p"].append(past_all[k])
        keep["a"].append(int(rng.choice(opts)))
        keep["t"].append(split.states[i, t])
    hw = split.states.shape[2:]
    if not keep["a"]:
        return M.SwapSet(np.zeros((0, h.k, *hw), np.uint8), np.zeros((0, h.k - 1), np.int64),
                         np.zeros(0, np.int64), np.zeros((0, *hw), np.uint8),
                         np.zeros((0, *hw), np.uint8), np.zeros(0, bool))
    truth = np.stack(keep["t"])
    return M.SwapSet(np.stack(keep["f"]), np.stack(keep["p"]), np.array(keep["a"], np.int64),
                     truth, truth.copy(), np.ones(len(truth), bool))


def make_blocked_sets(split: Split, spec: Any, h: M.Hist, n_actions: int, seed: int = 0,
                      max_items: int = 2048) -> BlockedSets:
    # build with >= 2 frames so the previous move is in the context; the
    # selection does not depend on K, so these are common_swap's swaps
    hh = M.Hist(max(h.k, 2), h.none)
    ss = M.make_swap_set(split, spec, hh, n_actions, seed=seed, max_items=max_items)
    prev = ss.past[:, -1].copy()
    cut = hh.k - h.k
    ss = dataclasses.replace(ss, frames=ss.frames[:, cut:], past=ss.past[:, cut:])
    return BlockedSets(ss, prev, heading_blocked_swaps(split, spec, h, n_actions, seed, max_items))


def _same(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x == y).all(axis=(1, 2))


def _mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else float("nan")


def _n_blocked_moves(cur: np.ndarray) -> np.ndarray:
    return sum((P.transition(cur, m) == cur).all((1, 2)) for m in range(len(P.DIRS)))


def _contexts(frames: np.ndarray, past: np.ndarray, h: M.Hist) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """(tag, frames, past, keep) for the real context and the three counterfactual ones."""
    ones = np.ones(len(frames), bool)
    sf, sp = still_context(frames, h)
    ff, fp, fk = free_heading_context(frames, h)
    bf, bp, bk = bump_heading_context(frames, past, h)
    return [("", frames, past, ones), ("_still", sf, sp, ones), ("_free", ff, fp, fk), ("_bump", bf, bp, bk)]


def blocked_probe(bs: BlockedSets, predict: M.Predictor, h: M.Hist) -> dict[str, float]:
    ss, hb = bs.swaps, bs.hb
    b = ss.blocked if ss.blocked is not None else np.zeros(0, bool)
    out: dict[str, float] = {"n": len(ss.action), "n_blocked": int(b.sum()), "n_hb": len(hb.action)}
    cur = ss.frames[:, -1]
    thru = through(cur, ss.action) if len(cur) else cur
    dot = (P.DIRS[bs.prev] * P.DIRS[ss.action]).sum(1) if len(cur) else np.zeros(0, int)
    rev, turn = b & (dot == -1), b & (dot == 0)
    two = b & ((_n_blocked_moves(cur) >= 2) if len(cur) else b)
    out["n_reverse"], out["n_turn"], out["n_blocked_2b"] = int(rev.sum()), int(turn.sum()), int(two.sum())
    ctx_s, ctx_h = _contexts(ss.frames, ss.past, h), _contexts(hb.frames, hb.past, h)
    for (tag, f, p, keep), (_, hf, hp, hkeep) in zip(ctx_s, ctx_h):
        if len(cur):
            pred = M.call(predict, f, ss.action, p, h)["grid"]
            acc = _same(pred, ss.truth)
            hab = _same(pred, ss.habit) & ~acc
            thr = _same(pred, thru) & ~acc & ~hab
            oth = ~(acc | hab | thr)
        else:
            acc = hab = thr = oth = np.zeros(0, bool)
        if tag in ("", "_still"):
            for name, v in (("acc", acc), ("habit", hab), ("through", thr), ("other", oth)):
                out[f"blocked_{name}{tag}"] = _mean(v[b])
        else:
            out[f"blocked_acc{tag}"] = _mean(acc[b & keep])
            out[f"n_blocked{tag}"] = int((b & keep).sum())
        out[f"blocked_acc_2b{tag}"] = _mean(acc[two & keep])
        if tag == "":
            out["blocked_acc_reverse"], out["blocked_acc_turn"] = _mean(acc[rev]), _mean(acc[turn])
        elif tag == "_still":
            out["moving_acc_still"] = _mean(acc[~b])
        if len(hb.action):
            ok = _same(M.call(predict, hf, hb.action, hp, h)["grid"], hb.truth)
        else:
            ok = np.zeros(0, bool)
        out[f"hb_blocked_acc{tag}"] = _mean(ok[hkeep])
        if tag in ("_free", "_bump"):
            out[f"n_hb{tag}"] = int(hkeep.sum())
    return out


def audit_blocked(split: Split) -> dict[str, float]:
    """Blocked transitions of a split. ``blocked_share`` is over all transitions;
    the other two over blocked ones at t >= 1 (t = 0 has no heading)."""
    n, steps = split.actions.shape
    pre = split.states[:, :-1].reshape(-1, *split.states.shape[2:])
    a = split.actions.reshape(-1)
    t = np.tile(np.arange(steps), n)
    blocked = (P.transition(pre, a) == pre).all((1, 2))
    prev = np.roll(a, 1)
    known = blocked & (t >= 1)
    heading = (P.transition(pre, np.where(t >= 1, prev, 0)) == pre).all((1, 2))
    return {"n_transitions": int(len(a)), "n_blocked": int(blocked.sum()), "n_blocked_known": int(known.sum()),
            "blocked_share": _mean(blocked),
            "blocked_heading_blocked": _mean(heading[known]),
            "blocked_repeat": _mean((a == prev)[known])}


def _predictor(config: dict, ckpt: Path, info, device):
    if config.get("model") == "dreamer3":
        from wm_grokking.dreamer_wm import load_predictor
        return load_predictor(ckpt, info, device)
    model, step = load_model(ckpt, info, device)
    return M.model_predictor(model, device), step


def select_ckpts(paths: list[Path], steps: list[int] | None) -> list[Path]:
    """All checkpoints, or for each requested step the nearest existing one (once each)."""
    paths = sorted(paths)
    if not steps:
        return paths
    at = {int(re.search(r"step_(\d+)", p.name)[1]): p for p in paths}
    picked = {min(at, key=lambda s: abs(s - want)) for want in steps}
    return [at[s] for s in sorted(picked)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--sets", nargs="+", help="Push-world datasets whose test_new gives the swaps")
    ap.add_argument("--max-items", type=int, default=2048, help="swaps per set")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", nargs="+", type=int, help="score the checkpoints nearest these steps (default: all)")
    ap.add_argument("--audit", nargs="+", metavar="DATA", help="audit the train split of these datasets")
    ap.add_argument("--audit-out", default="results/blocked_audit.json")
    args = ap.parse_args(argv)

    if args.audit:
        res = {}
        for d in args.audit:
            res[Path(d).name] = audit_blocked(load_split(d, "train"))
            print(Path(d).name, json.dumps(res[Path(d).name]), flush=True)
        out = Path(args.audit_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    if not args.runs:
        return
    if not args.sets:
        ap.error("--sets is required to score runs")
    if len({Path(d).name for d in args.sets}) != len(args.sets):
        ap.error("--sets need distinct directory names")

    skipped, runs, configs = [], [], []
    for r in map(Path, args.runs):
        if not (r / "config.json").exists():
            skipped.append(f"{r.name}: no config.json")
        elif not list((r / "ckpt").glob("step_*.pt")):
            skipped.append(f"{r.name}: no checkpoints yet")
        else:
            runs.append(r)
            configs.append(json.loads((r / "config.json").read_text()))
    for s in skipped:
        print("skipped", s, flush=True)
    if not runs:
        return

    specs = {d: G.spec_from_manifest(read_manifest(d)) for d in {*args.sets, *(c["data"] for c in configs)}}
    if any(s.name != "pushworld" for s in specs.values()):
        ap.error("Push-world only")
    if len({tuple(sorted(int(x) for x in s.holdout_enc)) for s in specs.values()}) != 1:
        ap.error("the datasets hold out different configurations")
    seen: set[bytes] = set()  # layouts as in common_swap: none from any run's training data
    for d in {c["data"] for c in configs}:
        seen.update(wall_keys(load_split(d, "train")))
    tests = {}
    for d in args.sets:
        sp = load_split(d, "test_new")
        tests[d] = sp.take([i for i, k in enumerate(wall_keys(sp)) if k not in seen])

    sets: dict = {}
    failed: list[str] = []
    device = torch.device(args.device)
    for run, c in zip(runs, configs):
        info = load_info(c["data"])
        h = M.Hist(c.get("history", 1), info.n_actions)
        rows, err = [], None
        for ckpt in select_ckpts(list((run / "ckpt").glob("step_*.pt")), args.steps):
            try:
                pred, step = _predictor(c, ckpt, info, device)
            except (RuntimeError, EOFError, OSError, pickle.UnpicklingError) as e:  # still being written
                err = e
                print(f"{run.name}: {ckpt.name} unreadable ({e.__class__.__name__}), skipped", flush=True)
                continue
            row: dict = {"step": step}
            for d, sp in tests.items():
                if (d, h.k) not in sets:
                    sets[d, h.k] = make_blocked_sets(sp, specs[d], h, info.n_actions, max_items=args.max_items)
                row |= {f"{Path(d).name}/{k}": v for k, v in blocked_probe(sets[d, h.k], pred, h).items()}
            rows.append(row)
        if not rows and err is not None:
            print(f"{run.name}: every checkpoint unreadable ({err.__class__.__name__}), run skipped", flush=True)
            failed.append(run.name)
            continue
        (run / "blocked_diag.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{run.name}: {len(rows)} checkpoints", flush=True)
    if failed:
        raise SystemExit(f"unreadable runs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
