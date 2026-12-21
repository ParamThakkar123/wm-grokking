"""Which transition class's errors does the planner hit, and which fix restores planning?

``audit`` plans every level with ``bfs_plan`` and scores every model query
against the exact rule, per transition class (eval/transitions.py):

    plan_success, plan_found
    q_<class>/n            queries of the class over all searches
    q_<class>/err          share with a wrong predicted grid
    q_<class>/permissive   share where the truth is "unchanged" but the prediction changes
    q_<class>/restrictive  share where the truth changes but the prediction does not
    fail_first/<class>     failed levels: class of the first wrong transition on the
                           executed path (it is on a real state, so never invalid);
                           fail_first/no_plan = no plan found
    exploit_ratio          error rate on the transitions of the found plans (as
                           imagined) / error rate over all queries

``diagnose`` adds ``plan_success_fix_<a+b>``: planning success when the exact
rule answers the queries of the named classes and the model the rest.
"""

from __future__ import annotations

import numpy as np

from wm_grokking.envs import pushworld as P
from wm_grokking.eval import transitions as TR
from wm_grokking.eval.planning import PlanningSet, bfs_plan, evaluate_planning

DEFAULT_FIXES = (("blocked_wall", "blocked_box"), ("push",), ("walk",),
                 ("blocked_wall", "blocked_box", "push"))


class CachedStep:
    """Memoised still-context step: ``(s (N,H,W), a (N,)) -> (N,H,W)``; each
    (state, action) reaches ``predict_grid`` once."""

    def __init__(self, predict_grid) -> None:
        self.predict_grid = predict_grid
        self.cache: dict[bytes, bytes] = {}

    def __call__(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.uint8)
        if s.ndim != 3:
            raise ValueError(f"CachedStep takes still contexts (N, H, W), got shape {s.shape}")
        a = np.asarray(a, dtype=np.int64).reshape(-1)
        n = len(s)
        if not n:
            return s.copy()
        keys = np.concatenate([s.reshape(n, -1), a.astype("<i8").view(np.uint8).reshape(n, 8)], 1)
        keys = [k.tobytes() for k in keys]
        miss = {}
        for i, k in enumerate(keys):
            if k not in self.cache and k not in miss:
                miss[k] = i
        if miss:
            idx = np.fromiter(miss.values(), np.int64, len(miss))
            pred = np.asarray(self.predict_grid(s[idx], a[idx]), dtype=np.uint8)
            for k, p in zip(miss, pred):
                self.cache[k] = p.tobytes()
        return np.frombuffer(b"".join(self.cache[k] for k in keys), np.uint8).reshape(s.shape).copy()


def oracle_step(step, fix):
    """The exact rule for queries whose class is in ``fix``, ``step`` for the rest."""
    unknown = set(fix) - set(TR.CLASSES)
    if unknown:
        raise ValueError(f"unknown transition classes {sorted(unknown)}")
    ids = [TR.CLASSES.index(c) for c in fix]

    def f(s: np.ndarray, a: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.uint8)
        a = np.asarray(a, dtype=np.int64).reshape(-1)
        cls = TR.classify(s, a)
        rule = np.isin(cls, ids)
        out = np.empty_like(s)
        if rule.any():
            out[rule] = TR.true_next(s[rule], a[rule], cls[rule])
        if (~rule).any():
            out[~rule] = step(s[~rule], a[~rule])
        return out

    return f


def _scores(s, a, pred):
    """Per query: class, wrong, permissive, restrictive."""
    cls = TR.classify(s, a)
    truth = TR.true_next(s, a, cls)
    flat = lambda x: x.reshape(len(x), -1)  # noqa: E731
    wrong = (flat(pred) != flat(truth)).any(1)
    same_t = (flat(truth) == flat(s)).all(1)
    same_p = (flat(pred) == flat(s)).all(1)
    return cls, wrong, same_t & ~same_p, ~same_t & same_p


def _rate(x: int, n: int) -> float:
    return x / n if n else float("nan")


def audit(step, ps: PlanningSet, max_nodes: int = 50_000) -> dict:
    k = len(TR.CLASSES)
    n, err, perm, restr = (np.zeros(k, np.int64) for _ in range(4))
    fail = dict.fromkeys([*TR.CLASSES, "no_plan"], 0)
    found = success = path_n = path_err = 0
    for g, opt in zip(ps.levels, ps.optimal):
        log = []

        def rec(s, a):
            p = step(s, a)
            log.append((np.asarray(s, np.uint8), np.asarray(a), np.asarray(p, np.uint8)))
            return p

        plan = bfs_plan(rec, g, int(opt) + 4, max_nodes)
        if log:
            cls, wrong, pm, rs = _scores(*(np.concatenate(x) for x in zip(*log)))
            n += np.bincount(cls, minlength=k)
            err += np.bincount(cls, wrong, minlength=k).astype(np.int64)
            perm += np.bincount(cls, pm, minlength=k).astype(np.int64)
            restr += np.bincount(cls, rs, minlength=k).astype(np.int64)
        if plan is None:
            fail["no_plan"] += 1
            continue
        found += 1
        real, ok = g, False
        for a in plan:
            real = P.transition(real, a)
            if P.is_solved(real):
                ok = True
                break
        success += ok
        imagined, first = g, None
        for a in plan:  # the planner's own predictions along the plan
            s, act = imagined[None], np.array([a])
            pred = step(s, act)
            cls, wrong, _, _ = _scores(s, act, pred)
            path_n += 1
            path_err += int(wrong[0])
            if wrong[0] and first is None:
                first = TR.CLASSES[cls[0]]
            imagined = pred[0]
        if not ok and first is not None:
            fail[first] += 1
    levels = len(ps.levels)
    n_fail = levels - success
    row: dict = {"plan_success": success / levels, "plan_found": found / levels,
                 "n_queries": int(n.sum()), "n_failed": n_fail}
    for i, c in enumerate(TR.CLASSES):
        row[f"q_{c}/n"] = int(n[i])
        row[f"q_{c}/err"] = _rate(int(err[i]), int(n[i]))
        row[f"q_{c}/permissive"] = _rate(int(perm[i]), int(n[i]))
        row[f"q_{c}/restrictive"] = _rate(int(restr[i]), int(n[i]))
    row |= {f"fail_first/{c}": _rate(v, n_fail) for c, v in fail.items()}
    overall = _rate(int(err.sum()), int(n.sum()))
    path = _rate(path_err, path_n)
    row["exploit_ratio"] = path / overall if overall and overall == overall else float("nan")
    return row


def diagnose(step, ps: PlanningSet, fixes=DEFAULT_FIXES, max_nodes: int = 50_000) -> dict:
    row = audit(step, ps, max_nodes)
    for fix in fixes:
        res = evaluate_planning(oracle_step(step, set(fix)), ps, max_nodes=max_nodes)
        row[f"plan_success_fix_{'+'.join(fix)}"] = res["plan_success"]
    return row
