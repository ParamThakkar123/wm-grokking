"""Which transition class's errors does the planner hit, and which fix restores planning?

Planning here is still-context planning, as analyze.py's ``plan_success``: every
query is a single frame (repeated for K > 1 models), not plan_history.py's
threaded path history.

``audit`` plans every level with ``bfs_plan`` and scores every model query
against the exact rule, per transition class (eval/transitions.py):

    plan_success, plan_found
    q_<class>/n            queries of the class over all searches
    q_<class>/err          share with a wrong predicted grid; for ``invalid`` this is
                           a convention: the grid has no legal move, so any
                           predicted change counts as wrong
    q_<class>/permissive   share where the truth is "unchanged" but the prediction changes
    q_<class>/restrictive  share where the truth changes but the prediction does not
    fail_first/<class>     failed levels: class of the first wrong transition on the
                           executed path (it is on a real state, so never invalid);
                           fail_first/no_plan = no plan found
    path_<class>/n, /err   transitions of all found plans as imagined (the model's
                           own predictions along the plan, after a first error too)
    exploit_<class>        path_<class>/err / q_<class>/err
    exploit_ratio          path error rate (all classes) / error rate over all
                           queries (all classes, invalid included); the class mix
                           differs, so read exploit_<class> as well
    exploit_ratio_failed   as exploit_ratio, on failed plans only, up to and
                           including their first wrong transition

``diagnose`` adds ``plan_success_fix_<a+b>``: planning success when the exact
rule answers the queries of the named classes and the model the rest. It goes
level by level and clears a ``CachedStep`` cache after each level.
"""

from __future__ import annotations

import numpy as np

from wm_grokking.envs import pushworld as P
from wm_grokking.envs import rules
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

    def clear(self) -> None:
        self.cache.clear()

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


def oracle_step(step, fix, env: str):
    """The exact rule of ``env`` for queries whose class is in ``fix``, ``step`` for the rest."""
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
            out[rule] = TR.true_next(s[rule], a[rule], env, cls[rule])
        if (~rule).any():
            out[~rule] = step(s[~rule], a[~rule])
        return out

    return f


def _scores(s, a, pred, env: str):
    """Per query: class, wrong, permissive, restrictive."""
    cls = TR.classify(s, a)
    truth = TR.true_next(s, a, env, cls)
    flat = lambda x: x.reshape(len(x), -1)  # noqa: E731
    wrong = (flat(pred) != flat(truth)).any(1)
    same_t = (flat(truth) == flat(s)).all(1)
    same_p = (flat(pred) == flat(s)).all(1)
    return cls, wrong, same_t & ~same_p, ~same_t & same_p


def _rate(x: int, n: int) -> float:
    return x / n if n else float("nan")


def _level(step, g: np.ndarray, opt: int, max_nodes: int, env: str) -> dict:
    """Raw counts for one level."""
    k = len(TR.CLASSES)
    c = {name: np.zeros(k, np.int64) for name in ("n", "err", "perm", "restr", "path_n", "path_err")}
    c |= {"found": 0, "success": 0, "fail": None, "fail_n": 0, "fail_err": 0}
    log = []

    def rec(s, a):
        p = step(s, a)
        log.append((np.asarray(s, np.uint8), np.asarray(a), np.asarray(p, np.uint8)))
        return p

    plan = bfs_plan(rec, g, opt + 4, max_nodes)
    if log:
        cls, wrong, pm, rs = _scores(*(np.concatenate(x) for x in zip(*log)), env)
        for name, w in (("n", None), ("err", wrong), ("perm", pm), ("restr", rs)):
            c[name] += np.bincount(cls, w, minlength=k).astype(np.int64)
    if plan is None:
        c["fail"] = "no_plan"
        return c
    c["found"] = 1
    real, ok = g, False
    for a in plan:
        real = rules(env).transition(real, a)
        if P.is_solved(real):
            ok = True
            break
    c["success"] = int(ok)
    imagined, first, upto = g, None, 0
    for a in plan:  # the planner's own predictions along the plan
        s, act = imagined[None], np.array([a])
        pred = step(s, act)
        cls, wrong, _, _ = _scores(s, act, pred, env)
        c["path_n"][cls[0]] += 1
        c["path_err"][cls[0]] += int(wrong[0])
        if first is None:
            upto += 1
            if wrong[0]:
                first = TR.CLASSES[cls[0]]
        imagined = pred[0]
    if not ok and first is not None:
        c["fail"], c["fail_n"], c["fail_err"] = first, upto, 1
    return c


def _summary(counts: list[dict]) -> dict:
    tot = {k: sum(c[k] for c in counts) for k in ("n", "err", "perm", "restr", "path_n", "path_err",
                                                     "found", "success", "fail_n", "fail_err")}
    levels = len(counts)
    n_fail = levels - tot["success"]
    n, err = tot["n"], tot["err"]
    row: dict = {"plan_success": tot["success"] / levels, "plan_found": tot["found"] / levels,
                 "n_queries": int(n.sum()), "n_failed": n_fail}
    for i, c in enumerate(TR.CLASSES):
        row[f"q_{c}/n"] = int(n[i])
        row[f"q_{c}/err"] = _rate(int(err[i]), int(n[i]))
        row[f"q_{c}/permissive"] = _rate(int(tot["perm"][i]), int(n[i]))
        row[f"q_{c}/restrictive"] = _rate(int(tot["restr"][i]), int(n[i]))
    fails = [c["fail"] for c in counts]
    row |= {f"fail_first/{c}": _rate(fails.count(c), n_fail) for c in [*TR.CLASSES, "no_plan"]}
    for i, c in enumerate(TR.CLASSES):
        row[f"path_{c}/n"] = int(tot["path_n"][i])
        row[f"path_{c}/err"] = _rate(int(tot["path_err"][i]), int(tot["path_n"][i]))
        row[f"exploit_{c}"] = _ratio(row[f"path_{c}/err"], row[f"q_{c}/err"])
    overall = _rate(int(err.sum()), int(n.sum()))
    row["exploit_ratio"] = _ratio(_rate(int(tot["path_err"].sum()), int(tot["path_n"].sum())), overall)
    row["exploit_ratio_failed"] = _ratio(_rate(tot["fail_err"], tot["fail_n"]), overall)
    return row


def _ratio(x: float, y: float) -> float:
    return x / y if y and y == y and x == x else float("nan")


def audit(step, ps: PlanningSet, env: str, max_nodes: int = 50_000) -> dict:
    return _summary([_level(step, g, int(opt), max_nodes, env) for g, opt in zip(ps.levels, ps.optimal)])


def diagnose(step, ps: PlanningSet, env: str, fixes=DEFAULT_FIXES, max_nodes: int = 50_000) -> dict:
    """``audit`` plus the fixes, level by level; a CachedStep is cleared after each level."""
    counts, wins = [], {fix: 0 for fix in fixes}
    for g, opt in zip(ps.levels, ps.optimal):
        counts.append(_level(step, g, int(opt), max_nodes, env))
        one = PlanningSet(g[None], np.array([opt]))
        for fix in fixes:
            wins[fix] += evaluate_planning(oracle_step(step, set(fix), env), one, env,
                                           max_nodes=max_nodes)["plan_success"]
        if isinstance(step, CachedStep):
            step.clear()
    row = _summary(counts)
    for fix in fixes:
        row[f"plan_success_fix_{'+'.join(fix)}"] = wins[fix] / len(ps.levels)
    return row
