import json
import re

import numpy as np
import pytest

from wm_grokking import false_path as FP
from wm_grokking.envs import pushworld as P
from wm_grokking.eval.planning import make_planning_set

KINDS = ("through_wall", "stall", "stall_push", "push_blocked")


def lvl(*rows):
    return P.parse_level(list(rows))


def random_states(n_layouts=30, walk=12, seed=0):
    """Reachable states of random layouts, with blocked moves and pushes among them."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_layouts):
        s = P.sample_layout(rng, (10, 10), 2, 0.2)
        for _ in range(walk):
            out.append(s)
            s = P.transition(s, int(rng.integers(4)))
    return np.stack(out)


def all_queries(states):
    return np.repeat(states, 4, axis=0), np.tile(np.arange(4), len(states))


def test_q0_is_exact():
    s, a = all_queries(random_states())
    exact = P.transition(s, a)
    for kind in KINDS:
        assert np.array_equal(FP.faulty_step(kind, 0.0, 0)(s, a), exact), kind


def test_classes_cover_the_random_states():
    s, a = all_queries(random_states())
    seen = set(FP.transition_class(s, a).tolist())
    assert {FP.WALK, FP.PUSH, FP.WALL, FP.BOX_BLOCKED} <= seen
    edge = lvl("@ $", "  .")
    got = FP.transition_class(np.stack([edge, edge, edge]), np.array([P.UP, P.RIGHT, P.DOWN]))
    assert got.tolist() == [FP.EDGE, FP.WALK, FP.WALK]
    tight = lvl("@$.", "   ")
    assert FP.transition_class(tight[None], np.array([P.RIGHT])).tolist() == [FP.PUSH]
    far = lvl("@ $", "  .")
    far[0, 1] = P.BOX
    far[1, 1] = P.TARGET
    assert FP.transition_class(far[None], np.array([P.RIGHT])).tolist() == [FP.BOX_BLOCKED]
    off = lvl(" @$", "  .")
    assert FP.transition_class(off[None], np.array([P.RIGHT])).tolist() == [FP.BOX_EDGE]


def test_deterministic():
    s, a = all_queries(random_states())
    step = FP.faulty_step("through_wall", 0.5, 3)
    out = step(s, a)
    assert np.array_equal(out, step(s, a))
    perm = np.random.default_rng(1).permutation(len(s))
    assert np.array_equal(step(s[perm], a[perm]), out[perm])
    assert np.array_equal(out[:7], FP.faulty_step("through_wall", 0.5, 3)(s[:7], a[:7]))
    # a query is answered the same alone and inside a batch
    assert np.array_equal(step(s[5], a[5]), out[5])
    # another seed gives another error set
    wall = FP.transition_class(s, a) == FP.WALL
    err0 = (out != P.transition(s, a)).any((1, 2))
    err1 = (FP.faulty_step("through_wall", 0.5, 4)(s, a) != P.transition(s, a)).any((1, 2))
    assert err0.sum() > 0 and err1.sum() > 0 and not np.array_equal(err0, err1)
    assert not err0[~wall].any() and not err1[~wall].any()
    assert 0.35 < err0[wall].mean() < 0.65


def test_error_rate_follows_q():
    s, a = all_queries(random_states(n_layouts=60))
    wall = FP.transition_class(s, a) == FP.WALL
    for q in (0.1, 0.3):
        err = (FP.faulty_step("through_wall", q, 0)(s, a) != P.transition(s, a)).any((1, 2))
        assert abs(err[wall].mean() - q) < 0.05


def test_through_wall_shape():
    g = lvl("#######", "#@#$. #", "#     #", "#######")
    step = FP.faulty_step("through_wall", 1.0, 0)
    out = step(g[None], np.array([P.RIGHT]))[0]
    want = g.copy()
    want[1, 1], want[1, 2] = P.FLOOR, P.AGENT
    assert np.array_equal(out, want)
    assert (out != g).sum() == 2  # nothing else changes
    # an agent on a target leaves the target behind
    g2 = lvl("#######", "#+#$  #", "#     #", "#######")
    out2 = step(g2[None], np.array([P.RIGHT]))[0]
    assert (out2[1, 1], out2[1, 2]) == (P.TARGET, P.AGENT)
    # box-blocked, off-grid and free moves are untouched
    box = lvl("#######", "#@$#. #", "#     #", "#######")
    assert np.array_equal(step(box[None], np.array([P.RIGHT]))[0], box)
    assert np.array_equal(step(box[None], np.array([P.DOWN]))[0], P.transition(box, P.DOWN))
    edge = lvl("@ $", "  .")
    for a in (P.UP, P.LEFT):
        assert np.array_equal(step(edge[None], np.array([a]))[0], edge)


def test_stall_kinds():
    g = lvl("#######", "#@$ . #", "#     #", "#######")
    for kind in ("stall", "stall_push"):
        step = FP.faulty_step(kind, 1.0, 0)
        assert np.array_equal(step(g[None], np.array([P.RIGHT]))[0], g), kind  # a push
        assert np.array_equal(step(g[None], np.array([P.UP]))[0], g), kind  # a wall
    walk = FP.faulty_step("stall", 1.0, 0)(g[None], np.array([P.DOWN]))[0]
    assert np.array_equal(walk, g)
    walk = FP.faulty_step("stall_push", 1.0, 0)(g[None], np.array([P.DOWN]))[0]
    assert np.array_equal(walk, P.transition(g, P.DOWN))  # only pushes are dropped


def test_empty_and_invalid_batches():
    empty = np.zeros((0, 10, 10), np.uint8)
    none = np.zeros(0, np.int64)
    for kind in KINDS:
        assert FP.faulty_step(kind, 1.0, 0)(empty, none).shape == (0, 10, 10)
    step, counts = FP.count_queries(FP.faulty_step("through_wall", 1.0, 0), "through_wall")
    assert step(empty, none).shape == (0, 10, 10) and counts.total == 0
    # no agent, two agents: class invalid, answered by the exact rule, no crash
    none_a = np.full((10, 10), P.WALL, np.uint8)
    none_a[1:9, 1:9] = P.FLOOR
    two = none_a.copy()
    two[2, 2] = two[5, 5] = P.AGENT
    states = np.stack([none_a, two])
    acts = np.array([P.UP, P.RIGHT])
    assert FP.transition_class(states, acts).tolist() == [FP.INVALID, FP.INVALID]
    for kind in KINDS:
        assert np.array_equal(FP.faulty_step(kind, 1.0, 0)(states, acts), P.transition(states, acts))


def test_count_queries():
    g = lvl("#######", "#@#$. #", "#     #", "#######")
    step, counts = FP.count_queries(P.transition, "through_wall")
    step(np.stack([g, g]), np.array([P.RIGHT, P.DOWN]))  # wall, walk
    step(g[None], np.array([P.UP]))  # wall
    assert (counts.total, counts.targeted) == (3, 2)
    step, counts = FP.count_queries(P.transition, "stall_push")
    box = lvl("#######", "#@$ . #", "#     #", "#######")
    step(box[None], np.array([P.RIGHT]))
    assert (counts.total, counts.targeted) == (1, 1)


def test_planning_breaks():
    ps = make_planning_set(5, "pushworld", seed=0)
    rows0 = [FP.plan_level("through_wall", 0.0, 0, g, int(o)) for g, o in zip(ps.levels, ps.optimal)]
    rows1 = [FP.plan_level("through_wall", 1.0, 0, g, int(o)) for g, o in zip(ps.levels, ps.optimal)]
    assert all(r["success"] and r["plan_len"] == r["optimal"] for r in rows0)
    assert np.mean([r["success"] for r in rows1]) < np.mean([r["success"] for r in rows0])
    assert all(r["n_targeted"] > 0 for r in rows0 + rows1)


def test_plan_level_failures_are_rows():
    ps = make_planning_set(2, "pushworld", seed=0)
    for kind in KINDS:
        r = FP.plan_level(kind, 1.0, 0, ps.levels[0], int(ps.optimal[0]), max_nodes=20)
        assert r["found"] is False and r["success"] is False and r["plan_len"] is None
        assert set(r) == {"kind", "q", "seed", "level", "optimal", "found", "success", "plan_len", "n_targeted"} - {"level"}


def row(kind, q, seed, level, optimal, success, n):
    return {"kind": kind, "q": q, "seed": seed, "level": level, "optimal": optimal, "found": True,
            "success": success, "plan_len": optimal, "n_targeted": n}


def test_summary_and_fit():
    rows = []
    for level, (opt, n) in enumerate([(5, 10), (9, 30)]):
        rows.append(row("through_wall", 0.0, 0, level, opt, True, n))
        for seed in (0, 1):
            rows.append(row("through_wall", 0.1, seed, level, opt, bool(seed == 0 or level == 0), n + 1))
    summ = FP.summarise(rows)
    tw = summ["through_wall"]
    assert tw["success"][0.0] == 1.0
    assert tw["success"][0.1] == pytest.approx(0.75)
    assert tw["seed_range"][0.1] == (0.5, 1.0)
    # prediction uses the queries of the exact run (q = 0)
    assert tw["predicted"][0.1] == pytest.approx((0.9 ** 10 + 0.9 ** 30) / 2)
    assert tw["mean_queries"] == pytest.approx(20)
    assert tw["by_length"]["short"][0.1] == 1.0 and tw["by_length"]["long"][0.1] == pytest.approx(0.5)


def test_macros_are_letters_only(tmp_path):
    rows = []
    for level, (opt, n) in enumerate([(5, 10), (9, 30)]):
        for kind in KINDS:
            for q in (0.0, 0.003, 0.1, 1.0):
                rows.append(row(kind, q, 0, level, opt, q < 0.5, n))
    path = tmp_path / "false_path.tex"
    FP.write_macros(FP.summarise(rows), path, levels=2, seeds=[0], max_nodes=50_000)
    text = path.read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", text)
    assert names and all(re.fullmatch(r"FP[A-Za-z]+", n) for n in names)
    assert len(names) == len(set(names))
    assert "\\newcommand{\\FPThroughWallPointZeroZeroThree}{100}" in text
    assert "\\newcommand{\\FPThroughWallOne}{0}" in text


def test_cli_smoke_and_resume(tmp_path):
    out, paper = tmp_path / "fp", tmp_path / "paper"
    argv = ["--levels", "2", "--q", "0", "1", "--seeds", "0", "1", "--workers", "1",
            "--kinds", "through_wall", "stall", "--out", str(out), "--paper", str(paper)]
    FP.main(argv)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 2 * 2  # kinds x q x levels; q = 0, 1 are stored once
    assert {r["seed"] for r in rows} == {0}
    assert (paper / "false_path.tex").exists() and (paper / "fig_false_path.pdf").exists()
    FP.main(argv)  # finished groups are skipped
    assert len((out / "rows.jsonl").read_text().splitlines()) == len(rows)


def test_push_blocked_shape():
    step = FP.faulty_step("push_blocked", 1.0, 0)
    # box against a wall: the box overwrites the wall, the agent takes the box's cell
    g = lvl("#######", "#@$#. #", "#     #", "#######")
    out = step(g[None], np.array([P.RIGHT]))[0]
    want = g.copy()
    want[1, 1], want[1, 2], want[1, 3] = P.FLOOR, P.AGENT, P.BOX
    assert np.array_equal(out, want) and (out != g).sum() == 3
    # agent on a target, box on a target: both keep their targets
    g2 = lvl("#######", "#+*#  #", "#$    #", "#######")
    out2 = step(g2[None], np.array([P.RIGHT]))[0]
    assert out2[1, 1:4].tolist() == [P.TARGET, P.AGENT_T, P.BOX]
    # box against a box (no box may be lost), off-grid pushes, free pushes, walks, bumps
    two = lvl("#######", "#@$$. #", "#.    #", "#######")
    assert np.array_equal(step(two[None], np.array([P.RIGHT]))[0], two)
    off = lvl(" @$", "  .")
    assert np.array_equal(step(off[None], np.array([P.RIGHT]))[0], off)
    free = lvl("#######", "#@$ . #", "#     #", "#######")
    for a in (P.RIGHT, P.DOWN, P.UP):
        assert np.array_equal(step(free[None], np.array([a]))[0], P.transition(free, a))


def test_push_blocked_keeps_the_box_count():
    s, a = all_queries(random_states(n_layouts=60))
    out = FP.faulty_step("push_blocked", 1.0, 0)(s, a)
    boxes = lambda x: ((x == P.BOX) | (x == P.BOX_T)).sum((1, 2))
    assert np.array_equal(boxes(out), boxes(s))


def test_rows_are_tied_to_their_settings(tmp_path):
    out, paper = tmp_path / "fp", tmp_path / "paper"
    argv = ["--levels", "2", "--q", "0", "--seeds", "0", "--workers", "1", "--kinds", "stall",
            "--out", str(out), "--paper", str(paper)]
    FP.main(argv)
    assert json.loads((out / "meta.json").read_text())["max_nodes"] == 50_000
    FP.main(argv)  # same settings: fine
    with pytest.raises(SystemExit, match="--fresh"):
        FP.main(argv + ["--max-nodes", "1000"])
    assert len((out / "rows.jsonl").read_text().splitlines()) == 2
    FP.main(argv + ["--max-nodes", "1000", "--fresh"])
    assert json.loads((out / "meta.json").read_text())["max_nodes"] == 1000
    assert len((out / "rows.jsonl").read_text().splitlines()) == 2
