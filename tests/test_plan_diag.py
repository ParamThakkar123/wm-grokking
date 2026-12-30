"""Per-transition-class planning audit (eval/transitions.py, eval/plan_diag.py, plan_diag.py)."""

import json
from collections import Counter

import numpy as np
import pytest
import torch

from wm_grokking import plan_diag as CLI
from wm_grokking import train as T
from wm_grokking.data import generate as G
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import plan_diag as D
from wm_grokking.eval import planning as PL
from wm_grokking.eval import transitions as TR


def test_classify():
    g = P.parse_level([
        "#######",
        "#  *  #",
        "#  *  #",
        "#  @* #",
        "#     #",
        "#######",
    ])
    cls = TR.classify(np.stack([g] * 4), np.array([P.UP, P.RIGHT, P.LEFT, P.DOWN]))
    # up: box with a box behind; right: box with floor behind; left/down: floor
    assert [TR.CLASSES[c] for c in cls] == ["blocked_box", "push", "walk", "walk"]
    wall = P.parse_level(["####", "#@ #", "####"])
    assert TR.CLASSES[TR.classify(wall[None], np.array([P.LEFT]))[0]] == "blocked_wall"
    edge = np.array([[P.AGENT, P.FLOOR], [P.FLOOR, P.FLOOR]], np.uint8)  # off-grid ahead
    assert TR.CLASSES[TR.classify(edge[None], np.array([P.UP]))[0]] == "blocked_wall"
    box_edge = np.array([[P.BOX, P.FLOOR], [P.AGENT, P.FLOOR]], np.uint8)  # box against the edge
    assert TR.CLASSES[TR.classify(box_edge[None], np.array([P.UP]))[0]] == "blocked_box"
    none = np.zeros((3, 3), np.uint8)
    two = none.copy()
    two[0, 0] = two[2, 2] = P.AGENT
    assert [TR.CLASSES[c] for c in TR.classify(np.stack([none, two]), np.array([0, 1]))] == ["invalid"] * 2
    out = TR.classify(np.zeros((0, 3, 3), np.uint8), np.zeros(0, int))
    assert out.shape == (0,) and out.dtype == np.int8


def _errs_zero(r):
    return all(r[f"q_{c}/err"] == 0 for c in TR.CLASSES if r[f"q_{c}/n"])


def test_exact_model():
    ps = PL.make_planning_set(5, "pushworld", seed=0)
    r = D.diagnose(PL.exact_step("pushworld"), ps, "pushworld")
    assert r["plan_success"] == 1.0 and r["q_invalid/n"] == 0
    assert r["q_walk/n"] > 0 and r["q_blocked_wall/n"] > 0
    assert _errs_zero(r)
    fixes = [k for k in r if k.startswith("plan_success_fix_")]
    assert len(fixes) == 4 and all(r[k] == 1.0 for k in fixes)


def through_wall(s, a):
    """Exact rule, except a move into an on-grid wall enters it (the wall is gone)."""
    out = P.transition(s, a)
    h, w = s.shape[1:]
    r, c = P.agent_positions(s)
    r1, c1 = r + P.DIRS[a, 0], c + P.DIRS[a, 1]
    inside = (r1 >= 0) & (r1 < h) & (c1 >= 0) & (c1 < w)
    for i in np.flatnonzero(inside):
        if s[i, r1[i], c1[i]] == P.WALL:
            out[i, r1[i], c1[i]] = P.AGENT
            out[i, r[i], c[i]] = P.TARGET if s[i, r[i], c[i]] == P.AGENT_T else P.FLOOR
    return out


def test_through_wall_model():
    ps = PL.make_planning_set(5, "pushworld", seed=0)
    r = D.diagnose(through_wall, ps, "pushworld")
    assert r["plan_success"] < 1.0
    assert r["plan_success"] == PL.evaluate_planning(through_wall, ps, "pushworld")["plan_success"]
    assert r["q_blocked_wall/permissive"] > 0 and r["q_blocked_wall/restrictive"] == 0
    assert r["q_invalid/n"] == 0
    assert all(r[f"q_{c}/err"] == 0 for c in ("walk", "push", "blocked_box") if r[f"q_{c}/n"])
    assert r["fail_first/blocked_wall"] == 1.0
    assert r["plan_success_fix_blocked_wall+blocked_box"] == 1.0
    assert r["exploit_ratio"] > 0


def test_cache():
    seen = Counter()

    def counting(s, a):
        for x, y in zip(s, a):
            seen[x.tobytes(), int(y)] += 1
        return P.transition(s, a)

    step = D.CachedStep(counting)
    ps = PL.make_planning_set(3, "pushworld", seed=0)
    first = D.audit(step, ps, "pushworld")
    n = len(seen)
    second = D.audit(step, ps, "pushworld")
    assert n > 0 and len(seen) == n and max(seen.values()) == 1
    assert json.dumps(first) == json.dumps(second)
    g = ps.levels[:1]
    both = step(np.concatenate([g, g]), np.array([1, 1]))  # duplicates within a batch
    assert np.array_equal(both, P.transition(np.concatenate([g, g]), np.array([1, 1])))
    assert step(np.zeros((0, 10, 10), np.uint8), np.zeros(0, int)).shape == (0, 10, 10)
    with pytest.raises(ValueError):
        step(np.zeros((2, 4, 10, 10), np.uint8), np.zeros(2, int))


def test_oracle_step_empty_and_invalid():
    calls = []

    def model(s, a):
        calls.append(len(s))
        return s.copy()

    fixed = D.oracle_step(model, {"walk", "push", "blocked_wall", "blocked_box"}, "pushworld")
    ps = PL.make_planning_set(2, "pushworld", seed=0)
    assert PL.evaluate_planning(fixed, ps, "pushworld")["plan_success"] == 1.0
    assert not calls  # every query answered by the rule
    bad = np.zeros((1, 10, 10), np.uint8)
    assert np.array_equal(D.oracle_step(model, {"invalid"}, "pushworld")(bad, np.array([0])), bad)
    with pytest.raises(ValueError):
        D.oracle_step(model, {"teleport"}, "pushworld")


def test_path_exploit_per_class():
    """Plan transitions scored per class; the failed-plan ratio stops at the first error."""
    ps = PL.make_planning_set(5, "pushworld", seed=0)
    r = D.audit(through_wall, ps, "pushworld")
    assert r["path_blocked_wall/n"] > 0 and r["path_blocked_wall/err"] == 1.0
    assert r["path_walk/n"] > 0 and r["path_walk/err"] == 0
    assert r["exploit_blocked_wall"] == pytest.approx(1.0 / r["q_blocked_wall/err"])
    assert np.isnan(r["exploit_walk"])  # no query errors to compare with
    overall = sum(r[f"q_{c}/err"] * r[f"q_{c}/n"] for c in TR.CLASSES if r[f"q_{c}/n"]) / r["n_queries"]
    # the one failed level walks into a wall on its first move
    assert r["n_failed"] == 1 and r["exploit_ratio_failed"] == pytest.approx(1.0 / overall)
    path_err = sum(r[f"path_{c}/err"] * r[f"path_{c}/n"] for c in TR.CLASSES if r[f"path_{c}/n"])
    path_n = sum(r[f"path_{c}/n"] for c in TR.CLASSES)
    assert r["exploit_ratio"] == pytest.approx(path_err / path_n / overall)


def test_diagnose_clears_cache_per_level():
    seen = Counter()
    sizes = []

    def counting(s, a):
        for x, y in zip(s, a):
            seen[x.tobytes(), int(y)] += 1
        sizes.append(len(step.cache))
        return P.transition(s, a)

    step = D.CachedStep(counting)
    ps = PL.make_planning_set(3, "pushworld", seed=0)
    r = D.diagnose(step, ps, "pushworld")
    assert not step.cache and max(seen.values()) == 1
    assert max(sizes) < len(seen)  # never holds every level's queries at once
    assert json.dumps(r) == json.dumps(D.diagnose(PL.exact_step("pushworld"), ps, "pushworld"))


def test_still_context_docstring():
    assert "still-context" in D.__doc__ and "plan_history" in D.__doc__
    assert "convention" in D.__doc__


def test_plan_diag_all_script():
    from pathlib import Path
    text = (Path(__file__).parents[1] / "scripts" / "plan_diag_all.sh").read_text()
    assert "EVERY=${EVERY:-3}" in text and "--every $EVERY" in text
    assert "exit 1" not in text.split("mkdir -p logs", 1)[1] and "continue" in text
    assert text.splitlines()[1].startswith("# Time one checkpoint")


@pytest.fixture(scope="module")
def k4_run(tmp_path_factory):
    data = tmp_path_factory.mktemp("push")
    spec = G.PushSpec(probe_per_config=3)
    sizes = G.SplitSizes(n_train_layouts=8, seqs_per_layout=2, n_test_same=4,
                         n_test_new_layouts=4, n_replay=2)
    G.write_splits(spec, G.build_splits(spec, sizes, seed=0), data)
    out = tmp_path_factory.mktemp("runs") / "pushworld_cnn_K4"
    T.main(["--data", str(data), "--out", str(out), "--model", "cnn", "--width", "16",
            "--layers", "2", "--history", "4", "--steps", "30", "--batch", "16", "--warmup", "5",
            "--eval-start", "10", "--evals-per-decade", "3", "--ckpts-per-decade", "3",
            "--device", "cpu", "--quiet", "--n-train", "8"])
    return out


def test_cli(k4_run):
    out = k4_run
    steps = sorted(torch.load(p, weights_only=False)["step"] for p in (out / "ckpt").glob("step_*.pt"))
    assert len(steps) >= 3
    args = [str(out), "--planning", "2", "--every", "2", "--tag", "t", "--device", "cpu"]
    CLI.main(args)
    rows = [json.loads(x) for x in (out / "plan_diag_t.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == steps[::2]
    assert all("plan_success_fix_walk" in r and "q_invalid/n" in r for r in rows)
    CLI.main(args)
    assert len((out / "plan_diag_t.jsonl").read_text().splitlines()) == len(rows)  # nothing redone
    CLI.main([str(out), "--planning", "2", "--steps", f"{steps[-1]}:", "--device", "cpu"])
    rows = [json.loads(x) for x in (out / "plan_diag.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [steps[-1]]


def test_cli_skips_run_without_config(k4_run, tmp_path, capsys):
    bare = tmp_path / "bare_run"
    (bare / "ckpt").mkdir(parents=True)
    (bare / "ckpt" / "step_00000010.pt").write_bytes(b"")
    steps = sorted(torch.load(p, weights_only=False)["step"] for p in (k4_run / "ckpt").glob("step_*.pt"))
    CLI.main([str(bare), str(k4_run), "--planning", "2", "--steps", f"{steps[-1]}:", "--tag", "bare",
              "--device", "cpu"])
    assert "bare_run" in capsys.readouterr().out.split("skipped", 1)[1]
    rows = [json.loads(x) for x in (k4_run / "plan_diag_bare.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [steps[-1]]  # later runs still processed
