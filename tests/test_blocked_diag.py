"""Blocked-move diagnostics: habit/through split, still contexts, heading-blocked swaps, audit."""

import json
from pathlib import Path

import numpy as np
import pytest

from wm_grokking import axis_results, paper_results, runq
from wm_grokking import blocked_diag as B
from wm_grokking import common_swap
from wm_grokking import train as T
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import Split, load_info, load_split, read_manifest
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M

SMALL = G.SplitSizes(n_train_layouts=12, seqs_per_layout=2, n_test_same=6,
                     n_test_new_layouts=6, n_replay=2)
TURN_DATA = Path(__file__).resolve().parents[1] / "data/habit/push_r0.5_b1.0_turn"


@pytest.fixture(scope="module")
def habit_dir(tmp_path_factory):
    spec = G.PushSpec(policy="habit", p_repeat=0.97, p_bump=0.5, probe_per_config=3)
    out = tmp_path_factory.mktemp("habit")
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), out)
    return out


def setup(habit_dir, k):
    info = load_info(habit_dir)
    spec = G.spec_from_manifest(read_manifest(habit_dir))
    h = M.Hist(k, info.n_actions)
    bs = B.make_blocked_sets(load_split(habit_dir, "test_new"), spec, h, info.n_actions)
    return info, h, bs


def habit_predictor(info):
    exact = M.exact_predictor(info)

    def predict(s, a, past=None):
        prev = a if past is None else np.where(past[:, -1] >= info.n_actions, a, past[:, -1])
        return exact(s, prev)

    return predict


def through_predictor(s, a, past=None):
    return {"grid": B.through(s[:, -1] if s.ndim == 4 else s, a)}


def corridor(action_lists):
    """Episodes in a 1x3 corridor (3x5 grid, wall border), agent starting at its left end."""
    g = np.full((3, 5), P.WALL, np.uint8)
    g[1, 1:4] = P.FLOOR
    g[1, 1] = P.AGENT
    states, acts = [], []
    for al in action_lists:
        s, seq = g, [g]
        for a in al:
            s = P.transition(s, a)
            seq.append(s)
        states.append(np.stack(seq))
        acts.append(al)
    n = len(acts)
    return Split("test_new", np.stack(states), np.array(acts, np.int64),
                 np.zeros(np.array(acts).shape, np.float32), None, None, [f"e{i}" for i in range(n)])


U, D, L, R = P.UP, P.DOWN, P.LEFT, P.RIGHT


def test_through():
    s = np.full((4, 4), P.FLOOR, np.uint8)
    s[0, :] = P.WALL
    s[1, 1] = P.AGENT_T
    s[1, 2] = P.BOX_T
    out = B.through(s, U)  # into the wall above; the agent leaves its target
    assert out[0, 1] == P.AGENT and out[1, 1] == P.TARGET
    out = B.through(s, R)  # overwrites the box on a target
    assert out[1, 2] == P.AGENT_T and out[1, 1] == P.TARGET
    s[1, 1] = P.AGENT
    s[1, 0] = P.WALL
    assert B.through(s, L)[1, 0] == P.AGENT
    s2 = np.full((3, 3), P.FLOOR, np.uint8)
    s2[0, 0] = P.AGENT
    assert np.array_equal(B.through(s2, U), s2)  # off the grid: unchanged
    batch = B.through(np.stack([s, s]), np.array([D, R]))
    assert batch.shape == (2, 4, 4)


def test_exact(habit_dir):
    info, h, bs = setup(habit_dir, 4)
    res = B.blocked_probe(bs, M.exact_predictor(info), h)
    assert res["n_blocked"] > 20 and res["n_hb"] > 20
    for k in ("blocked_acc", "blocked_acc_still", "hb_blocked_acc", "hb_blocked_acc_still",
              "moving_acc_still"):
        assert res[k] == 1.0, k


def test_habit_and_through_predictors(habit_dir):
    info, h, bs = setup(habit_dir, 4)
    res = B.blocked_probe(bs, habit_predictor(info), h)
    assert res["blocked_habit"] == 1.0 and res["blocked_acc"] == 0.0
    res = B.blocked_probe(bs, through_predictor, h)
    assert res["blocked_through"] == 1.0 and res["blocked_through_still"] == 1.0
    rng = np.random.default_rng(0)

    def noisy(s, a, past=None):
        g = M.exact_predictor(info)(s, a)["grid"].copy()
        g[rng.random(len(g)) < 0.5, 0, 0] ^= 3
        return {"grid": g}

    for pred in (habit_predictor(info), through_predictor, M.copy_predictor(info), noisy):
        res = B.blocked_probe(bs, pred, h)
        for tag in ("", "_still"):
            tot = sum(res[f"blocked_{k}{tag}"] for k in ("acc", "habit", "through", "other"))
            assert tot == pytest.approx(1.0)


def test_still_context(habit_dir):
    frames = np.random.default_rng(0).integers(0, 7, (5, 4, 3, 3)).astype(np.uint8)
    f, p = B.still_context(frames, M.Hist(4, 4))
    assert all((f[:, i] == frames[:, -1]).all() for i in range(4))
    assert p.shape == (5, 3) and (p == 4).all()
    info, h, bs = setup(habit_dir, 4)
    calls = []

    def rec(s, a, past=None):
        calls.append((s, past))
        return M.exact_predictor(info)(s, a)

    B.blocked_probe(bs, rec, h)
    still = [c for c in calls if (c[1] == info.n_actions).all()]
    real = [c for c in calls if not (c[1] == info.n_actions).all()]
    assert len(still) >= 2 and len(real) >= 2
    for s, _ in still:
        assert all((s[:, i] == s[:, -1]).all() for i in range(4))


@pytest.mark.parametrize("k", [1, 4])
def test_matches_common_swap(habit_dir, tmp_path, k):
    info, h, bs = setup(habit_dir, k)

    def half_right(s, a, past=None):  # deterministic in the input: wrong on about half the items
        g = M.exact_predictor(info)(s, a)["grid"].copy()
        g[(s.reshape(len(s), -1).sum(1) + a) % 2 == 0, 0, 0] ^= 3
        return {"grid": g}

    ss = M.make_swap_set(load_split(habit_dir, "test_new"),
                         G.spec_from_manifest(read_manifest(habit_dir)), h, info.n_actions)
    assert np.array_equal(ss.action, bs.swaps.action) and np.array_equal(ss.frames, bs.swaps.frames)
    cs, mine = M.swap_probe(ss, half_right, h), B.blocked_probe(bs, half_right, h)
    assert 0 < cs["blocked_acc"] < 1
    assert mine["blocked_acc"] == cs["blocked_acc"] and mine["n"] == cs["n"]

    # whole CLI on a tiny trained run
    run = tmp_path / "run"
    T.main(["--data", str(habit_dir), "--out", str(run), "--model", "cnn", "--width", "16", "--layers", "2",
            "--steps", "10", "--batch", "16", "--warmup", "5", "--eval-start", "5", "--device", "cpu",
            "--quiet", "--history", str(k)])
    common_swap.main([str(run), "--sets", str(habit_dir), "--device", "cpu"])
    B.main([str(run), "--sets", str(habit_dir), "--device", "cpu"])
    a = [json.loads(x) for x in (run / "common_swap.jsonl").read_text().splitlines()]
    b = [json.loads(x) for x in (run / "blocked_diag.jsonl").read_text().splitlines()]
    assert [r["step"] for r in a] == [r["step"] for r in b]
    d = habit_dir.name
    for ra, rb in zip(a, b):
        assert ra[f"{d}/blocked_acc"] == rb[f"{d}/blocked_acc"]
        assert ra[f"{d}/n"] == rb[f"{d}/n"]
    assert f"{d}/hb_blocked_acc_still" in b[-1] and f"{d}/blocked_acc_reverse" in b[-1]


def test_reverse_and_turn_split(habit_dir):
    info, h, bs = setup(habit_dir, 2)
    res = B.blocked_probe(bs, M.exact_predictor(info), h)
    assert res["n_reverse"] + res["n_turn"] > 0
    for k in ("reverse", "turn"):
        assert res[f"blocked_acc_{k}"] == 1.0 if res[f"n_{k}"] else np.isnan(res[f"blocked_acc_{k}"])
    dot = (P.DIRS[bs.prev] * P.DIRS[bs.swaps.action]).sum(1)
    assert res["n_reverse"] == int(((dot == -1) & bs.swaps.blocked).sum())
    assert res["n_turn"] == int(((dot == 0) & bs.swaps.blocked).sum())


def test_heading_blocked_swaps():
    split = corridor([[R, R, R, U, L, U], [U, R, R, R, L, L]])
    spec = G.PushSpec()
    h = M.Hist(2, 4)
    hb = B.heading_blocked_swaps(split, spec, h, 4, max_items=100)
    assert len(hb.action) == 6  # t = 2, 3, 4 and t = 1, 3, 4
    cur, prev = hb.frames[:, -1], hb.past[:, -1]
    assert (prev < 4).all()
    for s, p, a, truth in zip(cur, prev, hb.action, hb.truth):
        assert np.array_equal(P.transition(s, int(p)), s)
        assert a != p
        assert np.array_equal(truth, s) and np.array_equal(P.transition(s, int(a)), s)
    assert hb.blocked.all()
    assert len(B.heading_blocked_swaps(split, spec, h, 4, max_items=2).action) == 2


def test_heading_blocked_swaps_empty(habit_dir):
    info, h, bs = setup(habit_dir, 2)
    split = corridor([[R, R]])
    hb = B.heading_blocked_swaps(split, G.PushSpec(), h, 4)
    assert len(hb.action) == 0
    res = B.blocked_probe(B.BlockedSets(bs.swaps, bs.prev, hb), M.exact_predictor(info), h)
    assert res["n_hb"] == 0 and np.isnan(res["hb_blocked_acc"])


def test_audit_hand_counted():
    split = corridor([[R, R, R, U, L, U], [U, R, R, R, L, L]])
    a = B.audit_blocked(split)
    assert a["blocked_share"] == pytest.approx(5 / 12)
    assert a["blocked_heading_blocked"] == pytest.approx(3 / 4)  # t = 0 excluded
    assert a["blocked_repeat"] == pytest.approx(2 / 4)


@pytest.mark.skipif(not TURN_DATA.exists(), reason="data/habit not available")
def test_audit_turn_data_bumps_only_with_heading_blocked():
    a = B.audit_blocked(load_split(TURN_DATA, "train"))
    assert a["blocked_heading_blocked"] == 1.0 and a["blocked_repeat"] == 0.0


def test_audit_cli(habit_dir, tmp_path):
    out = tmp_path / "audit.json"
    B.main(["--audit", str(habit_dir), "--audit-out", str(out)])
    res = json.loads(out.read_text())
    assert res[habit_dir.name]["blocked_repeat"] == 1.0  # repeat-mode bumps


def test_run_without_checkpoints_is_skipped(habit_dir, tmp_path, capsys):
    run = tmp_path / "empty"
    (run / "ckpt").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"data": str(habit_dir), "history": 2}))
    B.main([str(run), str(tmp_path / "nocfg"), "--sets", str(habit_dir), "--device", "cpu"])
    assert not (run / "blocked_diag.jsonl").exists()
    out = capsys.readouterr().out
    assert "empty" in out and "nocfg" in out


def test_ksweep_jobs():
    jobs = runq.read_jobs(Path(__file__).resolve().parents[1] / "jobs/gpu_ksweep.jsonl")
    assert len(jobs) == 18
    assert {j.history for j in jobs} == {2, 8} and {j.seed for j in jobs} == {0, 1, 2}
    assert {j.data for j in jobs} == {"data/habit/push_r0.5_b0.5", "data/habit/push_r0.997_b0.5",
                                      "data/habit/push_r0.5_b1.0_turn"}
    for j in jobs:
        assert "_wd0.1_ks" in j.name and "--steps" not in j.args  # default 20k steps
        assert not paper_results.NAME.match(j.name) and not axis_results.NAME.match(j.name)
    assert paper_results.NAME.match("gate_cnn_r0.5_b0.5_K2_n1000_wd0.1_s1")  # the guard matters


# ------------------------------------------------- counterfactual contexts (review fixes)

def test_free_and_bump_contexts():
    split = corridor([[R, R, R, U, L, U]])
    h = M.Hist(4, 4)
    frames, _ = M.episode_contexts(split.states, split.actions, h)
    frames = frames[[1, 2]]  # agent at (1,2), then at (1,3)
    f, p, keep = B.free_heading_context(frames, h, seed=0)
    assert keep.all() and f.shape == frames.shape
    for i in range(2):
        cur, prev, m = f[i, -1], f[i, -2], int(p[i, -1])
        assert np.array_equal(cur, frames[i, -1]) and (p[i, :-1] == 4).all()
        assert all(np.array_equal(f[i, j], prev) for j in range(3))
        assert not np.array_equal(prev, cur) and np.array_equal(P.transition(prev, m), cur)
    frames, past = M.episode_contexts(split.states, split.actions, h)
    frames, past = frames[[2, 3]], past[[2, 3]]  # steps 2 and 3: real older frames and actions
    f, p, keep = B.bump_heading_context(frames, past, h, seed=0)
    for i in range(2):
        cur, m = frames[i, -1], int(p[i, -1])
        assert np.array_equal(f[i, -1], cur) and np.array_equal(P.transition(cur, m), cur)
        assert np.array_equal(f[i, :-1], frames[i, 1:])  # real history, oldest dropped
        assert np.array_equal(p[i, :-1], past[i, 1:])
    # an agent walled in on every side has no free heading: dropped and counted
    g = np.full((3, 3), P.WALL, np.uint8)
    g[1, 1] = P.AGENT
    f, p, keep = B.free_heading_context(np.repeat(g[None, None], 4, 1), h, seed=0)
    assert keep.tolist() == [False]
    # K = 1 has no heading: contexts are the real ones
    f1, p1, keep1 = B.free_heading_context(frames[:, -1:], M.Hist(1, 4), seed=0)
    assert np.array_equal(f1, frames[:, -1:]) and p1.shape == (2, 0) and keep1.all()


def test_free_and_bump_metrics(habit_dir):
    info, h, bs = setup(habit_dir, 4)
    res = B.blocked_probe(bs, M.exact_predictor(info), h)
    for k in ("blocked_acc_free", "blocked_acc_bump", "hb_blocked_acc_free", "hb_blocked_acc_bump"):
        assert res[k] == 1.0, k
    assert 0 < res["n_blocked_free"] <= res["n_blocked"] and res["n_blocked_bump"] == res["n_blocked"]
    exact = M.exact_predictor(info)

    def bump_reader(s, a, past=None):  # "nothing changes" only when the last move bumped
        out = exact(s, a)["grid"].copy()
        bumped = (s[:, -2] == s[:, -1]).all((1, 2)) & (past[:, -1] < info.n_actions)
        out[bumped] = s[bumped, -1]
        out[~bumped] = B.through(s[~bumped, -1], a[~bumped])
        return {"grid": out}

    res = B.blocked_probe(bs, bump_reader, h)
    assert res["blocked_acc_bump"] == 1.0 and res["blocked_acc_free"] == 0.0
    assert res["hb_blocked_acc_bump"] == 1.0 and res["hb_blocked_acc_free"] == 0.0
    # K = 1: the counterfactual contexts are the real one
    info, h1, bs1 = setup(habit_dir, 1)
    r1 = B.blocked_probe(bs1, M.exact_predictor(info), h1)
    assert r1["blocked_acc_free"] == r1["blocked_acc"] and r1["n_blocked_free"] == r1["n_blocked"]


def test_two_blocked_moves_geometry(habit_dir):
    info, h, bs = setup(habit_dir, 4)
    cur = bs.swaps.frames[:, -1]
    nb = sum((P.transition(cur, a) == cur).all((1, 2)) for a in range(4))
    want = int((bs.swaps.blocked & (nb >= 2)).sum())
    exact = M.exact_predictor(info)

    def right_only_when_cornered(s, a, past=None):
        g = exact(s, a)["grid"].copy()
        last = s[:, -1]
        few = sum((P.transition(last, k) == last).all((1, 2)) for k in range(4)) < 2
        g[few, 0, 0] ^= 3
        return {"grid": g}

    res = B.blocked_probe(bs, right_only_when_cornered, h)
    assert res["n_blocked_2b"] == want > 0
    for tag in ("", "_still", "_free", "_bump"):
        assert f"blocked_acc_2b{tag}" in res
    assert res["blocked_acc_2b"] == 1.0 and res["blocked_acc_2b_bump"] == 1.0
    assert res["blocked_acc"] < 1.0


def test_select_checkpoints_nearest():
    names = [Path(f"step_{s:08d}.pt") for s in (100, 900, 1066, 1925, 2232, 3000)]
    assert B.select_ckpts(names, None) == names
    got = B.select_ckpts(names, [1000, 2000, 3000])
    assert [p.name for p in got] == ["step_00001066.pt", "step_00001925.pt", "step_00003000.pt"]
    assert len(B.select_ckpts(names, [1000, 1100])) == 1  # same checkpoint twice: once


def test_unreadable_checkpoints(habit_dir, tmp_path, monkeypatch):
    run = tmp_path / "bad"
    (run / "ckpt").mkdir(parents=True)
    for s in (10, 20):
        (run / "ckpt" / f"step_{s:08d}.pt").write_bytes(b"x")
    (run / "config.json").write_text(json.dumps({"data": str(habit_dir), "history": 2}))
    info = load_info(habit_dir)

    def flaky(config, ckpt, info_, device, fail=("00000010",)):
        if any(f in ckpt.name for f in fail):
            raise RuntimeError("half written")
        return M.exact_predictor(info_), int(ckpt.stem.split("_")[1])

    monkeypatch.setattr(B, "_predictor", flaky)
    B.main([str(run), "--sets", str(habit_dir), "--device", "cpu"])  # one bad checkpoint: skipped
    assert len((run / "blocked_diag.jsonl").read_text().splitlines()) == 1
    (run / "blocked_diag.jsonl").unlink()
    # every checkpoint of one run bad: that run is skipped and listed, the others are still scored,
    # and the exit status is non-zero
    good = tmp_path / "good"
    (good / "ckpt").mkdir(parents=True)
    (good / "ckpt" / "step_00000030.pt").write_bytes(b"x")
    (good / "config.json").write_text(json.dumps({"data": str(habit_dir), "history": 2}))
    monkeypatch.setattr(B, "_predictor", lambda c, ck, *a: flaky(c, ck, *a, fail=("00000010", "00000020")))
    with pytest.raises(SystemExit) as e:
        B.main([str(run), str(good), "--sets", str(habit_dir), "--device", "cpu"])
    assert e.value.code != 0
    assert not (run / "blocked_diag.jsonl").exists()
    assert len((good / "blocked_diag.jsonl").read_text().splitlines()) == 1


def test_ksweep_header_has_turn_data_line():
    head = (Path(__file__).resolve().parents[1] / "jobs/gpu_ksweep.jsonl").read_text().splitlines()[:4]
    assert any("--bump-mode turn --p-bump 1.0" in x for x in head)
