"""Planning (step 6), internal measures (3.5), analyze.py and summarize.py."""

import json
import shlex

import numpy as np
import pytest
import torch

from wm_grokking import analyze, summarize, sweep, train as T
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import env_info
from wm_grokking.envs import life as L
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import internals as I
from wm_grokking.eval import planning as PL
from wm_grokking.models import build_model


# ------------------------------------------------------------------ planning

def test_pull_is_undone_by_a_push():
    rng = np.random.default_rng(0)
    for _ in range(200):
        g = PL.solved_layout(rng)
        for _ in range(10):
            d = int(rng.integers(4))
            m = PL.pull(g, d)
            if m is None:
                continue
            P.validate_state(m)
            back = {0: 1, 1: 0, 2: 3, 3: 2}[d]
            assert np.array_equal(P.transition(m, back), g)
            g = m


def test_planning_set_and_planners():
    ps = PL.make_planning_set(8, "pushworld", seed=1)
    assert ((ps.optimal >= 4) & (ps.optimal <= 12)).all()
    for g in ps.levels:
        P.validate_state(g)
        assert not P.is_solved(g)
    exact = PL.evaluate_planning(PL.exact_step("pushworld"), ps, "pushworld")
    assert exact == {"plan_found": 1.0, "plan_success": 1.0, "plan_length_ratio": 1.0}
    copy = PL.evaluate_planning(lambda s, a: s.copy(), ps, "pushworld")
    assert copy["plan_success"] == 0.0


def test_planning_with_path_history_exposes_a_habit():
    """With history the planner shows the model the heading its path built up:
    the exact rule still solves every level, a model that keeps the agent's
    previous move whenever it sees one plans well only from still contexts."""
    ps = PL.make_planning_set(8, "pushworld", seed=1)
    shapes = []

    def exact_hist(ctx, a):
        shapes.append(ctx.shape[1:])
        return P.transition(ctx[:, -1], a)

    res = PL.evaluate_planning(exact_hist, ps, "pushworld", history=4)
    assert res == {"plan_found": 1.0, "plan_success": 1.0, "plan_length_ratio": 1.0}
    assert set(shapes) == {(4, 10, 10)}

    def habit(ctx, a):
        if ctx.ndim == 3:
            return P.transition(ctx, a)
        a = a.copy()
        agent = lambda g: np.argwhere((g == P.AGENT) | (g == P.AGENT_T))[0]  # noqa: E731
        for i in range(len(a)):
            d = agent(ctx[i, -1]) - agent(ctx[i, -2])
            hit = np.flatnonzero((P.DIRS == d).all(1))
            if len(hit):
                a[i] = hit[0]
        return P.transition(ctx[:, -1], a)

    assert PL.evaluate_planning(habit, ps, "pushworld")["plan_success"] == 1.0
    assert PL.evaluate_planning(habit, ps, "pushworld", history=4)["plan_success"] < 0.5


def test_planning_excludes_training_walls():
    ps = PL.make_planning_set(3, "pushworld", seed=2)
    walls = {(g == P.WALL).tobytes() for g in ps.levels}
    ps2 = PL.make_planning_set(3, "pushworld", seed=2, exclude_layouts=walls)
    assert not walls & {(g == P.WALL).tobytes() for g in ps2.levels}


# ----------------------------------------------------------------- internals

def test_life_targets_explain_the_rule():
    info = env_info("life", 16, 16)
    rng = np.random.default_rng(0)
    s = (rng.random((20, 16, 16)) < 0.3).astype(np.uint8)
    a = rng.integers(0, 257, 20)
    s1 = L.transition(s, a)
    t = I.rule_targets(info, s, a, s1)
    nb, alive = t["neighbours"], t["alive"]
    assert np.array_equal((nb == 3) | (alive & (nb == 2)), s1.reshape(20, -1).astype(bool))


def test_pushworld_ahead_target():
    info = env_info("pushworld", 3, 6)
    g = P.parse_level(["######", "#@$. #", "######"])
    t = I.rule_targets(info, g[None], np.array([P.RIGHT]), P.transition(g, P.RIGHT)[None])
    assert t["ahead"].reshape(3, 6)[1, 2] and t["ahead"].sum() == 1
    assert t["changes"].sum() == 3


def test_effective_rank():
    rng = np.random.default_rng(0)
    low = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 64))
    assert I.effective_rank(low) <= 3.01
    assert I.effective_rank(rng.normal(size=(500, 64))) > 40


@pytest.mark.parametrize("kind", ["transformer", "cnn"])
def test_internals_keys(kind):
    info = env_info("life", 16, 16)
    m = build_model(kind, info, width=16, layers=2, heads=2)
    rng = np.random.default_rng(0)
    s = (rng.random((16, 16, 16)) < 0.3).astype(np.uint8)
    a = rng.integers(0, 257, 16)
    res = I.internals(m, info, s, a, L.transition(s, a), "cpu")
    assert res["n_layers_probed"] == 2
    assert {"erank/L0", "erank/L1", "probe/neighbours/L1", "probe/alive/L0"} <= set(res)


def test_cnn_features_match_grid():
    info = env_info("pushworld", 10, 10)
    m = build_model("cnn", info, width=8, layers=3)
    o = m(torch.zeros(2, 10, 10, dtype=torch.long), torch.zeros(2, dtype=torch.long), return_features=True)
    assert [f.shape for f in o["features"]] == [(2, 100, 8)] * 3


# --------------------------------------------------------- analyze/summarize

@pytest.fixture(scope="module")
def push_run(tmp_path_factory):
    data = tmp_path_factory.mktemp("push")
    spec = G.PushSpec(probe_per_config=3)
    sizes = G.SplitSizes(n_train_layouts=8, seqs_per_layout=2, n_test_same=4,
                         n_test_new_layouts=4, n_replay=2)
    G.write_splits(spec, G.build_splits(spec, sizes, seed=0), data)
    runs = tmp_path_factory.mktemp("runs")
    out = runs / "pushworld_cnn_n8_wd0.1_s0"
    T.main(["--data", str(data), "--out", str(out), "--model", "cnn", "--width", "16",
            "--layers", "2", "--steps", "30", "--batch", "16", "--warmup", "5",
            "--eval-start", "10", "--evals-per-decade", "3", "--ckpts-per-decade", "2",
            "--device", "cpu", "--quiet", "--n-train", "8"])
    return runs, out


def test_analyze_and_summarize(push_run, tmp_path):
    runs, out = push_run
    analyze.main([str(out), "--planning", "3", "--device", "cpu", "--n-probe", "32"])
    rows = [json.loads(x) for x in (out / "analysis.jsonl").read_text().splitlines()]
    assert rows and all("plan_success" in r and "erank/L0" in r for r in rows)
    n = len(rows)
    analyze.main([str(out), "--planning", "3", "--device", "cpu", "--n-probe", "32"])
    assert len((out / "analysis.jsonl").read_text().splitlines()) == n  # nothing redone
    summarize.main(["--runs", str(runs), "--out", str(tmp_path)])
    text = (tmp_path / "summary.csv").read_text()
    assert "pushworld_cnn_n8_wd0.1_s0" in text
    assert (tmp_path / "fig1_curves.png").exists() and (tmp_path / "fig3_planning.png").exists()


def test_analyze_tagged_planning_pass(push_run):
    """A larger planning set in its own file, for a step window, leaving analysis.jsonl alone."""
    _, out = push_run
    before = (out / "analysis.jsonl").read_text() if (out / "analysis.jsonl").exists() else None
    ckpt_steps = sorted(torch.load(p, weights_only=False)["step"] for p in (out / "ckpt").glob("step_*.pt"))
    lo = ckpt_steps[-1]
    args = [str(out), "--planning", "4", "--tag", "p4", "--plan-only", "--steps", f"{lo}:",
            "--device", "cpu"]
    analyze.main(args)
    rows = [json.loads(x) for x in (out / "analysis_p4.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [s for s in ckpt_steps if s >= lo]
    assert all("plan_success" in r and not any(k.startswith(("replay", "erank")) for k in r) for r in rows)
    analyze.main(args)
    assert len((out / "analysis_p4.jsonl").read_text().splitlines()) == len(rows)  # nothing redone
    after = (out / "analysis.jsonl").read_text() if (out / "analysis.jsonl").exists() else None
    assert after == before
    assert analyze.step_window("1000:3000") == (1000, 3000) and analyze.step_window(":") == (0, None)


def test_first_stable():
    assert summarize.first_stable([1, 2, 3, 4], [False, True, False, True]) == 4
    assert summarize.first_stable([1, 2, 3], [True, True, True]) == 1
    assert summarize.first_stable([1, 2], [True, False]) is None


def _habit_run(root, name, swap_lag, p=0.97, seed=0):
    """A finished run whose swapped-action accuracy rises swap_lag evals after held-out accuracy."""
    d = root / name
    d.mkdir(parents=True)
    cfg = {"env": "pushworld", "data": "gone", "model": "cnn", "n_train_episodes": 1000, "wd": 0.1,
           "seed": seed, "layers": 4, "width": 128, "history": 4, "policy": "habit", "p_repeat": p}
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "done.json").write_text("{}")
    rows = [{"step": 100 * 2**i, "train/grid_acc": float(i >= 2), "test_new/grid_acc": float(i >= 2),
             "test_new/swap/moving_swap_acc": float(i >= 2 + swap_lag),
             "test_new/swap/habit_rate": 0.9 if i == 1 else 0.0} for i in range(6)]
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_summarize_habit_runs(tmp_path):
    runs = tmp_path / "runs"
    lag = summarize.summarise_run(_habit_run(runs, "lag", 2), 0.99, 0.95, 4.0)
    assert (lag["hold_step"], lag["switch_step"], lag["switch_delay"]) == (400, 1600, 4.0)
    assert (lag["max_gap"], lag["max_gap_step"], lag["peak_habit"], lag["peak_habit_step"]) == (1.0, 400, 0.9, 200)
    none = summarize.summarise_run(_habit_run(runs, "nolag", 0, p=0.5), 0.99, 0.95, 4.0)
    assert none["switch_delay"] == 1.0 and none["p_repeat"] == 0.5
    never = summarize.summarise_run(_habit_run(runs, "never", 9), 0.99, 0.95, 4.0)
    assert never["switch_step"] is None and never["switch_delay"] is None
    summarize.main(["--runs", str(runs), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "fig6_habit.png").exists()
    assert not (tmp_path / "out" / "fig1_curves.png").exists()  # habit runs stay out of figures 1-4


def test_habit_sweep_commands(capsys):
    sweep.main(["--groups", "habit", "habit_k1", "habit_tf"])
    cmds = capsys.readouterr().out.splitlines()
    assert len(cmds) == 45 + 15 + 6
    outs = [c.split("--out ")[1].split(" --steps")[0] for c in cmds]
    assert len(set(outs)) == len(outs)
    for c in cmds:  # every command is one train.py accepts
        a = T.build_parser().parse_args(shlex.split(c)[3:])
        assert a.steps == 20_000 and a.eval_start == 100 and a.seed == a.data_seed
        assert a.history == (1 if "_K1_" in a.out else 4) and a.data.endswith("_b0.5")
    sweep.main(["--groups", "main", "--seeds", "1"])
    assert all("--steps 100000" in c for c in capsys.readouterr().out.splitlines())


def test_resume_point_saved_between_evals(push_run, tmp_path, monkeypatch):
    """A run killed between evaluations resumes from the last --save-every step."""
    data = json.loads((push_run[1] / "config.json").read_text())["data"]
    saved = []
    real = T.torch.save
    monkeypatch.setattr(T.torch, "save", lambda o, p: (saved.append(o["step"]) if "opt" in o else None, real(o, p)))
    T.main(["--data", data, "--out", str(tmp_path / "r"), "--model", "cnn", "--width", "8", "--layers", "1",
            "--steps", "30", "--batch", "8", "--eval-start", "30", "--save-every", "7", "--device", "cpu",
            "--quiet", "--n-train", "4"])
    assert {7, 14, 21, 28, 30} <= set(saved)


def test_bump_mode_in_summary_and_habit_figure_rows(tmp_path):
    runs = tmp_path / "runs"
    run = _habit_run(runs, "old", 2)  # config without bump_mode, data folder missing
    assert summarize.summarise_run(run, 0.99, 0.95, 4.0)["bump_mode"] == "repeat"
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "manifest.json").write_text(json.dumps({"spec": {"bump_mode": "turn"}}))
    assert summarize.bump_mode_of({"data": str(tmp_path / "d")}) == "turn"
    assert summarize.bump_mode_of({"data": str(tmp_path / "d"), "bump_mode": "side"}) == "side"
    row = lambda name, bump, mode: {"run": name, "switch_delay": 2.0, "finished": True, "p_bump": bump,  # noqa: E731
                                    **({"bump_mode": mode} if mode else {})}
    paper = [row("pilot", 0.0, None), row("rep", 0.5, "repeat"), row("old_rep", 0.5, None), row("turn", 1.0, "turn")]
    kept = [r["run"] for r in summarize.habit_figure_rows(paper)]
    assert kept == ["rep", "old_rep", "turn"]  # as before: p_bump > 0 runs only, turn included
    side = paper + [row("side", 0.19, "side")]
    assert summarize.habit_figure_rows(side) == summarize.habit_figure_rows(paper)
