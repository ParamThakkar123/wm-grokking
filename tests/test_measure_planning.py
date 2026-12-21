import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from wm_grokking import measure_planning as M

SHARED = M.SETS
ACC = "test_new/grid_acc"


def _write(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fake(root: Path, name: str, plan: list[float], held: float = 0.99, model: str = "cnn", history: int = 4,
          steps=(500, 1000, 1500, 2000, 3000, 5000)) -> Path:
    """A run whose shared blocked accuracy (mean of the two sets) equals planning success."""
    run = root / name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"model": model, "history": history}))
    (run / "done.json").write_text("{}")
    (run / "ckpt_steps.json").write_text(json.dumps(list(steps)))
    _write(run / "metrics.jsonl", [{"step": s, ACC: held, "loss_cell": 1.0 / (i + 1)} for i, s in enumerate(steps)])
    _write(run / "common_swap.jsonl", [
        {"step": s, f"{SHARED[0]}/blocked_acc": p + 0.05, f"{SHARED[1]}/blocked_acc": p - 0.05,
         f"{SHARED[0]}/moving_swap_acc": 0.2, f"{SHARED[1]}/moving_swap_acc": 0.4}
        for s, p in zip(steps, plan)])
    _write(run / "analysis.jsonl", [{"step": s, "plan_success": p} for s, p in zip(steps, plan)])
    return run


def test_perfect_tracker(tmp_path):
    _fake(tmp_path, "a", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    _fake(tmp_path, "b", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    runs, skipped = M.collect(tmp_path)
    assert skipped == []
    st = M.statistics(runs)
    blk, held = st["shared/blocked"], st[ACC]
    assert blk["pooled_rho"] == pytest.approx(1.0)
    assert blk["median_rho"] == pytest.approx(1.0)
    assert math.isnan(held["pooled_rho"]) or held["pooled_rho"] == 0
    # Step 500 is before the window: planning 0.0 there must not enter any range.
    assert (held["plan_min"], held["plan_max"]) == (0.1, 1.0)
    assert held["n_high"] == 10
    assert (blk["plan_min"], blk["plan_max"]) == (pytest.approx(1.0), pytest.approx(1.0)) and blk["n_high"] == 1


def test_nearest_eval_step(tmp_path):
    run = tmp_path / "tf_run"
    run.mkdir()
    _write(run / "metrics.jsonl", [{"step": 1100, ACC: 0.1, "loss_cell": 3.0}, {"step": 1150, ACC: 0.2, "loss_cell": 2.0},
                                   {"step": 2000, ACC: 0.9, "loss_cell": 1.0}])
    _write(run / "analysis.jsonl", [{"step": 1127, "plan_success": 0.5}, {"step": 1125, "plan_success": 0.6},
                                    {"step": 2000, "plan_success": 0.7}])
    _write(run / "common_swap.jsonl", [{"step": s} for s in (1127, 1125, 2000)])
    rows = M.join_run(run)
    by_step = {r["step"]: r for r in rows}
    assert by_step[1127]["eval_step"] == 1150 and by_step[1127][ACC] == 0.2  # nearer by 23 than by 27
    assert by_step[1125]["eval_step"] == 1100 and by_step[1125][ACC] == 0.1  # tie: the earlier step
    assert by_step[2000]["eval_step"] == 2000 and by_step[2000]["-loss_cell"] == -1.0


def test_missing_files_listed(tmp_path):
    _fake(tmp_path, "good", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    _fake(tmp_path, "no_swap", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).joinpath("common_swap.jsonl").unlink()
    _fake(tmp_path, "no_analysis", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).joinpath("analysis.jsonl").unlink()
    (tmp_path / "empty").mkdir()
    (tmp_path / "notes.txt").write_text("not a run")
    runs, skipped = M.collect(tmp_path)
    assert list(runs) == ["good"]
    assert [s.split(" (")[0] for s in skipped] == ["empty", "no_analysis", "no_swap"]
    assert "missing common_swap.jsonl" in skipped[2]


def test_unfinished_or_partly_analysed_runs_skipped(tmp_path):
    _fake(tmp_path, "good", [0.1] * 6)
    _fake(tmp_path, "unfinished", [0.1] * 6).joinpath("done.json").unlink()
    part = _fake(tmp_path, "partial", [0.1] * 6)
    _write(part / "analysis.jsonl", [{"step": 1000, "plan_success": 0.1}])  # 1 of 6 checkpoints
    runs, skipped = M.collect(tmp_path)
    assert list(runs) == ["good"]
    assert [s.split(" (")[0] for s in skipped] == ["partial", "unfinished"]
    assert "analysis 1" in skipped[0] and "done.json" in skipped[1]


def test_nearest_needs_the_key_and_a_close_step():
    rows = [{"step": 1000, "a": 1.0}, {"step": 1100}, {"step": 5000, "a": 2.0}]
    assert M.nearest(rows, 1090)["step"] == 1100
    assert M.nearest(rows, 1090, "a")["step"] == 1000  # skips the row without the key
    assert M.nearest(rows, 3000) is None  # too far from any evaluation
    assert M.nearest(rows, 1200, "a") is None  # gap 200 > 10% of 1200
    assert M.nearest(rows, 1110, "a")["step"] == 1000  # gap 110 <= 111
    assert M.nearest([], 100) is None


def test_far_evaluation_gives_nan(tmp_path):
    run = _fake(tmp_path, "r", [0.5] * 6)
    _write(run / "metrics.jsonl", [{"step": 100, ACC: 0.9, "loss_cell": 1.0}])
    by_step = {r["step"]: r for r in M.join_run(run)}
    assert math.isnan(by_step[5000][ACC]) and by_step[5000]["eval_step"] is None
    assert by_step[500][ACC] != by_step[500][ACC]  # 400 steps away from the only evaluation


def test_missing_runs_dir_still_writes_macros(tmp_path, capsys):
    out = tmp_path / "paper"
    M.main(["--runs", str(tmp_path / "nope"), "--out", str(out), "--json", str(tmp_path / "m.json")])
    assert "warning" in capsys.readouterr().err
    assert "\\newcommand{\\MeasHeldOutRho}{--}" in (out / "measures.tex").read_text()
    assert (tmp_path / "m.json").exists()


def test_default_runs_dir_is_runs():
    import inspect

    assert 'default="runs"' in inspect.getsource(M.main)


def test_join_run_values(tmp_path):
    run = _fake(tmp_path, "r", [0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    _write(run / "analysis_p200.jsonl", [{"step": 2000, "plan_success": 0.25}])
    by_step = {r["step"]: r for r in M.join_run(run)}
    r = by_step[2000]
    assert r["plan_success"] == 0.5 and r["plan_success_p200"] == 0.25
    assert r["shared/blocked"] == pytest.approx(0.5) and r["shared/moving"] == pytest.approx(0.3)
    assert r["-loss_cell"] == pytest.approx(-0.25)
    assert math.isnan(r["rule_probe/rule_exact"])  # not logged by this fake run
    assert math.isnan(by_step[1500]["plan_success_p200"])


def test_shared_measures_need_the_same_step(tmp_path):
    run = _fake(tmp_path, "r", [0.5] * 6)
    _write(run / "common_swap.jsonl", [{"step": 1000, f"{SHARED[0]}/blocked_acc": 1.0, f"{SHARED[1]}/blocked_acc": 1.0}])
    by_step = {r["step"]: r for r in M.join_run(run)}
    assert by_step[1000]["shared/blocked"] == 1.0
    assert math.isnan(by_step[2000]["shared/blocked"])


def test_spearman_handles_ties_and_constants():
    assert M.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(4.5 / np.sqrt(22.5))
    assert M.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(M.spearman([1, 1, 1], [1, 2, 3]))
    assert math.isnan(M.spearman([], []))


def test_statistics_skip_nan_and_short_runs(tmp_path):
    _fake(tmp_path, "a", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    _fake(tmp_path, "short", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9], steps=(100, 200, 300, 400, 500, 1000))
    runs, _ = M.collect(tmp_path)
    st = M.statistics(runs)["shared/blocked"]
    assert st["n"] == 6 and st["n_runs_within"] == 1  # one point of "short" is in the window: no within-run rho
    assert M.statistics({"a": runs["a"]})["step"]["pooled_rho"] == pytest.approx(1.0)  # baseline: planning rises with step
    assert M.statistics({})["shared/blocked"]["n"] == 0  # empty batch


def test_select_cnn_k4_only(tmp_path):
    _fake(tmp_path, "k4", [0.1] * 6)
    _fake(tmp_path, "k1", [0.1] * 6, history=1)
    _fake(tmp_path, "tf", [0.1] * 6, model="transformer")
    (tmp_path / "noconfig").mkdir()
    assert [M.is_cnn_k4(tmp_path / n) for n in ("k4", "k1", "tf", "noconfig")] == [True, False, False, False]


def test_macros_are_letters_only_and_total(tmp_path):
    _fake(tmp_path, "a", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    runs, _ = M.collect(tmp_path)
    tex = M.macros(M.statistics(runs), n_runs=1)
    names = re.findall(r"\\newcommand\{\\(\w+)\}", tex)
    assert names and all(re.fullmatch(r"Meas[A-Za-z]+", n) for n in names)
    assert "\\newcommand{\\MeasSharedBlockedRho}{1.00}" in tex
    assert "\\newcommand{\\MeasHeldOutRho}{--}" in tex
    assert "\\newcommand{\\MeasStepMedianRho}{1.00}" in tex and "\\newcommand{\\MeasStepPlanMin}{--}" in tex  # constant measure: undefined
    assert "\\newcommand{\\MeasNRuns}{1}" in tex
    assert "\\newcommand{\\MeasSharedBlockedPlanMin}{--}" in tex  # never reaches 98%
    assert "\\newcommand{\\MeasHeldOutPlanMin}{10}" in tex and "\\newcommand{\\MeasHeldOutPlanMax}{90}" in tex
    # Every measure gets every macro, so the paper builds without runs.
    empty = M.macros(M.statistics({}), n_runs=0)
    assert sorted(re.findall(r"\\newcommand\{\\(\w+)\}", empty)) == sorted(names)


def test_cli_writes_all_outputs(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    _fake(root, "a", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    _fake(root, "b", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _fake(root, "k1", [0.1] * 6, history=1)
    (root / "dreamer").mkdir()
    out, js = tmp_path / "paper", tmp_path / "measures" / "measures.json"
    M.main(["--runs", str(root), "--out", str(out), "--json", str(js)])
    assert (out / "measures.tex").read_text().startswith("% Written by python -m wm_grokking.measure_planning")
    assert "\\begin{tabular}" in (out / "table_measures.tex").read_text()
    data = json.loads(js.read_text())
    assert data["runs"] == ["a", "b"] and data["other_runs"] == ["k1"] and [s.split(" (")[0] for s in data["skipped"]] == ["dreamer"]
    assert data["stats"]["shared/blocked"]["pooled_rho"] == pytest.approx(1.0)
    assert data["stats"][ACC]["pooled_rho"] is None  # NaN is written as null
    assert {r["step"] for r in data["rows"]["a"]} == {500, 1000, 1500, 2000, 3000, 5000}
