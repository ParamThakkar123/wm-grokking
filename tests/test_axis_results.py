import json
from pathlib import Path

import pytest

from wm_grokking import axis_results as A


def _write(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _run(root: Path, name: str, blocked_early: float, analysis: bool = False) -> Path:
    run = root / name
    run.mkdir(parents=True)
    steps = [100, 500, 1000, 2000, 4000]
    _write(run / "metrics.jsonl", [
        {"step": s, "test_new/grid_acc": [0.5, 0.74, 0.96, 0.99, 0.99][i],
         "test_new/swap/moving_swap_acc": [0.0, 0.01, 0.97, 0.98, 0.99][i],
         "test_new/swap/habit_rate": [0.3, 0.8, 0.1, 0.05, 0.0][i]} for i, s in enumerate(steps)])
    sets = A.SETS
    _write(run / "common_swap.jsonl", [
        {"step": s, **{f"{d}/blocked_acc": (blocked_early if s < 3000 else 0.9) for d in sets}}
        for s in (1000, 2000, 4000)])
    if analysis:
        _write(run / "analysis.jsonl", [{"step": s, "plan_success": 0.5} for s in (1000, 2000, 4000)])
    return run


def test_parse_names():
    assert A.parse("gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1_8k") == \
        {"p": 0.5, "bump": "1.0turn", "k": 4, "n": 1000, "wd": 0.1, "short": "8k", "seed": 0}
    assert A.parse("gate_cnn_r0.997_b0.5_K4_n300_wd0.1_s1")["seed"] == 1
    assert A.parse("gate_cnn_r0.997_b0.5_K4_n1000_wd0_s2")["wd"] == 0.0
    assert A.parse("gate_tf_r0.5_b0.5_K4_n1000_wd0.1") is None
    assert A.parse("something_else") is None


def test_summarise_without_analysis(tmp_path):
    run = _run(tmp_path, "gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1_8k", 0.6)
    s = A.summarise(run)
    assert s["switch"] == 1000 and s["hold"] == 1000
    assert s["peak_habit"] == pytest.approx(0.8)
    assert s["blind_heldout"] == pytest.approx(0.74)
    assert s["blockedEarly"] == pytest.approx(0.6)
    assert s["blockedMid"] == pytest.approx(0.9)
    assert s["planLate"] is None and s["last_step"] == 4000


def test_collect_groups_seeds_and_skips_unscored(tmp_path):
    _run(tmp_path, "gate_cnn_r0.5_b0.5_K4_n1000_wd0", 0.6, analysis=True)
    _run(tmp_path, "gate_cnn_r0.5_b0.5_K4_n1000_wd0_s1", 0.8, analysis=True)
    (tmp_path / "gate_cnn_r0.5_b0.5_K4_n1000_wd1").mkdir()  # no metrics yet
    groups, skipped = A.collect(tmp_path)
    assert skipped == ["gate_cnn_r0.5_b0.5_K4_n1000_wd1"]
    (key, runs), = groups.items()
    assert key == (0.5, "0.5", 4, 1000, 0.0, "") and len(runs) == 2
    table = A.markdown(groups)
    assert "0.70 [0.60, 0.80]" in table  # blocked 1k-3k: mean [min, max] over seeds


def test_macros_skip_short_runs_and_cover_every_setting(tmp_path):
    _run(tmp_path, "gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1", 0.6)
    _run(tmp_path, "gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1_s1", 0.8)
    _run(tmp_path, "gate_cnn_r0.997_b0.75turn_K4_n1000_wd0.1_8k", 0.5)  # CPU 8k run: table only
    groups, _ = A.collect(tmp_path)
    tex = A.macros(groups)
    assert "\\newcommand{\\NTurnWeakSeeds}{2}" in tex
    assert "\\newcommand{\\TurnWeakBlockedEarly}{70}" in tex
    assert "\\newcommand{\\TurnWeakBlockedEarlyMin}{60}" in tex
    assert "\\newcommand{\\TurnWeakSwitch}{1{,}000}" in tex
    assert "\\newcommand{\\NTurnStrongSeeds}{0}" in tex and "\\newcommand{\\TurnStrongBlockedEarly}{--}" in tex
    assert "\\newcommand{\\TurnWeakRepeatShare}{--}" in tex  # no data dir given
    for g in A.AXIS_GROUPS.values():
        assert f"\\newcommand{{\\{g}PlanLate}}" in tex
    assert "| 8k |" in A.markdown(groups)
