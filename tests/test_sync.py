import json

from wm_grokking import paper_results as PR
from wm_grokking import sync_results as S


def _fake_run(root, name="gate_cnn_r0.5_b0.5_K4_n1000_wd0.1"):
    run = root / name
    (run / "ckpt").mkdir(parents=True)
    for s in (10, 20):
        (run / "ckpt" / f"step_{s:08d}.pt").write_bytes(b"x" * 64)
    (run / "last.pt").write_bytes(b"x" * 64)
    (run / "config.json").write_text(json.dumps({"data": "data/habit/push_r0.5_b0.5"}))
    (run / "done.json").write_text("{}")
    (run / "metrics.jsonl").write_text('{"step": 10}\n')
    (run / "analysis.jsonl").write_text('{"step": 10}\n{"step": 20}\n')
    (run / "common_swap.jsonl").write_text('{"step": 10}\n{"step": 20}\n')
    return run


def test_sync_copies_only_small_outputs(tmp_path):
    _fake_run(tmp_path / "runs")
    _fake_run(tmp_path / "runs", "not_a_gate_run")
    copied = S.sync(tmp_path / "runs", tmp_path / "results" / "runs")
    dst = tmp_path / "results" / "runs" / "gate_cnn_r0.5_b0.5_K4_n1000_wd0.1"
    names = sorted(p.name for p in dst.iterdir())
    assert names == ["analysis.jsonl", "ckpt_steps.json", "common_swap.jsonl", "config.json", "done.json",
                     "metrics.jsonl"]
    assert json.loads((dst / "ckpt_steps.json").read_text()) == [10, 20]
    assert len(copied) == 6
    assert not (tmp_path / "results" / "runs" / "not_a_gate_run").exists()


def test_sync_is_idempotent(tmp_path):
    _fake_run(tmp_path / "runs")
    S.sync(tmp_path / "runs", tmp_path / "out")
    assert S.sync(tmp_path / "runs", tmp_path / "out") == []


def test_checkpoint_count_from_synced_copy(tmp_path):
    run = _fake_run(tmp_path / "runs")
    S.sync(tmp_path / "runs", tmp_path / "out")
    assert PR.n_checkpoints(run) == 2
    assert PR.n_checkpoints(tmp_path / "out" / run.name) == 2


def _complete_run(root, name):
    run = root / name
    (run / "ckpt").mkdir(parents=True)
    steps = [100, 1000, 2000, 5000, 9000]
    for s in steps:
        (run / "ckpt" / f"step_{s:08d}.pt").write_bytes(b"x")
    (run / "done.json").write_text("{}")
    (run / "config.json").write_text("{}")
    rows = [{"step": s, "test_new/grid_acc": 0.5 + 0.1 * i, "test_new/swap/moving_swap_acc": 0.2 * i,
             "test_new/swap/habit_rate": 0.5 - 0.1 * i} for i, s in enumerate(steps)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cs = [{"step": s, **{f"{d}/blocked_acc": 0.1 * i for d in PR.SETS}} for i, s in enumerate(steps)]
    (run / "common_swap.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cs))
    an = [{"step": s, "plan_success": 0.2 * i} for i, s in enumerate(steps)]
    (run / "analysis.jsonl").write_text("".join(json.dumps(r) + "\n" for r in an))


def test_paper_results_same_from_synced_copy(tmp_path):
    for name in ("gate_cnn_r0.5_b0.5_K4_n1000_wd0.1", "gate_cnn_r0.997_b0.5_K4_n1000_wd0.1_s1"):
        _complete_run(tmp_path / "runs", name)
    S.sync(tmp_path / "runs", tmp_path / "results" / "runs")
    orig, skipped = PR.find_runs(tmp_path / "runs")
    copy, skipped_copy = PR.find_runs(tmp_path / "results" / "runs")
    assert len(orig) == 2 and skipped == skipped_copy == []
    assert json.dumps(orig, sort_keys=True) == json.dumps(copy, sort_keys=True)
