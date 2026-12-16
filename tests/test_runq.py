"""The CPU job queue: gate-settings commands, skipping, parallel runs, failures."""

import json
import threading

from wm_grokking import runq


def test_build_steps_gate_defaults(tmp_path):
    job = runq.Job.from_dict({"name": "x", "data": "data/d", "history": 4, "seed": 1})
    steps = runq.build_steps(job, tmp_path, python="py")
    assert len(steps) == 3
    train, analyze, hist = steps
    assert train[:3] == ["py", "-m", "wm_grokking.train"]
    s = " ".join(train)
    for part in ("--model cnn", "--history 4", "--n-train 1000", "--wd 0.1", "--steps 20000",
                 "--eval-start 100", "--evals-per-decade 30", "--ckpts-per-decade 15",
                 "--seed 1", "--data-seed 1", "--resume", "--device cpu", "--data data/d"):
        assert part in s, part
    assert train[train.index("--out") + 1] == str(tmp_path / "x")
    assert analyze[2] == "wm_grokking.analyze" and "--planning" in analyze and "--no-internals" in analyze
    assert hist[2] == "wm_grokking.plan_history"


def test_overrides_and_k1(tmp_path):
    job = runq.Job.from_dict({"name": "y", "data": "d", "history": 1, "args": ["--wd", "1.0"]})
    steps = runq.build_steps(job, tmp_path, python="py")
    assert len(steps) == 2  # no path-history planning for K = 1
    train = steps[0]
    # argparse keeps the last value: the override comes after the gate default
    assert train.index("1.0") > train.index("0.1")


def test_queue_runs_in_parallel_skips_done_and_reports_failures(tmp_path):
    jobs = [runq.Job.from_dict({"name": n, "data": "d"}) for n in ("a", "b", "c", "bad")]
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / runq.DONE).write_text("{}")
    seen, envs, lock = [], [], threading.Lock()
    active, peak = [0], [0]

    def runner(cmd, env, log):
        with lock:
            seen.append(cmd)
            envs.append(env)
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        import time
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return 1 if str(tmp_path / "bad") in cmd else 0

    failed = runq.run_queue(jobs, tmp_path, tmp_path / "logs", n_jobs=2, threads=3,
                            runner=runner, python="py")
    assert failed == ["bad"]
    names = {c[c.index("--out") + 1] for c in seen if "--out" in c}
    assert str(tmp_path / "c") not in names  # finished pipeline skipped
    assert (tmp_path / "a" / runq.DONE).exists() and not (tmp_path / "bad" / runq.DONE).exists()
    assert peak[0] == 2
    assert all(e["OMP_NUM_THREADS"] == "3" and e["MKL_NUM_THREADS"] == "3" for e in envs)


def test_train_only_and_device(tmp_path):
    job = runq.Job.from_dict({"name": "z", "data": "d", "planning": 0})
    steps = runq.build_steps(job, tmp_path, python="py", device="cuda")
    assert len(steps) == 1 and steps[0][steps[0].index("--device") + 1] == "cuda"


def test_read_jobs_skips_comments(tmp_path):
    p = tmp_path / "jobs.jsonl"
    p.write_text("# comment\n\n" + json.dumps({"name": "a", "data": "d", "seed": 2}) + "\n")
    jobs = runq.read_jobs(p)
    assert [j.name for j in jobs] == ["a"] and jobs[0].seed == 2 and jobs[0].history == 4
