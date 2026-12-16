"""Run gate-setting jobs on CPU, several at a time.

    python -m wm_grokking.runq jobs.jsonl --jobs 3 --threads 4
    python -m wm_grokking.runq jobs.jsonl --dry-run          # print the commands

Each line of the jobs file is a JSON object (``#`` lines are comments)::

    {"name": "gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1", "data": "data/habit/push_r0.5_b1.0_turn",
     "history": 4, "seed": 0, "args": []}

A job runs the pipeline behind the paper's numbers (``scripts/gate_seeds.sh``):
``train`` with the gate settings (CNN, n=1000, wd 0.1, 20k steps, 30 evals and
15 checkpoints per decade from step 100, ``--seed s --data-seed s``), then
``analyze --planning 50 --no-internals``, then ``plan_history`` (K > 1 only).
``args`` are appended to the train command, so they override the defaults.
Every step resumes or skips finished work; a job whose pipeline finished has
``<run>/pipeline_done.json`` and is skipped. Thread counts go through
``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS``, so no script needs a new flag.
Logs: ``<logs>/<name>.log``. Exit status 1 if any job failed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DONE = "pipeline_done.json"

GATE_TRAIN = ["--model", "cnn", "--n-train", "1000", "--wd", "0.1", "--steps", "20000",
              "--eval-start", "100", "--evals-per-decade", "30", "--ckpts-per-decade", "15"]


@dataclass
class Job:
    name: str
    data: str
    history: int = 4
    seed: int = 0
    planning: int = 50
    args: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        return cls(name=d["name"], data=d["data"], history=int(d.get("history", 4)),
                   seed=int(d.get("seed", 0)), planning=int(d.get("planning", 50)),
                   args=[str(a) for a in d.get("args", [])])


def read_jobs(path: str | Path) -> list[Job]:
    jobs = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            jobs.append(Job.from_dict(json.loads(line)))
    names = [j.name for j in jobs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate job names")
    return jobs


def build_steps(job: Job, runs_dir: str | Path, python: str = sys.executable,
                device: str = "cpu") -> list[list[str]]:
    """``planning: 0`` trains only (planning can be added later by rerunning with planning)."""
    out = str(Path(runs_dir) / job.name)
    train = [python, "-m", "wm_grokking.train", "--data", job.data, *GATE_TRAIN,
             "--history", str(job.history), "--seed", str(job.seed), "--data-seed", str(job.seed),
             "--out", out, "--quiet", "--resume", "--device", device, *job.args]
    steps = [train]
    if job.planning > 0:
        steps.append([python, "-m", "wm_grokking.analyze", out, "--planning", str(job.planning),
                      "--no-internals", "--device", device])
        if job.history > 1:
            steps.append([python, "-m", "wm_grokking.plan_history", out, "--planning",
                          str(job.planning), "--device", device])
    return steps


Runner = Callable[[list[str], dict, Path], int]


def subprocess_runner(cmd: list[str], env: dict, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def run_queue(jobs: list[Job], runs_dir: str | Path, logs_dir: str | Path, n_jobs: int = 1,
              threads: int = 4, runner: Runner = subprocess_runner,
              python: str = sys.executable, device: str = "cpu") -> list[str]:
    """Run every unfinished job; return the names of the jobs that failed."""
    runs_dir, logs_dir = Path(runs_dir), Path(logs_dir)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    todo = [j for j in jobs if not (runs_dir / j.name / DONE).exists()]

    def one(job: Job) -> str | None:
        t0 = time.time()
        for cmd in build_steps(job, runs_dir, python, device):
            if runner(cmd, env, logs_dir / f"{job.name}.log") != 0:
                print(f"{time.strftime('%H:%M')} FAILED {job.name}: {cmd[2]}", flush=True)
                return job.name
        (runs_dir / job.name).mkdir(parents=True, exist_ok=True)
        (runs_dir / job.name / DONE).write_text(json.dumps({"minutes": round((time.time() - t0) / 60, 1)}))
        print(f"{time.strftime('%H:%M')} done {job.name} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as ex:
        results = list(ex.map(one, todo))
    return [r for r in results if r]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", help="JSON-lines jobs file")
    ap.add_argument("--jobs", dest="n_jobs", type=int, default=1, help="jobs at a time")
    ap.add_argument("--threads", type=int, default=4, help="torch threads per job")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--shard", default="0/1", help="i/k: every k-th job from i (for cloud sessions)")
    ap.add_argument("--device", default="cpu", help="cpu, or cuda on a GPU machine")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    i, k = (int(x) for x in a.shard.split("/"))
    jobs = read_jobs(a.jobs)[i::k]
    if a.dry_run:
        for j in jobs:
            for cmd in build_steps(j, a.runs_dir, device=a.device):
                print(" ".join(cmd))
        return
    failed = run_queue(jobs, a.runs_dir, a.logs_dir, a.n_jobs, a.threads, device=a.device)
    if failed:
        print("failed: " + ", ".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
