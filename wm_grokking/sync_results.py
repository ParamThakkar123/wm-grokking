"""Copy the small outputs of the gate runs into results/runs, for git.

    python -m wm_grokking.sync_results [--runs runs] [--out results/runs]

runs/ is not in git (checkpoints are large), so each author's run outputs stay
on one machine. This copies each ``gate_*`` and ``ice_*`` run's top-level .json and .jsonl
files (config, metrics, analysis, common_swap, plan_history, plan_diag, done) and writes
``ckpt_steps.json``, the checkpoint steps, so paper_results can check that a
copied run is complete without its checkpoints:

    python -m wm_grokking.paper_results --runs results/runs

Files that already match are left alone; prints what changed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CKPT = re.compile(r"step_(\d+)\.pt$")


def _put(path: Path, data: bytes) -> bool:
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def sync(runs: Path, out: Path) -> list[Path]:
    """Copy every gate run's json/jsonl outputs; return the files written."""
    written = []
    for run in sorted([*runs.glob("gate_*"), *runs.glob("ice_*")]):
        if not run.is_dir():
            continue
        dst = out / run.name
        for f in sorted(run.iterdir()):
            if f.is_file() and f.suffix in (".json", ".jsonl") and _put(dst / f.name, f.read_bytes()):
                written.append(dst / f.name)
        ckpt = run / "ckpt"
        if ckpt.is_dir():
            steps = sorted(int(m[1]) for p in ckpt.iterdir() if (m := CKPT.match(p.name)))
            if _put(dst / "ckpt_steps.json", json.dumps(steps).encode()):
                written.append(dst / "ckpt_steps.json")
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/runs")
    args = ap.parse_args(argv)
    written = sync(Path(args.runs), Path(args.out))
    for p in written:
        print(p)
    print(f"{len(written)} files written")


if __name__ == "__main__":
    main()
