"""Planning with path history: does the habit hurt planning?

    python -m wm_grokking.plan_history runs/<a> runs/<b> ... [--planning 50]

The planning check in analyze.py queries the model with still contexts (the
frame repeated), so a model never sees a heading while planning and the habit
cannot mislead it. Here every search node keeps the last K imagined frames of
its path (eval/planning.py, ``history``), as when the plan is replayed. Same
levels as analyze.py (seed 0, without the run's training layouts). Appends to
``<run>/plan_history.jsonl``, skipping checkpoints already there; runs with
K = 1 are skipped (nothing changes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from wm_grokking.analyze import load_model
from wm_grokking.data.dataset import load_info, load_split
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.eval.planning import evaluate_planning, make_planning_set
from wm_grokking.summarize import read_jsonl


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--planning", type=int, default=50, help="levels (analyze.py's --planning)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    for run in map(Path, args.runs):
        config = json.loads((run / "config.json").read_text())
        k = config.get("history", 1)
        if k == 1:
            print(f"{run.name}: K = 1, skipped", flush=True)
            continue
        info = load_info(config["data"])
        walls = {(st[0] == P.WALL).tobytes() for st in load_split(config["data"], "train").states}
        ps = make_planning_set(args.planning, info.name, seed=0, exclude_layouts=walls)
        out = run / "plan_history.jsonl"
        done = {r["step"] for r in read_jsonl(out)}
        for ckpt in sorted((run / "ckpt").glob("step_*.pt")):
            model, step = load_model(ckpt, info, device)
            if step in done:
                continue
            predict = M.model_predictor(model, device, batch=args.batch)
            row = {"step": step, **evaluate_planning(lambda x, y: predict(x, y)["grid"], ps, info.name, history=k)}
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(f"{run.name}: {len(read_jsonl(out))} checkpoints", flush=True)


if __name__ == "__main__":
    main()
