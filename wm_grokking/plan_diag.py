"""Per-transition-class planning audit of a run's checkpoints (eval/plan_diag.py).

    python -m wm_grokking.plan_diag runs/<run> [runs/<run2> ...] [--planning 50] [--steps lo:hi] [--every k] [--tag t]

Plans the paper's levels (seed 0, without the run's training layouts; depth =
optimal + 4) with still contexts, as analyze.py does, scores every model query
by transition class and replans with the exact rule standing in for chosen
classes. Appends one row per checkpoint to ``<run>/plan_diag[_<tag>].jsonl``,
skipping checkpoints already there. ``--every k`` keeps every k-th checkpoint
of the step window. Push-world model runs only; others are skipped and listed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from wm_grokking.analyze import load_model, step_window
from wm_grokking.data.dataset import load_info, load_split
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.eval.plan_diag import CachedStep, diagnose
from wm_grokking.envs import BOX_WORLDS
from wm_grokking.eval.planning import make_planning_set
from wm_grokking.summarize import read_jsonl

SHOW = ("plan_success", "q_blocked_wall/err", "q_walk/err", "q_invalid/n", "exploit_ratio")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--planning", type=int, default=50, help="levels")
    ap.add_argument("--steps", default=":", help="checkpoint steps lo:hi (hi exclusive)")
    ap.add_argument("--every", type=int, default=1, help="every k-th checkpoint in the window")
    ap.add_argument("--tag", default="", help="write plan_diag_<tag>.jsonl")
    ap.add_argument("--max-nodes", type=int, default=50_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    lo, hi = step_window(args.steps)
    skipped = []
    for run in map(Path, args.runs):
        cfg_path = run / "config.json"
        config = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        ckpts = sorted((run / "ckpt").glob("step_*.pt"))
        if ("data" not in config or config.get("env") not in (None, *BOX_WORLDS)
                or config.get("model") == "dreamer3" or not ckpts):
            skipped.append(run.name)
            continue
        info = load_info(config["data"])
        if info.name not in BOX_WORLDS:
            skipped.append(run.name)
            continue
        walls = {(st[0] == P.WALL).tobytes() for st in load_split(config["data"], "train").states}
        ps = make_planning_set(args.planning, info.name, seed=0, exclude_layouts=walls)
        out = run / (f"plan_diag_{args.tag}.jsonl" if args.tag else "plan_diag.jsonl")
        done = {r["step"] for r in read_jsonl(out)}
        steps = {p: int(p.stem.split("_")[1]) for p in ckpts}
        window = [p for p in ckpts if steps[p] >= lo and (hi is None or steps[p] < hi)]
        for ckpt in window[:: args.every]:
            if steps[ckpt] in done:
                continue
            t0 = time.time()
            model, step = load_model(ckpt, info, device)
            predict = M.model_predictor(model, device, batch=args.batch)
            row = {"step": step, "levels": args.planning,
                   **diagnose(CachedStep(lambda x, y: predict(x, y)["grid"]), ps, info.name,
                              max_nodes=args.max_nodes),
                   "seconds": round(time.time() - t0, 1)}
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(run.name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                        for k, v in row.items() if k in ("step", "seconds", *SHOW)
                                        or k.startswith("plan_success_fix")}), flush=True)
        print(f"{run.name}: {len(read_jsonl(out))} checkpoints in {out.name}", flush=True)
    if skipped:
        print("skipped (not a box-world model run with checkpoints):", " ".join(skipped), flush=True)


if __name__ == "__main__":
    main()
