"""Post-hoc analysis of a run's log-spaced checkpoints (steps 3.5 and 6).

    python -m wm_grokking.analyze runs/<run> [--planning 100] [--no-internals]

For every ``ckpt/step_*.pt`` it records, in ``<run>/analysis.jsonl``:
  * internal measures (eval/internals.py): effective rank per layer and
    linear-probe accuracy for rule features, on ``test_new`` transitions;
  * the replay probe and its null (as in metrics.jsonl; recomputed here for
    runs that predate the null);
  * Push-world: planning success on new layouts (eval/planning.py).
Checkpoints already in analysis.jsonl are skipped, so it can run while the
run is still training.

A second planning pass, e.g. on more levels for chosen checkpoints only:

    python -m wm_grokking.analyze runs/<run> --planning 200 --tag p200 --plan-only --steps 1000:20001

writes ``analysis_p200.jsonl`` and leaves ``analysis.jsonl`` alone. Planning
sets are drawn in order from one seed, so the first 50 of 200 levels are the
50-level set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm_grokking.data.dataset import load_info, load_split, transitions
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.eval.internals import internals
from wm_grokking.envs import BOX_WORLDS
from wm_grokking.eval.planning import evaluate_planning, make_planning_set
from wm_grokking.models import build_model


def load_model(ckpt: Path, info, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    c = ck["config"]
    m = build_model(c["model"], info, c["width"], c["layers"], c["heads"], c["kernel"], c["dropout"],
                    c.get("history", 1), c.get("past_actions", False))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck["step"]


def step_window(text: str) -> tuple[int, int | None]:
    """``lo:hi`` (either side may be empty) -> (lo, hi), hi exclusive or None."""
    lo, hi = text.split(":")
    return int(lo or 0), (int(hi) if hi else None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--planning", type=int, default=100, help="planning levels (Push-world; 0 = off)")
    ap.add_argument("--no-internals", action="store_true")
    ap.add_argument("--n-probe", type=int, default=512, help="test_new transitions for probes")
    ap.add_argument("--tag", default="", help="write analysis_<tag>.jsonl instead of analysis.jsonl")
    ap.add_argument("--plan-only", action="store_true", help="planning only: no probes or internals")
    ap.add_argument("--steps", default=":", help="checkpoint steps lo:hi (hi exclusive)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    run = Path(args.run)
    config = json.loads((run / "config.json").read_text())
    info = load_info(config["data"])
    device = torch.device(args.device)
    out = run / (f"analysis_{args.tag}.jsonl" if args.tag else "analysis.jsonl")
    lo, hi = step_window(args.steps)
    done = set()
    if out.exists():
        done = {json.loads(x)["step"] for x in out.read_text().splitlines() if x.strip()}

    defaults = {"per_layout": None, "switch_at": 16, "n_eval": 256, "data_seed": 0,
                "history": 1, "past_actions": False}
    targs = argparse.Namespace(**{**defaults, **config})
    h = M.Hist(targs.history, info.n_actions)
    if not args.plan_only:
        t = transitions(load_split(config["data"], "test_new"))
        pick = np.random.default_rng(0).permutation(len(t["s"]))[: args.n_probe]
        s, a, s1 = t["s"][pick], t["a"][pick], t["s1"][pick]
        from wm_grokking.train import load_data

        _, ev, (replay, null), swaps = load_data(targs)
    ps = None
    if info.name in BOX_WORLDS and args.planning:
        train = load_split(config["data"], "train")
        walls = {(st[0] == P.WALL).tobytes() for st in train.states}
        ps = make_planning_set(args.planning, info.name, seed=0, exclude_layouts=walls)

    for ckpt in sorted((run / "ckpt").glob("step_*.pt")):
        model, step = load_model(ckpt, info, device)
        if step in done or step < lo or (hi is not None and step >= hi):
            continue
        row: dict = {"step": step}
        pred = M.model_predictor(model, device)
        if not args.plan_only:
            for prefix, rs in (("replay", replay), ("replay_null", null)):
                row |= {f"{prefix}/{k}": v for k, v in M.replay_probe(rs, pred, h).items()}
            for name, ss in swaps.items():
                row |= {f"{name}/swap/{k}": v for k, v in M.swap_probe(ss, pred, h).items()}
        if not args.no_internals and not args.plan_only:
            row |= internals(model, info, s, a, s1, device)
        if ps is not None:
            predict = M.model_predictor(model, device)
            row |= evaluate_planning(lambda x, y: predict(x, y)["grid"], ps, info.name)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                          if k == "step" or k.startswith(("plan_", "erank/L0", "probe/neighbours/", "probe/ahead/"))}),
              flush=True)


if __name__ == "__main__":
    main()
