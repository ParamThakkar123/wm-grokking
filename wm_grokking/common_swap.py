"""Score several runs on the same counterfactual swaps.

    python -m wm_grokking.common_swap runs/<a> runs/<b> --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5

The swap probe logged in training uses each run's own data, so runs with
different habit strengths are tested on different states (and different shares
of blocked moves). Here every checkpoint of every run sees the same swaps. Any
one dataset's states suit the model trained on that data, so give a weak-habit
and a strong-habit dataset and compare within each set.

Swaps come from each set's ``test_new`` split, without layouts (wall patterns)
found in the training data of any run given. Overwrites
``<run>/common_swap.jsonl`` (``common_swap_g<w>.jsonl`` with ``--guidance w``): one row per checkpoint, ``<set name>/<metric>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from wm_grokking.analyze import load_model
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import Split, load_info, load_split, read_manifest
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M


def wall_keys(split: Split) -> list[bytes]:
    return [(st[0] == P.WALL).tobytes() for st in split.states]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--sets", nargs="+", required=True, help="Push-world datasets whose test_new gives the swaps")
    ap.add_argument("--max-items", type=int, default=2048, help="swaps per set")
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="w: logits = l_none + w (l_a - l_none); writes common_swap_g<w>.jsonl when w != 1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    runs = [Path(r) for r in args.runs]
    configs = [json.loads((r / "config.json").read_text()) for r in runs]
    if len({Path(d).name for d in args.sets}) != len(args.sets):
        ap.error("--sets need distinct directory names")
    specs = {d: G.spec_from_manifest(read_manifest(d)) for d in {*args.sets, *(c["data"] for c in configs)}}
    worlds = {s.name for s in specs.values()}
    if len(worlds) != 1 or not worlds <= {"pushworld", "iceworld"}:
        ap.error(f"runs and sets must all be Push-world or all Ice-world, got {sorted(worlds)}")
    if len({tuple(sorted(int(x) for x in s.holdout_enc)) for s in specs.values()}) != 1:
        ap.error("the datasets hold out different configurations")

    skipped: dict[str, str] = {}
    if args.guidance != 1.0:
        for r, c in zip(runs, configs):
            if c.get("env", "pushworld") != "pushworld":
                skipped[r.name] = f"env {c.get('env')!r}: guidance is Push-world only"
            elif c.get("model") != "cnn":
                skipped[r.name] = f"model {c.get('model')!r}: guidance needs a cnn run"
            elif c.get("action_dropout", 0) == 0:
                skipped[r.name] = "trained without --action-dropout, so it has no \"none\" action to guide with"
    fname = "common_swap.jsonl" if args.guidance == 1.0 else f"common_swap_g{args.guidance:g}.jsonl"

    seen: set[bytes] = set()
    for d in {c["data"] for c in configs}:
        seen.update(wall_keys(load_split(d, "train")))
    tests = {}
    for d in args.sets:
        sp = load_split(d, "test_new")
        keep = [i for i, k in enumerate(wall_keys(sp)) if k not in seen]
        tests[d] = sp.take(keep)
        print(f"{Path(d).name}: {len(keep)} of {len(sp)} test episodes kept", flush=True)

    swaps: dict = {}  # the same swaps for every history length; only the context differs
    device = torch.device(args.device)
    for run, c in zip(runs, configs):
        if run.name in skipped:
            print(f"{run.name}: skipped, {skipped[run.name]}", flush=True)
            continue
        info = load_info(c["data"])
        h = M.Hist(c.get("history", 1), info.n_actions)
        rows = []
        for ckpt in sorted((run / "ckpt").glob("step_*.pt")):
            if c.get("model") == "dreamer3":  # DreamerV3 world model (dreamer_wm.py)
                from wm_grokking.dreamer_wm import load_predictor
                pred, step = load_predictor(ckpt, info, device)
            else:
                model, step = load_model(ckpt, info, device)
                pred = M.model_predictor(model, device, guidance=args.guidance)
            row: dict = {"step": step}
            for d, sp in tests.items():
                if (d, h.k) not in swaps:
                    swaps[d, h.k] = M.make_swap_set(sp, specs[d], h, info.n_actions, max_items=args.max_items)
                row |= {f"{Path(d).name}/{k}": v for k, v in M.swap_probe(swaps[d, h.k], pred, h).items()}
            rows.append(row)
        (run / fname).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{run.name}: {len(rows)} checkpoints", flush=True)


if __name__ == "__main__":
    main()
