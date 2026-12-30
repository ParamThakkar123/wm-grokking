"""Appendix numbers: pilot runs on data without blocked moves (p_bump = 0).

    python -m wm_grokking.appendix_results [--out results/paper]

For the final checkpoint of each pilot run trained on the first habit data
(data/habit/push_r<p>, where the agent turned before every obstacle):
  * moving and blocked swaps on the shared swap sets of common_swap.py;
  * planning on the paper's 50 levels with the model as trained, with blocked
    moves corrected by the true rule (a move that changes nothing in the real
    environment is predicted as no change), and, for K > 1, with path history.
Also the transformer pilot's hold and switch steps from its training log.
Writes appendix.tex (macros), appendix_nobump.tex (table), appendix.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm_grokking.analyze import load_model
from wm_grokking.common_swap import wall_keys
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import load_info, load_split, read_manifest
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.eval.planning import evaluate_planning, make_planning_set
from wm_grokking.summarize import first_stable, read_jsonl

# (run, macro tag, table label)
NOBUMP = [
    ("pilot_habit_cnn_r0.5_K1_n1000_wd0.1", "CnnWeakKOne", r"CNN, $\prep=0.5$, $K=1$"),
    ("pilot_habit_cnn_r0.97_K1_n1000_wd0.1", "CnnStrongKOne", r"CNN, $\prep=0.97$, $K=1$"),
    ("pilot_habit_cnn_r0.5_K4_n1000_wd0.1", "CnnWeakKFourPA", r"CNN, $\prep=0.5$, $K=4$ + past actions"),
    ("pilot_habit_cnn_r0.97_K4_n1000_wd0.1", "CnnStrongKFourPA", r"CNN, $\prep=0.97$, $K=4$ + past actions"),
    ("pilot2_cnn_r0.997_K4fo_n1000_wd0.1", "CnnStrongerKFour", r"CNN, $\prep=0.997$, $K=4$"),
    ("pilot2_tf_r0.97_K4pa_n1000_wd0.1", "TfStrongKFourPA", r"Transformer, $\prep=0.97$, $K=4$ + past actions"),
]
SETS = ("data/habit/push_r0.5_b0.5", "data/habit/push_r0.997_b0.5")
TRANSFORMER = "pilot2_tf_r0.97_K4pa_n1000_wd0.1"


def pct(x: float | None) -> str:
    return "--" if x is None or np.isnan(x) else f"{100 * x:.0f}"


def steps_str(x) -> str:
    return "--" if x is None else f"{x:,}".replace(",", "{,}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--planning", type=int, default=50)
    ap.add_argument("--batch", type=int, default=256, help="model batch (the transformer needs a small one)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    out, root, device = Path(args.out), Path(args.runs), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)

    runs = [(root / r, tag, lab) for r, tag, lab in NOBUMP if (root / r / "done.json").exists()]
    configs = [json.loads((r / "config.json").read_text()) for r, _, _ in runs]
    seen: set[bytes] = set()
    for d in {c["data"] for c in configs}:
        seen.update(wall_keys(load_split(d, "train")))
    tests = {}
    for d in SETS:
        sp = load_split(d, "test_new")
        tests[d] = sp.take([i for i, k in enumerate(wall_keys(sp)) if k not in seen])
    swaps: dict = {}

    rows = []
    for (run, tag, lab), c in zip(runs, configs):
        data = c["data"]
        info, spec = load_info(data), G.spec_from_manifest(read_manifest(data))
        if info.name != "pushworld":
            raise SystemExit(f"{run}: appendix_results is Push-world only, got {info.name}")
        assert getattr(spec, "p_bump", 0) == 0, f"{run.name}: data has bumps"
        k = c.get("history", 1)
        h = M.Hist(k, info.n_actions)
        train = load_split(data, "train")
        blocked_share = float((train.states[:, 1:] == train.states[:, :-1]).all(axis=(2, 3)).mean())
        ckpt = sorted((run / "ckpt").glob("step_*.pt"))[-1]
        model, step = load_model(ckpt, info, device)
        predict = M.model_predictor(model, device, batch=args.batch)
        row = {"run": run.name, "tag": tag, "label": lab, "step": step, "k": k,
               "train_blocked_share": blocked_share}
        mv, bl = [], []
        for d, sp in tests.items():
            if (d, k) not in swaps:
                swaps[d, k] = M.make_swap_set(sp, G.spec_from_manifest(read_manifest(d)), h, info.n_actions)
            r = M.swap_probe(swaps[d, k], predict, h)
            mv.append(r["moving_swap_acc"])
            bl.append(r["blocked_acc"])
        row |= {"moving": float(np.mean(mv)), "blocked": float(np.mean(bl))}

        walls = {(st[0] == P.WALL).tobytes() for st in train.states}
        ps = make_planning_set(args.planning, "pushworld", seed=0, exclude_layouts=walls)

        def raw(x, y):
            return predict(x, y)["grid"]

        def corrected(x, y):
            g = raw(x, y)
            cur = x[:, -1] if x.ndim == 4 else x
            b = (P.transition(cur, y) == cur).all(axis=(1, 2))
            g[b] = cur[b]
            return g

        row["plan"] = evaluate_planning(raw, ps, "pushworld")["plan_success"]
        row["plan_corrected"] = evaluate_planning(corrected, ps, "pushworld")["plan_success"]
        row["plan_history"] = (evaluate_planning(raw, ps, "pushworld", history=k)["plan_success"]
                               if k > 1 else None)
        print(json.dumps({x: (round(v, 3) if isinstance(v, float) else v) for x, v in row.items()}), flush=True)
        rows.append(row)

    tf = {}
    if (root / TRANSFORMER / "metrics.jsonl").exists():
        m = read_jsonl(root / TRANSFORMER / "metrics.jsonl")
        st = [r["step"] for r in m]
        hab = max(m, key=lambda r: r["test_new/swap/habit_rate"])
        tf = {"hold": first_stable(st, [r["test_new/grid_acc"] >= 0.95 for r in m]),
              "switch": first_stable(st, [r["test_new/swap/moving_swap_acc"] >= 0.95 for r in m]),
              "peak_habit": hab["test_new/swap/habit_rate"], "peak_habit_step": hab["step"],
              "steps": m[-1]["step"], "n_params": json.loads((root / TRANSFORMER / "config.json").read_text())
              .get("n_params")}

    lines = ["% Written by python -m wm_grokking.appendix_results; do not edit."]
    for r in rows:
        t = r["tag"]
        lines += [f"\\newcommand{{\\NoBump{t}{x}}}{{{pct(r[y])}}}" for x, y in
                  (("Moving", "moving"), ("Blocked", "blocked"), ("Plan", "plan"),
                   ("PlanCorrected", "plan_corrected"), ("PlanHistory", "plan_history"))]
    if rows:
        lines += [f"\\newcommand{{\\NoBumpTrainBlockedMax}}{{{pct(max(r['train_blocked_share'] for r in rows))}}}",
                  f"\\newcommand{{\\NoBumpBlockedMax}}{{{pct(max(r['blocked'] for r in rows))}}}",
                  f"\\newcommand{{\\NoBumpPlanMin}}{{{pct(min(r['plan'] for r in rows))}}}",
                  f"\\newcommand{{\\NoBumpPlanMax}}{{{pct(max(r['plan'] for r in rows))}}}",
                  f"\\newcommand{{\\NoBumpPlanCorrectedMin}}{{{pct(min(r['plan_corrected'] for r in rows))}}}",
                  f"\\newcommand{{\\NoBumpPlanCorrectedMax}}{{{pct(max(r['plan_corrected'] for r in rows))}}}",
                  f"\\newcommand{{\\NoBumpSteps}}{{{steps_str(rows[0]['step'])}}}"]
    if tf:
        lines += [f"\\newcommand{{\\TfHold}}{{{steps_str(tf['hold'])}}}",
                  f"\\newcommand{{\\TfSwitch}}{{{steps_str(tf['switch'])}}}",
                  f"\\newcommand{{\\TfPeakHabit}}{{{pct(tf['peak_habit'])}}}",
                  f"\\newcommand{{\\TfSteps}}{{{steps_str(tf['steps'])}}}"]
    (out / "appendix.tex").write_text("\n".join(lines) + "\n")
    body = [" & ".join([r["label"], pct(r["moving"]), pct(r["blocked"]), pct(r["plan"]),
                        pct(r["plan_corrected"]), pct(r["plan_history"])]) + r"\\" for r in rows]
    (out / "appendix_nobump.tex").write_text(
        "\\begin{tabular}{lrrrrr}\\toprule\n & \\multicolumn{2}{c}{shared swaps (\\%)} & "
        "\\multicolumn{3}{c}{planning success (\\%)}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\n"
        "Model and data & moving & blocked & as trained & corrected & history\\\\\n\\midrule\n"
        + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
    (out / "appendix.json").write_text(json.dumps({"nobump": rows, "transformer": tf}, indent=1))


if __name__ == "__main__":
    main()
