"""Summaries for the mechanism and axis runs (E1-E3), which paper_results skips.

    python -m wm_grokking.axis_results [--runs runs] [--out results/axes]

paper_results reads only the gate names (``_b0.5_..._n1000_wd0.1``). This reads
every ``gate_cnn_r<p>_b<bump>[turn]_K<k>_n<n>_wd<wd>[_<steps>k][_s<seed>]`` run
that has a metrics.jsonl, groups seeds, and writes:

  axes.json  the per-run numbers
  axes.md    one row per setting: mean [min, max] over seeds
  axes.tex   \\newcommand macros for the E1-E3 settings and the DreamerV3 runs (D5) (full 20k-step runs only;
             short CPU runs, named ``_<steps>k``, are listed in axes.md but kept
             out of the macros), with the paper's number formats

DreamerV3 runs (``gate_dreamer3_r<p>_b0.5_K4_n1000_wd<wd>``, D5) get their own
macros: the swap probe on the training layouts (``train/swap``, the only one they
get right at all), held-out accuracy, and the best shared-set swap score. The CNN
gate runs get the same training-layout probe, for comparison.

Blocked swaps come from common_swap.jsonl (run common_swap with the paper's
shared sets first); planning from analysis.jsonl. Either may be missing: those
columns are then left empty, so a train-only CPU run (8k steps, no planning)
still gets a row. Windows and thresholds are the paper's.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from wm_grokking.paper_results import SETS, THR, WIN_NAMES, WINDOWS, pct, stats, steps_str, window_mean
from wm_grokking.summarize import first_stable, read_jsonl

NAME = re.compile(r"gate_cnn_r(?P<p>[\d.]+)_b(?P<bump>[\d.]+(?:turn)?)_K(?P<k>\d+)_n(?P<n>\d+)"
                  r"_wd(?P<wd>[\d.]+)(?:_(?P<short>\d+k))?(?:_s(?P<s>\d+))?$")
NEW, MOV, HAB = "test_new/grid_acc", "test_new/swap/moving_swap_acc", "test_new/swap/habit_rate"
# (p, bump, K, n, wd) -> macro prefix. Weak/Strong = p_repeat 0.5/0.997, as in paper_results.
AXIS_GROUPS = {
    (0.5, "1.0turn", 4, 1000, 0.1): "TurnWeak", (0.997, "0.75turn", 4, 1000, 0.1): "TurnStrong",
    (0.5, "1.0turn", 1, 1000, 0.1): "TurnWeakKOne", (0.997, "0.75turn", 1, 1000, 0.1): "TurnStrongKOne",
    (0.5, "0.5", 4, 1000, 0.0): "WdZeroWeak", (0.997, "0.5", 4, 1000, 0.0): "WdZeroStrong",
    (0.5, "0.5", 4, 1000, 1.0): "WdOneWeak", (0.997, "0.5", 4, 1000, 1.0): "WdOneStrong",
    (0.5, "0.5", 4, 300, 0.1): "NSmallWeak", (0.997, "0.5", 4, 300, 0.1): "NSmallStrong",
    (0.5, "0.5", 4, 4000, 0.1): "NLargeWeak", (0.997, "0.5", 4, 4000, 0.1): "NLargeStrong",
}
MACRO_FIELDS = {"Switch": ("switch", steps_str), "Hold": ("hold", steps_str), "PeakHabit": ("peak_habit", pct),
                "BlindHeldout": ("blind_heldout", pct), "BlockedEarly": ("blockedEarly", pct),
                "BlockedMid": ("blockedMid", pct), "BlockedLate": ("blockedLate", pct),
                "PlanEarly": ("planEarly", pct), "PlanMid": ("planMid", pct), "PlanLate": ("planLate", pct)}
TURN_DATA = {"TurnWeak": "push_r0.5_b1.0_turn", "TurnStrong": "push_r0.997_b0.75_turn"}
COLS = ("hold", "switch", "peak_habit", "blind_heldout", "blockedEarly", "blockedMid", "blockedLate",
        "planEarly", "planMid", "planLate", "last_step")


DREAMER = re.compile(r"gate_dreamer3_r(?P<p>[\d.]+)_b0\.5_K4_n1000_wd(?P<wd>[\d.]+)$")
DREAMER_GROUPS = {(0.5, 0.0): "DreamerWeak", (0.997, 0.0): "DreamerStrong",
                  (0.5, 1.0): "DreamerWeakWdOne", (0.997, 1.0): "DreamerStrongWdOne"}
# CNN gate runs (wd 0.1, n 1000, K 4, 3 seeds) on the same training-layout probe.
CNN_TRAIN_GROUPS = {0.5: "CnnWeak", 0.997: "CnnStrong"}
TMOV, THAB, TBLK = "train/swap/moving_swap_acc", "train/swap/habit_rate", "train/swap/blocked_acc"
DREAMER_FIELDS = {"TrainMoving": ("train_moving", "pct"), "TrainHabit": ("train_habit", "pct"),
                  "TrainBlocked": ("train_blocked", "pct"), "PeakTrainHabit": ("peak_train_habit", "pct"),
                  "PeakTrainHabitStep": ("peak_train_habit_step", "steps"),
                  "TrainSwitch": ("train_switch", "steps"), "TrainGrid": ("train_grid", "pct"),
                  "SameGrid": ("same_grid", "pct"), "NewGridMax": ("new_grid_max", "pct"),
                  "NewCell": ("new_cell", "pct"), "SharedMax": ("shared_max", "pct"),
                  "LastStep": ("last_step", "steps")}


def train_probe(rows: list[dict]) -> dict:
    """Training-layout swap probe: final values, habit peak, and the step from which moving swaps stay >= 95%."""
    steps, f = [r["step"] for r in rows], rows[-1]
    peak = max(rows, key=lambda r: r[THAB])
    return {"train_moving": f[TMOV], "train_habit": f[THAB], "train_blocked": f[TBLK],
            "peak_train_habit": peak[THAB], "peak_train_habit_step": peak["step"],
            "train_switch": first_stable(steps, [r[TMOV] >= THR for r in rows]), "last_step": steps[-1]}


def dreamer_summary(run: Path) -> dict:
    rows = read_jsonl(run / "metrics.jsonl")
    cs = read_jsonl(run / "common_swap.jsonl")
    m = DREAMER.match(run.name)
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    shared = [r[f"{d}/{k}"] for r in cs for d in SETS for k in ("moving_swap_acc", "blocked_acc")]
    return {"run": run.name, "p": float(m["p"]), "wd": float(m["wd"]), **train_probe(rows),
            "train_grid": rows[-1]["train/grid_acc"], "same_grid": rows[-1]["test_same/grid_acc"],
            "new_grid_max": max(r[NEW] for r in rows), "new_cell": rows[-1]["test_new/cell_acc"],
            "shared_max": max(shared) if shared else None,
            "n_params": cfg.get("n_params"), "lr": cfg.get("lr")}


def collect_dreamer(root: Path) -> dict[tuple, dict]:
    out = {}
    for run in sorted(root.glob("gate_dreamer3_*")):
        m = DREAMER.match(run.name)
        if m and read_jsonl(run / "metrics.jsonl"):
            out[(float(m["p"]), float(m["wd"]))] = dreamer_summary(run)
    return out


def collect_cnn_train(root: Path) -> dict[float, list[dict]]:
    out: dict[float, list[dict]] = {}
    for p in CNN_TRAIN_GROUPS:
        for run in sorted(root.glob(f"gate_cnn_r{p}_b0.5_K4_n1000_wd0.1*")):
            meta = parse(run.name)
            rows = read_jsonl(run / "metrics.jsonl")
            if meta and not meta["short"] and rows and TMOV in rows[-1]:
                out.setdefault(p, []).append(train_probe(rows))
    return out


def _lr_tex(lr: float | None) -> str:
    if lr is None:
        return "--"
    mant, exp = f"{lr:.0e}".split("e")
    return f"${mant}\\times 10^{{{int(exp)}}}$"


def dreamer_macros(dreamer: dict[tuple, dict], cnn: dict[float, list[dict]]) -> str:
    fmt = {"pct": pct, "steps": steps_str}
    lines = ["% DreamerV3 (D5): one seed per setting; CNN rows: mean [min, max] over the gate seeds."]
    for key, g in DREAMER_GROUPS.items():
        r = dreamer.get(key, {})
        for suf, (k, f) in DREAMER_FIELDS.items():
            lines.append(f"\\newcommand{{\\{g}{suf}}}{{{fmt[f](r.get(k))}}}")
    any_run = next(iter(dreamer.values()), {})
    n = any_run.get("n_params")
    lines += [f"\\newcommand{{\\DreamerParams}}{{{'--' if n is None else f'{n / 1e6:.1f}'}}}",
              f"\\newcommand{{\\DreamerLR}}{{{_lr_tex(any_run.get('lr'))}}}",
              f"\\newcommand{{\\NDreamerRuns}}{{{len(dreamer)}}}"]
    for p, g in CNN_TRAIN_GROUPS.items():
        rs = cnn.get(p, [])
        lines.append(f"\\newcommand{{\\N{g}TrainSeeds}}{{{len(rs)}}}")
        for suf, k, f in (("TrainSwitch", "train_switch", steps_str), ("PeakTrainHabit", "peak_train_habit", pct),
                          ("PeakTrainHabitStep", "peak_train_habit_step", steps_str)):
            mean, lo, hi = stats([r[k] for r in rs])
            lines += [f"\\newcommand{{\\{g}{suf}}}{{{f(mean)}}}", f"\\newcommand{{\\{g}{suf}Min}}{{{f(lo)}}}",
                      f"\\newcommand{{\\{g}{suf}Max}}{{{f(hi)}}}"]
    return "\n".join(lines) + "\n"


def dreamer_markdown(dreamer: dict[tuple, dict]) -> str:
    cols = [k for k, _ in DREAMER_FIELDS.values()]
    lines = ["", "DreamerV3 (D5), seed 0", "", "| p | wd | " + " | ".join(cols) + " |", "|" + "---|" * (2 + len(cols))]
    for (p, wd), r in sorted(dreamer.items()):
        lines.append(f"| {p} | {wd} | " + " | ".join(_cell([r[c]]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def parse(name: str) -> dict | None:
    m = NAME.match(name)
    if m is None:
        return None
    return {"p": float(m["p"]), "bump": m["bump"], "k": int(m["k"]), "n": int(m["n"]),
            "wd": float(m["wd"]), "short": m["short"] or "", "seed": int(m["s"] or 0)}


def _nan_none(x: float) -> float | None:
    return None if x is None or np.isnan(x) else x


def summarise(run: Path) -> dict:
    rows = read_jsonl(run / "metrics.jsonl")
    steps = [r["step"] for r in rows]
    out = {"run": run.name, **parse(run.name), "last_step": steps[-1],
           "hold": first_stable(steps, [r[NEW] >= THR for r in rows]),
           "switch": first_stable(steps, [r[MOV] >= THR for r in rows]),
           "peak_habit": max(r[HAB] for r in rows)}
    blind = [r[NEW] for r in rows if r[MOV] < 0.05]
    out["blind_heldout"] = max(blind) if blind else None
    cs = read_jsonl(run / "common_swap.jsonl")
    an = read_jsonl(run / "analysis.jsonl")
    for (lo, hi), w in zip(WINDOWS[:3], WIN_NAMES[:3]):
        b = [float(np.mean([r[f"{s}/blocked_acc"] for s in SETS])) for r in cs]
        out[f"blocked{w}"] = _nan_none(window_mean([r["step"] for r in cs], b, lo, hi)) if cs else None
        out[f"plan{w}"] = _nan_none(window_mean([r["step"] for r in an], [r["plan_success"] for r in an],
                                                lo, hi)) if an else None
    return out


def collect(root: Path) -> tuple[dict[tuple, list[dict]], list[str]]:
    groups: dict[tuple, list[dict]] = {}
    skipped = []
    for run in sorted(root.glob("gate_cnn_r*")):
        meta = parse(run.name)
        if meta is None:
            continue
        if not read_jsonl(run / "metrics.jsonl"):
            skipped.append(run.name)
            continue
        key = (meta["p"], meta["bump"], meta["k"], meta["n"], meta["wd"], meta["short"])
        groups.setdefault(key, []).append(summarise(run))
    return dict(sorted(groups.items())), skipped


def _cell(vals: list) -> str:
    v = [x for x in vals if x is not None]
    if not v:
        return ""
    if all(float(x).is_integer() and x > 1 for x in v):
        return f"{np.mean(v):.0f}" + (f" [{min(v):.0f}, {max(v):.0f}]" if len(v) > 1 else "")
    return f"{np.mean(v):.2f}" + (f" [{min(v):.2f}, {max(v):.2f}]" if len(v) > 1 else "")


def markdown(groups: dict[tuple, list[dict]]) -> str:
    head = "| p | bump | K | n | wd | steps | seeds | " + " | ".join(COLS) + " |"
    lines = [head, "|" + "---|" * (7 + len(COLS))]
    for (p, bump, k, n, wd, short), runs in groups.items():
        cells = [_cell([r[c] for r in runs]) for c in COLS]
        lines.append(f"| {p} | {bump} | {k} | {n} | {wd} | {short or 'full'} | {len(runs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def macros(groups: dict[tuple, list[dict]], data_root: Path | None = None) -> str:
    """Every macro is written, as -- when its runs are missing, so the paper builds."""
    lines = ["% Written by python -m wm_grokking.axis_results; do not edit."]
    for key, g in AXIS_GROUPS.items():
        rs = groups.get((*key, ""), [])
        lines.append(f"\\newcommand{{\\N{g}Seeds}}{{{len(rs)}}}")
        for suf, (k, fmt) in MACRO_FIELDS.items():
            mean, lo, hi = stats([r[k] for r in rs])
            lines += [f"\\newcommand{{\\{g}{suf}}}{{{fmt(mean)}}}",
                      f"\\newcommand{{\\{g}{suf}Min}}{{{fmt(lo)}}}",
                      f"\\newcommand{{\\{g}{suf}Max}}{{{fmt(hi)}}}"]
    for g, name in TURN_DATA.items():  # repeat and blocked shares of the turn-bump training data
        rep = blk = None
        d = data_root / name if data_root else None
        if d is not None and (d / "manifest.json").exists():
            from wm_grokking.data.dataset import load_split

            sp = load_split(d, "train")
            rep = float((sp.actions[:, 1:] == sp.actions[:, :-1]).mean())
            blk = float((sp.states[:, 1:] == sp.states[:, :-1]).all(axis=(2, 3)).mean())
        lines += [f"\\newcommand{{\\{g}RepeatShare}}{{{pct(rep)}}}",
                  f"\\newcommand{{\\{g}BlockedShare}}{{{pct(blk)}}}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/axes")
    ap.add_argument("--data", default="data/habit", help="for the turn-bump data shares")
    args = ap.parse_args(argv)
    groups, skipped = collect(Path(args.runs))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dreamer, cnn = collect_dreamer(Path(args.runs)), collect_cnn_train(Path(args.runs))
    (out / "axes.json").write_text(json.dumps({"runs": [r for g in groups.values() for r in g],
                                               "dreamer": list(dreamer.values()), "skipped": skipped}, indent=1))
    table = markdown(groups) + (dreamer_markdown(dreamer) if dreamer else "")
    (out / "axes.md").write_text(table)
    (out / "axes.tex").write_text(macros(groups, Path(args.data)) + dreamer_macros(dreamer, cnn))
    print(table + (f"\nskipped (no metrics): {', '.join(skipped)}" if skipped else ""))


if __name__ == "__main__":
    main()
