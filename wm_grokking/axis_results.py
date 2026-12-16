"""Summaries for the mechanism and axis runs (E1-E3), which paper_results skips.

    python -m wm_grokking.axis_results [--runs runs] [--out results/axes]

paper_results reads only the gate names (``_b0.5_..._n1000_wd0.1``). This reads
every ``gate_cnn_r<p>_b<bump>[turn]_K<k>_n<n>_wd<wd>[_<steps>k][_s<seed>]`` run
that has a metrics.jsonl, groups seeds, and writes:

  axes.json  the per-run numbers
  axes.md    one row per setting: mean [min, max] over seeds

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

from wm_grokking.paper_results import SETS, THR, WIN_NAMES, WINDOWS, window_mean
from wm_grokking.summarize import first_stable, read_jsonl

NAME = re.compile(r"gate_cnn_r(?P<p>[\d.]+)_b(?P<bump>[\d.]+(?:turn)?)_K(?P<k>\d+)_n(?P<n>\d+)"
                  r"_wd(?P<wd>[\d.]+)(?:_\d+k)?(?:_s(?P<s>\d+))?$")
NEW, MOV, HAB = "test_new/grid_acc", "test_new/swap/moving_swap_acc", "test_new/swap/habit_rate"
COLS = ("hold", "switch", "peak_habit", "blind_heldout", "blockedEarly", "blockedMid", "blockedLate",
        "planEarly", "planMid", "planLate", "last_step")


def parse(name: str) -> dict | None:
    m = NAME.match(name)
    if m is None:
        return None
    return {"p": float(m["p"]), "bump": m["bump"], "k": int(m["k"]), "n": int(m["n"]),
            "wd": float(m["wd"]), "seed": int(m["s"] or 0)}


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
        key = (meta["p"], meta["bump"], meta["k"], meta["n"], meta["wd"])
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
    head = "| p | bump | K | n | wd | seeds | " + " | ".join(COLS) + " |"
    lines = [head, "|" + "---|" * (6 + len(COLS))]
    for (p, bump, k, n, wd), runs in groups.items():
        cells = [_cell([r[c] for r in runs]) for c in COLS]
        lines.append(f"| {p} | {bump} | {k} | {n} | {wd} | {len(runs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/axes")
    args = ap.parse_args(argv)
    groups, skipped = collect(Path(args.runs))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "axes.json").write_text(json.dumps({"runs": [r for g in groups.values() for r in g],
                                               "skipped": skipped}, indent=1))
    table = markdown(groups)
    (out / "axes.md").write_text(table)
    print(table + (f"\nskipped (no metrics): {', '.join(skipped)}" if skipped else ""))


if __name__ == "__main__":
    main()
