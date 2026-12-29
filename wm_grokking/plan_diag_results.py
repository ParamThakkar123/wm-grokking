"""Paper macros from the per-transition-class planning audit (plan_diag.py).

    python -m wm_grokking.plan_diag_results [--runs runs] [--out results/paper]

For the nine K = 4 runs of the main data (p = 0.5, 0.9, 0.997, seeds 0-2), reads
``plan_diag.jsonl``: planning on the paper's 50 levels as trained and with the exact
rule standing in for one class of transitions (blocked moves into a wall or an
immovable box, pushes, plain walks) or for blocked moves and pushes together.
Averages over the paper's step windows and takes the value at the paper's first
checkpoint with 98% held-out accuracy (``plan_at98_step`` in summary.json, written by
paper_results). Checks that planning as trained equals ``analysis.jsonl`` at every
checkpoint, so these numbers and the paper's planning numbers are the same planning.

Writes plan_diag.tex: ``\\Diag<Group><Window><Fix>`` with Min/Max over seeds, where
Group is Weak/Medium/Strong, Window Early/Mid/Late/AtNinetyEight and Fix
Plan/Blocked/Push/Walk/Both; and ``\\DiagAtNinetyEight<Fix>Lo``/``Hi``, the smallest and
largest of the three group means; ``\\DiagHours``, the audit's logged GPU time (the
sum of each checkpoint's ``seconds``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wm_grokking.summarize import read_jsonl

GROUPS = {0.5: "Weak", 0.9: "Medium", 0.997: "Strong"}
FIXES = {"Plan": "plan_success",
         "Blocked": "plan_success_fix_blocked_wall+blocked_box",
         "Push": "plan_success_fix_push",
         "Walk": "plan_success_fix_walk",
         "Both": "plan_success_fix_blocked_wall+blocked_box+push"}
WINDOWS = {"Early": (1000, 3000), "Mid": (3000, 8000), "Late": (8000, 20001)}  # as paper_results


def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper macros from the per-class planning audit.")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args(argv)
    root, out = Path(args.runs), Path(args.out)
    at98 = {r["run"]: r["plan_at98_step"] for r in json.loads((out / "summary.json").read_text())["runs"]}
    lines = ["% Written by python -m wm_grokking.plan_diag_results; do not edit."]
    group_means: dict[str, list[float]] = {f: [] for f in FIXES}
    n_runs = n_ck = 0
    seconds = 0.0
    for p, g in GROUPS.items():
        vals: dict[tuple[str, str], list[float]] = {}
        for suffix in ("", "_s1", "_s2"):
            run = root / f"gate_cnn_r{p:g}_b0.5_K4_n1000_wd0.1{suffix}"
            diag = {r["step"]: r for r in read_jsonl(run / "plan_diag.jsonl")}
            plan = {r["step"]: r["plan_success"] for r in read_jsonl(run / "analysis.jsonl")}
            if not diag or set(diag) != set(plan):
                raise SystemExit(f"{run}: plan_diag.jsonl does not cover the checkpoints of analysis.jsonl")
            bad = [s for s in diag if abs(diag[s]["plan_success"] - plan[s]) > 1e-9]
            if bad:
                raise SystemExit(f"{run}: planning differs from analysis.jsonl at steps {bad}")
            n_runs, n_ck = n_runs + 1, n_ck + len(diag)
            seconds += sum(r["seconds"] for r in diag.values())
            for w, (lo, hi) in WINDOWS.items():
                for f, k in FIXES.items():
                    vals.setdefault((w, f), []).append(float(np.mean([r[k] for s, r in diag.items() if lo <= s < hi])))
            s98 = at98[run.name]
            for f, k in FIXES.items():
                vals.setdefault(("AtNinetyEight", f), []).append(diag[s98][k])
        for (w, f), v in vals.items():
            lines += [f"\\newcommand{{\\Diag{g}{w}{f}}}{{{pct(float(np.mean(v)))}}}",
                      f"\\newcommand{{\\Diag{g}{w}{f}Min}}{{{pct(min(v))}}}",
                      f"\\newcommand{{\\Diag{g}{w}{f}Max}}{{{pct(max(v))}}}"]
            if w == "AtNinetyEight":
                group_means[f].append(float(np.mean(v)))
    for f, v in group_means.items():
        lines += [f"\\newcommand{{\\DiagAtNinetyEight{f}Lo}}{{{pct(min(v))}}}",
                  f"\\newcommand{{\\DiagAtNinetyEight{f}Hi}}{{{pct(max(v))}}}"]
    lines += [f"\\newcommand{{\\DiagNRuns}}{{{n_runs}}}", f"\\newcommand{{\\DiagNCheckpoints}}{{{n_ck}}}",
              f"\\newcommand{{\\DiagHours}}{{{seconds / 3600:.1f}}}"]  # logged GPU time of the audit
    (out / "plan_diag.tex").write_text("\n".join(lines) + "\n")
    print(f"{n_runs} runs, {n_ck} checkpoints -> {out / 'plan_diag.tex'}")


if __name__ == "__main__":
    main()
