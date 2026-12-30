"""Paper macros and table for the Ice-world runs (Section 4.7, scripts/gate_ice.sh).

    python -m wm_grokking.ice_results [--runs runs] [--data data/ice] [--out results/paper]

Reads every ``runs/ice_cnn_r<p>_b0.5_K<k>_n1000_wd0.1[_s<seed>]`` run and summarises it
with exactly the definitions of the Push-world runs (``paper_results.summarise``, with
Ice-world's shared swap sets). For the K = 4 runs it also reads the per-class planning
audit (``plan_diag.jsonl``) at the first checkpoint with 98% held-out accuracy, and
checks that the audit's planning as trained equals ``analysis.jsonl`` at every checkpoint.

Writes ice.tex (``\\Ice<Group><Field>`` with Min/Max over seeds, the data's shares
of repeated, blocked and pushing moves, the audit's ``\\IceDiag<Group>AtNinetyEight<Fix>``
and its GPU hours) and ice_table.tex. Every expected run must be finished and fully
analysed: a missing one is an error, so no number comes from a partial set.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from wm_grokking.paper_results import FIELDS, n_checkpoints, pct, stats, steps_str, summarise
from wm_grokking.plan_diag_results import FIXES
from wm_grokking.summarize import read_jsonl

NAME = re.compile(r"ice_cnn_r(?P<p>[\d.]+)_b0\.5_K(?P<k>\d+)_n1000_wd0\.1(?:_s(?P<s>\d+))?$")
SETS = ("ice_r0.5_b0.5", "ice_r0.997_b0.5")
GROUPS = {(0.5, 4): "Weak", (0.997, 4): "Strong", (0.5, 1): "WeakKOne", (0.997, 1): "StrongKOne"}
LABEL = {(0.5, 4): r"$p=0.5$", (0.997, 4): r"$p=0.997$",
         (0.5, 1): r"$p=0.5$, $K=1$", (0.997, 1): r"$p=0.997$, $K=1$"}
SEEDS = (0, 1, 2)


def run_name(p: float, k: int, seed: int) -> str:
    return f"ice_cnn_r{p:g}_b0.5_K{k}_n1000_wd0.1" + (f"_s{seed}" if seed else "")


def load_runs(root: Path) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for key in GROUPS:
        for seed in SEEDS:
            run = root / run_name(*key, seed)
            need = ("done.json", "common_swap.jsonl", "analysis.jsonl")
            missing = [f for f in need if not (run / f).exists()]
            if missing:
                raise SystemExit(f"{run}: missing {', '.join(missing)}")
            n_ck = n_checkpoints(run)
            for f in need[1:]:
                if len(read_jsonl(run / f)) != n_ck:
                    raise SystemExit(f"{run}: {f} does not cover the {n_ck} checkpoints")
            groups.setdefault(key, []).append(summarise(run, sets=SETS, name=NAME))
    return groups


def audit(root: Path, groups: dict) -> tuple[dict[tuple, dict[str, list[float]]], float]:
    """Audit values at the 98% checkpoint per K = 4 group and fix; logged GPU seconds."""
    vals: dict[tuple, dict[str, list[float]]] = {}
    seconds = 0.0
    for key, rs in groups.items():
        if key[1] != 4:
            continue
        for r in rs:
            run = root / r["run"]
            diag = {d["step"]: d for d in read_jsonl(run / "plan_diag.jsonl")}
            plan = {a["step"]: a["plan_success"] for a in read_jsonl(run / "analysis.jsonl")}
            if not diag or set(diag) != set(plan):
                raise SystemExit(f"{run}: plan_diag.jsonl does not cover the checkpoints of analysis.jsonl")
            bad = [s for s in diag if abs(diag[s]["plan_success"] - plan[s]) > 1e-9]
            if bad:
                raise SystemExit(f"{run}: planning differs from analysis.jsonl at steps {bad}")
            if r["plan_at98_step"] is None:
                raise SystemExit(f"{run}: held-out accuracy never reaches 98%")
            seconds += sum(d["seconds"] for d in diag.values())
            for f, k in FIXES.items():
                vals.setdefault(key, {}).setdefault(f, []).append(diag[r["plan_at98_step"]][k])
    return vals, seconds


def data_stats(data_root: Path) -> dict[str, dict[str, float]]:
    """Shares of repeated, blocked (nothing changes) and pushing moves in each training set."""
    from wm_grokking.data.dataset import load_split

    out = {}
    for (p, k), g in GROUPS.items():
        if k != 4:
            continue
        sp = load_split(data_root / f"ice_r{p:g}_b0.5", "train")
        a, s = sp.actions, sp.states
        box = lambda x: (x == 3) | (x == 4)  # noqa: E731  BOX, BOX_T
        out[g] = {"repeat": float((a[:, 1:] == a[:, :-1]).mean()),
                  "blocked": float((s[:, 1:] == s[:, :-1]).all(axis=(2, 3)).mean()),
                  "push": float((box(s[:, 1:]) != box(s[:, :-1])).any(axis=(2, 3)).mean())}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data/ice")
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args(argv)
    root, out = Path(args.runs), Path(args.out)
    groups = load_runs(root)
    lines = ["% Written by python -m wm_grokking.ice_results; do not edit."]
    for g, st in data_stats(Path(args.data)).items():
        lines += [f"\\newcommand{{\\Ice{g}RepeatShare}}{{{pct(st['repeat'])}}}",
                  f"\\newcommand{{\\Ice{g}BlockedShare}}{{{pct(st['blocked'])}}}",
                  f"\\newcommand{{\\Ice{g}PushShare}}{{{pct(st['push'])}}}"]
    for key, rs in groups.items():
        g = GROUPS[key]
        lines.append(f"\\newcommand{{\\IceN{g}Seeds}}{{{len(rs)}}}")
        for suf, (k, fmt) in FIELDS.items():
            if k.startswith(("planHist", "plan_hist", "planP200")):
                continue  # not computed for Ice-world
            mean, lo, hi = stats([r[k] for r in rs])
            lines += [f"\\newcommand{{\\Ice{g}{suf}}}{{{fmt(mean)}}}",
                      f"\\newcommand{{\\Ice{g}{suf}Min}}{{{fmt(lo)}}}",
                      f"\\newcommand{{\\Ice{g}{suf}Max}}{{{fmt(hi)}}}"]
    k4 = [r for (_, k), rs in groups.items() if k == 4 for r in rs]
    lines += [f"\\newcommand{{\\IceNRunsKFour}}{{{len(k4)}}}",
              f"\\newcommand{{\\IceNRuns}}{{{sum(len(rs) for rs in groups.values())}}}",
              f"\\newcommand{{\\IceHeldoutAtNinetyEightMin}}{{{pct(min(r['heldout_at98'] for r in k4))}}}",
              f"\\newcommand{{\\IcePlanAtNinetyEightAllMax}}{{{pct(max(r['plan_at98'] for r in k4))}}}",
              f"\\newcommand{{\\IceStepAtNinetyEightMax}}{{{steps_str(max(r['plan_at98_step'] for r in k4))}}}"]
    vals, seconds = audit(root, groups)
    both = []
    for key, fixes in vals.items():
        g = GROUPS[key]
        for f, v in fixes.items():
            lines += [f"\\newcommand{{\\IceDiag{g}AtNinetyEight{f}}}{{{pct(float(np.mean(v)))}}}",
                      f"\\newcommand{{\\IceDiag{g}AtNinetyEight{f}Min}}{{{pct(min(v))}}}",
                      f"\\newcommand{{\\IceDiag{g}AtNinetyEight{f}Max}}{{{pct(max(v))}}}"]
        both.append(float(np.mean(fixes["Both"])))
    lines += [f"\\newcommand{{\\IceDiagAtNinetyEightBothLo}}{{{pct(min(both))}}}",
              f"\\newcommand{{\\IceDiagAtNinetyEightBothHi}}{{{pct(max(both))}}}",
              f"\\newcommand{{\\IceDiagHours}}{{{seconds / 3600:.1f}}}"]
    (out / "ice.tex").write_text("\n".join(lines) + "\n")

    def cell(rs, k, fmt):
        mean, lo, hi = stats([r[k] for r in rs])
        return fmt(mean) if len(rs) == 1 or lo == hi else f"{fmt(mean)} \\tiny{{({fmt(lo)}--{fmt(hi)})}}"

    def audit_cell(key, f):
        if key not in vals:
            return "--"
        v = vals[key][f]
        mean = pct(float(np.mean(v)))
        return mean if min(v) == max(v) else f"{mean} \\tiny{{({pct(min(v))}--{pct(max(v))})}}"

    head = (r"\begin{tabular}{lc rr r rr rr rr}\toprule"
            "\n & & \\multicolumn{2}{c}{stays $\\ge 95\\%$ from step} & peak & "
            r"\multicolumn{2}{c}{blocked swaps (\%)} & \multicolumn{2}{c}{planning (\%)} & "
            r"\multicolumn{2}{c}{at 98\% held-out (\%)}\\"
            "\n\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
            r"Data & seeds & held-out & moving swaps & habit (\%) & 1k--3k & 8k--20k & 1k--3k & 8k--20k"
            r" & planning & true rule\\"
            "\n\\midrule")
    body = [" & ".join([LABEL[key], str(len(rs)), cell(rs, "hold", steps_str), cell(rs, "switch", steps_str),
                        cell(rs, "peak_habit", pct), cell(rs, "blockedEarly", pct), cell(rs, "blockedLate", pct),
                        cell(rs, "planEarly", pct), cell(rs, "planLate", pct),
                        cell(rs, "plan_at98", pct), audit_cell(key, "Both")]) + r"\\"
            for key, rs in groups.items()]
    (out / "ice_table.tex").write_text(head + "\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
    (out / "ice_summary.json").write_text(json.dumps(
        {"runs": [{k: v for k, v in r.items() if k != "curves"} for rs in groups.values() for r in rs]}, indent=1))
    print(f"{sum(len(rs) for rs in groups.values())} runs -> {out / 'ice.tex'}, {out / 'ice_table.tex'}")


if __name__ == "__main__":
    main()
