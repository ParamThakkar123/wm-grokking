"""Which training-time measure tracks planning success?

    python -m wm_grokking.measure_planning [--runs runs] [--out results/paper]
                                           [--json results/measures/measures.json]

Joins, for every checkpoint in a run's ``analysis.jsonl``, planning success with the
measures logged during training (``metrics.jsonl``, at the same step or the nearest
evaluation; ties go to the earlier one) and the shared-set swap scores
(``common_swap.jsonl``, same step). Over the CNN K = 4 runs (every data variant, weight
decay and data size), checkpoints from step 1,000 on, it reports per measure:

  pooled rho    Spearman correlation with planning success over all checkpoints
  median rho    median over runs of the within-run Spearman correlation
  range         lowest and highest planning success among checkpoints where the
                measure is at least 98% (accuracy-type measures only)

and writes

  measures.tex        \\newcommand macros (prefix \\Meas), one set per measure
  table_measures.tex  the same numbers as a table
  measures.json       statistics, joined rows of the runs used, and the runs left out

Only finished runs (done.json) whose analysis.jsonl and common_swap.jsonl cover every
checkpoint are used; the others (short and dense-evaluation runs, DreamerV3) are skipped and
listed with the reason. Like paper_results, it reads ``runs``; the committed outputs were
generated from the synced copy, ``--runs results/runs`` (same data on this machine).
A missing runs directory gives a warning and macros that read '--', so the paper builds.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from wm_grokking.paper_results import SETS, n_checkpoints, pct
from wm_grokking.summarize import read_jsonl

NAN = float("nan")
MIN_STEP = 1000  # statistics use checkpoints from this step on
HIGH = 0.98  # "near perfect" for the planning range
MIN_POINTS = 5  # fewest checkpoints for a within-run correlation
NEED = ("metrics.jsonl", "analysis.jsonl", "common_swap.jsonl")
# key: (macro name, table label, accuracy-type). Keys that are not metrics.jsonl names are
# computed in join_run: shared/* average the two shared swap sets, -loss_cell flips the sign,
# step is the training step itself (a baseline).
MEASURES = {
    "test_new/grid_acc": ("HeldOut", "Held-out one-step accuracy", True),
    "test_same/grid_acc": ("SameLayouts", "Held-out, training layouts", True),
    "train/grid_acc": ("Train", "Training accuracy", True),
    "test_new/rollout_grid_acc@8": ("RolloutEight", "Held-out rollout accuracy, 8 steps", True),
    "test_new/rollout_steps_correct": ("RolloutSteps", "Held-out rollout steps correct", False),
    "rule_probe/rule_exact": ("RuleProbe", "Rule probe, exact", True),
    "test_new/swap/moving_swap_acc": ("MovingSwap", "Moving swaps, held-out", True),
    "test_new/swap/blocked_acc": ("BlockedSwap", "Blocked swaps, held-out", True),
    "shared/moving": ("SharedMoving", "Moving swaps, shared sets", True),
    "shared/blocked": ("SharedBlocked", "Blocked swaps, shared sets", True),
    "-loss_cell": ("NegLoss", "Negative cell loss", False),
    "step": ("Step", "Training step (baseline)", False),
}


def _num(row: dict | None, key: str) -> float:
    v = None if row is None else row.get(key)
    return NAN if v is None else float(v)


def _shared(row: dict | None, kind: str) -> float:
    """Mean of ``kind`` over the two shared swap sets (as paper_results.blocked)."""
    vals = [_num(row, f"{s}/{kind}") for s in SETS]
    return float(np.mean(vals)) if not any(math.isnan(v) for v in vals) else NAN


def nearest(rows: list[dict], step: int, key: str | None = None) -> dict | None:
    """The evaluation at ``step``, or the closest one (the earlier of two equally close) that
    has ``key``; None when it is more than 10% of the step (at least 50 steps) away."""
    cand = [r for r in rows if key is None or r.get(key) is not None]
    if not cand:
        return None
    best = min(cand, key=lambda r: (abs(r["step"] - step), r["step"]))
    return best if abs(best["step"] - step) <= max(50, 0.1 * step) else None


def join_run(run: Path) -> list[dict]:
    """One row per checkpoint of ``analysis.jsonl``: planning success (``plan_success``, and
    ``plan_success_p200`` where analysis_p200.jsonl has the step) and every measure."""
    metrics = read_jsonl(run / "metrics.jsonl")
    swaps = {r["step"]: r for r in read_jsonl(run / "common_swap.jsonl")}
    p200 = {r["step"]: r["plan_success"] for r in read_jsonl(run / "analysis_p200.jsonl")}
    rows = []
    for a in read_jsonl(run / "analysis.jsonl") if metrics else []:
        ev, sw = nearest(metrics, a["step"]), swaps.get(a["step"])
        row = {"step": a["step"], "eval_step": ev["step"] if ev else None, "plan_success": _num(a, "plan_success"),
               "plan_success_p200": p200.get(a["step"], NAN)}
        for key in MEASURES:
            if key.startswith("shared/"):
                row[key] = _shared(sw, key.split("/")[1] + ("_swap_acc" if key.endswith("moving") else "_acc"))
            elif key == "step":
                row[key] = a["step"]
            elif key == "-loss_cell":
                row[key] = -_num(nearest(metrics, a["step"], "loss_cell"), "loss_cell")
            else:
                row[key] = _num(nearest(metrics, a["step"], key), key)
        rows.append(row)
    return rows


def collect(root: Path) -> tuple[dict[str, list[dict]], list[str]]:
    """Joined rows of every finished run folder under ``root`` whose analysis.jsonl and
    common_swap.jsonl cover every checkpoint. The others are listed as "name (reason)"."""
    runs, skipped = {}, []
    if not root.is_dir():
        print(f"warning: no runs directory {root}", file=sys.stderr)
        return runs, skipped
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        missing = [f for f in NEED + ("done.json",) if not (run / f).exists()]
        if missing:
            skipped.append(f"{run.name} (missing {', '.join(missing)})")
            continue
        n_ck, n_an, n_cs = n_checkpoints(run), len(read_jsonl(run / "analysis.jsonl")), len(read_jsonl(run / "common_swap.jsonl"))
        rows = join_run(run) if n_ck == n_an == n_cs else []
        if rows:
            runs[run.name] = rows
        else:
            skipped.append(f"{run.name} (checkpoints {n_ck}, analysis {n_an}, common_swap {n_cs})")
    return runs, skipped


def is_cnn_k4(run: Path) -> bool:
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    return cfg.get("model") == "cnn" and cfg.get("history") == 4


def _ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks, ties get their average."""
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inv]


def spearman(x, y) -> float:
    """Spearman rank correlation; nan when undefined (fewer than two points or a constant)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return NAN
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


def _points(rows: list[dict], key: str, plan: str, min_step: int) -> tuple[np.ndarray, np.ndarray]:
    pts = [(r[key], r[plan]) for r in rows if r["step"] >= min_step and not math.isnan(r[key] + r[plan])]
    x, y = np.array(pts, float).reshape(-1, 2).T
    return x, y


def _pool(pts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    return (np.concatenate([p[0] for p in pts]), np.concatenate([p[1] for p in pts])) if pts else (np.array([]),) * 2


def statistics(runs: dict[str, list[dict]], min_step: int = MIN_STEP) -> dict[str, dict]:
    """Per measure: pooled and median within-run rho with planning success, the planning
    range where an accuracy-type measure is >= HIGH, and the counts behind them."""
    out = {}
    for key, (_, _, acc) in MEASURES.items():
        pts = [_points(r, key, "plan_success", min_step) for r in runs.values()]
        p200 = [_points(r, key, "plan_success_p200", min_step) for r in runs.values()]
        x, y = _pool(pts)
        x2, y2 = _pool(p200)
        within = [spearman(*p) for p in pts if len(p[0]) >= MIN_POINTS]
        within = [v for v in within if not math.isnan(v)]
        high = y[x >= HIGH] if acc else np.array([])
        out[key] = {"pooled_rho": spearman(x, y), "median_rho": float(np.median(within)) if within else NAN,
                    "pooled_rho_p200": spearman(x2, y2), "n": len(x), "n_p200": len(x2),
                    "n_runs_within": len(within),
                    "plan_min": float(high.min()) if len(high) else NAN,
                    "plan_max": float(high.max()) if len(high) else NAN, "n_high": len(high)}
    return out


def rho_str(x: float) -> str:
    if math.isnan(x):
        return "--"
    s = f"{x:.2f}"
    s = "0.00" if float(s) == 0 else s
    return f"${s}$" if s.startswith("-") else s


def macros(stats: dict[str, dict], n_runs: int, n_checkpoints: int = 0) -> str:
    """Every macro is written for every measure ('--' when undefined), so the paper builds
    without runs."""
    lines = ["% Written by python -m wm_grokking.measure_planning; do not edit.",
             f"\\newcommand{{\\MeasNRuns}}{{{n_runs}}}",
             f"\\newcommand{{\\MeasNCheckpoints}}{{{n_checkpoints:,}}}".replace(",", "{,}"),
             f"\\newcommand{{\\MeasMinStep}}{{{MIN_STEP:,}}}".replace(",", "{,}"),
             f"\\newcommand{{\\MeasHigh}}{{{pct(HIGH)}}}"]
    for key, (name, _, _) in MEASURES.items():
        s = stats[key]
        lines += [f"\\newcommand{{\\Meas{name}Rho}}{{{rho_str(s['pooled_rho'])}}}",
                  f"\\newcommand{{\\Meas{name}MedianRho}}{{{rho_str(s['median_rho'])}}}",
                  f"\\newcommand{{\\Meas{name}PlanMin}}{{{pct(s['plan_min'])}}}",
                  f"\\newcommand{{\\Meas{name}PlanMax}}{{{pct(s['plan_max'])}}}",
                  f"\\newcommand{{\\Meas{name}NHigh}}{{{s['n_high']}}}"]
    return "\n".join(lines) + "\n"


def table(stats: dict[str, dict]) -> str:
    head = (r"\begin{tabular}{lrrr}\toprule" "\n"
            f"Measure & pooled $\\rho$ & within-run $\\rho$ & planning when $\\geq {pct(HIGH)}\\%$ (\\%)\\\\" "\n\\midrule")
    body = []
    for key, (_, label, acc) in MEASURES.items():
        s = stats[key]
        rng = f"{pct(s['plan_min'])}--{pct(s['plan_max'])}" if s["n_high"] else "--"
        body.append(f"{label} & {rho_str(s['pooled_rho'])} & {rho_str(s['median_rho'])} & "
                    f"{rng if acc else '--'}" + r"\\")
    return head + "\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n"


def _clean(x):
    """NaN to None, so the JSON is valid."""
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 6)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def write_json(path: Path, stats: dict, runs: dict, other: list[str], skipped: list[str]) -> None:
    """Statistics and run lists indented; the joined rows one run per line."""
    head = {"min_step": MIN_STEP, "high": HIGH, "runs": list(runs), "other_runs": other, "skipped": skipped,
            "stats": _clean(stats)}
    body = json.dumps(head, indent=1)[:-2]
    rows = ",\n".join(f"  {json.dumps(n)}: {json.dumps(_clean(r))}" for n, r in runs.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{body},\n "rows": {{\n{rows}\n }}\n}}\n')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--json", default="results/measures/measures.json")
    args = ap.parse_args(argv)
    root, out = Path(args.runs), Path(args.out)
    joined, skipped = collect(root)
    used = {n: r for n, r in joined.items() if is_cnn_k4(root / n)}
    other = [n for n in joined if n not in used]
    stats = statistics(used)
    out.mkdir(parents=True, exist_ok=True)
    n_ck = stats["test_new/grid_acc"]["n"]
    (out / "measures.tex").write_text(macros(stats, len(used), n_ck))
    (out / "table_measures.tex").write_text(table(stats))
    write_json(Path(args.json), stats, used, other, skipped)
    print(f"{len(used)} CNN K=4 runs, {n_ck} checkpoints from step {MIN_STEP}")
    print(f"{'measure':34} {'pooled':>7} {'median':>7} {'plan range at >= 98%'}")
    for key, (_, label, acc) in MEASURES.items():
        s = stats[key]
        rng = f"{pct(s['plan_min'])}-{pct(s['plan_max'])} (n={s['n_high']})" if acc and s["n_high"] else ""
        print(f"{label:34} {rho_str(s['pooled_rho']):>7} {rho_str(s['median_rho']):>7} {rng}")
    print("not CNN K=4:", ", ".join(other) or "none")
    print("skipped:", ", ".join(skipped) or "none")


if __name__ == "__main__":
    main()
