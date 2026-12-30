"""Figures, table and numbers for the ICWM paper, from the gate runs.

    python -m wm_grokking.paper_results [--runs runs] [--out results/paper]

Reads every finished ``runs/gate_cnn_r<p>_b0.5_K<k>_n1000_wd0.1[_s<seed>]`` run
(scripts/gate_seeds.sh) and writes:

  numbers.tex   \\newcommand macros for every number quoted in the paper
  table.tex     per-setting summary (mean and range over seeds)
  fig_curves    one weak- and one strong-habit run over training
  fig_blocked   blocked-move accuracy on the shared swaps, per habit strength
  fig_planning  planning success and held-out accuracy over training
  summary.json  the per-run numbers behind all of the above

Runs that are not finished, or have no common_swap.jsonl or analysis.jsonl,
are left out and listed. Seed 0 of p_repeat 0.97 has too few checkpoints for
the planning and blocked-move windows and is left out.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from wm_grokking.summarize import first_stable, read_jsonl

NAME = re.compile(r"gate_(?:cnn|tf)_r(?P<p>[\d.]+)_b0\.5_K(?P<k>\d+)_n1000_wd0\.1(?:_s(?P<s>\d+))?$")
SETS = ("push_r0.5_b0.5", "push_r0.997_b0.5")  # shared swaps: weak- and strong-habit states
WINDOWS = ((1000, 3000), (3000, 8000), (8000, 20001), (20001, 50001))  # the last one: transformers only
WIN_NAMES = ("Early", "Mid", "Late", "Long")
GROUPS = {(0.5, 4): "Weak", (0.9, 4): "Medium", (0.997, 4): "Strong", (0.5, 1): "WeakKOne",
          (0.997, 1): "StrongKOne"}
LABEL = {(0.5, 4): r"$p=0.5$", (0.9, 4): r"$p=0.9$", (0.997, 4): r"$p=0.997$",
         (0.5, 1): r"$p=0.5$, $K=1$", (0.997, 1): r"$p=0.997$, $K=1$"}
# Habit strength is ordered: light orange to deep violet (plasma), far enough apart in
# hue and lightness to tell the three settings apart; K = 1 controls in grey.
COLOR = {(0.5, 4): "#f0a03c", (0.9, 4): "#c33d80", (0.997, 4): "#41049d",
         (0.5, 1): "#bdbdbd", (0.997, 1): "#636363"}
THR = 0.95
P200_FROM = 700  # first checkpoint step re-scored on 200 planning levels


def blocked(row: dict, sets: tuple[str, ...] = SETS) -> float:
    """Blocked-swap accuracy averaged over the two shared swap sets."""
    return float(np.mean([row[f"{s}/blocked_acc"] for s in sets]))


def window_mean(steps: list[int], vals: list[float], lo: int, hi: int) -> float:
    v = [x for s, x in zip(steps, vals) if lo <= s < hi]
    return float(np.mean(v)) if v else float("nan")


def summarise(run: Path, sets: tuple[str, ...] = SETS, name: re.Pattern = NAME) -> dict:
    """Per-run numbers. ``sets`` and ``name``: the shared swap sets and run-name pattern
    (Push-world's by default; ice_results passes Ice-world's)."""
    m = name.match(run.name)
    assert m is not None, run.name
    p, k, seed = float(m["p"]), int(m["k"]), int(m["s"] or 0)
    rows = read_jsonl(run / "metrics.jsonl")
    steps = [r["step"] for r in rows]
    new, mov, hab = "test_new/grid_acc", "test_new/swap/moving_swap_acc", "test_new/swap/habit_rate"
    out = {"run": run.name, "p": p, "k": k, "seed": seed,
           "hold": first_stable(steps, [r[new] >= THR for r in rows]),
           "switch": first_stable(steps, [r[mov] >= THR for r in rows])}
    pk = max(rows, key=lambda r: r[hab])
    out |= {"peak_habit": pk[hab], "peak_habit_step": pk["step"]}
    by_step = {r["step"]: r for r in rows}

    def at(step: int) -> dict:
        """The evaluation at a checkpoint step, or the nearest one (transformer checkpoints
        are saved at fewer steps than evaluations, and not always at the same ones)."""
        return by_step.get(step) or min(rows, key=lambda r: abs(r["step"] - step))

    # Held-out accuracy reached while the model still ignores the action on moving swaps.
    blind = [r[new] for r in rows if r[mov] < 0.05]
    out["blind_heldout"] = max(blind) if blind else None

    cs = read_jsonl(run / "common_swap.jsonl")
    cst = [r["step"] for r in cs]
    b = [blocked(r, sets) for r in cs]
    an = read_jsonl(run / "analysis.jsonl")
    ast = [r["step"] for r in an]
    plan = [r["plan_success"] for r in an]
    for (lo, hi), w in zip(WINDOWS, WIN_NAMES):
        out[f"blocked{w}"] = window_mean(cst, b, lo, hi)
        out[f"plan{w}"] = window_mean(ast, plan, lo, hi)
    # Planning at the first checkpoint where held-out accuracy reaches 0.98.
    hit = [(s, x) for s, x in zip(ast, plan) if at(s)[new] >= 0.98]
    out["plan_at98"], out["plan_at98_step"] = (hit[0][1], hit[0][0]) if hit else (None, None)
    out["heldout_at98"] = at(hit[0][0])[new] if hit else None
    out["final_plan"], out["final_blocked"] = plan[-1], b[-1]
    # Planning with path history (plan_history.py), when every checkpoint has it.
    ph = {r["step"]: r["plan_success"] for r in read_jsonl(run / "plan_history.jsonl")}
    has_ph = bool(ast) and all(s in ph for s in ast)
    for (lo, hi), w in zip(WINDOWS, WIN_NAMES):
        out[f"planHist{w}"] = window_mean(ast, [ph[s] for s in ast], lo, hi) if has_ph else None
    out["plan_hist_at98"] = ph[hit[0][0]] if has_ph and hit else None
    # How many checkpoints the transformer-only 20k-50k path-history mean rests on, and their spread.
    lo, hi = WINDOWS[3]
    lw = [ph[s] for s in ast if lo <= s < hi] if has_ph else []
    out["planHistLongN"] = len(lw) if lw else None
    out["planHistLongCkMin"], out["planHistLongCkMax"] = (min(lw), max(lw)) if lw else (None, None)
    # Planning re-scored on 200 levels (analyze --planning 200 --tag p200, checkpoints from step 700).
    p2 = {r["step"]: r["plan_success"] for r in read_jsonl(run / "analysis_p200.jsonl")}
    late = [s for s in ast if s >= P200_FROM]
    has_p2 = bool(late) and all(s in p2 for s in late)
    for (lo, hi), w in zip(WINDOWS[:3], WIN_NAMES[:3]):
        out[f"planP200{w}"] = window_mean(late, [p2[s] for s in late], lo, hi) if has_p2 else None
    out["curves"] = {"steps": steps, "heldout": [r[new] for r in rows], "moving": [r[mov] for r in rows],
                     "habit": [r[hab] for r in rows], "cs_steps": cst, "blocked": b,
                     "plan_steps": ast, "plan": plan,
                     "plan_hist": [ph[s] for s in ast] if has_ph else None}
    return out


def n_checkpoints(run: Path) -> int:
    """Checkpoints of a run, or of a copy made by sync_results (which keeps
    ckpt_steps.json instead of the checkpoint files)."""
    if (run / "ckpt").is_dir():
        return len(list((run / "ckpt").glob("step_*.pt")))
    listed = run / "ckpt_steps.json"
    return len(json.loads(listed.read_text())) if listed.exists() else 0


def find_runs(root: Path) -> tuple[list[dict], list[str]]:
    good, skipped = [], []
    for run in sorted(root.glob("gate_cnn_r*")):
        m = NAME.match(run.name)
        if not m:
            continue
        key = (float(m["p"]), int(m["k"]))
        need = ("done.json", "common_swap.jsonl", "analysis.jsonl")
        if key not in GROUPS or not all((run / f).exists() for f in need):
            skipped.append(run.name)
            continue
        n_ck = n_checkpoints(run)
        if len(read_jsonl(run / "common_swap.jsonl")) != n_ck or len(read_jsonl(run / "analysis.jsonl")) != n_ck:
            skipped.append(run.name)
            continue
        good.append(summarise(run))
    return good, skipped


def group(runs: list[dict]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for r in runs:
        out.setdefault((r["p"], r["k"]), []).append(r)
    return dict(sorted(out.items(), key=lambda kv: (kv[0][1] == 1, kv[0][0])))


def pct(x: float | None) -> str:
    return "--" if x is None or np.isnan(x) else f"{100 * x:.0f}"


def steps_str(x: float | None) -> str:
    return "--" if x is None else f"{x:,.0f}".replace(",", "{,}")


FIELDS = {  # macro suffix: (summary key, formatter)
    "Hold": ("hold", steps_str), "Switch": ("switch", steps_str), "PeakHabit": ("peak_habit", pct),
    "BlockedEarly": ("blockedEarly", pct), "BlockedMid": ("blockedMid", pct),
    "BlockedLate": ("blockedLate", pct), "PlanEarly": ("planEarly", pct), "PlanMid": ("planMid", pct),
    "PlanLate": ("planLate", pct), "PlanAtNinetyEight": ("plan_at98", pct),
    "BlindHeldout": ("blind_heldout", pct), "FinalPlan": ("final_plan", pct),
    "PlanHistEarly": ("planHistEarly", pct), "PlanHistMid": ("planHistMid", pct),
    "PlanHistLate": ("planHistLate", pct), "PlanHistAtNinetyEight": ("plan_hist_at98", pct),
    "PlanTwoHundredEarly": ("planP200Early", pct), "PlanTwoHundredMid": ("planP200Mid", pct),
    "PlanTwoHundredLate": ("planP200Late", pct),
}
TF_FIELDS = FIELDS | {"BlockedLong": ("blockedLong", pct), "PlanLong": ("planLong", pct),
                      "PlanHistLong": ("planHistLong", pct), "FinalBlocked": ("final_blocked", pct),
                      "PlanHistLongN": ("planHistLongN", steps_str),
                      "PlanHistLongCkMin": ("planHistLongCkMin", pct),
                      "PlanHistLongCkMax": ("planHistLongCkMax", pct)}
TF_GROUPS = {0.5: "TfWeak", 0.997: "TfStrong"}  # transformer, K = 4 frames, data with blocked moves


def stats(vals: list) -> tuple[float | None, float | None, float | None]:
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return (float(np.mean(v)), float(min(v)), float(max(v))) if v else (None, None, None)


def data_stats(data_root: Path) -> dict[str, dict[str, float]]:
    """Share of repeated moves and of blocked moves (nothing changes) in each training set."""
    from wm_grokking.data.dataset import load_split

    out = {}
    for key, g in GROUPS.items():
        d = data_root / f"push_r{key[0]:g}_b0.5"
        if key[1] != 4 or not (d / "manifest.json").exists():
            continue
        sp = load_split(d, "train")
        a, s = sp.actions, sp.states
        out[g] = {"repeat": float((a[:, 1:] == a[:, :-1]).mean()),
                  "blocked": float((s[:, 1:] == s[:, :-1]).all(axis=(2, 3)).mean()),
                  "episodes": len(a), "steps": a.shape[1]}
    return out


def write_numbers(groups: dict, stats_by_data: dict, out: Path) -> None:
    lines = ["% Written by python -m wm_grokking.paper_results; do not edit."]
    for g, st in stats_by_data.items():
        lines += [f"\\newcommand{{\\{g}RepeatShare}}{{{pct(st['repeat'])}}}",
                  f"\\newcommand{{\\{g}BlockedShare}}{{{pct(st['blocked'])}}}"]
    if stats_by_data:
        st = next(iter(stats_by_data.values()))
        lines += [f"\\newcommand{{\\TrainEpisodes}}{{{st['episodes']:,}}}".replace(",", "{,}"),
                  f"\\newcommand{{\\EpisodeSteps}}{{{st['steps']}}}"]
    for key in GROUPS:  # every macro exists, so the paper builds while runs are missing
        rs = groups.get(key, [])
        g = GROUPS[key]
        lines.append(f"\\newcommand{{\\N{g}Seeds}}{{{len(rs)}}}")
        for suf, (k, fmt) in FIELDS.items():
            mean, lo, hi = stats([r[k] for r in rs])
            lines += [f"\\newcommand{{\\{g}{suf}}}{{{fmt(mean)}}}",
                      f"\\newcommand{{\\{g}{suf}Min}}{{{fmt(lo)}}}",
                      f"\\newcommand{{\\{g}{suf}Max}}{{{fmt(hi)}}}"]
    all4 = [r for (_, k), rs in groups.items() if k == 4 for r in rs]
    lines.append(f"\\newcommand{{\\NRunsKFour}}{{{len(all4)}}}")
    if all4:
        h = [r["heldout_at98"] for r in all4 if r["heldout_at98"] is not None]
        pl = [r["plan_at98"] for r in all4 if r["plan_at98"] is not None]
        st = [r["plan_at98_step"] for r in all4 if r["plan_at98_step"] is not None]
        lines += [f"\\newcommand{{\\HeldoutAtNinetyEightMin}}{{{pct(min(h))}}}",
                  f"\\newcommand{{\\PlanAtNinetyEightAllMax}}{{{pct(max(pl))}}}",
                  f"\\newcommand{{\\PlanAtNinetyEightAllMin}}{{{pct(min(pl))}}}",
                  f"\\newcommand{{\\StepAtNinetyEightMax}}{{{steps_str(max(st))}}}"]
    # 50 vs 200 planning levels: largest change of a window mean, in points, over K = 4 runs.
    p2 = [r for r in all4 if r.get("planP200Late") is not None]
    diff = [abs(r[f"planP200{w}"] - r[f"plan{w}"]) for r in p2 for w in WIN_NAMES[:3]]
    lines += [f"\\newcommand{{\\NRunsPlanTwoHundred}}{{{len(p2)}}}",
              f"\\newcommand{{\\PlanTwoHundredMaxDiff}}{{{pct(max(diff)) if diff else '--'}}}"]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n")


DENSE = {0.5: "DenseWeak", 0.997: "DenseStrong"}  # E5: seed 0, steps 300-1500, dense evaluations


def write_dense(root: Path, groups: dict, out: Path) -> None:
    """Switch timing from the dense-evaluation runs (``..._wd0.1_dense``), against
    seed 0 of the same setting evaluated at the usual rate. Appends to numbers.tex."""
    new, mov, hab = "test_new/grid_acc", "test_new/swap/moving_swap_acc", "test_new/swap/habit_rate"
    lines, shift = [], []
    for p, g in DENSE.items():
        run = root / f"gate_cnn_r{p:g}_b0.5_K4_n1000_wd0.1_dense"
        rows = read_jsonl(run / "metrics.jsonl")
        sparse = [r for r in groups.get((p, 4), []) if r["seed"] == 0]
        sp = sparse[0]["switch"] if sparse and sparse[0]["switch"] is not None else None
        lines.append(f"\\newcommand{{\\{g}SparseSwitch}}{{{steps_str(sp) if sp is not None else '--'}}}")
        if not (run / "done.json").exists() or not rows:
            lines += [f"\\newcommand{{\\{g}{k}}}{{--}}" for k in ("Switch", "PeakHabit", "PeakHabitStep")]
            continue
        steps = [r["step"] for r in rows]
        sw = first_stable(steps, [r[mov] >= THR for r in rows])
        pk = max(rows, key=lambda r: r[hab])
        lines += [f"\\newcommand{{\\{g}Switch}}{{{steps_str(sw)}}}",
                  f"\\newcommand{{\\{g}PeakHabit}}{{{pct(pk[hab])}}}",
                  f"\\newcommand{{\\{g}PeakHabitStep}}{{{steps_str(pk['step'])}}}"]
        if sw is not None and sparse and sparse[0]["switch"] is not None:
            shift.append(abs(sw - sparse[0]["switch"]))
        cfg = json.loads((run / "config.json").read_text())
        lines += [f"\\renewcommand{{\\DenseEvalsPerDecade}}{{{cfg['evals_per_decade']}}}",
                  f"\\renewcommand{{\\DenseFrom}}{{{steps_str(cfg['eval_start'])}}}",
                  f"\\renewcommand{{\\DenseTo}}{{{steps_str(cfg['steps'])}}}"]
    head = [r"\newcommand{\DenseEvalsPerDecade}{--}", r"\newcommand{\DenseFrom}{--}",
            r"\newcommand{\DenseTo}{--}"]
    tail = [f"\\newcommand{{\\DenseSwitchShiftMax}}{{{steps_str(max(shift)) if shift else '--'}}}"]
    with open(out / "numbers.tex", "a") as f:
        f.write("\n".join(head + lines + tail) + "\n")


def write_tf(root: Path, out: Path) -> list[str]:
    """Macros (mean, Min, Max over seeds) and a table for the transformer runs
    (``gate_tf_*``, seeds 0-2) on the data with blocked moves."""
    lines = ["% Written by python -m wm_grokking.paper_results; do not edit."]
    rows, found, last = [], [], []
    for p, g in TF_GROUPS.items():
        rs = []
        for suffix in ("", "_s1", "_s2"):
            run = root / f"gate_tf_r{p:g}_b0.5_K4_n1000_wd0.1{suffix}"
            if not all((run / f).exists() for f in ("done.json", "common_swap.jsonl", "analysis.jsonl")):
                continue
            n_ck = n_checkpoints(run)
            if not len(read_jsonl(run / "common_swap.jsonl")) == n_ck == len(read_jsonl(run / "analysis.jsonl")):
                continue
            r = summarise(run)
            rs.append(r)
            found.append(run.name)
            last.append(r["curves"]["steps"][-1])
        lines.append(f"\\newcommand{{\\N{g}Seeds}}{{{len(rs)}}}")
        for suf, (k, fmt) in TF_FIELDS.items():
            mean, lo, hi = stats([r[k] for r in rs])
            lines += [f"\\newcommand{{\\{g}{suf}}}{{{fmt(mean)}}}",
                      f"\\newcommand{{\\{g}{suf}Min}}{{{fmt(lo)}}}",
                      f"\\newcommand{{\\{g}{suf}Max}}{{{fmt(hi)}}}"]
        if rs:
            def cell(k, fmt):
                mean, lo, hi = stats([r[k] for r in rs])
                return fmt(mean) if len(rs) == 1 or lo == hi else f"{fmt(mean)} \\tiny{{({fmt(lo)}--{fmt(hi)})}}"
            rows.append(" & ".join([rf"$p={p:g}$", str(len(rs)), cell("hold", steps_str), cell("switch", steps_str),
                                    cell("peak_habit", pct), cell("blind_heldout", pct), cell("blockedEarly", pct),
                                    cell("blockedLate", pct), cell("blockedLong", pct), cell("planLate", pct),
                                    cell("planLong", pct)]) + r"\\")
    lines.append(f"\\newcommand{{\\TfNewSteps}}{{{steps_str(max(last) if last else None)}}}")
    (out / "tf_numbers.tex").write_text("\n".join(lines) + "\n")
    head = (r"\begin{tabular}{lc rr rr rrr rr}\toprule"
            "\n & & \\multicolumn{2}{c}{stays $\\ge 95\\%$ from step} & peak & blind & "
            r"\multicolumn{3}{c}{blocked swaps (\%)} & \multicolumn{2}{c}{planning (\%)}\\"
            "\n\\cmidrule(lr){3-4}\\cmidrule(lr){7-9}\\cmidrule(lr){10-11}\n"
            r"Data & seeds & held-out & moving & habit (\%) & held-out (\%) & 1k--3k & 8k--20k & 20k--50k & 8k--20k & 20k--50k\\"
            "\n\\midrule")
    (out / "table_tf.tex").write_text(head + "\n" + ("\n".join(rows) or r"\multicolumn{11}{c}{runs not finished}\\")
                                      + "\n\\bottomrule\n\\end{tabular}\n")
    return found


def write_table(groups: dict, out: Path) -> None:
    def cell(rs, k, fmt):
        mean, lo, hi = stats([r[k] for r in rs])
        return fmt(mean) if len(rs) == 1 or lo == hi else f"{fmt(mean)} \\tiny{{({fmt(lo)}--{fmt(hi)})}}"

    head = (r"\begin{tabular}{lc rr r rrr rr}\toprule"
            "\n & & \\multicolumn{2}{c}{stays $\\ge 95\\%$ from step} & peak & "
            r"\multicolumn{3}{c}{blocked swaps (\%)} & \multicolumn{2}{c}{planning (\%)}\\"
            "\n\\cmidrule(lr){3-4}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\n"
            r"Data & seeds & held-out & moving swaps & habit (\%) & 1k--3k & 3k--8k & 8k--20k & 1k--3k & 8k--20k\\"
            "\n\\midrule")
    body = []
    for key, rs in groups.items():
        body.append(" & ".join([LABEL[key], str(len(rs)), cell(rs, "hold", steps_str), cell(rs, "switch", steps_str),
                                cell(rs, "peak_habit", pct), cell(rs, "blockedEarly", pct),
                                cell(rs, "blockedMid", pct), cell(rs, "blockedLate", pct),
                                cell(rs, "planEarly", pct), cell(rs, "planLate", pct)]) + r"\\")
    (out / "table.tex").write_text(head + "\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "lines.linewidth": 1.4, "legend.frameon": False,
                         "pdf.fonttype": 42})
    return plt


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=220)


def fig_curves(groups: dict, out: Path) -> None:
    plt = _plt()
    pick = [rs[0] for key, rs in groups.items() if key in ((0.5, 4), (0.997, 4))]
    if not pick:
        return
    fig, axes = plt.subplots(1, len(pick), figsize=(6.8, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    series = [("heldout", "steps", "held-out accuracy", "#525252", "-"),
              ("moving", "steps", "moving swaps: action's effect", "#2166ac", "-"),
              ("habit", "steps", "moving swaps: habit's effect", "#d6604d", "-"),
              ("blocked", "cs_steps", "blocked swaps (shared)", "#1b7837", "--"),
              ("plan", "plan_steps", "planning success", "#762a83", ":")]
    for ax, r in zip(axes, pick):
        c = r["curves"]
        for k, sk, lab, col, ls in series:
            ax.plot(c[sk], c[k], ls, color=col, label=lab, marker="o" if k == "plan" else None, ms=2.5)
        ax.set_xscale("log")
        ax.set_xlim(150, 20000)
        ax.set_title(f"$p_\\mathrm{{repeat}}={r['p']:g}$, seed {r['seed']}")
        ax.set_xlabel("training step")
    axes[0].set_ylabel("fraction")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    _save(fig, out, "fig_curves")
    plt.close(fig)


def _band(ax, rs, xk, yk, key, label, ls="-"):
    grid = sorted(set().union(*[set(r["curves"][xk]) for r in rs]))
    ys = np.array([np.interp(grid, r["curves"][xk], r["curves"][yk]) for r in rs])
    ax.plot(grid, ys.mean(0), ls, color=COLOR[key], label=f"{label} ({len(rs)})")
    if len(rs) > 1:
        ax.fill_between(grid, ys.min(0), ys.max(0), color=COLOR[key], alpha=0.18, lw=0)


def fig_blocked(groups: dict, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for key, rs in groups.items():
        _band(ax, rs, "cs_steps", "blocked", key, LABEL[key], "--" if key[1] == 1 else "-")
    ax.set_xscale("log")
    ax.set_xlim(300, 20000)
    ax.set_ylim(0, 1)
    ax.set_xlabel("training step")
    ax.set_ylabel("blocked swaps predicted correctly")
    ax.legend(fontsize=6.5, loc="lower right", title="data (seeds)", title_fontsize=6.5)
    _save(fig, out, "fig_blocked")
    plt.close(fig)


def fig_planning(groups: dict, out: Path) -> None:
    plt = _plt()
    keys = [k for k in groups if k[1] == 4]
    if not keys:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    for key in keys:
        _band(axes[0], groups[key], "steps", "heldout", key, LABEL[key])
        _band(axes[1], groups[key], "plan_steps", "plan", key, LABEL[key])
        hist = [r for r in groups[key] if r["curves"]["plan_hist"] is not None]
        if hist:
            _band(axes[1], hist, "plan_steps", "plan_hist", key, LABEL[key] + ", path history", ":")
    for ax, t in zip(axes, ("held-out one-step accuracy (exact grid)", "planning success on new levels")):
        ax.set_xscale("log")
        ax.set_xlim(300, 20000)
        ax.set_ylim(0, 1.02)
        ax.set_title(t)
        ax.set_xlabel("training step")
    axes[0].set_ylabel("fraction")
    # The left panel is empty below its curves; the right one is not.
    h, lab = axes[1].get_legend_handles_labels()
    axes[0].legend(h, lab, fontsize=6.5, loc="lower right", title="data (seeds)", title_fontsize=6.5)
    _save(fig, out, "fig_planning")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data/habit")
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, skipped = find_runs(Path(args.runs))
    groups = group(runs)
    write_numbers(groups, data_stats(Path(args.data)), out)
    write_dense(Path(args.runs), groups, out)
    write_table(groups, out)
    fig_curves(groups, out)
    fig_blocked(groups, out)
    fig_planning(groups, out)
    tf = write_tf(Path(args.runs), out)
    (out / "summary.json").write_text(json.dumps(
        {"runs": [{k: v for k, v in r.items() if k != "curves"} for r in runs], "skipped": skipped}, indent=1))
    for key, rs in groups.items():
        print(f"{LABEL[key]:>22}: seeds {sorted(r['seed'] for r in rs)}")
    print("transformers:", ", ".join(tf) or "none finished")
    print("skipped:", ", ".join(skipped) or "none")


if __name__ == "__main__":
    main()
