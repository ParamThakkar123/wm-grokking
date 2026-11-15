"""Per-run summary (fit step, grok step, delay, phase) and the paper figures.

    python -m wm_grokking.summarize --runs runs --out results

Definitions (all from metrics.jsonl, evaluated at log-spaced steps):
  fit_step   first step from which train/grid_acc >= FIT for every later eval
  grok_step  first step from which BOTH the main rule probe exact rate
             (Life: window5, Push-world: config) and test_new/grid_acc are
             >= GROK (0.95, the plan's threshold) for every later eval
  delay      grok_step / fit_step
  plan_step  (Push-world, from analysis.jsonl) first step from which planning
             success on new layouts stays >= 0.5; compare with grok_step
  phase      no_fit        never fits the training data
             memorise      fits, never groks
             grokking      groks at least DELAY_X times later than it fits
             immediate     groks within DELAY_X of fitting (or before)
The thresholds are arguments; the CSV keeps the raw steps so they can be
changed without re-running anything.

Figures (PDF + PNG in --out):
  fig1_curves      train accuracy, rule accuracy, replay copy rate over steps
  fig2_phase       dataset size x weight decay: phase and log10 delay
  fig3_planning    planning success over steps with the grokking step marked
  fig4_arch        transformer vs CNN grokking step; probe accuracy over steps
  fig5_validation  rule accuracy of IRIS / Dreamer runs (``--validation``
                   dir of runs with wmg_scores.jsonl, docs/validation.md) next
                   to main-model runs of the same env and dataset size
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

MAIN_PROBE = {"life": "window5", "pushworld": "config"}


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def first_stable(steps: list[int], ok: list[bool]) -> int | None:
    """First step from which ``ok`` holds at every later evaluation."""
    out = None
    for st, good in zip(steps, ok):
        if good and out is None:
            out = st
        elif not good:
            out = None
    return out


def rule_key(env: str) -> str:
    return f"rule_probe/{MAIN_PROBE[env]}/rule_exact"


def summarise_run(run: Path, fit: float, grok: float, delay_x: float) -> dict | None:
    cfg_p = run / "config.json"
    rows = read_jsonl(run / "metrics.jsonl")
    if not cfg_p.exists() or not rows:
        return None
    cfg = json.loads(cfg_p.read_text())
    env = cfg["env"]
    steps = [r["step"] for r in rows]
    fit_step = first_stable(steps, [r["train/grid_acc"] >= fit for r in rows])
    rk = rule_key(env)
    grok_step = first_stable(steps, [r.get(rk, 0) >= grok and r["test_new/grid_acc"] >= grok
                                     for r in rows])
    if fit_step is None:
        phase = "no_fit"
    elif grok_step is None:
        phase = "memorise"
    elif grok_step >= delay_x * fit_step:
        phase = "grokking"
    else:
        phase = "immediate"
    an = sorted((r for r in read_jsonl(run / "analysis.jsonl") if "plan_success" in r),
                key=lambda r: r["step"])
    plan_step = first_stable([r["step"] for r in an], [r["plan_success"] >= 0.5 for r in an]) if an else None
    last = rows[-1]
    return {
        "run": run.name, "env": env, "model": cfg["model"], "n_train": cfg["n_train_episodes"],
        "n_layouts": cfg.get("n_train_layouts"), "per_layout": cfg.get("per_layout"),
        "wd": cfg["wd"], "seed": cfg["seed"], "layers": cfg["layers"], "width": cfg["width"],
        "augment": cfg.get("augment", False), "steps_done": steps[-1], "finished": (run / "done.json").exists(),
        "fit_step": fit_step, "grok_step": grok_step,
        "delay": (grok_step / fit_step) if fit_step and grok_step else None,
        "phase": phase,
        "final_train_grid_acc": last["train/grid_acc"], "final_rule_exact": last.get(rk),
        "final_test_new_grid_acc": last["test_new/grid_acc"],
        "final_copy_rate": last.get("replay/copy_rate"),
        "final_copy_rate_null": last.get("replay_null/copy_rate"),
        "max_copy_rate": max((r.get("replay/copy_rate") or 0) for r in rows),
        "plan_step": plan_step,
        "final_plan_success": an[-1]["plan_success"] if an else None,
        "final_rollout32": last.get("test_new/rollout_grid_acc@32"),
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)


def fig_curves(run: Path, out: Path, name: str = "fig1_curves") -> None:
    plt = _plt()
    cfg = json.loads((run / "config.json").read_text())
    rows = read_jsonl(run / "metrics.jsonl")
    st = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(st, [r["train/grid_acc"] for r in rows], label="training accuracy")
    ax.plot(st, [r.get(rule_key(cfg["env"]), np.nan) for r in rows], label="rule accuracy (probe)")
    ax.plot(st, [r["test_new/grid_acc"] for r in rows], label="new layouts", ls="--")
    ax.plot(st, [r.get("replay/copy_rate", np.nan) for r in rows], label="copy rate (replay)")
    ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"{cfg['env']}, {cfg['model']}, n={cfg['n_train_episodes']}, wd={cfg['wd']:g}")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, out, name)
    plt.close(fig)


def fig_phase(rows: list[dict], out: Path, model: str = "transformer") -> None:
    plt = _plt()
    envs = sorted({r["env"] for r in rows})
    if not envs:
        return
    fig, axes = plt.subplots(1, len(envs), figsize=(3.6 * len(envs), 2.9), squeeze=False)
    marks = {"grokking": "G", "immediate": "I", "memorise": "M", "no_fit": "-"}
    for ax, env in zip(axes[0], envs):
        sel = [r for r in rows if r["env"] == env and r["model"] == model and not r["augment"]
               and r["per_layout"] is None and r["layers"] == 4 and r["width"] == 128]
        sizes = sorted({r["n_train"] for r in sel})
        wds = sorted({r["wd"] for r in sel})
        if not sizes or not wds:
            continue
        grid = np.full((len(wds), len(sizes)), np.nan)
        for i, wd in enumerate(wds):
            for j, n in enumerate(sizes):
                cell = [r for r in sel if r["wd"] == wd and r["n_train"] == n]
                d = [math.log10(r["delay"]) for r in cell if r["delay"]]
                if d:
                    grid[i, j] = float(np.median(d))
                ph = [r["phase"] for r in cell]
                if ph:
                    top = max(set(ph), key=ph.count)
                    ax.text(j, i, f"{marks[top]}\n{ph.count(top)}/{len(ph)}", ha="center",
                            va="center", fontsize=7)
        im = ax.imshow(grid, origin="lower", cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
        ax.set_yticks(range(len(wds)), [f"{w:g}" for w in wds])
        ax.set_xlabel("training trajectories")
        ax.set_ylabel("weight decay")
        ax.set_title(f"{env} ({model})")
        fig.colorbar(im, ax=ax, label="log10 grok delay")
    _save(fig, out, f"fig2_phase_{model}")
    plt.close(fig)


def fig_planning(run: Path, summary: dict | None, out: Path) -> None:
    plt = _plt()
    an = read_jsonl(run / "analysis.jsonl")
    an = [r for r in an if "plan_success" in r]
    if not an:
        return
    an.sort(key=lambda r: r["step"])
    rows = read_jsonl(run / "metrics.jsonl")
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot([r["step"] for r in an], [r["plan_success"] for r in an], "o-", label="planning success")
    ax.plot([r["step"] for r in rows], [r["test_same/grid_acc"] for r in rows], label="one-step acc. (familiar layouts)")
    if summary and summary["grok_step"]:
        ax.axvline(summary["grok_step"], color="k", ls=":", label="grokking step")
    ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=7)
    _save(fig, out, "fig3_planning")
    plt.close(fig)


def fig_arch(rows: list[dict], runs_dir: Path, out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    ax = axes[0]
    for model, mk in (("transformer", "o"), ("cnn", "s")):
        sel = [r for r in rows if r["model"] == model and r["grok_step"] and not r["augment"]
               and r["per_layout"] is None]
        ax.scatter([r["n_train"] for r in sel], [r["grok_step"] for r in sel], marker=mk, label=model, s=12)
    if any(r["grok_step"] for r in rows):
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "no run has grokked yet", ha="center", transform=ax.transAxes)
    ax.set_xlabel("training trajectories")
    ax.set_ylabel("grokking step")
    ax.legend(frameon=False)
    ax = axes[1]
    shown = 0
    for r in rows:
        an = read_jsonl(runs_dir / r["run"] / "analysis.jsonl")
        keys = [k for k in (an[0] if an else {}) if k.startswith(("probe/neighbours/L", "probe/ahead/L"))]
        if not keys or shown >= 4:
            continue
        k = sorted(keys)[-1]
        an.sort(key=lambda x: x["step"])
        ax.plot([x["step"] for x in an], [x[k] for x in an], label=f"{r['run']} {k.split('/')[1]}")
        shown += 1
    if shown:
        ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("linear-probe accuracy (last layer)")
    ax.legend(frameon=False, fontsize=6)
    _save(fig, out, "fig4_arch")
    plt.close(fig)


def fig_validation(val_dir: Path, rows: list[dict], runs_dir: Path, out: Path) -> None:
    plt = _plt()
    val = sorted(p for p in val_dir.iterdir() if (p / "wmg_scores.jsonl").exists())
    if not val:
        return
    envs = sorted({e for p in val for e in MAIN_PROBE if f"_{e}_" in p.name})
    fig, axes = plt.subplots(1, len(envs), figsize=(3.8 * len(envs), 2.8), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for p in (q for q in val if f"_{env}_" in q.name):
            sc = sorted(read_jsonl(p / "wmg_scores.jsonl"), key=lambda r: r["step"])
            ax.plot([r["step"] for r in sc], [r.get(rule_key(env), np.nan) for r in sc],
                    label=p.name, lw=1)
        for r in rows:  # main-model runs with the same sizes, for reference
            if r["env"] == env and r["model"] == "transformer" and any(
                    f"_n{r['n_train']}_" in q.name for q in val) and r["layers"] == 4                     and r["width"] == 128 and not r["augment"] and r["per_layout"] is None:
                m = read_jsonl(runs_dir / r["run"] / "metrics.jsonl")
                ax.plot([x["step"] for x in m], [x.get(rule_key(env), np.nan) for x in m],
                        color="k", lw=0.8, alpha=0.5)
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("training step")
        ax.set_ylabel("rule accuracy (probe)")
        ax.set_title(f"{env}: IRIS / Dreamer (colour), main model (grey)")
        ax.legend(frameon=False, fontsize=5)
    _save(fig, out, "fig5_validation")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fit", type=float, default=0.99)
    ap.add_argument("--grok", type=float, default=0.95)
    ap.add_argument("--delay-x", type=float, default=4.0)
    ap.add_argument("--curve-run", default=None, help="run for Figure 1 (default: first grokking run)")
    ap.add_argument("--planning-run", default=None, help="run for Figure 3")
    ap.add_argument("--validation", default="runs_val", help="validation runs dir (Figure 5)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    runs_dir, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [s for p in sorted(runs_dir.iterdir()) if p.is_dir()
            for s in [summarise_run(p, args.fit, args.grok, args.delay_x)] if s]
    if rows:
        with open(out / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["phase"]] = counts.get(r["phase"], 0) + 1
    print(f"{len(rows)} runs; phases: {counts}")
    if args.no_figures or not rows:
        return
    curve = args.curve_run or next((r["run"] for r in rows if r["phase"] == "grokking"), rows[0]["run"])
    fig_curves(runs_dir / curve, out)
    for model in ("transformer", "cnn"):
        fig_phase(rows, out, model)
    plan = args.planning_run or next((r["run"] for r in rows if r["env"] == "pushworld"
                                      and (runs_dir / r["run"] / "analysis.jsonl").exists()), None)
    if plan:
        fig_planning(runs_dir / plan, next(r for r in rows if r["run"] == plan), out)
    fig_arch(rows, runs_dir, out)
    if Path(args.validation).is_dir():
        fig_validation(Path(args.validation), rows, runs_dir, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
