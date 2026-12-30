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
Habit runs (data from ``--policy habit``) also get, on held-out trajectories:
  hold_step     first step from which test_new/grid_acc stays >= GROK
  switch_step   first step from which moving_swap_acc stays >= GROK (the same
                threshold, so the delay is not an artefact of unequal bars)
  switch_delay  switch_step / hold_step
  max_gap       largest test_new/grid_acc - moving_swap_acc, and its step
  peak_habit    largest swap habit_rate, and its step
Runs that predate the moving/blocked split have no switch columns. Figures 1-4
leave habit runs out; they have their own figure.

The thresholds are arguments; the CSV keeps the raw steps so they can be
changed without re-running anything.

Figures (PDF + PNG in --out):
  fig1_curves      train accuracy, rule accuracy, replay copy rate over steps
  fig2_phase       dataset size x weight decay: phase and log10 delay
  fig3_planning    planning success over steps with the grokking step marked
  fig4_arch        transformer vs CNN grokking step; probe accuracy over steps
  fig6_habit       held-out vs swapped-action accuracy and habit rate for one
                   run; switch delay against p_repeat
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

MAIN_PROBE = {"life": "window5", "pushworld": "config", "iceworld": "config"}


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


def habit_info(cfg: dict) -> tuple[str | None, float | None]:
    """(policy, p_repeat); older configs lack them, so fall back to the manifest."""
    if "policy" not in cfg:
        p = Path(cfg["data"]) / "manifest.json"
        cfg = json.loads(p.read_text())["spec"] if p.exists() else {}
    policy = cfg.get("policy")
    return policy, cfg.get("p_repeat") if policy == "habit" else None


def bump_mode_of(cfg: dict) -> str:
    """bump_mode of a run; older configs lack it, so fall back to the manifest, then "repeat"."""
    if "bump_mode" in cfg:
        return cfg["bump_mode"]
    p = Path(cfg.get("data", "")) / "manifest.json"
    return json.loads(p.read_text())["spec"].get("bump_mode", "repeat") if p.is_file() else "repeat"


def habit_summary(rows: list[dict], thr: float) -> dict:
    steps = [r["step"] for r in rows]
    new, sw, hb = "test_new/grid_acc", "test_new/swap/moving_swap_acc", "test_new/swap/habit_rate"
    out = dict.fromkeys(("hold_step", "switch_step", "switch_delay", "max_gap", "max_gap_step",
                         "peak_habit", "peak_habit_step"))
    out["hold_step"] = first_stable(steps, [r[new] >= thr for r in rows])
    if any(hb in r for r in rows):
        pk = max(rows, key=lambda r: r.get(hb, -1))
        out |= {"peak_habit": pk[hb], "peak_habit_step": pk["step"]}
    if all(sw in r for r in rows):
        out["switch_step"] = first_stable(steps, [r[sw] >= thr for r in rows])
        gap = max(rows, key=lambda r: r[new] - r[sw])
        out |= {"max_gap": gap[new] - gap[sw], "max_gap_step": gap["step"]}
        if out["hold_step"] and out["switch_step"]:
            out["switch_delay"] = out["switch_step"] / out["hold_step"]
    return out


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
    policy, p_repeat = habit_info(cfg)
    habit = habit_summary(rows, grok)
    if policy != "habit":
        habit = dict.fromkeys(habit)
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
        "policy": policy, "p_repeat": p_repeat, "p_bump": cfg.get("p_bump", 0.0),
        "bump_mode": bump_mode_of(cfg), "history": cfg.get("history", 1),
        "past_actions": cfg.get("past_actions", False), **habit,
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


SERIES = ("#2a78d6", "#1baf7a", "#eb6834")  # categorical: held-out, swapped, habit
WD_BLUES = ("#86b6ef", "#2a78d6", "#104281", "#0d366b")  # ordered: light to dark with weight decay
INK, GRID = "#52514e", "#e1e0d9"


def habit_figure_rows(rows: list[dict]) -> list[dict]:
    """Finished runs with a switch delay; side-bump runs stay out (their own comparison)."""
    done = [r for r in rows if r["switch_delay"] and r["finished"] and r.get("bump_mode") != "side"]
    if any(r["p_bump"] > 0 for r in done):  # never mix with the pilots, whose data has no blocked moves
        done = [r for r in done if r["p_bump"] > 0]
    return done


def fig_habit(rows: list[dict], runs_dir: Path, out: Path, curve_run: str | None = None) -> None:
    """Left: one run's held-out vs swapped-action accuracy. Right: switch delay."""
    done = habit_figure_rows(rows)
    if not done:
        return
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    run = curve_run or max(done, key=lambda r: r["max_gap"])["run"]
    meta = next(r for r in rows if r["run"] == run)
    m = read_jsonl(runs_dir / run / "metrics.jsonl")
    for key, lab, col, ls in (("test_new/grid_acc", "held-out data", SERIES[0], "-"),
                              ("test_new/swap/moving_swap_acc", "swapped actions", SERIES[1], "--"),
                              ("test_new/swap/habit_rate", "predicts the habit", SERIES[2], ":")):
        ax.plot([x["step"] for x in m], [x.get(key, np.nan) for x in m], color=col, ls=ls, lw=1.8, label=lab)
    ax.set_xscale("log")
    ax.set_xlim(left=max(100, m[0]["step"]))
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("training step")
    ax.set_ylabel("fraction of transitions")
    ax.set_title(f"{meta['model']}, p_repeat {meta['p_repeat']:g}, {meta['history']} frame(s)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="center right")

    # one comparable setting per line; everything else is in summary.csv
    sel = [r for r in done if r["n_train"] == 1000 and not r["past_actions"] and not r["augment"]
           and r["per_layout"] is None and r["layers"] == 4 and r["width"] == 128]
    wds = sorted({r["wd"] for r in sel if r["model"] == "cnn" and r["history"] > 1})
    lines = [("cnn", 4, wd, WD_BLUES[min(i, 3)], "o", "-", f"CNN, wd {wd:g}") for i, wd in enumerate(wds)]
    lines += [("cnn", 1, 0.1, INK, "s", "--", "CNN, 1 frame (control)"),
              ("transformer", 4, 0.1, SERIES[2], "^", "-", "transformer, wd 0.1")]
    ps = sorted({r["p_repeat"] for r in sel})
    for j, (model, k, wd, col, mk, ls, lab) in enumerate(lines):
        pts = {p: [r["switch_delay"] for r in sel if (r["model"], r["history"], r["wd"], r["p_repeat"])
                   == (model, k, wd, p)] for p in ps}
        xs = [i for i, p in enumerate(ps) if pts[p]]
        if not xs:
            continue
        off = 0.07 * (j - (len(lines) - 1) / 2)
        bx.plot([i + off for i in xs], [float(np.median(pts[ps[i]])) for i in xs], color=col, marker=mk,
                ls=ls, lw=1.5, ms=5, label=lab)
        for i in xs:  # every seed, so the spread is visible
            bx.scatter([i + off] * len(pts[ps[i]]), pts[ps[i]], color=col, s=7, alpha=0.5, lw=0)
    bx.axhline(1, color=INK, lw=0.8, ls=":")
    bx.set_xticks(range(len(ps)), [f"{p:g}" for p in ps])
    bx.set_xlabel("probability of repeating the last move")
    bx.set_ylabel("switch step / held-out step")
    if bx.get_legend_handles_labels()[0]:
        bx.legend(frameon=False, fontsize=7)
    for a in (ax, bx):
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
    _save(fig, out, "fig6_habit")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fit", type=float, default=0.99)
    ap.add_argument("--grok", type=float, default=0.95)
    ap.add_argument("--delay-x", type=float, default=4.0)
    ap.add_argument("--curve-run", default=None, help="run for Figure 1 (default: first grokking run)")
    ap.add_argument("--habit-run", default=None, help="run for Figure 6, left (default: largest gap)")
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
    fig_habit([r for r in rows if r["policy"] == "habit"], runs_dir, out, args.habit_run)
    rows = [r for r in rows if r["policy"] != "habit"]
    if not rows:
        print(f"figures in {out}")
        return
    curve = args.curve_run or next((r["run"] for r in rows if r["phase"] == "grokking"), rows[0]["run"])
    fig_curves(runs_dir / curve, out)
    for model in ("transformer", "cnn"):
        fig_phase(rows, out, model)
    plan = args.planning_run or next((r["run"] for r in rows if r["env"] == "pushworld"
                                      and (runs_dir / r["run"] / "analysis.jsonl").exists()), None)
    if plan:
        fig_planning(runs_dir / plan, next((r for r in rows if r["run"] == plan), None), out)
    fig_arch(rows, runs_dir, out)
    if Path(args.validation).is_dir():
        fig_validation(Path(args.validation), rows, runs_dir, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
