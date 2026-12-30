"""Compute macros for Appendix F and the checklist, from the logged training times.

    python -m wm_grokking.compute_results [--runs runs] [--synced results/runs] [--out results/paper]

Each row of a run's metrics.jsonl carries ``time_s``, the wall time since training
(re)started, measured at that evaluation, so it includes the in-training evaluations.
The timer restarts when a run is resumed from last.pt; a restart shows as ``time_s``
falling. A run's logged training time is the sum, over its segments, of the last
``time_s`` of each segment. This is a lower bound on the time spent: work after a
segment's last evaluation that was lost to an interruption is not logged, nor is
anything run after training (planning, shared swaps, path history, the 200-level
re-score).

Writes compute.tex (macros) and compute.json (per-run times).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

# Runs in the paper's main text and appendices (B--E); pilots of Appendix A and B.
MAIN = [re.compile(p) for p in (r"gate_cnn_.*", r"gate_tf_.*", r"gate_dreamer3_.*", r"ice_cnn_.*")]
PILOTS_REPORTED = ("pilot_habit_cnn_r0.5_K1_n1000_wd0.1", "pilot_habit_cnn_r0.97_K1_n1000_wd0.1",
                   "pilot_habit_cnn_r0.5_K4_n1000_wd0.1", "pilot_habit_cnn_r0.97_K4_n1000_wd0.1",
                   "pilot2_cnn_r0.997_K4fo_n1000_wd0.1", "pilot2_tf_r0.97_K4pa_n1000_wd0.1")


def logged(run: Path) -> dict | None:
    rows = []
    for line in (run / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "time_s" in r:
            rows.append((r["step"], r["time_s"]))
    if not rows:
        return None
    segs, cur = [], rows[0][1]
    for (_, t0), (_, t1) in zip(rows, rows[1:]):
        if t1 < t0:
            segs.append(t0)
        cur = t1
    segs.append(cur)
    cfg = json.loads((run / "config.json").read_text())
    return {"run": run.name, "seconds": sum(segs), "segments": len(segs), "last_step": rows[-1][0],
            "steps": cfg.get("steps"), "device": cfg.get("device"), "done": (run / "done.json").exists()}


def hours(s: float) -> str:
    return f"{s / 3600:.1f}"


def minutes(s: float) -> str:
    return f"{s / 60:.0f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Compute macros from the logged training times.")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--synced", default="results/runs", help="copies of runs made on other machines")
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args(argv)
    root, out = Path(args.runs), Path(args.out)
    runs = [r for r in (logged(d) for d in sorted(root.iterdir())
                        if d.is_dir() and (d / "metrics.jsonl").exists()) if r]
    # Runs made on another machine, synced without their checkpoints (CPU pilots).
    local = {r["run"] for r in runs}
    synced = [r for r in (logged(d) for d in sorted(Path(args.synced).iterdir())
                          if d.is_dir() and d.name not in local and (d / "metrics.jsonl").exists()) if r]

    def pick(cond):
        return [r for r in runs if cond(r)]

    is_main = lambda r: any(p.fullmatch(r["run"]) for p in MAIN) and r["done"]  # noqa: E731
    cnn = pick(lambda r: is_main(r) and r["run"].startswith("gate_cnn_"))
    cnn_full = [r for r in cnn if r["steps"] == 20000]
    tf = pick(lambda r: is_main(r) and r["run"].startswith("gate_tf_"))
    dreamer = pick(lambda r: is_main(r) and r["run"].startswith("gate_dreamer3_"))
    ice = pick(lambda r: is_main(r) and r["run"].startswith("ice_cnn_"))
    main_runs = cnn + tf + dreamer + ice
    pilots = pick(lambda r: r["run"] in PILOTS_REPORTED)
    other = pick(lambda r: r not in main_runs and r not in pilots)
    assert len(pilots) == len(PILOTS_REPORTED), [r["run"] for r in pilots]
    assert all(r["device"] == "cuda" for r in runs), "a local run did not use the GPU"

    cnn_s = [r["seconds"] for r in cnn_full]
    m = {
        "ComputeNCnn": str(len(cnn)), "ComputeNTf": str(len(tf)), "ComputeNDreamer": str(len(dreamer)),
        "ComputeNIce": str(len(ice)), "ComputeNMain": str(len(main_runs)),
        "ComputeIceMinutesMin": minutes(min(r["seconds"] for r in ice)),
        "ComputeIceMinutesMax": minutes(max(r["seconds"] for r in ice)),
        "ComputeCnnMinutesMin": minutes(min(cnn_s)), "ComputeCnnMinutesMax": minutes(max(cnn_s)),
        "ComputeCnnMinutesMedian": minutes(statistics.median(cnn_s)),
        "ComputeNCnnFull": str(len(cnn_full)),
        "ComputeTfHoursMin": hours(min(r["seconds"] for r in tf)),
        "ComputeTfHoursMax": hours(max(r["seconds"] for r in tf)),
        "ComputeDreamerHoursMin": hours(min(r["seconds"] for r in dreamer)),
        "ComputeDreamerHoursMax": hours(max(r["seconds"] for r in dreamer)),
        "ComputeMainHours": hours(sum(r["seconds"] for r in main_runs)),
        "ComputeNPilots": str(len(pilots)), "ComputePilotHours": hours(sum(r["seconds"] for r in pilots)),
        "ComputeNOther": str(len(other)), "ComputeOtherHours": hours(sum(r["seconds"] for r in other)),
        "ComputeNCpu": str(len(synced)), "ComputeCpuHours": hours(sum(r["seconds"] for r in synced)),
        "ComputeGpuHours": hours(sum(r["seconds"] for r in runs)),
    }
    lines = ["% Written by python -m wm_grokking.compute_results; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (out / "compute.tex").write_text("\n".join(lines) + "\n")
    groups = {"main": main_runs, "pilots_reported": pilots, "other_gpu": other, "cpu_synced": synced}
    (out / "compute.json").write_text(json.dumps({"macros": m, **groups}, indent=1) + "\n")
    for k, v in m.items():
        print(f"{k:26s} {v}")
    print("other GPU runs:", ", ".join(r["run"] for r in other))
    print("CPU runs:", ", ".join(f"{r['run']} ({r['device']})" for r in synced))


if __name__ == "__main__":
    main()
