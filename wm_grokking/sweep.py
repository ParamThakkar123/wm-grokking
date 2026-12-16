"""Step 5 / 7 sweeps, as named groups of train.py runs.

    python -m wm_grokking.sweep --groups main --list            # print commands
    python -m wm_grokking.sweep --groups main cnn --run         # run (restartable)
    python -m wm_grokking.sweep --groups main --run --shard 1/4 # every 4th, from 1

Runs with ``done.json`` are skipped; unfinished ones resume from ``last.pt``.

Groups (per env, life and pushworld; data in ``--data-dir``/<env>[_lowdiv]):
  main       transformer: sizes 100,300,1k,3k,10k x wd 0,0.01,0.1,1.0 x 3 seeds  (120)
  cnn        the same grid with the CNN                                          (120)
  diversity  1000 trajectories as 1000 layouts x 1, 100 x 10 or 10 x 100
             (the last two from the _lowdiv dataset) x wd 0.1,1.0 x 3 seeds      (36)
  modelsize  transformer 2x128, 4x256, 6x256 on sizes 300,3k x wd 0.1,1.0 x 2 seeds (48)
  habit      CNN on habit data, 4 frames: p_repeat 0.5,0.9,0.97,0.99,0.997
             x wd 0,0.1,1.0 x 3 seeds                                            (45)
  habit_k1   the control that cannot see the habit: 1 frame, wd 0.1, 3 seeds     (15)
  habit_tf   transformer, 4 frames, p_repeat 0.5,0.97,0.997, wd 0.1, 2 seeds     (6)
  augment    transformer + D4 augmentation on sizes 300,3k x wd 0.1,1.0 x 2 seeds (16)

The habit groups are Push-world only, read ``--habit-dir``/push_r<p_repeat>_b0.5
(``data.generate --policy habit --p-bump 0.5``, scripts/gen_habit_data.sh), and by default run 20k steps with dense
evaluations from step 100, because the habit phase lasts only a few hundred steps.
"""

from __future__ import annotations

import argparse
import itertools
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ENVS = ("life", "pushworld")
SIZES = (100, 300, 1000, 3000, 10000)
WDS = (0.0, 0.01, 0.1, 1.0)
P_REPEATS = (0.5, 0.9, 0.97, 0.99, 0.997)
P_BUMP = 0.5  # habit data includes blocked moves, see PushSpec.p_bump
HABIT_GROUPS = ("habit", "habit_k1", "habit_tf")
HABIT_STEPS, DEFAULT_STEPS = 20_000, 100_000
HABIT_ARGS = ("--eval-start", "100", "--evals-per-decade", "30", "--ckpts-per-decade", "10")


@dataclass
class Run:
    name: str
    data: str
    args: list[str] = field(default_factory=list)


def _run(env: str, model: str, n: int, wd: float, seed: int, tag: str = "", data_suffix: str = "",
         extra: tuple[str, ...] = ()) -> Run:
    name = f"{env}_{model}{tag}_n{n}_wd{wd:g}_s{seed}"
    return Run(name, env + data_suffix,
               ["--model", model, "--n-train", str(n), "--wd", f"{wd:g}", "--seed", str(seed), *extra])


def habit_group(name: str, seeds: int) -> list[Run]:
    model, k, ps, wds = {"habit": ("cnn", 4, P_REPEATS, (0.0, 0.1, 1.0)),
                         "habit_k1": ("cnn", 1, P_REPEATS, (0.1,)),
                         "habit_tf": ("transformer", 4, (0.5, 0.97, 0.997), (0.1,))}[name]
    if name == "habit_tf":
        seeds = min(seeds, 2)
    # the seed also picks the training subset, so seeds differ in data as well
    return [Run(f"habit_{model}_r{p:g}_K{k}_n1000_wd{wd:g}_s{s}", f"push_r{p:g}_b{P_BUMP:g}",
                ["--model", model, "--history", str(k), "--n-train", "1000", "--wd", f"{wd:g}",
                 "--seed", str(s), "--data-seed", str(s), *HABIT_ARGS])
            for p, wd, s in itertools.product(ps, wds, range(seeds))]


def group(name: str, envs: tuple[str, ...], seeds: int) -> list[Run]:
    if name in HABIT_GROUPS:
        return habit_group(name, seeds) if "pushworld" in envs else []
    out: list[Run] = []
    for env in envs:
        if name in ("main", "cnn"):
            model = "transformer" if name == "main" else "cnn"
            for n, wd, s in itertools.product(SIZES, WDS, range(seeds)):
                out.append(_run(env, model, n, wd, s))
        elif name == "diversity":
            for wd, s in itertools.product((0.1, 1.0), range(seeds)):
                out.append(_run(env, "transformer", 1000, wd, s, "_div1", "", ("--per-layout", "1")))
                for e in (10, 100):
                    out.append(_run(env, "transformer", 1000, wd, s, f"_div{e}", "_lowdiv",
                                    ("--per-layout", str(e))))
        elif name == "modelsize":
            for (layers, width), n, wd, s in itertools.product(
                    ((2, 128), (4, 256), (6, 256)), (300, 3000), (0.1, 1.0), range(min(seeds, 2))):
                out.append(_run(env, "transformer", n, wd, s, f"_L{layers}w{width}", "",
                                ("--layers", str(layers), "--width", str(width))))
        elif name == "augment":
            for n, wd, s in itertools.product((300, 3000), (0.1, 1.0), range(min(seeds, 2))):
                out.append(_run(env, "transformer", n, wd, s, "_aug", "", ("--augment",)))
        else:
            raise ValueError(f"unknown group {name!r}")
    return out


def commands(args: argparse.Namespace) -> list[tuple[Path, list[str]]]:
    cmds = []
    for g in args.groups:
        habit = g in HABIT_GROUPS
        data_dir = args.habit_dir if habit else args.data_dir
        steps = args.steps or (HABIT_STEPS if habit else DEFAULT_STEPS)
        for r in group(g, tuple(args.envs), args.seeds):
            out = Path(args.runs_dir) / r.name
            cmd = [sys.executable, "-m", "wm_grokking.train", "--data", str(Path(data_dir) / r.data),
                   "--out", str(out), "--steps", str(steps), "--resume", "--quiet",
                   *r.args, *args.extra]
            cmds.append((out, cmd))
    return cmds


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=["main"])
    ap.add_argument("--envs", nargs="+", default=list(ENVS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=None, help="default: 100k; habit groups 20k")
    ap.add_argument("--data-dir", default="data/sweep")
    ap.add_argument("--habit-dir", default="data/habit", help="habit groups: holds push_r<p_repeat>_b0.5")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--shard", default="0/1", help="i/k: run every k-th command starting at i")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the commands (the default)")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --: passed to train.py")
    args = ap.parse_args(argv)
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]
    i, k = (int(x) for x in args.shard.split("/"))
    todo = commands(args)[i::k]
    if not args.run:
        for _, cmd in todo:
            print(shlex.join(cmd))
        print(f"# {len(todo)} runs", file=sys.stderr)
        return
    for j, (out, cmd) in enumerate(todo):
        if (out / "done.json").exists():
            continue
        print(f"[{j + 1}/{len(todo)}] {out.name}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
