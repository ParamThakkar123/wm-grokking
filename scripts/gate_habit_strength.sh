#!/usr/bin/env bash
# Weak (0.5) and strong (0.997) habit versions of the gate run in gen_habit_data.sh:
# do blocked moves and planning lag more when the habit is stronger?
# Same settings as the 0.97 gate run, with more checkpoints for planning (they
# include the steps that run saved). Rerun to resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for r in 0.5 0.997; do
  run=runs/gate_cnn_r${r}_b0.5_K4_n1000_wd0.1
  log=logs/gate_r${r}.log
  [ -f $run/done.json ] || python -m wm_grokking.train --data data/habit/push_r${r}_b0.5 --model cnn \
    --history 4 --n-train 1000 --wd 0.1 --steps 20000 --eval-start 100 --evals-per-decade 30 \
    --ckpts-per-decade 15 --out $run --quiet --resume >> $log 2>&1 || { echo "training failed: $run"; exit 1; }
  echo "trained $run"
  python -m wm_grokking.analyze $run --planning 50 --no-internals >> $log 2>&1 \
    || { echo "planning failed: $run"; exit 1; }
  echo "planning done $run"
done
# Each run logs swaps on its own data; score all three on the same swaps too.
python -m wm_grokking.common_swap runs/gate_cnn_r{0.5,0.97,0.997}_b0.5_K4_n1000_wd0.1 \
  --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5
