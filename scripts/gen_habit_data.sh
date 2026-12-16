#!/usr/bin/env bash
# Habit datasets for the sweep (with blocked moves), then one gate run: start
# the sweep only if blocked_acc and planning recover. Rerun to resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for r in 0.97 0.5 0.9 0.99 0.997; do
  out=data/habit/push_r${r}_b0.5
  [ -f $out/manifest.json ] && { echo "$out exists"; continue; }
  python -m wm_grokking.data.generate --env pushworld --policy habit --p-repeat $r --p-bump 0.5 \
    --n-train-layouts 2500 --seqs-per-layout 4 --out $out --overwrite > logs/gen_habit_r${r}_b0.5.log 2>&1 \
    || { echo "generation failed: $out"; exit 1; }
  echo "wrote $out"
done
run=runs/gate_cnn_r0.97_b0.5_K4_n1000_wd0.1
[ -f $run/done.json ] || python -m wm_grokking.train --data data/habit/push_r0.97_b0.5 --model cnn \
  --history 4 --n-train 1000 --wd 0.1 --steps 20000 --eval-start 100 --evals-per-decade 30 \
  --ckpts-per-decade 2 --out $run --quiet --resume >> logs/gate.log 2>&1 || { echo "gate run failed"; exit 1; }
python -m wm_grokking.analyze $run --planning 50 --no-internals >> logs/gate.log 2>&1
echo "gate analysis exit $?"
