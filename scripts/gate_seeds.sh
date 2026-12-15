#!/usr/bin/env bash
# Does the blocked-move delay repeat across seeds? p_repeat 0.5, 0.9 and 0.997
# with seeds 0-2, same settings as gate_habit_strength.sh (which trained seed 0
# of 0.5 and 0.997). The seed also picks the training episodes, as in the sweep.
# Then the K = 1 control (one frame: the previous move cannot be seen, so no
# habit can be learned) at p_repeat 0.5 and 0.997, seed 0.
# Finished runs are skipped. Rerun to resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
runs=()
for job in {0,1,2}:{0.5,0.997,0.9}:4 0:0.5:1 0:0.997:1; do
  IFS=: read -r s r k <<< "$job"
  name=gate_cnn_r${r}_b0.5_K${k}_n1000_wd0.1
  [ $s = 0 ] || name=${name}_s$s
  run=runs/$name
  log=logs/$name.log
  runs+=("$run")
  [ -f $run/done.json ] || python -m wm_grokking.train --data data/habit/push_r${r}_b0.5 --model cnn \
    --history $k --n-train 1000 --wd 0.1 --steps 20000 --eval-start 100 --evals-per-decade 30 \
    --ckpts-per-decade 15 --seed $s --data-seed $s --out $run --quiet --resume >> $log 2>&1 \
    || { echo "training failed: $run"; exit 1; }
  python -m wm_grokking.analyze $run --planning 50 --no-internals >> $log 2>&1 \
    || { echo "planning failed: $run"; exit 1; }
  echo "$(date +%H:%M) done $run"
done
python -m wm_grokking.common_swap "${runs[@]}" --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5 \
  > logs/common_swap_seeds.log 2>&1
code=$?
echo "common swap exit $code"
exit $code
