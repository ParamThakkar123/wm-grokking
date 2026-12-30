#!/usr/bin/env bash
# Ice-world (Section 4.7): does the pattern repeat with sliding boxes? The same
# CNN, settings and analyses as gate_seeds.sh, at p_repeat 0.5 and 0.997 with
# seeds 0-2, then the K = 1 control (seeds 0-2, seed 0 first). Then the shared swap sets
# and the per-class planning audit. Finished runs and checkpoints are skipped;
# rerun to resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
runs=()
for job in {0,1,2}:{0.5,0.997}:4 0:{0.5,0.997}:1 {1,2}:{0.5,0.997}:1; do
  IFS=: read -r s r k <<< "$job"
  name=ice_cnn_r${r}_b0.5_K${k}_n1000_wd0.1
  [ $s = 0 ] || name=${name}_s$s
  run=runs/$name
  log=logs/$name.log
  runs+=("$run")
  [ -f $run/done.json ] || python -m wm_grokking.train --data data/ice/ice_r${r}_b0.5 --model cnn \
    --history $k --n-train 1000 --wd 0.1 --steps 20000 --eval-start 100 --evals-per-decade 30 \
    --ckpts-per-decade 15 --seed $s --data-seed $s --out $run --quiet --resume >> $log 2>&1 \
    || { echo "training failed: $run"; exit 1; }
  python -m wm_grokking.analyze $run --planning 50 --no-internals >> $log 2>&1 \
    || { echo "planning failed: $run"; exit 1; }
  echo "$(date +%H:%M) done $run"
done
python -m wm_grokking.common_swap "${runs[@]}" --sets data/ice/ice_r0.5_b0.5 data/ice/ice_r0.997_b0.5 \
  > logs/common_swap_ice.log 2>&1 || { echo "common swap failed"; exit 1; }
for run in "${runs[@]}"; do
  case $run in *_K1_*) continue;; esac
  python -m wm_grokking.plan_diag $run --planning 50 >> logs/plan_diag_ice.log 2>&1 \
    || { echo "plan_diag failed: $run"; exit 1; }
done
echo "ice done"
