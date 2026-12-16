#!/usr/bin/env bash
# Runs added for the ICWM submission, after gate_seeds.sh:
# 1. Seeds 1 and 2 of the K = 1 control (one frame) at p_repeat 0.5 and 0.997.
# 2. A transformer (frames only, K = 4) on the data with blocked moves, at
#    p_repeat 0.5 and 0.997, seeds 0-2. It learns more slowly than the CNN (see the
#    pilot in the appendix), so it trains for 50k steps.
# Then the shared swaps on all of them, and planning with path history on the
# transformers. Finished runs are skipped. Rerun to resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
runs=()
for job in cnn:1:0.5:1:20000 cnn:2:0.5:1:20000 cnn:1:0.997:1:20000 cnn:2:0.997:1:20000 \
           transformer:0:0.5:4:50000 transformer:0:0.997:4:50000 \
           transformer:1:0.5:4:50000 transformer:1:0.997:4:50000 \
           transformer:2:0.5:4:50000 transformer:2:0.997:4:50000; do
  IFS=: read -r m s r k steps <<< "$job"
  if [ $m = cnn ]; then name=gate_cnn_r${r}_b0.5_K${k}_n1000_wd0.1; else name=gate_tf_r${r}_b0.5_K${k}_n1000_wd0.1; fi
  [ $s = 0 ] || name=${name}_s$s
  run=runs/$name
  ckpts=15; [ $m = cnn ] || ckpts=8  # fewer planning checkpoints for the slower transformer
  log=logs/$name.log
  runs+=("$run")
  [ -f $run/done.json ] || python -m wm_grokking.train --data data/habit/push_r${r}_b0.5 --model $m \
    --history $k --n-train 1000 --wd 0.1 --steps $steps --eval-start 100 --evals-per-decade 30 \
    --ckpts-per-decade $ckpts --seed $s --data-seed $s --out $run --quiet --resume >> $log 2>&1 \
    || { echo "training failed: $run"; exit 1; }
  # Skip planning when every checkpoint already has it (a restart would redo it all).
  n_ck=$(ls $run/ckpt | wc -l); n_an=$(cat $run/analysis.jsonl 2>/dev/null | wc -l)
  [ "$n_ck" = "$n_an" ] || python -m wm_grokking.analyze $run --planning 50 --no-internals >> $log 2>&1 \
    || { echo "planning failed: $run"; exit 1; }
  echo "$(date +%H:%M) done $run"
done
python -m wm_grokking.common_swap "${runs[@]}" --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5 \
  > logs/common_swap_extra.log 2>&1 || { echo "common swap failed"; exit 1; }
echo "$(date +%H:%M) common swap done"
for run in runs/gate_tf_r*_b0.5_K4_n1000_wd0.1*; do
  python -m wm_grokking.plan_history $run >> logs/plan_history_extra.log 2>&1 \
    || { echo "path history failed: $run"; exit 1; }
done
echo "$(date +%H:%M) all done"
