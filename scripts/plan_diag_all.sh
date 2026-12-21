#!/usr/bin/env bash
# Per-transition-class planning audit (wm_grokking/plan_diag.py) of every K = 4
# CNN run of the main data (the gate_cnn_*_K4_* runs in results/runs/), on all
# their checkpoints, 50 levels as in the paper. Appends to runs/<run>/plan_diag.jsonl
# and skips checkpoints already there: rerun to resume. Then
# python -m wm_grokking.sync_results copies the rows to results/runs/.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for name in $(ls results/runs | grep '^gate_cnn_.*_K4_'); do
  run=runs/$name
  [ -d $run/ckpt ] || { echo "no checkpoints: $run"; continue; }
  python -m wm_grokking.plan_diag $run --planning 50 >> logs/plan_diag_$name.log 2>&1 \
    || { echo "plan_diag failed: $run"; exit 1; }
  echo "$(date +%H:%M) done $run"
done
