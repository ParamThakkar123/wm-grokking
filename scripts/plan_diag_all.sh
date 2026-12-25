#!/usr/bin/env bash
# Time one checkpoint on this machine first (python -m wm_grokking.plan_diag runs/<run>
# --steps <s>:<s+1> --tag timing): most of the time is Python BFS re-plans, not the GPU.
# Per-transition-class planning audit (wm_grokking/plan_diag.py) of every K = 4
# CNN run of the main data (the gate_cnn_*_K4_* runs in results/runs/), every
# EVERY-th checkpoint (default 3; EVERY=1 for all), 50 levels as in the paper.
# Appends to runs/<run>/plan_diag.jsonl and skips checkpoints already there:
# rerun to resume. A failed run is logged and the loop goes on. Then
# python -m wm_grokking.sync_results copies the rows to results/runs/.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
EVERY=${EVERY:-3}
failed=()
for name in $(ls results/runs | grep '^gate_cnn_.*_K4_'); do
  run=runs/$name
  [ -d $run/ckpt ] || { echo "no checkpoints: $run"; continue; }
  if ! python -m wm_grokking.plan_diag $run --planning 50 --every $EVERY >> logs/plan_diag_$name.log 2>&1; then
    echo "$(date +%H:%M) plan_diag failed: $run (see logs/plan_diag_$name.log)"
    failed+=("$name")
    continue
  fi
  echo "$(date +%H:%M) done $run"
done
[ ${#failed[@]} -eq 0 ] || echo "failed: ${failed[*]}"
