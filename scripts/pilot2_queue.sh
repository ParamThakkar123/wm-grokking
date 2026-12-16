#!/usr/bin/env bash
# Step 0, second round (no-go adjustments from plan_v2): sharper habit, frames
# only, less data, transformer. Waits for the first round's last control, runs
# one job at a time, and skips anything already finished (rerun to resume).
cd "$(dirname "$0")/.." || exit 1
LAST=runs/pilot_habit_cnn_r0.5_K1_n1000_wd0.1/done.json
while [ ! -f "$LAST" ]; do sleep 60; done

if [ ! -f data/habit/push_r0.997/manifest.json ]; then
  rm -rf data/habit/push_r0.997
  python -m wm_grokking.data.generate --env pushworld --policy habit --p-repeat 0.997 \
    --n-train-layouts 2500 --seqs-per-layout 4 --out data/habit/push_r0.997 \
    > logs/gen_habit_r0.997.log 2>&1 || { echo "gen r0.997 failed"; exit 1; }
fi

run() {  # name data model n history [extra args...]
  local name=$1 data=$2 model=$3 n=$4 k=$5; shift 5
  [ -f runs/$name/done.json ] && { echo "$name already done"; return; }
  local resume=""; [ -f runs/$name/last.pt ] && resume="--resume"
  python -m wm_grokking.train --data data/habit/$data --model $model --history $k \
    --n-train $n --wd 0.1 --steps 50000 --out runs/$name --quiet $resume "$@" >> logs/$name.log 2>&1
  local rc=$?
  # only for a fresh run: never delete a run that already has a checkpoint
  if [ $rc -ne 0 ] && [ "$model" = transformer ] && [ ! -f runs/$name/last.pt ] && grep -q "out of memory" logs/$name.log; then
    echo "$name OOM at batch 256, retrying with batch 64"
    rm -rf runs/$name
    python -m wm_grokking.train --data data/habit/$data --model $model --history $k \
      --n-train $n --wd 0.1 --steps 50000 --out runs/$name --quiet --batch 64 --eval-batch 64 "$@" \
      >> logs/$name.log 2>&1
    rc=$?
  fi
  echo "$name exit $rc"
}

# A: sharper habit, frames only (what a pixel world model sees)
run pilot2_cnn_r0.997_K4fo_n1000_wd0.1 push_r0.997 cnn 1000 4
# B: less data, frames only
run pilot2_cnn_r0.97_K4fo_n300_wd0.1 push_r0.97 cnn 300 4
# C: transformer, same setting as the first-round main arm
run pilot2_tf_r0.97_K4pa_n1000_wd0.1 push_r0.97 transformer 1000 4 --past-actions
# D: transformer, the sharpest setting: sharper habit, frames only, less data
run pilot2_tf_r0.997_K4fo_n300_wd0.1 push_r0.997 transformer 300 4
