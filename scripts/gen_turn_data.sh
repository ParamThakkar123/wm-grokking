#!/usr/bin/env bash
# E1 data: the habit collector with turn bumps (bump_mode=turn): when the
# previous move has just become blocked, walk into a different blocked move
# instead of repeating it. p_bump is set so the blocked share matches the
# repeat-bump data (~11%): 1.0 at p_repeat 0.5 (10.1%) and 0.75 at 0.997 (10.7%).
# Then the E1-E3 queue: python -m wm_grokking.runq jobs/gpu_e1_e3.jsonl --device cuda
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for spec in 0.5:1.0 0.997:0.75; do
  IFS=: read -r r b <<< "$spec"
  out=data/habit/push_r${r}_b${b}_turn
  [ -f $out/manifest.json ] && { echo "$out exists"; continue; }
  python -m wm_grokking.data.generate --env pushworld --policy habit --p-repeat $r --p-bump $b \
    --bump-mode turn --n-train-layouts 2500 --seqs-per-layout 4 --out $out --overwrite \
    > logs/gen_habit_r${r}_b${b}_turn.log 2>&1 || { echo "generation failed: $out"; exit 1; }
  echo "wrote $out"
done
