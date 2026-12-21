#!/usr/bin/env bash
# H1 data: the habit collector with side bumps (bump_mode=side): turn bumps plus
# bumps into other blocked moves while the heading is free (the next step resumes the heading with probability
# p_repeat). p_bump is set so the
# blocked share matches the repeat-bump data (~11%): 0.26 at p_repeat 0.5 and
# 0.19 at 0.997. Then: python -m wm_grokking.runq jobs/side_cpu.jsonl
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for spec in 0.5:0.26 0.997:0.19; do
  IFS=: read -r r b <<< "$spec"
  out=data/habit/push_r${r}_b${b}_side
  [ -f $out/manifest.json ] && { echo "$out exists"; continue; }
  python -m wm_grokking.data.generate --env pushworld --policy habit --p-repeat $r --p-bump $b \
    --bump-mode side --n-train-layouts 2500 --seqs-per-layout 4 --out $out --overwrite \
    > logs/gen_habit_r${r}_b${b}_side.log 2>&1 || { echo "generation failed: $out"; exit 1; }
  echo "wrote $out"
done
