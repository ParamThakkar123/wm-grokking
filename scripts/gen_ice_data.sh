#!/usr/bin/env bash
# Ice-world habit datasets (Section 4.7): weak and strong habit, the same
# collector settings and sizes as data/habit/push_r*_b0.5. Rerun to resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for r in 0.5 0.997; do
  out=data/ice/ice_r${r}_b0.5
  [ -f $out/manifest.json ] && { echo "$out exists"; continue; }
  python -m wm_grokking.data.generate --env iceworld --policy habit --p-repeat $r --p-bump 0.5 \
    --n-train-layouts 2500 --seqs-per-layout 4 --out $out --overwrite > logs/gen_ice_r${r}_b0.5.log 2>&1 \
    || { echo "generation failed: $out"; exit 1; }
  echo "wrote $out"
done
