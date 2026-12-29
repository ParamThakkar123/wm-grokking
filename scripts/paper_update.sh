#!/usr/bin/env bash
# After scripts/gate_seeds.sh (and gate_extra.sh): path-history planning for
# every K = 4 run in the paper, then all paper numbers, figures and the PDF.
# Safe to rerun: finished checkpoints are skipped. One process per run, so a
# low-memory failure loses at most one checkpoint.
cd "$(dirname "$0")/.." || exit 1
for run in runs/gate_cnn_r{0.5,0.9,0.997}_b0.5_K4_n1000_wd0.1{,_s1,_s2} runs/gate_tf_r*_b0.5_K4_n1000_wd0.1; do
  [ -f "$run/done.json" ] || continue
  python -m wm_grokking.plan_history "$run" || exit 1
done
python -m wm_grokking.appendix_results || exit 1
python -m wm_grokking.paper_results || exit 1
python -m wm_grokking.axis_results || exit 1
python -m wm_grokking.false_path --levels 200 --exclude-data data/habit/push_r0.5_b0.5 --out results/false_path || exit 1
python -m wm_grokking.overview_figure || exit 1
python -m wm_grokking.measure_planning || exit 1
python -m wm_grokking.compute_results || exit 1
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null && echo "paper built: paper/main.pdf"
