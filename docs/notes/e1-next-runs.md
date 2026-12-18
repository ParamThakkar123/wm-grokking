# E1 next runs (18 Dec 2026)

Written from a cloud session on `main` at `a811667` (PRs 2–9 merged), while the laptop is offline.

## Where E1 stands

| Item | State on `main` |
|---|---|
| CPU E1, seed 0, steps 1k–3k (blocked swaps on the shared sets) | In the research log only (17 Dec 03:30): p=0.5 turn **86%**, p=0.997 turn **92%**. |
| CPU E1, full 8k table (3k–8k window, `results/axes`) | **Not on `main`.** `scripts/e1_score.ps1` wrote it to `results/axes/axes.md` in the laptop's `jay/e1-runs` worktree; it was never synced or pushed. |
| GPU E1 seeds 0–2 (`jobs/gpu_e1_e3.jsonl` rows 1–8) | **Not on `main`.** No `*turn*` run under `results/runs`; no reply on PR #5 to the request for the GPU queue. |
| Turn-data K=1 controls, CPU, seed 0, 3k steps (`results/runs/*turn_K1*_3k`) | p=0.5 **91%**, p=0.997 **95%** (18 Dec, cloud). |
| Repeat-bump reference (GPU, 3 seeds, from `results/runs` via `axis_results`) | p=0.5 K=4: 84% [79, 88]; p=0.997 K=4: 59% [42, 71]; K=1: 97% [96, 98] and 98% [97, 98]. |

The preliminary p=0.997 turn number (92%) is above the whole repeat-bump seed range (max 71%), and the p=0.5 number (86%) is inside its range. So the reading in the log holds against the seed spread, not just the mean: the habit-strength ordering goes away, and a gap to K=1 remains at both strengths (3–5 points against the CPU turn-data K=1 runs, 91% and 95%). It is still one CPU seed. A CPU repeat-bump control at p=0.997 (41%, see below) shows that fp32 on CPU does not inflate blocked swaps.

The LR schedule is warmup then constant (`train.py`), so stopping at 8k instead of 20k does not change the 1k–3k window.

## Next runs

### Param (RTX 3050, `runq --device cuda`), in this order

1. `bash scripts/gen_turn_data.sh`, then **rows 1–8** of `jobs/gpu_e1_e3.jsonl`: E1 turn K=4 × seeds 0–2 at p=0.5 and 0.997, and the turn K=1 controls. About 3.5 GPU-hours. These are the only E1 numbers the paper can use.
2. `python -m wm_grokking.common_swap <the 8 runs> --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5`, then `python -m wm_grokking.sync_results` and a PR with `results/runs/gate_cnn_*turn*`. With those in `main`, anyone can rebuild `axis_results` and pick the §4.2 variant.
3. Rows 9–28 (E2 weight decay, E3 data size). About 8.5 GPU-hours, can run overnight.
4. 200-level planning re-score on his existing checkpoints (`analyze --tag p200 --plan-only --steps lo:hi`, PR #8).

### Jay (CPU: laptop, and cloud sessions for short jobs)

1. **When the laptop is back on:** `python -m wm_grokking.sync_results` for the two `*_8k` runs and push `results/runs/gate_cnn_*turn*_8k` plus the `e1_score` output on a branch. `axis_results` keeps short CPU runs out of the paper macros, so this only makes the CPU table checkable.
2. **CPU control (Review Focus, deferred on 16 Dec):** gate setting r0.997 b0.5 repeat bumps, K=4, seed 0, fp32 on CPU, to 3k steps, then `common_swap` on the 1k–3k checkpoints. **Done 18 Dec:** 41% over 1k–3k, just under the lowest GPU seed (42%; GPU range 42–71%, mean 59%). CPU fp32 does not raise blocked swaps, so the 59% → 92% jump is the data, not CPU vs GPU. One seed, 8 checkpoints in the window. Outputs in `results/runs/gate_cnn_r0.997_b0.5_K4_n1000_wd0.1_3k`.
3. Turn K=1 on CPU. **Done 18 Dec** (cloud, seed 0, 3k steps): 91% at p=0.5 and 95% at p=0.997. The CPU turn K=4 runs (laptop, 8k steps) are 5 and 3 points below, so on one seed the leftover gap is small and C vs A is open until the GPU seeds land.
4. E5 (dense evaluations 300–1500, seed 0) stays "if time"; it is cheap on CPU only up to ~1.5k steps.

### Go/no-go on 20 Dec

- If the GPU turn seeds put p=0.997 above 71% and inside the p=0.5 range, with both still below K=1: write §4.2 with Variant C (`e1-text-draft.md`).
- If they also reach the K=1 level (turn K=4 ranges overlap the turn-data K=1 ranges from rows 1–8; the repeat-data 97–98% if those are missing): Variant A.
- If the GPU turn seeds keep p=0.997 inside 42–71%: Variant B, and the CPU turn result (92%) goes in the log as a seed or platform effect to explain (the CPU control makes a platform effect unlikely).
