# Author A plan to the ICWM 2027 deadline (8 Jan 2027 AoE)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Checkbox steps. Fetch + pull `main` before starting; every piece of work on its own branch, pushed, with a PR into `main` (never push to `main`). Commits and PRs in Jay's name only.

**Goal:** Strengthen "Held-Out Accuracy Hides What World Models Ignore: Habits and Blocked Moves over Training" with Author A's experiments: test the paper's blocked-move explanation, add the weight-decay and data-size axes, and make the planning numbers less noisy. Freeze numbers on **3 Jan**, submit on **7 Jan**.

**Architecture:** Param's merged pipeline. `data.generate --policy habit --p-repeat r --p-bump 0.5` → `train.py` (CNN w128 L4, K=4, 20k steps, 30 evals/decade, 15 ckpts/decade) → `analyze --planning 50` and `plan_history` → `common_swap` (shared swap sets from the r0.5 and r0.997 data) → `paper_results` / `appendix_results` → `results/paper/*.tex` macros → `paper/main.tex`. Rebuild everything with `scripts/paper_update.sh`.

**Tech Stack:** Python 3.13, numpy, PyTorch CPU (`.venv`), Git Bash for `scripts/*.sh`, LaTeX (`latexmk`) for the paper.

**Spec:** `docs/plan_v2.md` (with the 8 Jan deadline), `paper/main.tex` (current draft), this file.

## State on 16 Dec (after pulling `c3b8447`)

| Item | State |
|---|---|
| Deadline | **8 Jan 2027 AoE**, checked on icwm.cc/call-for-papers on 16 Dec (Param found it on 8 Dec). 9 pages; refs and appendix excluded; single-blind, names included; OpenReview; the paper must be self-contained (reviewers need not read the appendix). |
| Data package | `wm_grokking/data/` is on `main` (Param's original, PR #1). The 16 Dec rebuild is discarded. |
| Done (Param, RTX 3050) | CNN K=4 at p_repeat 0.5 / 0.9 / 0.997 × 3 seeds; K=1 controls × 3 seeds; transformer K=4 at 0.5 / 0.997 (seeds 0–2 per the last commit); pilots without bumps (appendix A); path-history planning; shared swap sets; every paper number generated as macros. |
| Paper | Full draft: abstract, intro, related work, setup, results (habit phase, blocked moves, planning), what to measure, limitations, appendices A–C, checklist. Remaining `\todo`: author names, repository link. |
| Findings | (i) Habit phase is real but short: at p=0.997 held-out accuracy reaches 74% while ignoring the action; moving swaps stay ≥95% from step 772 vs 543 at p=0.5. (ii) Blocked swaps lag with K=4 (59% at p=0.997 vs 84% at 0.5 over steps 1k–3k), not with K=1 (97–98%). (iii) Planning lags held-out accuracy at every habit strength (6–18% solved when held-out first reaches 98%). |
| Gaps a reviewer will raise | (a) The blocked-move explanation is "plausible, not tested" (§4.2). (b) Only weight decay 0.1 and n=1000; the plan's "what controls the switch" axes (wd, data size) are missing. (c) Planning on 50 levels "varies by tens of points between neighbouring checkpoints". (d) No standard world model (IRIS/Dreamer/LeWM). (e) Switch steps sit on a 30-per-decade grid (615, 663, 715, 772): a 4-evaluation difference. |
| Compliance | `icwm.sty` is in its default anonymous mode and the code link is "anonymous repository link", but ICWM is single-blind and says **"Authors should not anonymize"**. Must be fixed before submission. |
| Run outputs | `runs/` and `data/` are gitignored; Param's run folders exist only on his laptop, so `paper_results` can't be rerun elsewhere. |

## Decisions

1. **D1 Mechanism experiment (recommended: yes, top priority).** New collector option `--bump-mode turn`: when the previous move has just become blocked, the bump uses a *different* blocked move instead of repeating the previous one. Same trigger and probability as `p_bump`, so the blocked share stays about the same. If the paper's explanation is right, K=4 blocked swaps over 1k–3k rise to the K=1 level (~97%) and the habit ordering disappears. Either result goes in §4.2 and turns "not tested" into a test.
2. **D2 What-controls axes.** Weight decay {0, 1.0} (0.1 exists) × p {0.5, 0.997} × 3 seeds, and data size n {300, 4000} (1000 exists) × p {0.5, 0.997} × 2 seeds. Recommended placement: one compact figure or table in §4, with detail in an appendix.
3. **D3 Shared run outputs.** Commit each run's small outputs (`config.json`, `metrics.jsonl`, `analysis*.jsonl`, `done.json`, the common-swap output) under `results/runs/<run>/`, never `*.pt`. Param pushes his existing runs the same way, so `paper_results` can be rebuilt by anyone.
4. **D4 Planning noise.** Re-score selected checkpoints (first held-out ≥98%, and the 1k–3k and 8k–20k windows) on 200 levels instead of 50. Whoever holds the checkpoints runs it; for Param's runs that is Param, or he shares `ckpt/` through a drive.
5. **D5 Standard world model (Param, decided 16 Dec):** Dreamer V2 only, world-model-only on the r0.5 and r0.997 bump data, default vs weight decay 1.0, swap probe across checkpoints. With the extra time this is feasible and closes gap (d).
6. **D6 Anonymity (Param, paper owner):** switch `icwm.sty` to the non-anonymous mode with names, and link the public GitHub repository.

## Compute (CPU; measured 16–17 Dec, Task 2)

Laptop: 16 logical cores, 16 GB. Cloud Claude Code sessions (CPU) take whole shards and push run outputs as PRs (`results/runs/…`). One run = training 20k steps + planning on 15 checkpoints/decade + path-history planning. Fill in after the benchmark:

| Config | s/step (threads) | run incl. planning | concurrent on laptop |
|---|---|---|---|
| CNN w128 L4 K4, batch 256 | 3.8 (2) / 2.1 (4) / 1.7 (8) | ~10 h train + far more for planning (inference ~3 ms/state) | 2 × 6 threads |

**Consequence (16 Dec):** the full E1–E3 matrix runs on Param's GPU (`jobs/gpu_e1_e3.jsonl`, `runq --device cuda`, ~12 GPU-hours, PR #5). The laptop runs E1 seed 0 to 8k steps without planning, plus analysis (common swaps, paper macros). Cloud sessions only for light jobs.

## Experiments (all Push-world, CNN w128 L4, K=4, 20k steps, n=1000, wd 0.1 unless noted; names as `gate_cnn_…` so paper_results finds them)

| ID | What | Data | Runs |
|---|---|---|---|
| E1 | Turn-bump collector (D1), K=4, seeds 0–2 | r0.5 / r0.997, `--bump-mode turn` | 6 |
| E1c | Turn-bump K=1 control, seed 0 | same | 2 |
| E2 | Weight decay 0 and 1.0, seeds 0–2 | r0.5_b0.5 / r0.997_b0.5 | 12 |
| E3 | Data size n=300 and 4000, seeds 0–1 | r0.5_b0.5 / r0.997_b0.5 | 8 |
| E4 | 200-level planning re-score (D4) | my runs; Param's on his side | 0 new |
| E5 (if time) | Dense evaluations 300–1500 (100 per decade) for the switch timing, seed 0 | r0.5 / r0.997 | 2 |

Total 28–30 CNN runs.

## Day by day (IST)

| Day | Jay (Author A) | Param (Author B) |
|---|---|---|
| **Wed 16 Dec** | Sync with main; tests on CPU; regenerate r0.5 / r0.997 data and check it matches the paper's data stats; plan (this file, PR). | Push run outputs (D3); confirm D1, D2, D6. |
| **Thu 17** | Task 1 (`--bump-mode turn`, PR); Task 2 (benchmark, `--threads`, parallel runner); generate turn-bump data; start E1 on the laptop. | Dreamer V2 set-up on bump data. |
| **Fri 18 – Sun 20** | E1 running; Task 3 (results sync, PR); E2 shards to cloud sessions. **20 Dec: E1 go/no-go**, then write the §4.2 paragraph. | Dreamer V2 runs. |
| **Mon 21 – Thu 24** | E2 done, E3 on laptop + cloud; Task 4 (planning re-score at 200 levels); common_swap and plan_history on all new runs. | Dreamer V2 scoring; anonymity fix (D6). |
| **25 – 27 Dec** | Light: queue E3/E5 leftovers, no new code. | — |
| **Mon 28 – Thu 31** | Task 5 (paper_results macros, figure and table for E1–E3); draft text for §4.2 and the new what-controls paragraph and appendix; PRs. | Integrate Dreamer V2 (Fig 5 / appendix), related-work pass. |
| **Fri 1 – Sun 3 Jan** | `scripts/paper_update.sh` end to end from `results/runs`; **freeze numbers 3 Jan 23:59**. | Full-draft read. |
| **Mon 4 – Wed 6** | Check every number against `results/paper/summary.json`, page count ≤ 9, checklist answers, README release notes; repository public. | Final text, abstract, OpenReview form; at least one author registered as a reviewer. |
| **Thu 7 Jan** | **Submit on OpenReview**; arXiv. | Same. |
| **Fri 8 Jan** | Buffer only (deadline AoE = 9 Jan ~17:30 IST). | — |

## Global Constraints

- Never push to `main`; one branch and one PR per task. No Claude attribution in commits or PRs.
- Every result number in the paper comes from `results/paper/*.tex` macros written by code; nothing typed by hand.
- New runs use exactly the gate settings: `--model cnn --history K --n-train 1000 --wd 0.1 --steps 20000 --eval-start 100 --evals-per-decade 30 --ckpts-per-decade 15 --seed s --data-seed s`, then `analyze --planning 50 --no-internals`, then `plan_history`.
- Data via `data.generate --policy habit --p-repeat r --p-bump 0.5 --n-train-layouts 2500 --seqs-per-layout 4` (seed 0).

## Review Focus

- Regenerated data must equal Param's: compare repeat and blocked shares with `\WeakRepeatShare` / `\StrongBlockedShare` etc. in `results/paper/numbers.tex`, and the manifest hashes once Param pushes his manifests.
- CPU runs vs GPU runs: Param trained with bf16 on CUDA, CPU runs fp32. Rerun one existing gate setting (r0.997 seed 0) on CPU and check that the switch and blocked numbers fall inside the seed ranges before mixing CPU and GPU runs in one table.
- Turn-bump: the blocked share must stay comparable to `--bump-mode repeat` at the same p; report both.
- With `--bump-mode turn` the bump breaks the repeat, so the measured repeat share drops slightly; report it.
- Windows: `scripts/*.sh` call `python`; run them from Git Bash with `.venv/Scripts` on PATH.

---

### Task 1: `--bump-mode turn` in the habit collector

**Files:** Modify `wm_grokking/data/generate.py` (`PushSpec.bump_mode: str = "repeat"`, CLI `--bump-mode {repeat,turn}`, round trip through the manifest); Test: `tests/test_habits.py`.

- [ ] **Step 1:** Tests: `test_turn_bumps_are_not_repeats`: with `policy="habit", p_repeat=0.997, p_bump=1.0, bump_mode="turn"`, every blocked step t ≥ 1 (state unchanged) has `a_t != a_{t-1}`, and the blocked share is > 0; `test_repeat_bump_unchanged`: `bump_mode="repeat"` gives byte-identical rollouts to the current default for a fixed seed (old data stays reproducible); `test_bump_mode_round_trips_through_manifest`.
- [ ] **Step 2:** Run `pytest tests/test_habits.py -q` → the 3 new tests FAIL.
- [ ] **Step 3:** Implement: on a triggered bump with `turn`, pick uniformly among allowed moves that are blocked (`allowed` and not `moving`) and differ from `prev`; if there are none, fall back to repeating `prev`. The trigger and the random draws are unchanged for `repeat`.
- [ ] **Step 4:** Tests PASS; whole suite PASS. Branch `jay/bump-mode-turn`, PR.

### Task 2: CPU benchmark and parallel runs

**Files:** Modify `wm_grokking/train.py` (`--threads N` → `torch.set_num_threads(N)`, default unchanged); Create `scripts/jay_queue.py` (runs a list of shell-free train/analyze/plan_history commands J at a time, skipping runs with `done.json`; cross-platform); Test: `tests/test_queue.py`.

- [ ] **Step 1:** Test: with 3 fake jobs (one already done), `--jobs 2` runs exactly 2 and returns 0; a failing job returns non-zero and is reported.
- [ ] **Step 2:** FAIL → implement → PASS.
- [ ] **Step 3:** Benchmark 500 steps of the gate CNN at threads 2/4/8 and fill in the Compute table. Rerun gate r0.997 seed 0 on CPU (Review Focus: CPU vs GPU).
- [ ] **Step 4:** PR `jay/cpu-runner`.

### Task 3: Run outputs in git (D3)

**Files:** Create `wm_grokking/sync_results.py`; Modify `wm_grokking/paper_results.py`, `appendix_results.py` to read `--runs` (default `runs`, falling back to `results/runs`); Test: `tests/test_sync.py`.

- [ ] **Step 1:** Test: a fake run folder with `last.pt`, `ckpt/step_10.pt`, `metrics.jsonl`, `analysis.jsonl`, `config.json` → only json/jsonl copied; a second call changes nothing; `paper_results` on the copied folder gives the same macros as on the original.
- [ ] **Step 2:** FAIL → implement → PASS. PR `jay/results-sync`.

### Task 4: 200-level planning re-score

**Files:** Modify `wm_grokking/analyze.py` (`--planning-levels-file` or `--tag` so a 200-level pass writes `analysis_p200.jsonl` beside the 50-level one, for chosen checkpoints only via `--steps-window lo:hi`); Test: `tests/test_analysis.py`.

- [ ] **Step 1:** Test: a second pass with `--planning 200 --tag p200` writes a separate file and doesn't redo finished checkpoints.
- [ ] **Step 2:** FAIL → implement → PASS. PR `jay/planning-200`.

### Task 5: Paper macros, figure and table for E1–E3

**Files:** Modify `wm_grokking/paper_results.py` (macros `TurnWeakBlockedEarly`, `TurnStrongBlockedEarly`, ranges, blocked/repeat shares; wd and n table), `paper/main.tex` (§4.2 paragraph, what-controls paragraph, appendix D) in coordination with Param; Test: extend `tests/test_analysis.py` smoke test.

- [ ] **Step 1:** Smoke test on synthetic runs: macros file contains the new names; table renders.
- [ ] **Step 2:** FAIL → implement → PASS; `scripts/paper_update.sh` builds the PDF. PR `jay/paper-e1-e3`.
