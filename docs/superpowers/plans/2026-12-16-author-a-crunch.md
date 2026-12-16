# Author A crunch plan, 16–22 Dec 2026 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Pull before starting; push after every task (cloud sessions continue from GitHub).

**Goal:** Produce Author A's results for "Do World Models Learn Habits Before Actions?" (ICWM 2027, deadline 22 Dec AoE, internal 20 Dec): habit pilot, reduced p × weight-decay sweep with K=1 control, planning-vs-switch, and one mechanism probe. Numbers freeze 19 Dec 23:59 IST.

**Architecture:** Existing `wm_grokking` pipeline: `data.generate` (habit policy) → `train.py` (CNN/transformer, history K, swap probe logged per eval) → `summarize.py` (switch/fit steps, phase diagram) → `analyze.py` (planning, internals per checkpoint). Runs are CPU-only on Jay's side; run metrics (not checkpoints) are committed under `results/runs/` so cloud sessions and Author B can read them.

**Tech Stack:** Python 3.13, numpy, gymnasium, PyTorch (CPU wheel), matplotlib, pytest. Project venv `.venv`.

**Spec:** `docs/plan_v2.md` (core question, Step 0–5), plan PDF v2 (13 Nov) as summarised in the 16 Dec session; this file supersedes their dates.

## Audit (16 Dec 2026)

| Item | State |
|---|---|
| Git | One commit on GitHub (`6a165c6`, 15 Nov, by Param). No branches, PRs, or later work pushed. |
| **`wm_grokking/data/`** | **Missing everywhere on GitHub.** `.gitignore` had `data/`, which also matched the package. `generate.py` (LifeSpec, PushSpec incl. `policy="habit"`, `p_repeat`, SplitSizes, build/write_splits, hashes), `dataset.py` (EnvInfo, Split, load_split/info, read_manifest, transitions, cache), `episode_io.py`. Every train/eval/test module imports it, so **nothing runs**. Fixed `.gitignore` to root-anchored patterns. |
| Runs / results | None in the repo (`runs/` is ignored). Step 0 pilot status unknown — only on Param's machine if anywhere. |
| Habit pieces | Swap probe (`eval/metrics.py: make_swap_set, swap_probe`), K-frame history + past actions (models, `train.py --history --past-actions`) present and tested. |
| Gaps for the habit study | `summarize.py` has no switch step (only the old grok step); `sweep.py` has no habit/p_repeat/K groups; `eval/planning.py` and `eval/internals.py` ignore history (no K>1 planning, no prev- vs current-action probe). |
| Paper | `paper/main.tex` is the old "Do World Models Grok Physics?" skeleton; every results section is `\todo`. No `refs.bib`. |
| Env (Jay's laptop) | 16 logical cores, 16 GB RAM, no GPU. `.venv` with CPU torch. |
| Standard WMs | IRIS 0.10 steps/s on the 3050 (≈5.8 days / 50k) — infeasible. Dreamer V2 ≈6 steps/s (≈2.3 h / 50k) — feasible. DreamerV3 untested at length. LeWM not integrated. |

## Decisions (recommended defaults; Jay/Param can override)

1. **D1 data package:** Param pushes `wm_grokking/data/` today (it exists only on his machine). If it is not on GitHub by 17 Dec 10:00 IST, Jay's side rebuilds it from the test suite's interface (Task 1b). Ask Param also for any Step 0 run folders (`runs/…/metrics.jsonl`, `config.json`).
2. **D2 CPU model tier:** CNN (width 64, 4 layers) is the main CPU model. Transformer is reduced (width 64, 2 layers, batch 64) and only for the pilot + 1 sweep slice, unless Param's GPU takes the transformer slice.
3. **D3 Standard WMs (Param):** Dreamer V2 only, on habit data p ∈ {0.5, 0.99}, default vs wd 1.0. Drop IRIS default, DreamerV3, LeWM. IRIS only as reduced config if time remains.
4. **D4 Go/no-go:** 17 Dec 22:00 IST from the pilot. If no lag at 0.97, try 0.99/0.997 and frames-only (no past actions) on 18 Dec morning; if still none by 18 Dec 14:00, switch to the fallback framing ("habit audit": world models trained on habitual data follow habits; switch only with ≥X intervention), same sweep, different story.
5. **D5 Fit definition (measurement bug in the plan):** under the momentum policy a fraction ≈(1−p) of steps are turns, predictable only from the action. A pure habit model's in-distribution accuracy is capped near p (0.97 at p=0.97), so "fit = in-dist ≥ 0.99" cannot precede action reading and the lag is undetectable by construction at p ≤ 0.99. Recommended: fit step = `test_new/habitual/grid_acc` (steps with a_t = a_{t-1}) stays ≥ 0.99; also log `test_new/turn/grid_acc` (a_t ≠ a_{t-1}) as a second switch signal. Added to Task 3b **before any run starts**.
6. **D6 Paper title/framing:** change `main.tex` title to the habits framing now (Param owns text; Jay supplies numbers/figures by 19 Dec).

## Global Constraints

- Env: Push-world 10×10 only (Life dropped: no natural habit).
- Metrics definitions: switch step = first eval from which `test_new/swap/swap_acc` stays ≥ 0.95; fit step = first eval from which in-distribution accuracy on habitual steps (`test_new/habitual/grid_acc`, D5) stays ≥ 0.99 — the plan's whole-split `test_new/grid_acc` is kept as `fit_step_all`; delay = switch / fit.
- Every run: `--steps 20000` CPU default (extend only runs still mid-transition), evals ≥ 10/decade, `--resume`.
- Commits in Jay's git identity only; no Claude attribution in commits/PRs.
- `results/runs/<run>/` holds `config.json`, `metrics.jsonl`, `done.json`, `analysis.jsonl` only — never `*.pt`.

## Compute budget (CPU, measured in Task 2; estimates until then)

| Config | est. s/step | 20k steps |
|---|---|---|
| CNN w64 L4, K=4, batch 256, 4 threads | ~0.15 | ~50 min + eval |
| Transformer w64 L2, K=4 (401 tokens), batch 64, 4 threads | ~0.6 | ~3.5 h |

Laptop: 4 concurrent runs × 4 threads ≈ 4 CNN runs/hour → ~60–70 CNN runs over 17–19 Dec nights included. Cloud CPU sessions add shards (`sweep --shard i/k`), push results on completion.

## Experiment matrix (all Push-world, n = 1000 train episodes unless noted)

| Group | Model | p_repeat | wd | K / past | n | seeds | runs |
|---|---|---|---|---|---|---|---|
| pilot (Step 0) | CNN | 0.97, 0.5 | 0.1 | K4+acts; and 0.97 K1 | 1k | 1 | 3 |
| pilot-tf | TF small | same as above | 0.1 | same | 1k | 1 | 3 (Param GPU or CPU) |
| habit (Fig 2) | CNN | 0.5, 0.9, 0.97, 0.99, 0.997 | 0, 0.1, 1.0 | K4+acts | 1k | 2 | 30 |
| habit_k1 (control) | CNN | 0.97, 0.99 | 0, 0.1, 1.0 | K1 | 1k | 2 | 12 |
| habit_frames | CNN | 0.99 | 0.1, 1.0 | K4 frames only | 1k | 2 | 4 |
| habit_data | CNN | 0.99 | 0.1 | K4+acts | 300, 4000 | 2 | 4 |
| planning (Fig 3) | — | analyse 4 runs: p 0.5/0.99 × wd 0.1/1.0 | | | | | 0 new |
| mechanism (Fig 4) | — | prev- vs current-action probe on the same 4 runs | | | | | 0 new |

Datasets: `data/habit/p{0.5,0.9,0.97,0.99,0.997}` (4000 train episodes each, so n ≤ 4000 is nested).

## Day-by-day (IST)

| Day | Jay (Author A) | Needs from Param (Author B) |
|---|---|---|
| **Wed 16** | Audit; `.gitignore` fix; venv; this plan; Tasks 3–4 (switch step, habit sweep groups) coded against the interface; CPU benchmark of models. Push. | Push `wm_grokking/data/` + any Step 0 runs. |
| **Thu 17** | Task 1 (data package in, all tests green); generate 5 habit datasets; Task 2 benchmark; launch pilot (3 CNN) + reduced TF pilot; Task 5 (results sync). Evening: go/no-go (D4). Overnight: `habit` group shard 0/2 on laptop, shard 1/2 on cloud. | Dreamer V2 on p 0.5 / 0.99 data (2.3 h each). Rewrite intro/related work for habits framing. |
| **Fri 18** | Remaining sweep (`habit_k1`, `habit_frames`, `habit_data`); Task 6 (history-aware planning); Task 7 (action probe). Overnight: planning + probes over checkpoints of the 4 chosen runs. | Dreamer V2 wd 1.0 runs; score swap probe across checkpoints. Setup section. |
| **Sat 19** | Task 8 figures (Fig 1 curves, Fig 2 phase p × wd, Fig 3 planning vs switch, Fig 4 probes) + `results/summary.csv`. **Freeze numbers 23:59.** Write results paragraphs (numbers + one-line claims) for Param. | Integrate Fig 5 (Dreamer). Draft all sections. |
| **Sun 20** | Read the full draft, check every number against `summary.csv`, limitations; release-ready README. **Internal submission.** | Abstract, OpenReview form, refs.bib. |
| **Mon 21** | Buffer: reruns of anything broken; code release tag. Submit to OpenReview. | arXiv package. |
| **Tue 22** | Deadline buffer only. | — |

## Review Focus

- Swap set empty or tiny at p=0.5 (few a_t == a_{t-1} steps) → `swap_acc` NaN must not crash summary; report `n` per run.
- Runs that never reach fit/switch within 20k steps → phase `no_fit` / `habit_only`, plotted as censored (≥20k), not dropped.
- A K=1 model can't follow history: its `habit_rate` is the chance that the habit move equals a model guess — compare to the 0.5 control, not to 0.
- Resumed runs must not duplicate metric rows (train.py truncates; sync must copy after truncation).
- Planning with K>1 starts with padded history (`none` actions) — the habit cannot bias step 1; report success with a fixed warm-start history too.

---

### Task 1: Restore `wm_grokking/data/`

**Files:** Create `wm_grokking/data/{__init__,generate,dataset,episode_io}.py` (from Param — preferred) ; Modify `.gitignore` (done).

**Interfaces (Produces, as the tests use them):** `G.PushSpec(policy=, p_repeat=, probe_per_config=)` with `.rollout(layouts, rng) -> (r, ok)`, `.sample_layouts(rng, n)`, `.encode`, `.holdout_enc`, `.transition`, `.rewards`, `.extra_obs`, `.name`; `G.LifeSpec`; `G.SplitSizes(...)`; `G.build_splits(spec, sizes, seed)`; `G.write_splits(spec, splits, out)`; `G.SPLITS`; `G.grid_hash`, `G.seq_hash`; `G.spec_from_manifest(manifest)`; `dataset.EnvInfo` (name, height, width, n_values, n_actions, n_cells, wrap, pad_value, has_heads), `Split(name, states, actions, rewards, solved, layouts, files)` with `.take`, `len`; `env_info`, `load_info`, `load_split(dir, split, limit=None)`, `read_manifest`, `transitions`, `_cache_path`, `_load_files`; `episode_io.load_arrays`.

- [ ] **Step 1:** `git pull`; confirm `wm_grokking/data/*.py` exist and are tracked (`git ls-files wm_grokking/data`).
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest -q` → Expected: all pass (torchwm tests skipped).
- [ ] **Step 3 (only if Param's copy is unavailable by 17 Dec 10:00 — Task 1b):** rebuild the modules to the interface above, test-first using the existing `tests/test_splits.py`, `test_pushworld.py`, `test_habits.py`, `test_measures.py`; same verification as Step 2.
- [ ] **Step 4:** Commit `wm_grokking/data` + `.gitignore`: "Track wm_grokking/data (was hidden by unanchored data/ ignore)"; push.

### Task 2: CPU benchmark and parallel runner

**Files:** Modify `wm_grokking/train.py` (add `--threads N` → `torch.set_num_threads`); Modify `wm_grokking/sweep.py` (add `--jobs J`: run J commands concurrently, each `--threads T`); Test: `tests/test_sweep.py`.

- [ ] **Step 1:** Test `test_sweep_jobs_parallel_skips_done`: with a fake command list of 3 runs, one having `done.json`, `--jobs 2` runs exactly 2 and both finish.
- [ ] **Step 2:** Run it → FAIL; implement with `concurrent.futures.ThreadPoolExecutor` around `subprocess.run`; run → PASS.
- [ ] **Step 3:** Benchmark 300 steps for CNN K4 and TF-small K4 at threads 2/4/8; record s/step in this plan's Compute budget table.
- [ ] **Step 4:** Commit, push.

### Task 3: Switch step and habit phases in `summarize.py`

**Files:** Modify `wm_grokking/summarize.py`; Test: `tests/test_analysis.py`.

**Produces:** `summarise_run(...)` rows gain `p_repeat`, `history`, `past_actions`, `fit_step` (on `test_new/grid_acc` ≥ 0.99), `train_fit_step` (old definition), `switch_step` (`test_new/swap/swap_acc` ≥ 0.95, stable), `delay = switch_step / fit_step`, `final_swap_acc`, `final_habit_rate`, `swap_n`, `phase ∈ {no_fit, habit_only, late_switch, immediate}` (late if delay ≥ `--delay-x`, default 3).

- [ ] **Step 1:** Tests with synthetic `metrics.jsonl`: (a) fit at 100, switch at 1000 → `phase == "late_switch"`, `delay == 10`; (b) swap never ≥ 0.95 → `habit_only`, `switch_step is None`; (c) swap NaN rows (`n == 0`) → treated as not ok, no exception; (d) switch ≤ 3 × fit → `immediate`.
- [ ] **Step 2:** Run → FAIL; implement; run → PASS.
- [ ] **Step 3:** Commit, push.

### Task 3b: Habitual / turn accuracies in `eval/metrics.py` (before any run)

**Files:** Modify `wm_grokking/eval/metrics.py` (`one_step` gains a step mask; `evaluate` logs `<split>/habitual/{grid_acc,n}` and `<split>/turn/{grid_acc,n}` for `test_same`, `test_new`, `train`); Test: `tests/test_habits.py`.

- [ ] **Step 1:** Tests on `habit_dir`: `habit_predictor` → `test_new/habitual/grid_acc == 1.0` and `test_new/turn/grid_acc < 0.5`; `exact_predictor` → both 1.0; step 0 of each episode counts as neither.
- [ ] **Step 2:** FAIL → implement → PASS. Commit, push.

### Task 4: Habit sweep groups

**Files:** Modify `wm_grokking/sweep.py`; Test: `tests/test_sweep.py`.

**Produces:** groups `pilot`, `habit`, `habit_k1`, `habit_frames`, `habit_data` exactly per the Experiment matrix; data dir `<data-dir>/p<p>`; run name `pushworld_{model}_p{p}_K{k}{a|f}_n{n}_wd{wd}_s{seed}`; `--envs` ignored for habit groups. CNN args `--width 64 --layers 4`; TF-small `--width 64 --layers 2 --heads 4 --batch 64`.

- [ ] **Step 1:** Test counts: `habit` 30, `habit_k1` 12, `habit_frames` 4, `habit_data` 4, `pilot` 3; names unique; `habit_frames` commands lack `--past-actions`, all K4 others have `--history 4 --past-actions`.
- [ ] **Step 2:** FAIL → implement → PASS. Commit, push.

### Task 5: Results sync for cloud hand-off

**Files:** Create `wm_grokking/sync_results.py`; Test: `tests/test_sync.py`.

**Produces:** `python -m wm_grokking.sync_results --runs runs --out results/runs` copies `config.json, metrics.jsonl, done.json, analysis.jsonl` per run (skips `*.pt`), idempotent.

- [ ] **Step 1:** Test: a fake run with `last.pt`, `ckpt/step_10.pt`, `metrics.jsonl` → only json/jsonl copied; second call no change.
- [ ] **Step 2:** FAIL → implement → PASS. Commit, push.

### Task 6: History-aware planning

**Files:** Modify `wm_grokking/eval/planning.py`, `wm_grokking/analyze.py`; Test: `tests/test_analysis.py`.

**Produces:** `bfs_plan(step, s0, max_depth, max_nodes, h: Hist | None = None, warm: tuple[np.ndarray, np.ndarray] | None = None)`: when `h.k > 1`, each frontier node carries its last K frames and K-1 actions; `step(frames (N,K,H,W), actions (N,), past (N,K-1)) -> (N,H,W)`; dedup key = current grid + last action. `analyze.py` reads `history/past_actions` from `config.json`.

- [ ] **Step 1:** Tests: exact rule with K=4 solves every level optimally; `habit_predictor` (repeats previous move whenever history has one) solves fewer than exact on the same set.
- [ ] **Step 2:** FAIL → implement → PASS. Commit, push.

### Task 7: Previous- vs current-action probe

**Files:** Modify `wm_grokking/eval/internals.py`, `analyze.py`; Test: `tests/test_analysis.py`.

**Produces:** `action_probes(model, frames, action, past) -> {"probe/cur_action/L{i}", "probe/prev_action/L{i}"}` balanced accuracy of ridge probes on mean-pooled features per layer, on swap-set items (where current ≠ previous), written into `analysis.jsonl`.

- [ ] **Step 1:** Test on synthetic features where feature = one-hot(cur) → cur ≈ 1.0, prev ≈ chance (0.25 ± 0.1).
- [ ] **Step 2:** FAIL → implement → PASS. Commit, push.

### Task 8: Habit figures

**Files:** Modify `wm_grokking/summarize.py`; Test: `tests/test_analysis.py` (smoke: files written).

**Produces:** `results/fig1_habit_curves.pdf` (test_new grid_acc, swap_acc, habit_rate, rule_acc vs step, log x, fit/switch lines; p 0.99 vs 0.5), `fig2_phase_p_wd.pdf` (heatmap of median delay, censored cells hatched; K1 control panel), `fig3_planning.pdf` (planning success vs step with switch line), `fig4_action_probe.pdf`, `results/summary.csv`. Follow the dataviz skill for colours.

- [ ] **Step 1:** Smoke test on 2 synthetic runs → 4 PDFs + csv exist.
- [ ] **Step 2:** FAIL → implement → PASS. Commit, push.
