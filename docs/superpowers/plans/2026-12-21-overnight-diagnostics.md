# Overnight diagnostics and fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the research-gap survey of 21 Dec into measured results the paper can use before 8 Jan: which training-time measure tracks planning, why planning fails (a model-free check and a per-transition-class audit), what the K=4 blocked-move residual is, and whether two training-side fixes remove the habit phase and the blocked-move lag.

**Architecture:** Each task is one PR off `main`, in its own worktree (`C:\Experimentation\wm-grokking-<task>`, `data/` is a junction to the main checkout's data). New analyses are standalone modules with a CLI that reads run folders and writes one JSON line per checkpoint, like `common_swap.py` and `plan_history.py`. Paper numbers go through macros written by a script, never typed.

**Tech Stack:** Python 3.13, numpy, torch 2.16 (CPU here; Param runs CUDA), pytest, matplotlib.

**Spec:** the research notes in `C:\Experimentation\research_notes\World model grokking research gaps\` (summarised in `docs/notes/research-directions.md`, Task 6) and `paper/main.tex`.

## Global Constraints

- Every number in the paper is a macro from `results/paper/*.tex` written by a script; add the script to `scripts/paper_update.sh`.
- Short, informative comments; no reasoning or chat in code.
- No AI attribution in commits or PR text (no Co-Authored-By, no "Generated with").
- Existing behaviour and outputs unchanged unless the task says so; the full suite (`python -m pytest -q`) passes.
- Planning levels are the paper's: `make_planning_set(n, seed=0, exclude_layouts=<train walls of the run's data>)`.
- New run names must not match `paper_results.NAME` or `axis_results`' patterns unless the run belongs in those tables.
- Python: `C:\Experimentation\wm-grokking\.venv\Scripts\python.exe`, run from the task's worktree.

## Review Focus

- Imagined grids that are not valid states (no agent, two agents) reach the classifier or the true rule: count them as class `invalid`, never crash.
- BFS hits the node cap or finds no plan: a failure row, not an exception; empty batches pass through every step wrapper.
- A run folder lacks `analysis.jsonl` or `common_swap.jsonl`, or its checkpoint steps are not evaluation steps (transformers): skip and list it, or use the nearest evaluation.
- New flags at their defaults (`--action-dropout 0`, `--relabel 0`, `guidance=1`) reproduce today's training and predictions exactly.
- Prediction caches are keyed on the full model input (still contexts only); a history-context call must not hit a still-context cache.

---

### Task 1: Which training-time measure tracks planning (no compute)

**Files:**
- Create: `wm_grokking/measure_planning.py`
- Test: `tests/test_measure_planning.py`
- Modify: `scripts/paper_update.sh`, `paper/main.tex` (section "What to measure": one short paragraph with the new macros)

**Interfaces:**
- Produces: `python -m wm_grokking.measure_planning --runs results/runs --out results/paper` writing `measures.tex` (macros prefixed `\Meas`), `table_measures.tex`, `results/measures/measures.json`.
- `join_run(run: Path) -> list[dict]`: one row per checkpoint in `analysis.jsonl` (and `analysis_p200.jsonl` when present, key `plan_success_p200`), with the measures below taken from the `metrics.jsonl` row at the same step or the nearest one, and the shared-set measures from `common_swap.jsonl` at the same step.
- Measures: `test_new/grid_acc` (held-out), `test_same/grid_acc`, `train/grid_acc`, `test_new/rollout_grid_acc@8`, `test_new/rollout_steps_correct`, `rule_probe/rule_exact`, `test_new/swap/moving_swap_acc`, `test_new/swap/blocked_acc`, shared moving and shared blocked (mean of the two sets, as `paper_results.blocked`), `-loss_cell`.
- Statistics per measure over CNN K=4 runs (all data variants, wd and n), checkpoints with step >= 1000: pooled Spearman rho with `plan_success`; median within-run Spearman; planning range (min, max) over checkpoints where the measure is >= 0.98 (accuracy-type measures only).

- [ ] Test `test_perfect_tracker`: two fake runs in `tmp_path` where `plan_success` equals shared blocked accuracy and held-out accuracy is constant 0.99; assert pooled rho for shared blocked == 1.0 and held-out rho is nan or 0, and the held-out planning range spans both runs' planning values.
- [ ] Test `test_nearest_eval_step`: a checkpoint at step 1127 with evaluations only at 1100 and 1150 takes the 1150 row (nearest by absolute difference; ties go to the earlier step).
- [ ] Test `test_missing_files_listed`: a run without `common_swap.jsonl` is skipped and named in the returned `skipped` list.
- [ ] Run, see them fail; implement; run, see them pass.
- [ ] Run the CLI on `results/runs`; commit the module, tests and outputs.
- [ ] Add the paragraph to "What to measure" (2-4 sentences, macros only) and the command to `scripts/paper_update.sh`; commit.

### Task 2: Planning with injected errors in the true rule (no learned model)

**Files:**
- Create: `wm_grokking/false_path.py`
- Test: `tests/test_false_path.py`
- Modify: `scripts/paper_update.sh`, `paper/main.tex` (one sentence in Sec. 4.3 and a short appendix with one figure)

**Interfaces:**
- `faulty_step(kind: str, q: float, seed: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]`: the exact rule, except that a transition of the targeted class is wrong when `u(s, a, seed) < q`, where `u` is a deterministic uniform from a hash (blake2b) of the state bytes, the action and the seed, so the same query always gets the same answer.
  - `through_wall`: blocked moves whose next cell is an on-grid wall; the agent moves into that cell (the wall is gone from the imagined grid). Off-grid and box-blocked moves stay correct.
  - `stall`: any move that changes the state is predicted as no change.
  - `stall_push`: pushes only are predicted as no change.
- `count_queries` wrapper: counts the targeted-class queries BFS makes per level.
- CLI `python -m wm_grokking.false_path --levels 200 --exclude-data data/habit/push_r0.5_b0.5 --q 0 0.001 0.003 0.01 0.03 0.1 0.3 1 --seeds 0 1 2 --workers 4 --out results/false_path` writes `rows.jsonl` (kind, q, seed, level, optimal, found, success, plan_len, n_targeted), then `results/paper/false_path.tex` macros and `fig_false_path` (success vs q, one line per kind; a second panel by optimal length 4-7 vs 8-12 for `through_wall`), plus the fit of mean success to the mean over levels of (1-q)^n_targeted.

- [ ] Test `test_q0_is_exact`: for every kind, `faulty_step(kind, 0.0, 0)` equals `P.transition` on random states and actions.
- [ ] Test `test_deterministic`: the same (state, action) gets the same answer across calls and batch orders; different seeds give different error sets at q=0.5.
- [ ] Test `test_through_wall_shape`: on a hand-built grid with a wall right of the agent, q=1 moves the agent into the wall cell and leaves every other cell unchanged; a box-blocked move stays blocked.
- [ ] Test `test_planning_breaks`: on the first 5 levels, q=1 `through_wall` lowers success below q=0 (which is 100%), and `n_targeted` > 0.
- [ ] Run, fail; implement; pass; commit.
- [ ] Run the full CLI in the background (log to `logs/false_path.out`); commit outputs, macros and figure.
- [ ] Paper: a sentence in Sec. 4.3 and an appendix "Planning with a rule that is wrong on a few blocked moves" (observation: BFS returns the shortest imagined plan, so a through-wall error that shortens it is chosen whenever it is queried before the true solution depth); macros only; commit.

### Task 3: Per-transition-class planning audit of trained models

**Files:**
- Create: `wm_grokking/eval/transitions.py`, `wm_grokking/eval/plan_diag.py`, `wm_grokking/plan_diag.py` (CLI), `scripts/plan_diag_all.sh` (GPU job for Param's K=4 runs)
- Test: `tests/test_plan_diag.py`

**Interfaces:**
- `transitions.CLASSES = ("walk", "push", "blocked_wall", "blocked_box", "invalid")`; `classify(s: (N,H,W) uint8, a: (N,)) -> (N,) int8` from `P.local_config` (wall or off-grid ahead -> blocked_wall; box ahead with no free cell behind -> blocked_box; grids without exactly one agent -> invalid).
- `plan_diag.CachedStep(predict_grid)`: callable `(s (N,H,W), a (N,)) -> (N,H,W)`, memoised on `(s.tobytes(), a)`; raises on 4-D input.
- `plan_diag.oracle_step(step, fix: set[str])`: the true rule for queries whose class is in `fix`, `step` otherwise.
- `plan_diag.audit(step, ps: PlanningSet, max_nodes=50_000) -> dict`: plans every level with `bfs_plan`, records every query; returns `plan_success`, per class `q_<class>/n`, `q_<class>/err`, `q_<class>/permissive` (truth unchanged, prediction changed), `q_<class>/restrictive` (truth changed, prediction unchanged), and for failed plans the class of the first wrong transition on the executed path (`fail_first/<class>` shares), and `exploit_ratio` = error rate on executed-plan transitions / error rate over all queries.
- `plan_diag.diagnose(step, ps, fixes=(("blocked_wall","blocked_box"), ("push",), ("walk",), ("blocked_wall","blocked_box","push"))) -> dict`: `audit` plus `plan_success_fix_<names>` per fix.
- CLI `python -m wm_grokking.plan_diag runs/<run> [--planning 50] [--steps lo:hi] [--every k] [--tag]` appends to `<run>/plan_diag[_<tag>].jsonl`, skipping done steps.

- [ ] Test `test_classify`: hand-built grids for each class, including off-grid ahead and a grid with no agent.
- [ ] Test `test_exact_model`: with the true rule, every fix gives 1.0 on 5 levels and every `err` is 0.
- [ ] Test `test_through_wall_model`: a step that walks through walls (from `false_path` semantics, re-implemented in the test) fails some levels; `q_blocked_wall/permissive` > 0, other classes' `err` == 0; the blocked fix restores 1.0.
- [ ] Test `test_cache`: a counting step sees each (state, action) once across two audits; 4-D input raises.
- [ ] Run, fail; implement; pass; commit.
- [ ] Run on the local E1 CPU runs at about 6 checkpoints each (500-8000); keep the output for the PR text and research log. Commit `scripts/plan_diag_all.sh`.

### Task 4: What the K=4 blocked-move residual is

**Files:**
- Create: `wm_grokking/blocked_diag.py`, `jobs/gpu_ksweep.jsonl`
- Test: `tests/test_blocked_diag.py`

**Interfaces:**
- Consumes: `M.make_swap_set`, `M.swap_probe` conventions, swap sets as in `common_swap.py` (same `--sets`, same layout filtering).
- `through(s, a) -> (H,W)`: the agent moved one cell in direction `a` if that cell is on the grid, overwriting it.
- Per checkpoint and set, over blocked swaps: `blocked_acc`, `blocked_habit` (prediction == habit effect), `blocked_through` (== `through`), `blocked_other`; the same four with a still context (every frame = the current frame, past actions = none); `blocked_acc_reverse` / `blocked_acc_turn` (swapped move opposite to / perpendicular to the previous move); `moving_acc_still` as a control.
- Hypothesis H1 (from the survey): the collector bumps only when the heading move (a_{t-1}) is blocked (`generate.py`, `can_bump ... prev not in moving`), while the probe keeps blocked swaps only where the heading move is free (`truth != habit`). A model that sees the heading can learn "heading blocked => nothing happens". Two measures test it:
  - `heading_blocked_swaps(split, spec, h, n_actions, seed=0, max_items=2048) -> SwapSet`: steps t >= 1 of `test_new` episodes where T(s_t, a_{t-1}) == s_t (heading blocked), with a swapped-in move a' != a_{t-1} that is also blocked (so the truth is "nothing changes"); real context. Scored as `hb_blocked_acc` (and its still-context twin). H1 predicts K=4 is near the K=1 level here and below it on the ordinary blocked swaps.
  - `audit_blocked(split) -> dict`: over a split's transitions, `blocked_share`, `blocked_heading_blocked` (share of blocked transitions whose heading move, a_{t-1}, is also blocked; t = 0 counts as heading unknown and is excluded), and `blocked_repeat` (share with a_t == a_{t-1}). CLI `--audit <data dirs>` prints it for the train split of each dataset and writes `results/blocked_audit.json`.
- CLI `python -m wm_grokking.blocked_diag runs/<a> ... --sets <weak> <strong>` writes `<run>/blocked_diag.jsonl`.
- `jobs/gpu_ksweep.jsonl`: K in {2, 8}, seeds 0-2, 20k steps, on `push_r0.5_b0.5`, `push_r0.997_b0.5`, `push_r0.5_b1.0_turn` (runq format as `jobs/gpu_e1_e3.jsonl`).

- [ ] Test `test_exact`: the true rule scores `blocked_acc` 1 in both contexts.
- [ ] Test `test_habit_and_through_predictors`: a predictor returning the habit effect scores `blocked_habit` 1; one returning `through` scores `blocked_through` 1; the four shares sum to 1.
- [ ] Test `test_still_context`: frames are the current frame repeated and past actions are `none`.
- [ ] Test `test_matches_common_swap`: `blocked_acc` (real context) equals `common_swap`'s `blocked_acc` for the same model and set.
- [ ] Test `test_heading_blocked_swaps`: on a hand-built episode where the agent walks right into a wall and then bumps, every returned swap has T(s, a_{t-1}) == s, a' != a_{t-1}, and truth == s.
- [ ] Test `test_audit`: on a hand-built split with known bumps, `blocked_heading_blocked` and `blocked_repeat` equal the hand counts; on `data/habit/push_r0.5_b1.0_turn` train, `blocked_heading_blocked` is 1.0 (the collector bumps only with the heading blocked).
- [ ] Run, fail; implement; pass; commit.
- [ ] Run on the local E1 runs and the local K=2 / K=8 runs (`C:\Experimentation\wm-grokking-compute\runs`); sync the K-sweep runs' small outputs with `sync_results`; commit.

### Task 5: Training-side fixes scored with swaps

**Files:**
- Modify: `wm_grokking/train.py` (flags), `wm_grokking/eval/metrics.py` (`model_predictor(..., guidance=1.0)`), `wm_grokking/common_swap.py` (`--guidance`, output `common_swap_g<w>.jsonl` when w != 1)
- Create: `jobs/gpu_fixes.jsonl`
- Test: `tests/test_fixes.py`

**Interfaces:**
- `--action-dropout p`: during training, each sample's current action becomes the "none" index (`n_actions`, zero action planes) with probability p.
- `--relabel q`: each sample, with probability q, gets a uniform random action a' and targets recomputed by the exact rule from its current frame (grid `T(s_t, a')`, reward `P.step_reward`, done `P.is_solved`); the history frames stay real. Push-world only.
- `model_predictor(model, device, batch=1024, autocast=False, guidance=1.0)`: with guidance w != 1, logits = l_none + w (l_a - l_none); w = 1 is today's code path.
- `jobs/gpu_fixes.jsonl`: p_repeat in {0.5, 0.997}, `push_r*_b0.5`, K=4, 20k steps, seeds 0-2, one job with `--action-dropout 0.2` and one with `--relabel 0.25` per setting; names `gate_cnn_r<p>_b0.5_K4_n1000_wd0.1_adrop0.2[_s<seed>]` / `..._relabel0.25[...]`.

- [ ] Test `test_defaults_unchanged`: with both flags 0 the first 3 training losses equal a run without the flags (same seed, CPU, 3 steps).
- [ ] Test `test_relabel_targets`: a relabelled batch's targets equal `P.transition` of its current frame under the new action, with reward and done to match.
- [ ] Test `test_dropout_none`: with p=1 every action passed to the model is `n_actions`.
- [ ] Test `test_guidance_one_identity`: predictions with guidance 1.0 equal today's; with w=2 they follow the formula on a stub model.
- [ ] Run, fail; implement; pass; commit.
- [ ] CPU pilots, 3k steps, `--evals-per-decade 10`, on `push_r0.997_b0.5`: one with `--action-dropout 0.2`, one with `--relabel 0.25`; then `common_swap` (and `--guidance 2` for the dropout run); compare with the synced GPU baseline. Commit `jobs/gpu_fixes.jsonl` and the pilots' small outputs.

### Task 8: Side bumps, the causal test of H1

**Files:**
- Modify: `wm_grokking/data/generate.py` (`bump_mode="side"`, CLI choice), `scripts/gen_turn_data.sh` or a new `scripts/gen_side_data.sh`
- Create: `jobs/gpu_side.jsonl`
- Test: `tests/test_habits.py` (add tests)

**Interfaces:**
- Consumes: Task 4's `audit_blocked` definition (re-implement the count in the test; no cross-branch import).
- `bump_mode="side"`: as "turn" when the heading move is blocked; in addition, when the heading move still moves the agent and some other allowed move is blocked, bump into one of those with probability `p_bump` without changing the heading (the next step resumes the heading under the usual p_repeat rule). So blocked moves occur with the heading free as well as blocked.
- Data: `data/habit/push_r0.997_b<p>_side` and `push_r0.5_b<p>_side`, with `p` chosen so the blocked share of train transitions is within 10.0-11.5% (the paper's data: 10.9% / 10.5%); record the share and `blocked_heading_blocked` (target: between 0.3 and 0.7).
- Runs (CPU, 3k steps, `--evals-per-decade 10`): K=4 and K=1 at p_repeat 0.997 on the side data, names `gate_cnn_r0.997_b<p>side_K<k>_n1000_wd0.1_3k`; then `common_swap` and `blocked_diag` on the shared sets.
- `jobs/gpu_side.jsonl`: K in {1, 4}, p_repeat in {0.5, 0.997}, seeds 0-2, 20k steps.

- [ ] Test `test_side_mode_bumps_with_heading_free`: on 50 rollouts with p_bump 1.0, some blocked transitions have the heading move free, and none happen right after another bump.
- [ ] Test `test_repeat_and_turn_unchanged`: the existing fingerprint tests still pass (byte-identical repeat and turn data).
- [ ] Run, fail; implement; pass; commit.
- [ ] Generate the side data (both p_repeat), check the shares, commit the script; start the two CPU runs via `runq`; score them when done; commit the small outputs and `jobs/gpu_side.jsonl`.

### Task 6: Research directions and log (docs)

**Files:**
- Create: `docs/notes/research-directions.md` (the survey's ranked gaps, what this plan implements, what is left for Param's GPU and for later papers), this plan
- Modify: `docs/notes/research-log.md` (entries for 21-22 Dec with every result), `docs/related_work_notes.md` (new papers, with reading status)

- [ ] Write after Tasks 1-5 have results; commit.

### Task 7: Paper related work and framing

**Files:**
- Modify: `paper/main.tex` (related work, introduction framing), `paper/refs.bib`

- [ ] Add the papers that now crowd the claims, each checked on its arXiv page (title, authors, id): CoCo 2608.04653, NoPeBench 2611.27963, Dueling World Models 2608.06706, 2611.24840, 2611.24778, 2609.32322, 2610.19375, 2607.10362, 2611.28919, 2611.27124, 2609.16697.
- [ ] Reframe the planning claim around the training-time view and transition classes; one sentence on why the swap probe is interventional here (deterministic, fully observed); keep within nine pages.
- [ ] Commit.
