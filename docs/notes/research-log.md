# Author A research log

Newest entries at the bottom. Times are IST. Each entry: what ran, the result, and any decision with its reason.

## 16 Dec 2026

- **Audit** (before pulling): the repo had one commit; `wm_grokking/data/` was missing because `.gitignore`'s `data/` matched it. Fixed `.gitignore`, wrote the first crunch plan (`501ee46`, pushed to main before the PR-only rule).
- **Decisions taken with Jay:** data package rebuild (superseded, see below); fit metric on habitual steps (superseded: the paper uses "blind held-out" instead, which avoids the same problem); compute = laptop CPU + cloud Claude Code sessions; standard WMs = Dreamer V2 only (Param).
- **Pulled main `c3b8447` (PR #1, Param):** the original data package, habit runs, path-history planning, a full paper draft. **Deadline is 8 Jan 2027 AoE** (icwm.cc, checked today), not 22 Dec. Dropped my data-package rebuild (kept outside the repo); Param's original is canonical and matches his runs.
- **Compliance issue found:** ICWM is single-blind and says "Authors should not anonymize", but `icwm.sty` is in its anonymous default and the code link is a TODO. Raised in PR #2 for Param (paper owner).
- **Tests on CPU (Windows, Python 3.13, torch 2.16 CPU):** full suite on main, 125 passed, 7 skipped (torchwm-only), 7.5 min.
- **Data regenerated** with `gen_habit_data.sh` settings: `data/habit/push_r0.5_b0.5` (460 s). Repeat/blocked shares match the paper's macros (44% / 11% at 0.5; 78% / 11% at 0.997), so the data is consistent with Param's runs.
- **Plan rewritten** for 8 Jan → PR #2.
- **E1 collector (`--bump-mode turn`)** → PR #3. Repeat mode byte-identical (fingerprint test). Blocked share for turn bumps at p_bump 0.5 is only 5–8%. **Decision:** p_bump 1.0 at p_repeat 0.5 and 0.75 at 0.997 to match the paper's ~11%; otherwise more blocked data alone could explain faster learning. Caveat: turn bumps break the habit, so repeats drop (78% → ~67% at 0.997).
- **CPU benchmark** (i5-12500H, 4P+8E cores; data generators running at the same time, so somewhat pessimistic): gate CNN (w128 L4 K4, batch 256) trains at 3.8 / 2.1 / 1.7 s per step with 2 / 4 / 8 threads; inference ~3 ms per state. A 20k-step run is ~10 h on CPU against ~25 min on the 3050, and planning (50 levels × ~35 checkpoints, twice) costs far more. **Decision:** the CPU only runs E1 seed 0 to 8k steps (the 1k–3k and 3k–8k windows answer E1), with planning deferred; the full E1–E3 matrix (28 runs, ~12 GPU-hours) goes to Param via `runq --device cuda` (PR #5). Cloud sessions not used for training tonight: they're also CPU, and multi-hour jobs in an ephemeral container are risky.
- **Turn data generated and checked** (training split): r0.5 turn p_bump 1.0 → blocked 10.1% (paper data 10.9%), repeats 33.6% (44.5%); r0.997 turn p_bump 0.75 → blocked 10.7% (10.5%), repeats 67.3% (78.3%). Blocked moves that repeat the previous move: 0% (turn) vs 100% (paper data). Clean manipulation; the repeat-share drop is the caveat.
- **`runq`** (PR #4): CPU/GPU job queue; `--device`, train-only jobs. **E1 launched 23:08** as a detached process (PID 37796), 2 jobs × 6 threads, from the `jay/e1-runs` worktree: `gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1_8k` and `gate_cnn_r0.997_b0.75turn_K4_n1000_wd0.1_8k`. Expected done in about 5 h. **Decision:** the CPU repeat-bump control is deferred; it's only needed if the turn effect is small enough that CPU fp32 vs GPU bf16 could explain it.
- **E1 prediction (written before results):** if the paper's explanation holds, blocked swaps on the shared sets over steps 1k–3k rise from 59% (r0.997, repeat) / 84% (r0.5, repeat) toward the K=1 level (97–98%), and the r0.997 < r0.5 ordering disappears. If they stay at ~59%/84%, the explanation is wrong and §4.2 should say so.
- **Single-blind fix** → PR #6 (D6). Adds `\@anonymousfalse` after `\usepackage{icwm}`, which shows authors and keeps line numbers. The code link now points at the repo. Author names are still a `\todo`. Two open items for Jay and Param: the repo is **PRIVATE** and must be public before submitting, and the PDF build is unverified because there's no LaTeX on this laptop.
- **E1 swap sets are comparable to the paper's.** `common_swap` drops test layouts seen in the training data of the runs it is given. All four datasets share the same 2498 training wall layouts, and all 256 `test_new` episodes of both shared sets are kept with either training data. So scoring the E1 runs alone gives the same swap episodes as the paper.
- **`axis_results`** (PR #5): summarises the E1–E3 runs that `paper_results` skips. It reports switch, peak habit, blind held-out accuracy, and blocked swaps and planning in the paper's windows, all as mean [min, max] over seeds. Train-only runs get a row with the planning columns empty.
- **Run outputs in git** → PR #7 (`sync_results`, plan Task 3). `paper_results --runs results/runs` now works from the copied json/jsonl files. A test checks that the summaries are identical to those from the full run folder.
- **200-level planning pass** → PR #8 (`analyze --tag p200 --plan-only --steps lo:hi`, plan Task 4). The 50-level set is exactly the first 50 of the 200 levels (checked). Reason: at 50 levels the SE is ±5–7 points, which is larger than the 82% vs 84% gap between settings.
- **E1 timing:** training runs at ~2.5 s/step with two jobs × 6 threads, and each eval costs ~3.5 min on CPU. Most of that goes on the ~57 evals at 30 per decade. Expected finish is **~08:00 17 Dec**, not 04:00. **Decision:** keep the paper's eval density, because the switch step (543 vs 772 in the paper) needs it. A detached `scripts/e1_score.ps1` (PID 25752) waits for the queue, then runs `common_swap` with the shared sets and `axis_results`. Output goes to `logs/e1_score.out` and `results/axes/axes.md` in the e1 worktree.

## 17 Dec 2026

- **01:25 E1 interim** (step 894; CPU, fp32, seed 0; turn-bump data). These numbers come from the runs' own evals on their own data, so they are not the shared swap sets.
  - **r0.997, turn bumps:** the habit phase is there.
    - Habit rate peaks at 93% around steps 450–490.
    - Held-out accuracy reaches 81% while moving swaps are still at 0, at step 527.
    - Moving swaps hold ≥95% from step ~769.
    - The paper's r0.997 repeat-bump numbers are switch 772, peak habit 78%, blind held-out 74%.
  - **r0.5, turn bumps:** no habit phase (peak 23% for one eval, at step 390), and moving swaps hold ≥95% from step ~527. The paper's p=0.5 numbers are 543 and 12%.
  - **Reading:** the switch step and the habit phase don't depend on whether bumps repeat, and the CPU/fp32 runs land on the GPU numbers. This partly answers the CPU-vs-GPU check under Review Focus, but it is one seed only.
  - The blocked-swap question, which is what E1 is for, needs `common_swap`. That happens after training finishes (~08:00).
- **03:30 E1 answer (preliminary).** I ran `common_swap` on the shared sets for checkpoints at steps 1122–2778. That is every checkpoint in the 1k–3k window, scored on scratch copies so training wasn't touched. Each figure is the mean over the two sets: seed 0, CPU.

  | Data, K=4 | Blocked swaps 1k–3k | Paper, repeat bumps | Paper, K=1 |
  |---|---|---|---|
  | p=0.5, turn bumps | **86%** (range 70–97% across checkpoints) | 84% | 97% |
  | p=0.997, turn bumps | **92%** (85–97%) | 59% | 98% |

  - **Reading:**
    - The strong-habit deficit is nearly gone (59% → 92%), and the ordering by habit strength disappears; strong is now at or above weak. So the repeat-only bumps explain *why strong habits delay blocked moves*.
    - The weak-habit level barely moves (84% → 86%), and both stay below K=1 (97–98%). A smaller delay from past frames remains that the repeat-bump story does not explain.
    - This is the "partly holds" case: §4.2 should present the habit-strength ordering as explained and the residual K=4 vs K=1 gap as open. That means variant A for the ordering and variant B's wording for the residual (`docs/notes/e1-text-draft.md`).
  - **Caveats:** one seed, CPU fp32, and a noisy curve (p=0.5 dips to 70% at step 1765). The GPU seeds 0–2 in PR #5's queue are what the paper should use. The 3k–8k window and the full table come after training ends (~08:00, `scripts/e1_score.ps1`).

## 18 Dec 2026

- **Cloud session on `main` `a811667`** (laptop offline). The full 8k E1 table and the `e1_score` output are only in the laptop's `jay/e1-runs` worktree; they were never pushed. No GPU E1 runs (`*turn*`) are in `results/runs`, and PR #5 has no reply to the request for the GPU queue.
- **Repeat-bump reference with seed ranges** (`axis_results` on `results/runs`, GPU, 3 seeds): blocked swaps 1k–3k at K=4 are 84% [79, 88] at p=0.5 and 59% [42, 71] at p=0.997; K=1 is 97% and 98%. The CPU turn result for p=0.997 (92%) is above the whole range; p=0.5 (86%) is inside it. The LR schedule is warmup then constant, so the 8k CPU runs and the 20k GPU runs share the same 1k–3k schedule.
- **Next runs** written up in `docs/notes/e1-next-runs.md`; §4.2 draft gets a Variant C for the "partly holds" case.
- **CPU control started** (Review Focus, deferred on 16 Dec): `runs/gate_cnn_r0.997_b0.5_K4_n1000_wd0.1_cpu3k`, repeat-bump data regenerated with the gate settings, K=4, seed 0, fp32, 3k steps, 4 evals/decade (fewer than the gate's 30, to fit a cloud session) and 15 ckpts/decade. Training runs at ~2.5 s/step on 4 cores. `common_swap` on the 1k–3k checkpoints follows. **Decision rule:** inside 42–71% means the 59% → 92% jump comes from the data, not from CPU fp32 vs GPU bf16.
- **CPU control result** (`results/runs/gate_cnn_r0.997_b0.5_K4_n1000_wd0.1_3k`; cloud CPU, fp32, seed 0, repeat bumps, p=0.997). Training ran at ~1.0 s/step on 4 cores (50 min for 3k steps, evals included). `common_swap` on the shared sets, every checkpoint in steps 1066–3000 (8 checkpoints; the file in `results/runs` scores all 24 checkpoints, 100–3000): blocked swaps **41%** over 1k–3k (per checkpoint 19, 32, 30, 49, 17, 75, 68, 67%).
  - That is just under the lowest GPU seed (42%; range 42–71%, mean 59%), and far below the CPU turn-bump run (92%). The rule set before the run said "inside 42–71%"; I count 41% as passing because the rule was there to catch a CPU run that scores higher, and this one scores lower. Peak habit 74% and blind held-out 73% are close to the GPU runs (78%, 74%), though measured with only 4 evals per decade.
  - Trained as `runs/..._cpu3k` and renamed `_3k` when synced; `config.json` records the old name in `out` (made relative, `runs/..._cpu3k`, like Param's runs). The ~2.5 s/step in the start note was while data generation shared the cores.
  - **Reading:** CPU fp32 does not raise blocked swaps, so the 59% → 92% jump at p=0.997 comes from the turn-bump data, not from the platform. The Review Focus check for blocked swaps is done for this setting; the switch step isn't checked here (4 evals/decade).
  - The `_3k` suffix keeps the run out of `paper_results` (its name pattern ends at `wd0.1` or `_sN`) and marks it short in `axis_results`; `numbers.tex` and `table.tex` from `results/runs` are unchanged.
- **Turn-data K=1 controls on CPU** (`results/runs/gate_cnn_r0.5_b1.0turn_K1_n1000_wd0.1_3k`, `..._r0.997_b0.75turn_K1_...`; cloud CPU, fp32, seed 0, 3k steps, 4 evals/decade, 15 ckpts/decade, both runs side by side at 2 threads each, ~2 h). Run because Variant A vs C needs a K=1 reference on the same data, and Param's GPU queue hasn't started. `common_swap` on the shared sets, all 24 checkpoints. Blocked swaps 1k–3k (`axis_results`): **91%** at p=0.5 and **95%** at p=0.997 (per checkpoint 88–98% and 85–98%).
  - Against these, the CPU turn K=4 runs (86% and 92%) are 5 and 3 points below K=1. Against the repeat-data K=1 (97%, 98%) the gaps looked like 11 and 6. So the gap that Variant C calls "a smaller delay from past frames" is small, about the size of the checkpoint-to-checkpoint noise in one seed.
  - **Reading:** the CPU seed now sits between C and A. Only the GPU seeds can tell them apart; the rule stays as written (A needs the turn K=4 range to reach the turn K=1 level). If GPU seeds land like this, the §4.2 text should compare with the turn-data K=1 numbers, not the repeat-data ones.
  - Kept out of the paper macros by the `_3k` suffix; `axes.tex` macros and `paper_results` outputs unchanged.
- **GPU E1 runs scored and synced** (Param's RTX 3050, bf16, 20k steps, gate settings; trained 17 Dec 15:00–18:00 from `jobs/gpu_e1_e3.jsonl` rows 1–7). `common_swap` on the shared sets (`push_r0.5_b0.5`, `push_r0.997_b0.5`, 256 of 256 episodes kept), 36 checkpoints per run, then `sync_results` and `axis_results --runs results/runs`. Blocked swaps over 1k–3k, K=4, 3 seeds:
  - p=0.5 turn: **82% [76, 89]** (repeat bumps: 84% [79, 88]).
  - p=0.997 turn: **89% [85, 94]** (repeat bumps: 59% [42, 71]).
  - Turn K=1, p=0.5, seed 0: **96%**. Turn K=1 at p=0.997 (row 8) stopped at step 11,774 and is not synced; it needs `runq` to resume it. Until then the p=0.997 K=1 reference is the repeat-data 98% [97, 98].
  - Other columns: the p=0.997 turn switch is later (967 [716, 1414] vs 772) and the peak habit is higher (93% vs 78%). Planning solves far fewer levels on turn data at every window (e.g. 1k–3k: 20% and 18% vs 45% and 68%).
  - **Against the go/no-go rule** (`e1-next-runs.md`): p=0.997 is above 71% and overlaps the p=0.5 range, and neither K=4 range reaches the K=1 level (96%; 97–98%). That is the **Variant C** case, the same as the CPU seed. The switch `\Eonetrue` stays off until the 20 Dec check.

## 19 Dec 2026

- **E1 last control and E2/E3 scored and synced** (Param's RTX 3050, `jobs/gpu_e1_e3.jsonl` rows 8–28, finished 19 Dec 00:18; `common_swap` on the shared sets at 00:23, then `sync_results` and `axis_results --runs results/runs`). Mean [min, max] over seeds; blocked swaps over 1k–3k, planning (50 levels) over 8k–20k:
  - **E1 turn K=1, p=0.997, seed 0:** blocked 1k–3k **92%** (turn K=4: 89% [85, 94]). Both turn K=4 settings stay below their turn K=1 controls (82 vs 96, 89 vs 92): still **Variant C**.
  - **E2 weight decay** (3 seeds). Switch at p=0.5 / 0.997: wd 0 → 556 / 717, wd 0.1 → 543 / 772, wd 1.0 → 543 / 735; peak habit at p=0.997 is 78–79% for all three. Blocked 1k–3k: wd 0 → 81 / 49, wd 0.1 → 84 / 59, wd 1.0 → 77 / 62 (ranges overlap at wd 1.0: 69–83 vs 47–75). wd 1.0 lowers blocked 8k–20k to 85% at both strengths and planning 8k–20k at p=0.5 to 59% [53, 69] (wd 0.1: 84%).
  - **E3 data size** (2 seeds). Switch at p=0.997: n=300 → 744, n=4000 → 744 (n=1000: 772); peak habit 77–79%. Blocked 1k–3k at p=0.5 / 0.997: n=300 → 85 / 54, n=4000 → 87 / 44. Planning 8k–20k: n=300 → 59 / 65, n=4000 → 85 / **96**.
  - **Reading:** neither weight decay nor data size moves the habit phase or removes the blocked-move delay under strong habits. Held-out accuracy stays ≥95% from steps 592–743 in every setting, while planning over 8k–20k ranges from 59% to 96%. So held-out accuracy does not predict planning across these axes either.
- **Overnight crash:** the laptop shut down uncleanly at ~01:54 (Kernel-Power 41 at the 09:49 reboot, no events in between), 3 minutes into the second Dreamer run. AC sleep was set to 30 min; set to never. Queue restarted 18:45 from the Dreamer stage, with E4 cut to the K=4 runs.

## 20 Dec 2026

- **D5 DreamerV3 world model done** (simulusion `CategoricalRSSM`, 12m size, LaProp lr 3e-4, 20k steps, batch 64 × 16 frames, K=4 observe context; p ∈ {0.5, 0.997} × wd ∈ {0, 1.0}, seed 0). Two overnight crashes (19 Dec ~01:54 and ~22:20, unclean shutdowns, both during Dreamer runs; GPU at 86–87 °C with thermal slowdown) and one host-RAM OOM (19:25); every run resumed from `last.pt`, none restarted from scratch except a 248-step stub. Queue now restarts at logon (`wm-grokking-queue` task, `runs/queue_v5.sh`).
  - **New levels: total failure.** Exact-grid accuracy on held-out episodes on new layouts is 0% at every checkpoint of every run (cell accuracy 90–93%), and 0% of moving and blocked swaps are right on the shared swap sets. Unlike the CNN, this world model does not generalise across layouts at this data size, so the shared-set swap probe cannot separate the settings.
  - **Training levels: the habit pattern, still present at step 20,000.** Final swap probe on training layouts, p=0.5 vs p=0.997: moving swaps 92% vs 65% (wd 0) and 84% vs 53% (wd 1.0); habit rate 1–2% vs 19–20%; blocked swaps 39% vs 18% (wd 0) and 33% vs 10% (wd 1.0). Exact-grid accuracy on the training layouts is 96% (wd 0) and 81–86% (wd 1.0), on held-out episodes of seen layouts 59–69%.
  - **Reading:** a standard pixel world model shows the same two effects as the CNN (habit instead of action, blocked moves late and worse with strong habits), on the levels it can model at all, and much more slowly: at 20k steps the strong-habit models still follow the habit on a fifth of swaps. Weight decay 1.0 does not help.
- **E4: 200-level planning re-score done** (`analyze --planning 200 --tag p200 --plan-only --steps 700:20001`, the 9 gate runs with K=4, 23 checkpoints each, ~1 min per checkpoint, finished ~14:15). `paper_results` now reads `analysis_p200.jsonl` into `\…PlanTwoHundred{Early,Mid,Late}` and `\PlanTwoHundredMaxDiff`; the 50-level numbers stay the main ones (the K=1 controls and path-history planning were scored on 50).
  - Mean over seeds, 50 → 200 levels: steps 1k–3k, p=0.5 / 0.9 / 0.997: 45 → 49, 61 → 64, 68 → 70; steps 8k–20k: 84 → 83, 82 → 80, 80 → 81. No run's window mean moves by more than 5 points (largest: p=0.5 seed 0, 1k–3k, 48 → 53).
  - **Reading:** 50 levels was enough; "higher with stronger habits" early in training still holds. §4.3 gets one sentence and Limitations notes the re-score.
- **E5: dense evaluations done** (`jobs/gpu_e5.jsonl`, seed 0, steps 300–1500, 100 evals per decade, 71 evals per run, no planning; finished 14:32). Moving swaps ≥95% from step **533** at p=0.5 and **753** at p=0.997 (20 evals per decade, seed 0: 570 and 772); the gap between evaluations at the switch is 12 and 18 steps. Peak habit 15% at step 395 and **80% at step 509** (sparse: 18% at 421, 78% at 454). Held-out exact grid ≥95% from step 884 and 735.
  - **Reading:** the sparse switch steps are within ~40 steps of the dense ones, so the habit-phase numbers in §4.1 stand. Kept out of `paper_results` by the `_dense` suffix; no paper text yet.
- Queue (`runs/queue_v5.sh`) logged ALL DONE at 14:32 and removed the `wm-grokking-queue` logon task.
- **E1 go/no-go: Variant C** (decided 20 Dec). `\Eonetrue` in `paper/main.tex`; the paragraph now compares the turn K=4 runs (82%, 89%) with the turn-data K=1 controls (96%, 92%) instead of the repeat-data ones. Abstract and contributions say the extra delay under strong habits comes from bumps that repeat the previous move.
- **E5 note in §4.1:** `paper_results.write_dense` writes `\Dense{Weak,Strong}{Switch,PeakHabit,PeakHabitStep}` and `\DenseSwitchShiftMax` (37 steps, from the `_dense` runs against seed 0 at the usual rate). **DreamerV3 sentence** added to the abstract and the contributions list.

## 21 Dec 2026

- **Research-gap survey** (five notes in `research_notes/World model grokking research gaps/`, outside the repo; summary and ranking in `docs/notes/research-directions.md`). Every theme the paper touches now has 2026 work: action-blind models (CoCo 2608.04653, Dueling 2608.06706, 2611.24840), walking through walls (NoPeBench 2611.27963), and prediction error vs planning (2609.32322, 2610.19375, 2607.10362, 2611.28919). Almost all of it scores finished checkpoints and treats collector bias as something to fix. **Decision:** stop claiming "held-out accuracy does not predict planning" as new; claim the training-time view and errors by transition class instead (PR #22).
- **H1 from the survey** (`training_dynamics_rare_transitions.md`, Sec. 3), a candidate cause of the residual K=4 vs K=1 blocked-move gap (Variant C). The collector bumps only when the heading move is blocked (`can_bump ... prev not in moving`), and the swap probe keeps blocked swaps only where the heading move is free. A K=4 model can use "heading blocked" as a cue that is perfect in training and absent in the probe; a K=1 model cannot see the heading.
- **Overnight plan** (`docs/superpowers/plans/2026-12-21-overnight-diagnostics.md`): eight tasks, one branch and PR each off `main` `272cba7`. Task 4 (H1 diagnostics) and Task 8 (side bumps, the causal test) were added after the training-dynamics note arrived. **Decision:** implementers do not launch jobs longer than about 15 min; they list the commands, because background processes may die with the session.
- **Local K sweep started** ~23:50 in `wm-grokking-compute`: `gate_cnn_r0.5_b1.0turn_K2_n1000_wd0.1_3k` and `..._K8_...`, CPU, 3k steps. No checkpoints yet at the time of the Task 4 report.

## 22 Dec 2026

- **PR #22, related work and framing** (`jay/paper-related-work`, opened 02:09). Twelve 2026 papers added to `refs.bib`, each checked against the arXiv API: 2608.04653, 2608.06706, 2611.24840, 2611.27963, 2611.24778, 2609.32322, 2610.19375, 2607.10362, 2611.28919, 2611.27124, 2609.09210, 2609.16697. A new related-work paragraph "Prediction error and planning". The contributions bullet now says we follow the known gap between accuracy and planning over training, and that rare transitions learned late, such as blocked moves, are a likely cause. Sec. 4.3 is retitled "Planning lags held-out accuracy". One sentence in Measurements says why the swap probe is interventional and counterfactual at once. A task review fixed three overclaims (Singh, DRPE, our transition-class wording).
- **Paper build:** Tectonic 0.17 works from the scratchpad. `main` at `272cba7` is 16 pages, with the main text ending on page 6. With PR #22, #23 or #24 the main text ends on page 7, within the nine-page limit.
- **PR #23, which training-time measure tracks planning** (`jay/measure-planning`, opened 03:23). This needed no new compute: `measure_planning` joins planning with 12 measures over 36 CNN K=4 runs and 703 checkpoints from step 1000. Only finished, fully analysed runs count.
  - Held-out accuracy is ≥98% at 696 of 703 checkpoints, where planning ranges from 4% to 100%. Spearman ρ is 0.58 pooled and 0.64 within runs, driven by differences above 98%.
  - Shared blocked swaps: 0.62 within runs, 0.20 pooled.
  - Training step alone gives 0.50 within runs, so most within-run agreement is shared progress over training.
  - **Reading:** no measure is a usable stand-in for planning. The paper's "What to measure" paragraph now says counterfactual swaps measure whether the model reads the action, which a planner needs. They no longer claim to measure "what a planner needs". This slightly weakens the swaps-as-planning-proxy reading.
- **PR #24, planning with the exact rule made wrong on one class** (`jay/false-path`, opened 03:26). The error is a deterministic hash of (state, action, seed), at rate q. The run uses 200 paper levels with training walls excluded, 3 seeds, and q from 0 to 1. Success in %:

  | kind | q = 0.1 | q = 0.3 | q = 1 |
  |---|---|---|---|
  | walk through walls | 96 | 91 | 74 |
  | push through walls | 100 | 98 | 94 |
  | stall pushes | 78 | 42 | 0 |
  | stall any move | 70 | 19 | 0 |

  - Mean targeted queries M: 163 (walls), 14 (pushes into walls), 45 (pushes), 831 (any move).
  - (1−q)^M is a valid lower bound but loose: the largest gap is 92 points (through walls), and the best-fit scale is 0.002.
  - Through walls at q = 0.1, by plan length: 98% on 101 short levels and 95% on 99 long ones.
  - **Reading:** wrongly permissive errors on blocked moves are cheap. BFS returns the first shortest imagined plan, so a wall path only matters where it is as short as the real one. Errors that remove real moves are expensive.
  - This qualifies the survey's expectation for one kind of error: at the rates tested, permissive errors on wall-blocked moves are cheap, and errors that remove real moves are expensive. The appendix says so and leaves the no-bump models' failure to the per-class audit (Task 3).
  - Code review caught two bugs, now fixed and rerun: stale-result reuse, and a `push_blocked` edit that deleted boxes.
- **Task 3, per-transition-class planning audit** ([PR #26](https://github.com/ParamThakkar123/wm-grokking/pull/26), `jay/plan-diag`). *Preliminary.* `plan_diag` scores every BFS query against the exact rule by class (walk, push, wall-blocked, box-blocked, edge, invalid). It records the first wrong transition of failed plans and per-class exploit ratios, and replans with the true rule on one class at a time. One checkpoint so far: `gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1_8k` at step 1518, CPU, 50 levels, 564 s.
  - Planning is 16%. Plans were found for every level; 42 levels failed.
  - Query error by class: walk 0% (11,792 queries), push 3% (703), blocked_wall 62% (2,747, all permissive), blocked_box 97% (214, all permissive). There were 1,560 invalid-grid queries, and 45% of them were predicted to change.
  - Every failed plan first goes wrong on a blocked box move.
  - Fixing blocked moves (wall and box) restores 100%. Fixing pushes gives 12%, and fixing walks gives 16%.
  - **Reading:** at this checkpoint, blocked-move errors alone explain the planning failure. That is one checkpoint of one run.
  - On a hand-built through-wall model, the old `exploit_ratio` (0.13) hid the exploitation. The per-class `exploit_blocked_wall` (1.42) and `exploit_ratio_failed` (5.86) show it. Full suite on the first commit: 149 passed, 8 skipped.
  - Still running: more local checkpoints of the two 8k CPU runs are being scored. The results will go in a comment on #26. Reviews fixed the GPU job size, a misleading `exploit_ratio` (per-class ratios were added) and a crash on runs without `config.json`.
- **Task 4, what the blocked-move residual depends on** ([PR #25](https://github.com/ParamThakkar123/wm-grokking/pull/25), `jay/blocked-diag`). *Preliminary* (one seed). `blocked_diag` counts each blocked swap as correct, habit, through the obstacle, or other. It scores heading-blocked swaps, and it scores the same frame and move under counterfactual contexts: `still` (the frame repeated), `free` (the previous frame shows a free step arriving) and `bump` (real history, then the frame repeated after a blocked move). It also runs a geometry control (states with at least two blocked moves) and audits the data. `jobs/gpu_ksweep.jsonl` holds 18 jobs.
  - **Data audit (train split, 320,000 transitions each).** Blocked share: 10.9% (r0.5 repeat), 10.5% (r0.997 repeat), 10.1% (r0.5 turn), 10.7% (r0.997 turn). In all four, every blocked transition has the heading blocked. The blocked move repeats the previous move in 100% of cases for repeat data and 0% for turn data. So H1's premise holds.
  - **Scoring of the two turn-data K=4 CPU runs** at steps 1122 / 2053 / 3758, first shared set:
    - r0.5: blocked swaps 82 / 88 / 96% with the real context and 2 / 8 / 41% with a still context. Heading-blocked swaps are 78 / 90 / 94% (real) and 36 / 79 / 92% (still).
    - r0.997: blocked 82 / 95 / 94% (real) and 8 / 30 / 29% (still). Heading-blocked 81 / 90 / 79% (real) and 52 / 73 / 50% (still).
    - Errors are "other", never the habit, and through the obstacle at about 1% or less. Moving swaps with a still context stay at 100% (control).
  - With a real or `free` context, blocked swaps score 0.8–0.98 late in training. With no motion in the frames they score 0.1–0.4. Moving swaps stay at 1.00 in every context. The geometry control tracks ordinary blocked accuracy, and K=2, 4 and 8 (local 3k runs) are similar.
  - **Rescored last checkpoints with the fixed `bump` context** (set push_r0.5_b0.5):

    | run | step | blocked | still | free | bump | hb | hb bump |
    |---|---|---|---|---|---|---|---|
    | r0.5 turn K2 (3k) | 3000 | 0.98 | 0.33 | 0.90 | 0.33 | 0.96 | 0.90 |
    | r0.5 turn K8 (3k) | 3000 | 0.94 | 0.36 | 0.85 | 0.22 | 0.93 | 0.79 |
    | r0.5 turn K4 (8k run) | 3758 | 0.96 | 0.41 | 0.82 | 0.26 | 0.94 | 0.82 |
    | r0.997 turn K4 (8k run) | 3758 | 0.94 | 0.29 | 0.80 | 0.22 | 0.79 | 0.36 |

    After a bump, ordinary blocked swaps (heading free) fall to 0.22–0.33, the same as `still` or below. Heading-blocked swaps after a bump stay higher in three of four runs. In the turn data the policy always moves after a bump.
  - **Reading (after review):** this fits a learned motion prior ("with no motion in the frames, or after a bump, the agent moves") rather than a rule read from the walls. It does not yet separate that prior from H1's "heading blocked, so nothing happens".
    - The first reading, "blocked accuracy depends on the heading", overclaimed: the still context equals the episode-start context.
    - The K=1 vs K=4 comparison on heading-blocked swaps needs the K=1 checkpoints on the GPU machine.
    - No swap opposite to the previous move is blocked in this data, so the reverse/turn split is empty.
    - Code review also fixed the bump context (it was a first-step bump at K≥3) and a batch that stopped on one bad run.
- **Task 5, training-side fixes** ([PR #27](https://github.com/ParamThakkar123/wm-grokking/pull/27), `jay/interventions`). New flags `--action-dropout p` and `--relabel p` (a random action with targets from the exact rule, history kept real), plus `--guidance w` in `common_swap`. `jobs/gpu_fixes.jsonl` holds 12 jobs.
  - With the flags at 0, a 3-step check gives identical losses and weight hashes to the pre-change code.
  - Only 50-step smoke runs exist, where every swap metric is 0. They prove the plumbing and nothing more.
  - Guards added in review: dropout needs a CNN (the transformer embedding has no "none" slot), both flags need Push-world data, and the flag draws use their own generator. 11 tests pass.
  - Still running: the 3k CPU pilots on r0.997_b0.5 are queued on the laptop behind other runs. Their results will go in a comment on #27. No result yet.
- **Task 8, side bumps** ([PR #28](https://github.com/ParamThakkar123/wm-grokking/pull/28), `jay/side-bumps`). `--bump-mode side` also bumps when the heading is free, without changing the heading. The heading then resumes with probability p_repeat. Repeat and turn data stay byte-identical. Generated data (2,500 train layouts × 4 episodes):
  - `push_r0.5_b0.26_side`: blocked share 10.55%, heading-blocked share of blocked moves 0.257.
  - `push_r0.997_b0.19_side`: 11.00%, 0.247. The target was 0.3–0.7, missed with a single `p_bump`. About 75% of blocked moves have the heading free, which is what the test needs.
  - **Confound found in review:** at p_repeat 0.997, leaving a free heading is a bump 97.4% of the time, so a K=4 model can pass blocked swaps from action history. At 0.5 the rate is 0.216, near the base rate. **Decision:** r0.5 is the primary H1 test. At 0.997, read K=4 − K=1 together with moving swaps.
  - Effective repeat over moving steps (all / heading free), against turn data: r0.5 is 0.374 / 0.502 vs 0.424 / 0.502, and r0.997 is 0.752 / 0.996 vs 0.860 / 0.996. Side data weakens the habit overall, but not on free-heading steps.
  - Still running: the r0.5 K4/K1 CPU pair (`jobs/side_cpu.jsonl`) is training on the laptop. Its results will go in a comment on #28. `jobs/gpu_side.jsonl` (12 GPU jobs) is ready. Side runs are kept out of the paper's habit figure (tested).
- **Full test suite:** Task 1 (#23) 153 passed, 8 skipped on 77d4904; Task 2 (#24) 156 passed, 8 skipped on 1f6b53c; Task 3 (#26) 149 passed, 8 skipped. Later commits touch only each task's own module, and its tests pass. Not completed on Tasks 4, 5 and 8 (CPU load). The CPU was shared with training and scoring, so each run was stopped partway or was still running at report time. No failure was seen. Each task's own tests pass. Tasks 1 and 2 change no existing module. Task 5's default path is checked bit-identical. **Decision:** rerun `python -m pytest -q -x` on each branch when the machine is idle, before merging.
- **GPU jobs for Param** are listed in `docs/notes/research-directions.md`, with order and cost. The job files are on the PR branches (#25–#28), not on `main`. `gpu_side` comes first (r0.5 rows first), then `gpu_ksweep`, then `plan_diag_all.sh` after timing one checkpoint, then `gpu_fixes`.
