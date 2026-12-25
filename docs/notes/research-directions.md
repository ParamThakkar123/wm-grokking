# Research directions after the 21 Dec gap survey

Written 22 Dec 2026. Sources:
- The five survey notes of 21 Dec in `research_notes/World model grokking research gaps/` (kept outside the repo): `blogs_and_roadmaps.md`, `action_faithfulness_counterfactuals.md`, `prediction_vs_planning.md`, `data_collection_coverage.md`, `training_dynamics_rare_transitions.md`.
- The overnight plan `docs/superpowers/plans/2026-12-21-overnight-diagnostics.md`, its task reports, and PRs #22-#28.

Most 2026 papers below were read as abstracts or targeted full-text passages, not cover to cover; `docs/related_work_notes.md` gives the reading status of each. Results marked *preliminary* are from one seed on the local CPU (PRs #25-#28).

## What the survey found, in one paragraph

Every theme the paper touches is now named in 2026 work: models that ignore the action, failed or blocked actions, and held-out error that does not predict planning. Almost all of that work scores finished or released checkpoints, on robot or driving video without exact ground truth, and treats collector bias as something to fix rather than a dose to vary. Nobody names training dynamics as an open problem. So "held-out accuracy does not predict planning" and "world models ignore actions" cannot be claimed as new (PR #22 reframes both). What is still open, and cheap in push-world, is the time axis, the collector as a controlled variable, and errors scored by transition class.

## Ranked gaps

Ranked by fit to this paper, then by how little work exists. Each gap gives what it is, why it matters, who comes closest, and what would test it. Gap 1 is first because it is the paper's one open mechanism; gap 2 carries finding (iii) and is the better-supported so far.

### 1. Why blocked moves lag at K=4: a co-occurrence cue in the collector (H1)

- **What.** The collector bumps only when the move in the current heading is blocked (`can_bump ... prev not in moving` in `generate.py`, in both repeat and turn modes). The swap probe keeps a blocked swap only where the heading move is free. A model that sees the heading (K >= 2) can learn "heading blocked, so nothing happens", a cue that is perfectly predictive in training and absent in the probe. A K=1 model cannot see the heading. This is the survey's candidate explanation of the residual K=4 vs K=1 gap that the paper leaves open (Variant C: turn K=4 82% and 89% vs turn K=1 96% and 92%).
- **Why it matters.** It is the paper's one open mechanism. More widely, any agent's data ties "nothing happens" (collisions, failed grasps, blocked moves) to the contexts where the collector failed; a world model with history may then learn the failure only in those contexts, which is what a planner exploring new contexts breaks.
- **Closest.** Copycat and past-motion dropout in imitation (ChauffeurNet 1812.03079; keyframes 2106.06452); visual inertia in CoCo (2608.04653); driving forecasters use the action least where history determines it and leave history-consistent interventions open (2611.24840); AnyGoal (2610.26844) on expert state-action correlations in finished models. No paper manipulates such a co-occurrence and measures time to learn.
- **Test.** A data audit (share of blocked moves with the heading blocked); blocked swaps drawn where the heading is blocked; still-context scoring; an error taxonomy (habit / through / other); a collector that also bumps with the heading free ("side bumps"); a K sweep (H1 predicts K=2 behaves like K=4). Tasks 4 and 8 implement all of these. So far (#25, preliminary), blocked swaps fail whenever the context frames show no motion, the bump context included. That fits a learned motion prior as well as H1. The side-bump runs (#28) test H1 directly; whether they also separate it from a motion prior is not yet argued.

### 2. Which transition classes explain the planning lag over training

- **What.** At each checkpoint, score every query BFS makes against the exact rule, split by class (walk, push, blocked by wall, blocked by box), and replace one class at a time with the true rule to see how much planning returns.
- **Why it matters.** The headline "accuracy does not predict planning" is crowded (at least six preprints in Sep-Dec 2026). Causal attribution over a from-scratch run, with an exact planner, is what remains, and it turns the paper's finding (iii) from a report into an explanation.
- **Closest.** DRPE (2609.32322) leaves event-level evaluation as future work; event-patch restoration removes a median 70% of Atari return error at the end of training (2610.29435); one-step fidelity vs planning over fine-tuning checkpoints (2610.19375); approximate planner-side fidelity over 3 seeds (2607.10362); DRR and DAS (2611.28919); a code world model that is >= 98% state-accurate on its planner's queries yet loses (2607.14169); 55% of reported latent-planning failures attributed to search (2611.41001). None resolves classes over training.
- **Test.** Task 3 (`plan_diag`: per-class query errors, first wrong transition of failed plans, oracle fixes per class) and Task 1 (`measure_planning`: which existing measure tracks planning).

### 3. A false-edge account: per-class error rate, number of queries and BFS success

- **What.** Inject errors into one transition class of the exact rule at rate q and measure BFS success, by plan length. The survey proposed success ≈ (1−q)^M, with M the number of targeted queries.
- **Why it matters.** It says which kinds of error a planner can tolerate, with no learned model involved.
- **Closest.** Depth amplification of injected noise for D <= 4 (2609.32322); branch-rarity theory for value error (2610.33842); BFS with learned value functions collapsing in MuZero's Sokoban (2011.04021); "danger = playcost × (1−rarity)^N" for code world models (2607.14169). None varies one class's error rate under exact search.
- **Test.** Task 2 (PR #24). Done: see below. It qualifies the survey's expectation: at the rates tested, permissive errors on wall-blocked moves are cheap, and errors that remove real moves are expensive.

### 4. Action use over training as a function of collector habit strength

- **What.** When a world model starts reading the action, and how a controlled habit strength sets that timing. This is the paper's finding (i).
- **Why it matters.** It is the most often named problem (surveys 2609.16697 and 2606.15032, the Balestriero-LeCun counterfactual paper 2611.24778, Cosmos's "inconsistency in instruction following"). Dueling World Models (2608.06706) shows validation-loss selection picks action-blind checkpoints (17 of 36 runs on Freeway), so the time course matters for model selection.
- **Closest.** CoCo (2608.04653) tracks its action metrics over 50K fine-tuning steps on data with every action at every state (no habit); Dueling (distractors, not habits); CAER (2608.30897) over checkpoints, without varying the policy.
- **Test.** Done in the paper (swap probe over training at p_repeat 0.5 / 0.9 / 0.997; DreamerV3 on training levels). Open: whether the habit phase follows the marginal-before-conditional laws of 2603.10074 (plateau longer with higher learning rate and smaller batch, set by dataset size), via learning-rate × batch × data-size sweeps at p_repeat 0.997.

### 5. Blocked and null-effect transitions over training, as a function of bump frequency and context

- **What.** A p_bump dose-response (including p_bump → 0) crossed with habit strength, plus a factorial on the *context* of failures: the same number of blocked moves only under repeated actions, only under switched actions, or both.
- **Why it matters.** It tells collectors which failures to gather, not just how many. NoPeBench (2611.27963) shows large video world models pass through obstacles on 74% of obstacle-bound commands on average, and that interactive benchmarks mostly avoid wall-blocked routes; the paper's no-bump appendix gives a data-side cause.
- **Closest.** NoPeBench; CoCo's Mini-SSMB with blocked forward moves; ScratchWorld's invariance vs changed-outcome trade-off (2606.31689); DangerWorld's three-point safe:unsafe ablation (2612.29367); CureWM, counterfactual failures about 9× more informative than on-policy ones (2610.09134). All end of training.
- **Test.** A p_bump sweep on the CNN (for example {0, 0.02, 0.1, 0.3} × 2 p_repeat × 3 seeds). The side-bump data of Task 8 is one cell of the context factorial.

### 6. Fixes judged by when they take effect

- **What.** Do known fixes shorten the habit phase or bring blocked moves earlier, not just improve the end point?
- **Why it matters.** It turns the diagnosis into a recommendation.
- **Closest.** Action dropout with classifier-free guidance (Vid2World 2505.14357, whose unconditional branch is a built-in history-only predictor); coverage plus intervention-effect loss (WorldSync 2608.24885); CoCo's consistency losses; Dueling's post-hoc centring; ChauffeurNet's history dropout. All evaluated at the end of training on their own metrics. Under H1, decorrelating the data should help and weight decay should help little; a changed-cell loss adds nothing for blocked moves, since nothing changes.
- **Test.** Task 5 (action dropout, exact-rule relabelling, guidance at inference), scored with the swap probe over training. Post-hoc centring is exact with 4 actions and needs no retraining; history dropout is one more flag.

### 7. History length and action reliance

- **What.** A sweep over context length K with blocked-move onset and action reliance, plus a linear probe that decodes a_t from the context frames alone (inverse-dynamics decodability over training).
- **Why it matters.** Long context is standard (DreamerV3, IRIS, video DiTs), and the paper's K=4 vs K=1 contrast suggests it delays rare action effects.
- **Closest.** 2611.24840 (action dependence largest at short horizons, where history determines the action); Long-WAM, "access to history is not the same as using it" (2610.10528); Dynamics Forcing, copying the previous frame under teacher forcing (2611.29839); single frames carry no velocity (2610.04585). None varies K against action use.
- **Test.** `jobs/gpu_ksweep.jsonl` (Task 4) adds K=2 and K=8 beside the existing K=1 and K=4 runs; the probe is cheap on saved checkpoints.

### 8. A controllability metric that does not penalise a correct "no change"

- **What.** ΔPSNR, inverse-dynamics action accuracy, trajectory-difference and instruction-following scores reward visible change or agreement with factual trajectories, so a correct blocked prediction scores as "empty" or zero contrast. No paper points this out (inference from the metric definitions in the notes).
- **Why it matters.** Benchmarks built on these metrics can rank a wall-penetrating model above a correct one.
- **Closest.** Genie ΔPSNR (2402.15391), IDM scoring in MineWorld and Matrix-Game, WorldModelBench (2502.20694), Dueling's action separation.
- **Test.** Writing, plus one calculation: an IDM- or ΔPSNR-style score on our own models, showing it rewards pass-through.

### 9. A real-data habit strength

- **What.** P(a_t = a_{t−1}) after discretisation, or history-to-action predictability, for DROID, Open X-Embodiment, nuPlan, VPT or Atari-HEAD. None is reported.
- **Why it matters.** Reviewers will ask whether p_repeat 0.997 is realistic.
- **Closest.** The nuScenes ego-status gap: a constant-velocity, constant-yaw-rate extrapolation leaves only about 30% of samples off by >= 2.14 m at 3 s and about 10% by >= 5 m (2605.21061); 73.9% of nuScenes is straight driving (2312.03031). Trajectory-level and threshold-dependent, not a per-step repeat rate.
- **Test.** Atari-HEAD action logs or a small DROID sample on a CPU, at the native frame rate. Download size not checked.

### 10. Stabilising checkpoint-to-checkpoint planning swings

- **What.** Majority vote over neighbouring checkpoints or seeds per imagined transition, EMA weights, and pessimistic pruning (refuse an edge on which models disagree).
- **Why it matters.** Practical checkpoint selection; also tests whether the swings come from independent or shared errors.
- **Closest.** DAS (2611.28919): consensus of independently trained checkpoints helps, weight averaging gave no closed-loop gain, and seeds of one recipe share most of their error; persistent, shared errors are the ones planners exploit (2611.11780).
- **Test.** Inference only on saved checkpoints (1-2 days); EMA needs retraining.

### 11. Are the phases partly a metric artefact?

- **What.** Exact-grid accuracy is discontinuous (Schaeffer, 2304.15004). Per-cell log-likelihood of the unchanged agent cell on swap items would show whether the blocked-move gap is a weakened signal or an absent one.
- **Test.** Re-score saved checkpoints on CPU.

### 12. Interventional vs counterfactual wording

- **What.** In a deterministic, fully observed world the swap probe is interventional and counterfactual at once; 2611.24778 and 2608.11601 draw a sharp line between the two.
- **Status.** Done in PR #22 (one sentence in Measurements).

## Implemented on 21-22 Dec

One branch and PR per task, each off `main` at `272cba7`. All seven PRs are open on ParamThakkar123/wm-grokking (#22-#28). The numbers below are the reviewed ones from the PR bodies and comments. Results for Tasks 3 and 4 come from one seed on the local CPU and are preliminary (Task 8 has none yet).

### Task 7: related work and framing ([PR #22](https://github.com/ParamThakkar123/wm-grokking/pull/22), `jay/paper-related-work`)

PR #22 adds twelve 2026 papers to `refs.bib`, each checked against arXiv, and reframes the planning claim. The contributions bullet now says we follow the known gap between accuracy and planning over from-scratch training, and that rare transitions learned late, such as blocked moves, are a likely cause. Sec. 4.3 is retitled "Planning lags held-out accuracy". The paper builds with Tectonic, and the main text ends on page 7.

### Task 1: which training-time measure tracks planning ([PR #23](https://github.com/ParamThakkar123/wm-grokking/pull/23), `jay/measure-planning`)

No measure is a usable stand-in for planning (36 CNN K=4 runs, 703 checkpoints from step 1000).
- Held-out accuracy is ≥98% at 696 of the 703 checkpoints, where planning ranges from 4% to 100%. Its Spearman ρ is 0.58 pooled and 0.64 within runs.
- Shared blocked swaps correlate as well within runs (0.62) but not across runs (0.20).
- Training step alone gives 0.50 within runs.

The paper now says swaps measure whether the model reads the action, which a planner needs. It no longer suggests that they predict planning.

### Task 2: planning with the exact rule made wrong on one class ([PR #24](https://github.com/ParamThakkar123/wm-grokking/pull/24), `jay/false-path`)

On the 200 paper levels with 3 seeds, permissive errors on blocked moves are cheap, and errors that remove real moves are expensive. Success at q = 0.1 / 0.3 / 1:
- walking through walls: 96 / 91 / 74%;
- pushing through walls: 100 / 98 / 94%;
- stalled pushes: 78 / 42 / 0%;
- any stalled move: 70 / 19 / 0%.

(1−q)^M is a valid lower bound but far from tight: the largest gap is 92 points, for walking through walls. The reason is that BFS returns the first shortest imagined plan, so a wall path only matters where it is as short as the real one.

### Task 3: which transition errors break planning ([PR #26](https://github.com/ParamThakkar123/wm-grokking/pull/26), `jay/plan-diag`)

`python -m wm_grokking.plan_diag` classifies every query BFS makes with the exact rule: walk, push, wall-blocked, box-blocked, edge or invalid. For each checkpoint it reports:
- the model's error rate per class;
- for each failed plan, the class of the first wrong step;
- planning success after re-planning with the true rule on one class (or on all blocked classes);
- per-class exploit ratios, measured on plans as the planner imagined them.

Planning is still-context, as in `analyze.py`. The first result is one local CPU checkpoint (r0.5 turn K=4, step 1518, 50 levels):
- Planning success is 16%, and every failed plan first goes wrong on a blocked box move.
- Error rates are 62% on wall-blocked queries, 97% on box-blocked queries and 0% on walks.
- Fixing blocked moves alone restores 100%. Fixing pushes (12%) or walks (16%) does not.

This does not contradict #24, which injected errors only on wall moves and wall pushes, one class at a time. Here the model is wrong on most blocked queries at once, and box-blocked moves were not part of #24.

More local checkpoints of the two 8k CPU runs are being scored now. They will be posted as a comment on #26.

### Task 4: what the blocked-move residual depends on ([PR #25](https://github.com/ParamThakkar123/wm-grokking/pull/25), `jay/blocked-diag`)

`python -m wm_grokking.blocked_diag` counts each blocked swap as correct, habit, through or other. It scores heading-blocked swaps, and it scores the same frame and move under counterfactual contexts:
- `still`: the frame repeated, no past action;
- `free`: the previous frame shows a free step arriving;
- `bump`: real history, then the current frame repeated after a blocked move.

It also scores a two-blocked-moves geometry control and audits the data.

The audit confirms H1's premise. In all four habit datasets, every blocked training transition has the heading blocked, while every blocked swap in the probe has the heading free.

Preliminary results (one seed; the two local K=4 runs to step 3758 and the K=2/K=8 runs to 3k steps):
- **No habit or through errors.** Blocked errors are never the habit and almost never through the obstacle.
- **The context frames decide.** With a real or `free` context, blocked swaps score 0.8–0.98 late in training. With no motion in the frames they score 0.1–0.4. Moving swaps stay at 1.00 in every context.
- **The bump context fails too.** On the rescored last checkpoints, ordinary blocked swaps after a bump drop to 0.22–0.33, the same as `still` or below it. Heading-blocked swaps after a bump stay higher in three of four runs. In the turn data the policy always moves after a bump.
- **Geometry ruled out; no K trend.** The geometry control tracks ordinary blocked accuracy, and K=2, 4 and 8 are similar (K=1 not yet scored).

Reading after review: this fits a learned motion prior ("after a bump, or with no motion in the frames, the agent moves") rather than a rule read from the walls. It does not yet separate that prior from H1's "heading blocked, so nothing happens". The first reading, which took the still-context drop as evidence about the heading, overclaimed: the still context equals the episode-start context. The K=1 vs K=4 comparison on heading-blocked swaps needs the K=1 checkpoints on the GPU machine.

### Task 5: training-side fixes ([PR #27](https://github.com/ParamThakkar123/wm-grokking/pull/27), `jay/interventions`)

PR #27 adds three flags:
- `--action-dropout p`: the current action becomes the "none" token, so the "none" branch learns the history-only (habit) prediction. CNN only.
- `--relabel p`: a random action, with the target taken from the exact rule.
- `common_swap --guidance w`: logits are `l_none + w·(l_a − l_none)`.

Both flags need Push-world data.

With the flags off, training is bit-identical to `main`. There are no results yet. The 3k CPU pilots on r0.997_b0.5 are queued on the laptop behind other runs, and their results will be posted as a comment on #27. The 50-step smoke runs only show the plumbing.

### Task 8: side bumps, the causal test of H1 ([PR #28](https://github.com/ParamThakkar123/wm-grokking/pull/28), `jay/side-bumps`)

`--bump-mode side` also bumps into a blocked side cell while the heading is free. Two datasets were generated:
- `push_r0.5_b0.26_side`: blocked share 10.6%, of which 0.26 have the heading blocked.
- `push_r0.997_b0.19_side`: blocked share 11.0%, of which 0.25 have the heading blocked.

About 75% of blocked moves now have the heading free.

r0.5 is the primary test. At p_repeat 0.997, a move away from a free heading is a bump 97.4% of the time, which creates a shortcut readable from action history. So at 0.997 the K4−K1 gap must be read together with moving swaps.

Side data also weakens the habit overall: the effective repeat rate is 0.374 (side) vs 0.424 (turn) at r0.5, and 0.752 vs 0.860 at r0.997. It is identical on free-heading steps. No results yet. The r0.5 K4/K1 CPU pair is training on the laptop, and its results will be posted as a comment on #28.

## GPU jobs for Param

The job files are on the PR branches, not on `main`: check out or merge the PR first. All use `runq` with the gate settings (20k steps, planning 50 levels): `python -m wm_grokking.runq <file> --device cuda`. Cost estimate: the seven E1 GPU runs took about 3 h on the RTX 3050 on 17 Dec, so a job takes roughly 25–30 min. K=8 jobs will be slower.

| File (PR, branch) | Jobs | Answers | Rough cost |
|---|---|---|---|
| `jobs/gpu_side.jsonl` ([#28](https://github.com/ParamThakkar123/wm-grokking/pull/28), `jay/side-bumps`) | 12: K ∈ {1, 4} × p_repeat {0.5, 0.997} × seeds 0–2 on side-bump data | H1: does the K=4 − K=1 blocked-swap gap close when blocked moves also occur with the heading free? | ~5–6 h, plus `scripts/gen_side_data.sh` for the data |
| `jobs/gpu_ksweep.jsonl` ([#25](https://github.com/ParamThakkar123/wm-grokking/pull/25), `jay/blocked-diag`) | 18: K ∈ {2, 8} × seeds 0–2 × three datasets (repeat r0.5, repeat r0.997, turn r0.5); names end in `_ks` | Is there a K trend over 3 seeds and 20k steps? (Locally, K=2/4/8 look similar.) Then score the K=1 and K=4 runs with `blocked_diag` for the K=1 vs K=4 comparison on heading-blocked swaps | ~7.5–9 h |
| `scripts/plan_diag_all.sh` ([#26](https://github.com/ParamThakkar123/wm-grokking/pull/26), `jay/plan-diag`) | Per-class planning audit of every `gate_cnn_*_K4_*` run, every 3rd checkpoint (`EVERY=1` for all); a failed run is logged and skipped | Which class's errors explain planning at each checkpoint, and does the lag follow blocked moves in the bump data too? | Unknown on GPU. On CPU it is about 9 min per checkpoint, so ~430 checkpoints is ~65 CPU-hours. Time one checkpoint first |
| `jobs/gpu_fixes.jsonl` ([#27](https://github.com/ParamThakkar123/wm-grokking/pull/27), `jay/interventions`) | 12: action dropout 0.2 and relabel 0.25 × p_repeat {0.5, 0.997} × seeds 0–2 | Do these fixes shorten the habit phase or bring blocked moves earlier? Score with `common_swap` against the paper's baseline runs, and with `--guidance 2` on the dropout runs | ~5–6 h |

**Order.** Run `gpu_side.jsonl` first, its r0.5 rows before the r0.997 ones: it is the direct test of H1, and r0.5 is the clean case. Then `gpu_ksweep.jsonl`, which tests the same mechanism from the K side. Start `plan_diag_all.sh` after timing one checkpoint; most of its time is Python BFS, so it can run on the CPU beside the GPU queue. `gpu_fixes.jsonl` last: it gives a mitigation result, which the paper needs least before 8 Jan. Scoring the side and K-sweep runs needs `blocked_diag` (#25) on the same checkout.

## Later papers

Directions too big for this paper:
- **A learning-order theory of the habit phase.** A two-feature model (a heading feature right with probability p_repeat, an action feature always right) to derive the habit-phase length against p_repeat, and redundant-cue weight splitting to predict partial accuracy on decorrelated probes and its insensitivity to L2. Closest: Hermann & Lampinen (2006.12433), the norm-hierarchy account (2603.07323), Bad Habits (2306.02419). Nobody has a learning-dynamics account.
- **Action routing over training.** When the action pathway forms relative to the swap-probe transition, and whether the "obstacle in the action direction" feature is learned but unused during the blocked-move delay. Closest: a routing head forming during a plateau (2603.10074), LLM circuits over training (2407.10827), transition kernels with obstacle negatives in a Sokoban RNN (2506.10138).
- **Quanta-style laws for world models.** Whether class frequency and conditional complexity predict the order in which transition classes are learned (2303.13506, 2412.11979). A first reanalysis fits in this paper; a law does not.
- **Standard world models at scale.** Multi-seed swap-probe and blocked-move curves for DreamerV3, IRIS or a video DiT over training. Our DreamerV3 runs fail on new layouts at this data size.
- **Habit-predictable latent actions.** Whether latent actions inferred from habitual data are themselves predictable from history, which would make Genie-style models habit-followers by construction (LAM leakage work: 2506.15691, 2605.20223, 2606.04130).
- **Exploration for absent transitions.** Is ensemble disagreement high or low on blocked moves when the collector never bumps, and does a disagreement-driven collector recover planning? Closest: Plan2Explore (2005.05960), PROWL (2605.18803).
- **Identifiability with a missing outcome class.** Sample complexity when zero-effect transitions have probability p_bump → 0, and how habit interacts with it. Closest: 2607.22430, 2611.24778, CF-KKT (2610.09350).
- **Habit vs survivorship in real driving.** Driving world models avoid imagined collisions by deviating the ego (2611.11516); whether that comes from predictable ego actions or missing crashes is confounded in real logs. Our p_repeat × p_bump grid is the clean version.
- **Planner-robust training objectives.** Up-weighting blocked transitions or training on simulator-generated swaps, as a full study (pilot only in Task 5); calibration on planner queries as a predictor of planning.
