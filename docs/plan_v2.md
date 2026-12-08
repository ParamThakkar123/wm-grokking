# Plan v2: Do world models learn habits before actions?

Revised 2026-11-11. Supersedes the core question of `ICWM_2027_World_Models_Grokking_Plan.pdf`;
format and Step 9 logistics are unchanged. **Deadline: January 8, 2027 AoE** (icwm.cc/call-for-papers,
checked 2026-12-08; this plan first said Dec 22). Dates below predate that correction.

## Core question

Does a world model learn its data collector's **habits** before it learns **what actions
do**, and what makes it switch? A world model trained on a predictable behaviour policy can
predict the next state from context (where the agent was heading) without reading the action
input. Such a model scores well on held-out data from the same policy and fails as soon as a
different action is taken, which is exactly what planning and control do. The grokking question
becomes: when, during training, does the model switch from the habit to the action rule, and
what (policy predictability, weight decay, data, history length, architecture) controls it?

## Why this framing

- **Fits ICWM and its creators.** ICWM is created by Balestriero, Zadeh and LeCun
  (icwm.cc/about). Balestriero co-authored "Deep Networks Always Grok" (2402.15555) and AnyGoal
  (2610.26844), which shows world models absorbing demonstrators' habits and failing on unseen
  state-action pairings across model families, but scores only finished models. Training time,
  weight decay and policy randomness are open. (Verified in `docs/pivot_citation_check.md`.)
- **Our own pilot says the old framing will not grok.** Life with random actions and a
  single-frame state: the model learns the rule while it fits the data, with no memorisation
  phase, and plateaus on a per-cell error (100 trajectories, weight decay 1.0, 50k steps:
  train 79% / new layouts 75% whole-grid accuracy, copy rate at its null). There is no shortcut
  to learn when the action is random and the state shows no history.
- **Either outcome is a result.** A late switch gives a recipe (what to change to get it); no
  switch says more training will not fix a habit-trained world model.

## What carries over (already built and tested)

Environments with exact rules and exact image decoding, split generation with zero-overlap
checks, the grid transformer and CNN, training loop with log-scale checkpoints and resume,
replay probe with null, rollouts, internal measures, planning on new layouts, D4 augmentation,
sweep and summary tooling, the IRIS / Dreamer / DreamerV3 validation adapter, the paper
skeleton.

## New pieces (built 2026-11-11)

| Piece | What | Where |
|---|---|---|
| Habit knob | Push-world momentum policy: keep the previous move with probability `p_repeat` while it still moves the agent, else turn to another move that does | `generate.py --policy habit --p-repeat r` |
| Blocked moves (added 2026-12-08) | When the way ahead becomes blocked, bump once with probability `p_bump` before turning. Without it the data has no blocked moves, so models plan through walls whatever the habit. The sweep uses 0.5; pilots before this date used 0 and are preliminary | `generate.py --p-bump 0.5` |
| History | Models see K frames (and optionally the K-1 previous actions), as Dreamer and IRIS do; K = 1 is the control where no habit shortcut is possible | `train.py --history K --past-actions` |
| Swap probe | At habitual steps of held-out trajectories, swap in a different move: `swap_acc` (predicts the move's true effect) vs `habit_rate` (predicts the habit's effect) | `eval/metrics.py`, logged as `test_new/swap/*`, `train/swap/*` |

## Steps

### Step 0: habit pilot (Nov 11-13) - go/no-go

Push-world, momentum policy, CNN and transformer:
- p_repeat 0.97 vs 0.5 (control), K = 4 with past actions vs K = 1 (control), weight decay 0.1.
- **Go:** with p_repeat 0.97 and K = 4, held-out accuracy (same policy) saturates early while
  `swap_acc` stays low and `habit_rate` high, and the switch to the action rule comes much
  later or not at all; with K = 1 or p_repeat 0.5 the lag is small.
- **No-go adjustments:** sharper habit (0.99, 0.997), longer history, frames only (no past
  actions, as in pixel world models), less data.
- A CPU toy pilot in another conversation reported a 40x lag at 97% repetition on an 8x8 grid.
  It has not been reproduced here; Step 0 is that reproduction on our environments.

### Step 1: measurements (Nov 13-17)

Swap probe on held-out and on training trajectories; in-distribution accuracy; rule probe
(held-out local configurations); replay probe with null; rollouts; internal measures, adding
linear probes for "previous action" vs "current action" information in the representation;
weight norm and effective rank. Define the switch step: first step from which `swap_acc`
stays >= 0.95; the fit step: in-distribution accuracy stays >= 0.99.

### Step 2: sweep and phase diagrams (Nov 17-30)

Push-world (Life only if a natural habit exists, e.g. a moving flip cursor):
- p_repeat: 0.5, 0.9, 0.97, 0.99, 0.997
- weight decay: 0, 0.01, 0.1, 1.0
- dataset size: 300, 1k, 4k (10k if compute allows)
- history: K = 1, 4 (frames only vs frames + past actions on a subset)
- model: transformer and CNN; 2-3 seeds.
Output: phase diagram of p_repeat x weight decay (switch delay), and the K = 1 control.
Compute: the CNN tier fits this laptop; the transformer with K = 4 (401 tokens) does not at
full grid size. Options: cloud GPUs, 8x8 grids, or a reduced grid. (Decision for the authors.)

### Step 3: standard world models (Nov 24 - Dec 7)

Train IRIS and DreamerV3 (validation adapter already built) and LeWorldModel (2603.19312, about
15M parameters, a few GPU-hours, code public) world-model-only on the habit data; score the swap
probe across checkpoints by decoding predicted frames to grids. If time allows, score AnyGoal's
shifted tasks across checkpoints too. Run each with default settings and with weight decay.

### Step 4: why it matters (Dec 1-5)

Planning on new layouts needs action-conditioned predictions: measure planning success over
training against the switch step (planner already built). Expected: planning fails while the
model follows the habit, even though held-out accuracy on the policy's own data looks fine.

### Step 5: mechanism (Dec 1-7)

Transformer vs CNN; history length; frames-only vs explicit past actions; probes for
previous- vs current-action information over training; interventions that speed the switch
(weight decay, action noise in the data, augmentation).

### Steps 6-7: paper and submission (Dec 8-22)

Numbers frozen Dec 12. Post to arXiv at submission (Balestriero's group is the obvious team to
do this follow-up, so priority matters).

## Related work to cite (all verified to exist; see docs/pivot_citation_check.md)

AnyGoal 2610.26844 (closest; finished models only) - Deep Networks Always Grok 2402.15555 -
LeWorldModel 2603.19312 - On the Identifiability of Controlled World Models 2607.22430
(counterfactual error under a non-exploring policy; the 1/sigma^2 is a worst-case bound) -
SmallWorlds 2511.23465 - Kang et al. 2411.02385 (case-based imitation in video models) -
Guo & Liu 2609.39604 (world models and cellular automata) - Kataria 2609.10657 (grokking
scaling laws) - Imagined Memorisation (ICML 2026; membership inference on DreamerV3 and IRIS;
arXiv id not found) - CAER 2608.30897 (closest training-time view; does not test habits).

## Risks

| Risk | Mitigation |
|---|---|
| No habit shortcut appears in our setting | Sharpen the habit, frames-only history, less data; report the negative result with the K=1 control |
| The switch never happens | That is itself the result: habit-trained world models need data or regularisation fixes, quantified by the sweep |
| Balestriero's group publishes first | Post to arXiv early; cite AnyGoal prominently and frame as its training-time complement |
| Compute | CNN tier locally; transformer tier needs cloud GPUs or a smaller grid |
