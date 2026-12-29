# wm-grokking

ICWM 2027 — *Do World Models Grok Physics?* Research code. Step 1: environments with exact
rules, and train/test/probe splits with verified zero overlap.

Nothing here modifies torchwm. The envs are plain Gymnasium. torchwm (`simulusion`) is needed
only for `wm_grokking.integration`. When it is importable, `Episode` files are written by
torchwm's own class; otherwise a fallback writes the identical `.npz` layout.

## Environments

| Env | File | State | Actions | Rule |
|---|---|---|---|---|
| E1 Interactive Life | `wm_grokking/envs/life.py` | 16×16 0/1 grid, wraps | `0..255` flip cell (row-major), `256` no-op | `next = life(flip(state, a))`, B3/S23 |
| E2 Push-world | `wm_grokking/envs/pushworld.py` | 10×10 cell codes (floor, wall, target, box, box-on-target, agent, agent-on-target) | up, down, left, right | standard Sokoban: walk, push one box, no pulls; off-grid = wall |
| E3 Billiards | — | — | — | stretch goal, not started |

Each env module provides:

- `transition(state, action)`: the exact rule, batched `(B,H,W),(B,) -> (B,H,W)` or unbatched.
- A Gymnasium env (`InteractiveLifeEnv`, `PushWorldEnv`) whose observation is `{"image", "grid"}`,
  with a 5-tuple `step` and `render(mode="rgb_array")`.
- `reset(options=...)`: `init_state=`, `layout_seed=` (independent of the env seed), and for
  Push-world `level_index=` into `levels=` (for example from `load_boxoban_levels(dir)`).
- `encode_image` / `decode_image`: each cell is a solid block (Life 4 px → 64×64,
  Push-world 6 px → 60×60). `decode_image(..., strict=True)` round-trips exactly.
- Push-world rewards follow gym-sokoban: −0.1 per step, ±1 per box on or off a target, +10 on the
  step that solves the level. `terminate_on_solve=False` keeps fixed-length episodes going.

## torchwm

```python
from wm_grokking.integration import register
import simulusion

register()  # registers the "wm-grokking" env backend
env = simulusion.make_env("life", backend="wm-grokking", seed=0)  # GymImageEnv, native size

# Dreamer baselines: pass a raw env as env_instance
from wm_grokking.envs import PushWorldEnv
args.env_instance = PushWorldEnv()
```

`GymImageEnv` bilinearly resizes to `size` (default 64×64). The factory sets `size` to the
env's native image size so frames stay exact. If you build `GymImageEnv` yourself for
Push-world, pass `size=(60, 60)`.

## Data

```bash
python -m wm_grokking.data.generate --env pushworld --out data/pushworld   # ~1 min
python -m wm_grokking.data.generate --env life      --out data/life        # ~3.5 min
# optional: --boxoban <dir of Boxoban .txt files> to take Push-world layouts from Boxoban
```

Each split is a directory of torchwm `Episode` `.npz` files: `frames` (rendered),
`actions`, `rewards`, `terminated`, `truncated`, `obs.grid` (the raw state), plus
`obs.solved` for Push-world. Episodes have 32 steps (33 frames).

| Split | Contents (default count) |
|---|---|
| `train` | 1000 layouts × 4 action sequences |
| `test_same` | 256 train layouts with new action sequences; no (layout, actions) pair is in train |
| `test_new` | 256 layouts that do not occur in train |
| `rule_probe` | one-step episodes around held-out local configurations; cells to score are in `obs.probe_mask[1]` |
| `replay` | 256 exact copies of train episodes (same file names), for measuring memorisation |

`manifest.json` records the config, the held-out set, the rejection statistics, the per-episode
layout and sequence hashes, and the result of the overlap checks. `build_splits` raises before
writing anything if a check fails. The checks cover layouts, sequences, held-out configurations
in every non-probe split, probe states, replay ⊆ train, and every recorded transition against
the rule.

### Held-out local configurations

- **Push-world:** `(direction, under_agent, c1, c2)`, meaning what the agent stands on and the
  two cells ahead (`c2` only matters when `c1` is a box). The training policy never takes an
  action that produces a held-out configuration. Defaults: push a box onto a target *leftwards*;
  push a box off a target *upwards* while standing on a target; push *rightwards* into a second
  box; walk *downwards* into a wall from a target. Each has the same event in other directions
  in train, so the probe tests compositional generalisation.
- **Life, `window5` (main rule probe):** cells whose 5×5 post-flip neighbourhood never occurs in
  train. Both outcomes occur. The 3×3 rule inside them has been seen, so this probe separates
  using the local rule from memorising wider context.
- **Life, `window3_all` (sanity check):** each of the 512 3×3 patterns stamped into a sparse
  grid, scored at the stamp centre. These patterns are all in train (the manifest's
  `train_stats` shows coverage), so a model that has learned the rule should get all of them right.
- **Life, `window3_heldout` (optional, off by default):** `--life-holdout3 341,495` holds whole
  D4 orbits of 3×3 patterns out of every non-probe split by rejecting trajectories. At 16×16 ×
  32 steps only the rarest patterns can be held out, all of them die next step (so "predict
  dead" passes), and about 90% of rollouts are rejected, which biases the training data.

### Data-generation policies

- **Life:** each step flips a cell with probability 0.5 (half of the flips next to live cells),
  otherwise no-op. Initial density 0.3.
- **Push-world:** with probability `p_goal = 0.7` the agent follows box-to-target steering. It
  picks the cheapest push that brings an off-target box closer to a free target, then walks to
  the pushing side by shortest path (BFS) or pushes. Otherwise it moves randomly. On 1000
  episodes this gives about 14% push steps, about 570 box-onto-target events per 32k steps and
  about 8% solved episodes, against about 70 events and 0.1% solved with the earlier
  "walk toward a box" policy. Higher `p_goal` solves more but jams more boxes and covers
  fewer local configurations.

## World models (step 2)

The main model learns the transition `s_{t+1} = f(s_t, a_t)` directly on the exact grid: the
dynamics core of a world model, without an encoder because the grid already is the state.

| Tier | File | Model |
|---|---|---|
| Main | `wm_grokking/models/transformer.py` | IRIS-style transformer, perfect tokenizer: one token per cell plus one action token, learned positions, pre-LN, predicts every cell's next code in parallel. Default 4 layers, width 128. |
| Comparison | `wm_grokking/models/cnn.py` | Residual CNN (local inductive bias). Life wraps (circular padding); Push-world pads with wall cells so off-grid is exactly a wall. The action is a one-hot plane at the flipped cell (Life) or 4 broadcast direction planes (Push-world). |

Push-world models add MLP heads for the reward and for episode end (the level is solved after
the step, i.e. the env's termination with `terminate_on_solve=True`).

The transformer predicts all cells at once instead of IRIS's token-by-token decoding: the rule
is deterministic and the state exact, so nothing is lost and a step is H·W times cheaper.

### Training

```bash
python -m wm_grokking.train --data data/life --model transformer     --n-train 1000 --wd 0.1 --steps 100000 --out runs/life_tf_n1000_wd0.1_s0
python -m wm_grokking.sweep --list            # the phase-diagram grid (150 runs)
python -m wm_grokking.sweep --run --shard 0/2 # run half of it; restartable
```

- AdamW (β = 0.9, 0.98), linear warm-up then constant learning rate, gradient clipping 1.0,
  bf16 autocast on GPU. Weight decay covers weight matrices, embeddings and positions; not
  biases or LayerNorm.
- `--n-train` takes the first n train episodes of a fixed permutation, so dataset sizes are
  nested.
- Evaluation at about 10 log-spaced steps per decade, checkpoints at 4 per decade
  (`ckpt/step_*.pt`), `last.pt` for `--resume`, `done.json` when finished.
- `metrics.jsonl` has one row per evaluation: losses, parameter norm, and the metrics below on
  a train subset (memorisation), `test_same`, `test_new` and `rule_probe`.

### Metrics (`wm_grokking/eval/metrics.py`)

| Metric | Meaning |
|---|---|
| `cell_acc`, `grid_acc` | one-step accuracy per cell / per whole grid |
| `changed_cell_acc` | accuracy on the cells that change (copying the input scores 0) |
| `identity_rate` | of the cells that change, the fraction predicted unchanged |
| `false_change_rate` | of the cells that stay, the fraction predicted to change |
| `rule_acc`, `rule_exact` | rule probe: accuracy on the scored cells, overall and per probe kind |
| `replay/copy_rate` | the plan's copy rate: switch the actions of a training trajectory at step 16 and roll out; fraction of steps (where they differ) that follow the memorised continuation instead of the truth |
| `replay_null/copy_rate` | the same probe on unseen `test_new` trajectories: the chance level of the copy rate |
| `rollout_grid_acc@k` | model fed its own predictions: fraction of episodes exactly right after k steps |
| `rollout_steps_correct` | mean number of leading error-free rollout steps |
| `reward_acc`, `solved_acc` | Push-world heads |

`exact_predictor` (the true rule) scores perfectly on every split and `copy_predictor` gives
copy rate 1; both are tested.

## Steps 3–7: measurements, sweep, planning, analysis

```bash
# step 5 data: 10k trajectories (2500 layouts x 4) and low-diversity (100 layouts x 100)
python -m wm_grokking.data.generate --env life --out data/sweep/life --n-train-layouts 2500 --seqs-per-layout 4
python -m wm_grokking.data.generate --env life --out data/sweep/life_lowdiv --n-train-layouts 100 --seqs-per-layout 100
# (same for pushworld)

python -m wm_grokking.train --data data/sweep/life --n-train 100 --wd 1.0 --out runs/pilot   # step 4 pilot
python -m wm_grokking.sweep --groups main cnn diversity modelsize augment --list            # step 5 / 7
python -m wm_grokking.analyze runs/<run> --planning 100   # internals + planning per checkpoint
python -m wm_grokking.summarize --runs runs --out results  # summary.csv + figures 1-4
```

- **Subsets.** `--n-train n` takes n trajectories (nested across n). `--per-layout E` takes E
  trajectories from each of n/E layouts (data diversity). `test_same` is regenerated for each
  run from its own training layouts, so it really is "same layouts, new actions" at every size.
- **Augmentation** (`--augment`): a random D4 rotation/flip per sample. Both rules are
  equivariant. It makes the Push-world probe configurations seen in rotation, so treat it as
  an intervention, not as a probe result.
- **Internals** (`eval/internals.py`): effective rank of cell features per layer; ridge linear
  probes for the Life live-neighbour count and the post-flip cell state, and for the Push-world
  cell ahead of the agent and cells that change (balanced accuracy).
- **Planning** (`eval/planning.py`): levels on fresh layouts generated by reverse play (pulls),
  so each is solvable; optimal length 4–12 by exact BFS. The model plans by BFS over imagined
  transitions; the plan is executed in the real env. The exact rule solves 100% optimally;
  the "nothing changes" model solves none.
- **Summary** (`summarize.py`): fit step (train accuracy stays ≥ 0.99), grok step (rule probe
  and new layouts both stay ≥ 0.95), delay, and phase (no_fit / memorise / grokking /
  immediate), plus figures.
- **Paper:** `paper/main.tex`, a skeleton whose results sections stay `	odo` until the
  numbers exist. Related-work notes are in `docs/related_work_notes.md`.

## Reproducing the ICWM 2027 paper

Every number, table and figure in `paper/main.tex` is a macro or file written by the
scripts below; the synced run outputs (no checkpoints) are in `results/runs`.
Each step skips finished work, so rerun to resume.

```bash
# Data: habit collectors with repeat bumps (p_repeat 0.5 / 0.9 / 0.997), and turn bumps (E1)
bash scripts/gen_habit_data.sh
bash scripts/gen_turn_data.sh
# Main CNN runs (3 seeds, K = 4 and K = 1), then extra K = 1 seeds and the transformer
bash scripts/gate_seeds.sh
bash scripts/gate_extra.sh
# E1 (turn bumps), E2 (weight decay), E3 (data size); E5 (dense evaluations)
python -m wm_grokking.runq jobs/gpu_e1_e3.jsonl --device cuda
python -m wm_grokking.runq jobs/gpu_e5.jsonl --device cuda
# DreamerV3 world model (needs simulusion), one run per p_repeat x weight decay, then the shared swaps
for p in 0.5 0.997; do for wd in 0 1; do
  python -m wm_grokking.dreamer_wm --data data/habit/push_r${p}_b0.5 --n-train 1000 --steps 20000 \
    --wd $wd --lr 3e-4 --out runs/gate_dreamer3_r${p}_b0.5_K4_n1000_wd${wd} --device cuda --resume
done; done
python -m wm_grokking.common_swap runs/gate_dreamer3_* --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5
# Planning re-scored on 200 levels for the K = 4 runs
for r in runs/gate_cnn_r{0.5,0.9,0.997}_b0.5_K4_n1000_wd0.1{,_s1,_s2}; do
  python -m wm_grokking.analyze $r --planning 200 --tag p200 --plan-only --steps 700:20001
done
# Copy results, then path-history planning, the per-class planning audit, all macros,
# figures and the PDF; copy again so the audit's rows reach results/runs
python -m wm_grokking.sync_results
bash scripts/paper_update.sh
python -m wm_grokking.sync_results
```

The pilot runs on data without blocked moves (Appendix A) come from `scripts/pilot2_queue.sh`.

## Tests

```bash
python -m pytest -q                                   # torchwm tests skip if simulusion is absent
PYTHONPATH=../torchwm python -m pytest -q             # include torchwm integration
```

Covered: Push-world steering (push from behind, walk round, raises box-onto-target rate); Life blinker, still lifes (including one across the wrap), glider with wrap-around,
flip-before-rule; Sokoban walk, push, blocked push, on/off target, off-grid; the transition
depends only on the local configuration; determinism; batched rule = env step; image decode
round-trip; split overlap (including that the check catches an injected leak); the Gymnasium
env checker; torchwm `make_env` and `Episode` compatibility.

## License

MIT, see [LICENSE](LICENSE).
