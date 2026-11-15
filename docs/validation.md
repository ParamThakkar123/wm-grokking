# Validation tier (step 5b): IRIS and Dreamer on our episodes

Goal: answer "does this happen in real world models, or only in your toy
transformer?" by training torchwm's pixel world models (world model only, no
RL) on the same saved episodes and scoring them with the main tier's metrics.

torchwm is not modified. `wm_grokking/validation/` registers three thin task
variants with torchwm's task registry and trains them with torchwm's own
`Trainer` (`simulusion.training.run.run`).

| Name | Model | Optimiser / weight decay |
|---|---|---|
| `wmg-iris-wm` | torchwm `iris-wm`: VQ autoencoder (16 tokens/frame, 512 codes) + 10-layer transformer | transformer AdamW, `model.weight_decay` (torchwm default **0.01**); autoencoder Adam, no decay |
| `wmg-dreamer-wm` | torchwm `dreamer-wm`, `variant: dreamer-v2` | torchwm default Adam, **no decay**; `weight_decay > 0` swaps in AdamW (same lr) after setup |
| `wmg-dreamerv3-wm` | torchwm `DreamerV3` (12m), world-model loss only | LaProp, `model.weight_decay` (default **0**) |

All three also save checkpoints at log-spaced steps (`checkpoints/log_<step>`,
4 per decade by default) for curves over training.

## How to run

Run the commands from the repo root with torchwm importable (`pip install -e
../torchwm`, or `PYTHONPATH=../torchwm`).

```bash
# 1. episodes: the same subset the main tier trains on (train.py's select_train)
python -m wm_grokking.validation.prepare --data data/sweep/pushworld --n-train 300 \
    --out runs_val/data/pushworld_n300
# 2. train (default settings, or --wd 1.0 for "+ weight decay")
python -m wm_grokking.validation.run_torchwm train --model iris \
    --episodes runs_val/data/pushworld_n300 --out runs_val \
    --name iris_pushworld_n300_wd1_s0 --steps 50000 --seed 0 --wd 1.0
# 3. score every checkpoint with eval/metrics.py -> <run>/wmg_scores.jsonl
python -m wm_grokking.validation.score --run runs_val/iris_pushworld_n300_wd1_s0 \
    --data data/sweep/pushworld --n-train 300
# the whole reduced grid (2 envs x 2 sizes x {iris, dreamer} x {default, wd 1.0} x 2 seeds)
python -m wm_grokking.validation.run_torchwm grid            # print the commands
python -m wm_grokking.validation.run_torchwm grid --run      # run them
```

Add `--models iris dreamer dreamerv3` to the grid to include DreamerV3.
Extra torchwm overrides go after the flags, e.g. `model.transformer_layers=4`.

## Scoring

The predictor fed to `eval/metrics.py` does: grid → exact block rendering →
resize to 64×64 exactly as torchwm's loader does (bilinear, antialias, rounded)
→ encode one frame → step with the action → decode the predicted frame →
resize back to native size → `decode_image` (nearest palette colour at block
centres) → grid. The round trip without a model is exact for both envs
(tested). A test also checks that a "model" which applies the true rule in
place of a network scores 1.0 on every accuracy metric through this pipeline.

- One-step, rule-probe, replay-probe (`replay=`, `replay_null=`) and rollout
  metrics are the main tier's own (`M.evaluate`). The evaluation sets come from
  `wm_grokking.train.load_data` with the same `--n-train` / `--per-layout` /
  `--data-seed`. Rollouts feed the decoded grid back in.
- `test_new/latent_rollout_*`: the model rolls forward in its own latent state
  for the whole episode (how IRIS and Dreamer imagine), decoding a grid each step.
- Deterministic prediction: IRIS takes the most likely token, DreamerV3 the most
  likely latent class, Dreamer V1 the prior mean. Dreamer V2's prior is sampled
  under a fixed seed.
- Push-world `solved` is read off the predicted grid. The data never terminates
  early, so the termination heads have nothing to learn.

## Findings (checked on this machine: RTX 3050 Laptop, 4 GB)

- **Loading:** torchwm's `EpisodeFolder` and the `iris-wm` / `dreamer-wm` window
  loaders read our episodes directly. `meta.json` is needed so that
  `action_dim` is the full action space (257 / 4), not the largest action in a
  small subset.
- **Sequence lengths:** episodes have 33 frames. IRIS's default window
  (`transformer_timesteps + 1` = 21) fits. Dreamer's default `train_seq_len=50`
  does not; we use 32.
- **Push-world frames** are 60×60 and the models run at 64×64. Resizing there
  and back is exact for our block renderer, so no model change is needed.
- **DreamerV3:** torchwm has no offline DreamerV3 task (`dreamer-wm` offers V1
  and V2 only), so `wmg-dreamerv3-wm` adds one on top of torchwm's `DreamerV3`
  class. Its tiny CPU test and GPU smoke run work; it has not been trained to
  convergence.
- **IRIS's perceptual loss** loads VGG16 weights (cached in the torch hub after
  the first run, 528 MB). If building it fails (for example GPU memory
  exhausted by another process), torchwm falls back to downloading VGG16-BN,
  another 528 MB.
- **Speed at default settings** (Push-world, 300 episodes; IRIS and Dreamer V2 on an otherwise idle GPU):

  | Model | Steps/s | 50k steps |
  |---|---|---|
  | IRIS (batch 64, 10 layers, VQ + perceptual loss) | 0.10 (GPU memory 3.95 of 4.1 GB) | ~5.8 days |
  | Dreamer V2 (batch 50, seq 32) | ~6 | ~2.3 h |
  | DreamerV3 12m (batch 16, seq 32) | ~0.4, measured while two pilot runs shared the GPU | ~1.5 days (contended) |

  IRIS at its default size does not fit a 4 GB laptop GPU in useful time. The
  reduced grid for IRIS (16 runs) needs a larger GPU (A100 class), or a reduced
  IRIS configuration (e.g. `--batch 16 model.transformer_layers=4`), reported
  as such.

## Not verified

- Whether any of these models groks: no long run was done here.
- The IRIS speed at reduced batch: the batch-16 measurement stalled on the
  VGG16-BN fallback download described above and gave no number.
