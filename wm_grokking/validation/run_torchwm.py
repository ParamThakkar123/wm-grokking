"""Validation tier: torchwm's IRIS and Dreamer world models, trained offline.

Training goes through torchwm's own ``Trainer`` and run-config machinery
(``simulusion.training.run.run``). This module only registers three thin task
variants under new names; torchwm itself is unchanged:

``wmg-iris-wm``
    torchwm's ``iris-wm`` (discrete autoencoder + transformer). IRIS's
    transformer already trains with AdamW, ``model.weight_decay`` (0.01 by
    default); the autoencoder uses Adam without decay, as in torchwm.
``wmg-dreamer-wm``
    torchwm's ``dreamer-wm``; ``variant: dreamer-v2`` (or ``dreamer`` = V1).
    Its world-model optimiser is Adam without weight decay. ``weight_decay > 0``
    swaps it for AdamW with the same learning rate after setup.
``wmg-dreamerv3-wm``
    torchwm has no offline DreamerV3 task. This one builds torchwm's
    ``DreamerV3`` and trains only its world model (``world_model_loss`` and
    its LaProp optimiser, ``model.weight_decay``, 0 by default) on windows
    from the same episode loader. Actor and critic stay untrained.

All three also write checkpoints at log-spaced steps
(``checkpoints/log_<step>``), next to torchwm's periodic ones.

Usage::

    python -m wm_grokking.validation.run_torchwm train --model iris \
        --episodes runs_val/data/pushworld_n1000 --out runs_val --name iris_push_n1000_wd0.01_s0 \
        --steps 50000 --seed 0 --wd 0.01
    python -m wm_grokking.validation.run_torchwm grid             # print the reduced grid (--run to run it)

``--wd default`` keeps each model's own default (IRIS 0.01, Dreamer 0).
"""

from __future__ import annotations

import argparse
import itertools
import math
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from simulusion.configs.dreamer_v3_config import DreamerV3Config
from simulusion.data.sequence import one_hot_actions
from simulusion.training.task import Metrics, TrainingTask, register_task
from simulusion.training.tasks.common import SequenceDataConfig, mean_metrics, sequence_loaders
from simulusion.training.tasks.dreamer import (
    DreamerWorldModelTask,
    DreamerWorldModelTaskConfig,
)
from simulusion.training.tasks.iris import IRISWorldModelTask, IRISWorldModelTaskConfig

#: Image size every pixel model is trained at (Push-world's 60x60 frames are
#: resized by torchwm's loader; see validation/score.py for the way back).
MODEL_PX = 64


def log_steps(total: int, per_decade: int, start: int = 10) -> set[int]:
    if total < start:
        return {total}
    n = max(2, int(math.ceil(per_decade * math.log10(total / start))) + 1)
    pts = np.unique(np.round(np.logspace(math.log10(start), math.log10(total), n)).astype(int))
    return set(pts.tolist()) | {total}


@dataclass
class LogCheckpoints:
    """Log-spaced checkpoint schedule shared by the three tasks."""

    per_decade: int = 4
    start: int = 10


class _LogCheckpointMixin:
    """Save ``checkpoints/log_<step>`` at log-spaced steps."""

    _ckpt_at: set[int]

    def _init_log_ckpt(self, trainer: Any, sched: LogCheckpoints) -> None:
        budget = int(trainer.config.max_steps or self.max_steps())  # type: ignore[attr-defined]
        self._ckpt_at = log_steps(budget, sched.per_decade, sched.start) if sched.per_decade else set()

    def _maybe_log_ckpt(self) -> None:
        trainer = self.trainer  # type: ignore[attr-defined]
        step = trainer.iteration + 1  # this train_step's progress once it returns
        if step in self._ckpt_at:
            trainer.save_checkpoint(name=f"log_{step:08d}")


# ------------------------------------------------------------------- IRIS

@dataclass
class WMGIrisConfig(IRISWorldModelTaskConfig):
    log_ckpt: LogCheckpoints = field(default_factory=LogCheckpoints)


@register_task("wmg-iris-wm")
class WMGIrisWorldModelTask(_LogCheckpointMixin, IRISWorldModelTask):
    config_cls = WMGIrisConfig

    def setup(self, trainer: Any) -> None:
        super().setup(trainer)
        self._init_log_ckpt(trainer, self.config.log_ckpt)

    def train_step(self) -> Metrics:
        out = super().train_step()
        self._maybe_log_ckpt()
        return out


# ------------------------------------------------------------- Dreamer V1/V2

@dataclass
class WMGDreamerConfig(DreamerWorldModelTaskConfig):
    weight_decay: float = 0.0  # 0 keeps torchwm's Adam; > 0 switches to AdamW
    log_ckpt: LogCheckpoints = field(default_factory=LogCheckpoints)


@register_task("wmg-dreamer-wm")
class WMGDreamerWorldModelTask(_LogCheckpointMixin, DreamerWorldModelTask):
    config_cls = WMGDreamerConfig

    def setup(self, trainer: Any) -> None:
        super().setup(trainer)
        wd = float(self.config.weight_decay)
        if wd > 0:
            d = self.dreamer
            d.world_model_opt = torch.optim.AdamW(
                d.world_model_params, lr=float(self.args.model_learning_rate), weight_decay=wd)
            d._build_updates()  # rebind the GradientUpdate to the new optimiser
        self._init_log_ckpt(trainer, self.config.log_ckpt)

    def train_step(self) -> Metrics:
        out = super().train_step()
        self._maybe_log_ckpt()
        return out


# ---------------------------------------------------------------- DreamerV3

def _v3_default() -> DreamerV3Config:
    # Offline world-model training: no replay buffer, no CUDA graphs (the
    # windows come from the episode loader), and a sequence that fits our
    # 33-frame episodes.
    return DreamerV3Config(model_size="12m", train_seq_len=32, batch_size=16,
                           buffer_size=64, cuda_graphs=False, actor_dist="onehot")


@dataclass
class WMGDreamerV3Config:
    model: DreamerV3Config = field(default_factory=_v3_default)
    data: SequenceDataConfig = field(default_factory=SequenceDataConfig)
    action_dim: Optional[int] = None
    log_ckpt: LogCheckpoints = field(default_factory=LogCheckpoints)


def v3_tensors(batch: dict, action_dim: int, device: torch.device) -> tuple:
    """A loader batch in DreamerV3's replay layout (time-major).

    Entry ``t`` is ``x_t`` with the action ``a_{t-1}`` and reward ``r_{t-1 -> t}``
    that led to it; ``t = 0`` starts an episode window (``is_first``) with zero
    action and reward.
    """
    # The trainer's loader may already have moved the batch to the device.
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    frames = batch["frames"]  # (B, L, C, H, W) uint8
    B, L = frames.shape[:2]
    obs = frames.transpose(0, 1).contiguous()
    acts = one_hot_actions(batch["actions"].long(), action_dim).float()  # (B, L-1, A)
    prev = torch.cat([torch.zeros_like(acts[:, :1]), acts], 1).transpose(0, 1)
    zeros = torch.zeros(B, L - 1, device=device)
    first = torch.zeros(B, 1, device=device)
    rew = batch.get("rewards", zeros).float()
    rewards = torch.cat([first, rew], 1).transpose(0, 1)
    term = batch.get("terminated", zeros.bool()).float()
    is_terminal = torch.cat([first, term], 1).transpose(0, 1)
    is_first = torch.zeros(L, B, device=device)
    is_first[0] = 1.0
    return obs, prev, rewards, is_terminal, is_first


@register_task("wmg-dreamerv3-wm")
class WMGDreamerV3WorldModelTask(_LogCheckpointMixin, TrainingTask):
    """DreamerV3's world model alone, from recorded episodes (see module doc)."""

    config_cls = WMGDreamerV3Config
    default_max_steps = 10_000

    def setup(self, trainer: Any) -> None:
        from simulusion.models.dreamer_v3 import DreamerV3

        cfg = self.config
        args = cfg.model
        args.batch_size = cfg.data.batch_size
        self.batches, self.val, meta = sequence_loaders(
            cfg.data, trainer, sequence_length=int(args.train_seq_len),
            image_size=(MODEL_PX, MODEL_PX), require_actions=True)
        n = cfg.action_dim or (meta.action_dim if meta else None)
        if n is None:
            raise ValueError("Set action_dim or give the episode folder a meta.json.")
        self.action_dim = int(n)
        self.dreamer = DreamerV3(args, (3, MODEL_PX, MODEL_PX), self.action_dim,
                                 trainer.device, restore=False)
        self.args = args
        self._init_log_ckpt(trainer, cfg.log_ckpt)

    def _loss(self, batch: dict) -> torch.Tensor:
        d = self.dreamer
        with torch.amp.autocast(device_type=d.device.type, enabled=d.use_amp):
            loss, _ = d.world_model_loss(*v3_tensors(batch, self.action_dim, d.device))
        return loss

    def train_step(self) -> Metrics:
        d = self.dreamer
        for m in d.world_model_modules:
            m.train()
        loss = self._loss(next(self.batches))
        d._optimize(loss, d.world_model_opt, d.world_model_scaler, d.world_model_params,
                    "world_model")
        out = {"model_loss": float(loss.detach())}
        out |= {k: float(v) for k, v in d._metrics.items()
                if k.startswith("wm/") and torch.as_tensor(v).numel() == 1}
        self._maybe_log_ckpt()
        return out

    def evaluate(self) -> Metrics:
        if self.val is None:
            return {}
        rows = []
        for m in self.dreamer.world_model_modules:
            m.eval()
        with torch.no_grad():
            for i, batch in enumerate(self.val):
                if i >= self.config.data.val_batches:
                    break
                rows.append({"val_model_loss": float(self._loss(batch))})
        return mean_metrics(rows)

    def save_checkpoint(self, directory: Path) -> None:
        self.dreamer.save(str(directory / "dreamer_v3.pt"))

    def load_checkpoint(self, directory: Path) -> None:
        self.dreamer.restore_checkpoint(directory / "dreamer_v3.pt", map_location=self.trainer.device)


# ------------------------------------------------------------------- CLI

TASKS = {"iris": "wmg-iris-wm", "dreamer": "wmg-dreamer-wm", "dreamerv3": "wmg-dreamerv3-wm"}
DEFAULT_WD = {"iris": 0.01, "dreamer": 0.0, "dreamerv3": 0.0}


def overrides_for(model: str, episodes: str, out: str, name: str, steps: int, seed: int,
                  wd: str, batch: int | None, device: str | None, ckpt_per_decade: int,
                  extra: list[str]) -> list[str]:
    o = [f"data.path={episodes}", f"trainer.max_steps={steps}", f"trainer.seed={seed}",
         f"trainer.out_dir={out}", f"trainer.run_name={name}", "trainer.resume=auto",
         "trainer.export_world_model=false", "trainer.eval_every=0",
         f"trainer.checkpoint_every={max(1, steps // 10)}", "trainer.keep_checkpoints=1",
         "trainer.early_stopping_metric=null", "trainer.log_every=100",
         "data.num_workers=0", "data.val_fraction=0",
         f"log_ckpt.per_decade={ckpt_per_decade}"]
    if device:
        o.append(f"trainer.device={device}")
    if model == "iris":
        # 20 context frames + 1 (IRIS's window) fits the 33-frame episodes.
        o += ["model.reward_transform=none", "model.reward_loss=mse"]
        if wd != "default":
            o.append(f"model.weight_decay={float(wd)}")
        if batch:
            o += [f"data.batch_size={batch}", f"model.transformer_batch_size={batch}"]
    elif model == "dreamer":
        o += ["variant=dreamer-v2", "model.train_seq_len=32", "model.image_size=[64,64]"]
        if wd != "default":
            o.append(f"weight_decay={float(wd)}")
        if batch:
            o.append(f"data.batch_size={batch}")
    elif model == "dreamerv3":
        if wd != "default":
            o.append(f"model.weight_decay={float(wd)}")
        if batch:
            o.append(f"data.batch_size={batch}")
    return o + list(extra)


def train(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="run_torchwm train")
    ap.add_argument("--model", choices=sorted(TASKS), required=True)
    ap.add_argument("--episodes", required=True, help="folder from validation.prepare")
    ap.add_argument("--out", default="runs_val")
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wd", default="default", help="weight decay, or 'default'")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpts-per-decade", type=int, default=4)
    ap.add_argument("extra", nargs="*", help="further torchwm key=value overrides")
    a = ap.parse_args(argv)
    from simulusion.training.run import run

    run(task=TASKS[a.model], overrides=overrides_for(
        a.model, a.episodes, a.out, a.name, a.steps, a.seed, a.wd, a.batch, a.device,
        a.ckpts_per_decade, a.extra))


def grid(argv: list[str]) -> None:
    """The reduced validation grid: 2 sizes x 2 weight decays x 2 seeds per model."""
    ap = argparse.ArgumentParser(prog="run_torchwm grid")
    ap.add_argument("--data-dir", default="data/sweep")
    ap.add_argument("--envs", nargs="+", default=["life", "pushworld"])
    ap.add_argument("--models", nargs="+", default=["iris", "dreamer"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[300, 3000])
    ap.add_argument("--wds", nargs="+", default=["default", "1.0"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--out", default="runs_val")
    ap.add_argument("--run", action="store_true", help="run sequentially instead of printing")
    a = ap.parse_args(argv)
    py = sys.executable
    cmds: list[list[str]] = []
    for env, n in itertools.product(a.envs, a.sizes):
        eps = f"{a.out}/data/{env}_n{n}"
        cmds.append([py, "-m", "wm_grokking.validation.prepare", "--data", f"{a.data_dir}/{env}",
                     "--n-train", str(n), "--out", eps, "--overwrite"])
        for model, wd, seed in itertools.product(a.models, a.wds, a.seeds):
            wd_name = f"default{DEFAULT_WD[model]:g}" if wd == "default" else f"{float(wd):g}"
            name = f"{model}_{env}_n{n}_wd{wd_name}_s{seed}"
            cmds.append([py, "-m", "wm_grokking.validation.run_torchwm", "train", "--model", model,
                         "--episodes", eps, "--out", a.out, "--name", name,
                         "--steps", str(a.steps), "--seed", str(seed), "--wd", wd])
            cmds.append([py, "-m", "wm_grokking.validation.score", "--run", f"{a.out}/{name}",
                         "--data", f"{a.data_dir}/{env}", "--n-train", str(n)])
    for c in cmds:
        if a.run:
            subprocess.run(c, check=True)
        else:
            print(shlex.join(c))


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "grid"):
        print(__doc__)
        raise SystemExit(2)
    {"train": train, "grid": grid}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
