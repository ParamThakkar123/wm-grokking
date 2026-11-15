"""Score IRIS / Dreamer validation runs with the main tier's grid metrics.

    python -m wm_grokking.validation.score --run runs_val/iris_pushworld_n300_wd1_s0 \
        --data data/pushworld --n-train 300

For every checkpoint of the run (``checkpoints/log_*`` and ``step_*``), the
world model is wrapped as a ``wm_grokking.eval.metrics`` predictor:

  grid -> render (exact blocks) -> resize to the model's 64x64, exactly as
  torchwm's episode loader does -> encode one frame -> step with the action ->
  decode the predicted frame -> resize back to native size -> decode_image
  (nearest palette colour at each block centre) -> grid.

So one-step, rule-probe, replay-probe and rollout metrics are computed by the
same code as for the main tier. Rollouts feed the decoded grid back in (the
model sees its own prediction, re-rendered). ``latent_rollout`` additionally
rolls the model forward in its own latent state for the whole episode, decoding
a grid at every step, which is how IRIS and Dreamer imagine.

The evaluation splits are built by ``wm_grokking.train.load_data`` with the same
``--n-train`` / ``--per-layout`` / ``--data-seed`` as the run's episodes, so
the train subset, ``test_same`` and the replay probe match the main tier's.

Prediction is deterministic for IRIS (most likely token) and DreamerV3 (most
likely latent class) and for Dreamer V1 (zero noise = prior mean). Dreamer V2's
prior is sampled, under a fixed seed per call.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from wm_grokking.data.dataset import EnvInfo, Split, load_info
from wm_grokking.envs import life as L
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.validation.run_torchwm import MODEL_PX

CELL_PX = {"life": 4, "pushworld": 6}


# --------------------------------------------------------------- rendering

def render(grids: np.ndarray, info: EnvInfo) -> np.ndarray:
    mod = L if info.name == "life" else P
    return mod.encode_image(grids, CELL_PX[info.name])


def to_model_frames(images: np.ndarray, device: torch.device) -> torch.Tensor:
    """(B, h, w, 3) uint8 -> (B, 3, 64, 64) uint8, resized like torchwm's loader."""
    x = torch.as_tensor(images, device=device).permute(0, 3, 1, 2)
    if tuple(x.shape[-2:]) != (MODEL_PX, MODEL_PX):
        x = F.interpolate(x.float(), size=(MODEL_PX, MODEL_PX), mode="bilinear",
                          align_corners=False, antialias=True).round().clamp(0, 255).to(torch.uint8)
    return x.contiguous()


def to_grids(frames01: torch.Tensor, info: EnvInfo) -> np.ndarray:
    """(B, 3, 64, 64) in [0, 1] -> grids, via the native resolution."""
    x = frames01.float().clamp(0, 1) * 255.0
    px = CELL_PX[info.name]
    native = (info.height * px, info.width * px)
    if tuple(x.shape[-2:]) != native:
        x = F.interpolate(x, size=native, mode="bilinear", align_corners=False, antialias=True)
    img = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    mod = L if info.name == "life" else P
    return mod.decode_image(img, px, strict=False).astype(np.uint8)


# ------------------------------------------------------------ world models

class DreamerV3WorldModel:
    """encode / step / decode for torchwm's DreamerV3 (no torchwm wrapper exists).

    One context frame is filtered through the posterior; ``step`` takes the
    prior with the most likely latent class (deterministic).
    """

    def __init__(self, dreamer: Any) -> None:
        self.d = dreamer
        for m in dreamer.world_model_modules:
            m.eval()
        self.device = dreamer.device
        self.key = next(iter(dreamer.obs_space))

    def _mode(self, state: dict) -> dict:
        logit = state["logit"]
        stoch = F.one_hot(logit.argmax(-1), logit.shape[-1]).to(logit.dtype)
        return {**state, "stoch": stoch}

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> dict:
        """frames (B, 3, 64, 64) uint8."""
        d = self.d
        b = frames.shape[0]
        embed = d.obs_encoder(d.preprocess({self.key: frames}))
        state = d.rssm.init_state(b, self.device)
        zero = torch.zeros(b, d.action_size, device=self.device)
        post, _ = d.rssm.observe_step(state, zero, embed, torch.ones(b, 1, device=self.device))
        return self._mode(post)

    @torch.no_grad()
    def step(self, state: dict, action: torch.Tensor) -> dict:
        a = F.one_hot(action.long(), self.d.action_size).float()
        return self._mode(self.d.rssm.imagine_step(state, a))

    @torch.no_grad()
    def decode(self, state: dict) -> torch.Tensor:
        return self.d.obs_decoder(self.d.rssm.get_feat(state))[self.key].clamp(0, 1)


class TorchwmAdapter:
    """One interface over torchwm's IRIS / Dreamer world models and ours for V3."""

    def __init__(self, family: str, wm: Any, action_dim: int, device: torch.device) -> None:
        self.family, self.wm, self.action_dim, self.device = family, wm, action_dim, device

    def encode(self, frames: torch.Tensor) -> Any:
        if self.family == "dreamerv3":
            return self.wm.encode(frames)
        return self.wm.encode(frames[:, None])  # torchwm: (B, T, C, H, W)

    def step(self, state: Any, actions: np.ndarray) -> Any:
        a = torch.as_tensor(actions, device=self.device).long()
        if self.family == "dreamerv3":
            return self.wm.step(state, a)
        if self.family == "iris":
            return self.wm.step(state, a).state
        onehot = F.one_hot(a, self.action_dim).float()
        stepper = self.wm.stepper
        if self.family == "dreamer-v1":  # Gaussian prior: zero noise = its mean
            noise = torch.zeros(a.shape[0], int(stepper.dreamer.args.stoch_size), device=self.device)
            with torch.no_grad():
                return stepper.imagine(state, onehot, noise=noise).state
        return self.wm.step(state, onehot).state

    def decode(self, state: Any) -> torch.Tensor:
        return self.wm.decode(state)


def load_checkpoint(run_dir: str | Path, ckpt: str | Path, action_dim: int,
                    device: str | torch.device) -> TorchwmAdapter:
    """Rebuild the run's model from its ``config.yaml`` and load ``ckpt``."""
    from simulusion.training.run import resolve_run_config

    run_dir, ckpt = Path(run_dir), Path(ckpt)
    device = torch.device(device)
    task_cls, _, cfg, _ = resolve_run_config(run_dir / "config.yaml")
    task_dir = ckpt / "task"
    if task_cls.name == "wmg-iris-wm":
        from simulusion.models.iris_agent import IRISAgent
        from simulusion.world_model.iris import IRISTokenWorldModel

        model_cfg = copy.deepcopy(cfg.model)
        model_cfg.use_amp = False
        agent = IRISAgent(config=model_cfg, action_size=action_dim, device=device)
        agent.load(str(task_dir / "agent.pt"))
        return TorchwmAdapter("iris", IRISTokenWorldModel(agent, sample=False), action_dim, device)
    if task_cls.name == "wmg-dreamer-wm":
        from simulusion.training.tasks.dreamer import _core_cls
        from simulusion.world_model.dreamer import DreamerWorldModel

        args = copy.deepcopy(cfg.model)
        args.batch_size, args.buffer_size = cfg.data.batch_size, 1
        dreamer = _core_cls(cfg.variant)(args, (3, MODEL_PX, MODEL_PX), action_dim, device,
                                         restore=False)
        dreamer.restore_checkpoint(task_dir / "dreamer.pt", map_location=device)
        family = "dreamer-v2" if cfg.variant == "dreamer-v2" else "dreamer-v1"
        return TorchwmAdapter(family, DreamerWorldModel(dreamer), action_dim, device)
    if task_cls.name == "wmg-dreamerv3-wm":
        from simulusion.models.dreamer_v3 import DreamerV3

        args = copy.deepcopy(cfg.model)
        args.batch_size = cfg.data.batch_size
        dreamer = DreamerV3(args, (3, MODEL_PX, MODEL_PX), action_dim, device, restore=False)
        dreamer.restore_checkpoint(task_dir / "dreamer_v3.pt", map_location=device)
        return TorchwmAdapter("dreamerv3", DreamerV3WorldModel(dreamer), action_dim, device)
    raise ValueError(f"{run_dir} is not a wm-grokking validation run ({task_cls.name}).")


# -------------------------------------------------------------- predictors

def frame_predictor(model: TorchwmAdapter, info: EnvInfo, batch: int = 256,
                    seed: int = 0) -> M.Predictor:
    """A ``metrics`` predictor: grids and actions in, decoded next grids out."""

    def predict(s: np.ndarray, a: np.ndarray) -> M.Prediction:
        torch.manual_seed(seed)  # only Dreamer V2 samples; keeps it reproducible
        out = []
        with torch.no_grad():
            for i in range(0, len(s), batch):
                frames = to_model_frames(render(s[i:i + batch], info), model.device)
                state = model.step(model.encode(frames), a[i:i + batch])
                out.append(to_grids(model.decode(state), info))
        grid = np.concatenate(out)
        res: M.Prediction = {"grid": grid}
        if info.name == "pushworld":
            res["solved"] = P.is_solved(grid)  # read off the predicted state
        return res

    return predict


def latent_rollout(split: Split, model: TorchwmAdapter, info: EnvInfo,
                   horizons: tuple[int, ...] = M.HORIZONS, batch: int = 256,
                   seed: int = 0) -> dict[str, float]:
    """Encode the first frame, then step in latent space for the whole episode."""
    torch.manual_seed(seed)
    n, steps = split.actions.shape
    ok_all = np.ones(n, bool)
    correct = np.zeros(n, np.int64)
    hits = {k: np.zeros(n, bool) for k in horizons}
    cells = {k: np.zeros(n) for k in horizons}
    with torch.no_grad():
        for i in range(0, n, batch):
            sl = slice(i, i + batch)
            state = model.encode(to_model_frames(render(split.states[sl, 0], info), model.device))
            ok = np.ones(len(split.states[sl]), bool)
            for t in range(steps):
                state = model.step(state, split.actions[sl, t])
                g = to_grids(model.decode(state), info)
                truth = split.states[sl, t + 1]
                same = (g == truth).all(axis=(1, 2))
                ok &= same
                correct[sl] += ok
                if t + 1 in horizons:
                    hits[t + 1][sl] = same
                    cells[t + 1][sl] = (g == truth).mean(axis=(1, 2))
            ok_all[sl] = ok
    res = {f"latent_rollout_grid_acc@{k}": float(hits[k].mean()) for k in horizons if k <= steps}
    res |= {f"latent_rollout_cell_acc@{k}": float(cells[k].mean()) for k in horizons if k <= steps}
    res["latent_rollout_steps_correct"] = float(correct.mean())
    return res


# --------------------------------------------------------------------- CLI

def checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """(step, dir) for every complete checkpoint; log_* wins over step_* at equal steps."""
    found: dict[int, Path] = {}
    root = run_dir / "checkpoints"
    for d in sorted(root.glob("step_*")) + sorted(root.glob("log_*")):
        if (d / "checkpoint.json").exists():
            found[int(d.name.split("_")[1])] = d
    return sorted(found.items())


def eval_sets(data: str, n_train: int | None, per_layout: int | None, data_seed: int,
              n_eval: int) -> tuple[dict[str, Split], Any]:
    from wm_grokking.train import build_parser, load_data

    argv = ["--data", data, "--out", "unused", "--data-seed", str(data_seed), "--n-eval", str(n_eval)]
    if n_train is not None:
        argv += ["--n-train", str(n_train)]
    if per_layout is not None:
        argv += ["--per-layout", str(per_layout)]
    _, ev, replays, _swaps = load_data(build_parser().parse_args(argv))
    return ev, replays  # (replay probe on train, the same switch on test_new)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True, help="the split directory the episodes came from")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--per-layout", type=int, default=None)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only", choices=["all", "log", "last"], default="all")
    ap.add_argument("--no-latent", action="store_true", help="skip the latent rollout")
    a = ap.parse_args(argv)
    run = Path(a.run)
    info = load_info(a.data)
    ev, (replay, replay_null) = eval_sets(a.data, a.n_train, a.per_layout, a.data_seed, a.n_eval)
    out = run / "wmg_scores.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(x)["step"] for x in out.read_text().splitlines() if x.strip()}
    todo = checkpoints(run)
    if a.only == "log":
        todo = [(s, d) for s, d in todo if d.name.startswith("log_")]
    elif a.only == "last":
        todo = todo[-1:]
    for step, ckpt in todo:
        if step in done:
            continue
        model = load_checkpoint(run, ckpt, info.n_actions, a.device)
        pred = frame_predictor(model, info)
        row: dict[str, Any] = {"step": step, "checkpoint": ckpt.name}
        row |= M.evaluate(ev, pred, replay=replay, replay_null=replay_null)
        if not a.no_latent:
            row |= {f"test_new/{k}": v for k, v in latent_rollout(ev["test_new"], model, info).items()}
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"step {step:>8}  new {row.get('test_new/grid_acc', float('nan')):.3f}  "
              f"rule {row.get('rule_probe/rule_acc', float('nan')):.3f}  "
              f"copy {row.get('replay/copy_rate', float('nan')):.3f}", flush=True)


if __name__ == "__main__":
    main()
