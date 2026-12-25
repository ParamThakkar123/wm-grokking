"""DreamerV3's world model (simulusion) on Push-world, scored like the CNN runs (D5).

    python -m wm_grokking.dreamer_wm --data data/habit/push_r0.997_b0.5 --n-train 1000 \\
        --steps 20000 --wd 0 --out runs/dreamer3_r0.997_b0.5_K4_n1000_wd0

The world model alone (encoder, categorical RSSM, decoder, reward and continue
heads; no actor or critic) learns from pixels: each grid is rendered at
``cell_px`` (60x60 for Push-world's 10x10 grids) and padded to 64x64. It trains
on random windows of ``--seq-len`` frames from the same training episodes as
``train.py`` (``load_data``: same ``--n-train`` / ``--data-seed`` subset), with
the state reset at each window start, so a short context in the middle of an
episode is something it has seen.

To predict the next grid for the probes it observes the K context frames
(``--history``, like the CNN's), steps the prior once with the action, decodes
the image and reads each cell back with ``decode_image`` (nearest palette
colour). The predicted step uses the prior's mode and evaluation runs under a
fixed RNG, so predictions are deterministic.

Outputs match ``train.py``: ``config.json`` (``model: dreamer3``),
``metrics.jsonl`` from ``M.evaluate`` at the same log-spaced steps,
``ckpt/step_*.pt`` and ``done.json``. ``common_swap`` loads these checkpoints
through :func:`load_predictor`.

Weight decay is LaProp's decoupled decay (``p *= 1 - lr * wd``), applied to
every world-model parameter (the CNN's AdamW exempts norms and biases).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wm_grokking.data.dataset import load_info, read_manifest
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.train import load_data, log_steps

SIZE = 64  # V3's CNN halves down to 4x4 from here


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--history", type=int, default=4, help="context frames K for the probes")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--per-layout", type=int, default=None)
    ap.add_argument("--switch-at", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=64, help="windows per batch")
    ap.add_argument("--seq-len", type=int, default=16, help="frames per window")
    ap.add_argument("--model-size", default="12m")
    ap.add_argument("--lr", type=float, default=None, help="default: DreamerV3's (4e-5)")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--evals-per-decade", type=int, default=30)
    ap.add_argument("--ckpts-per-decade", type=int, default=15)
    ap.add_argument("--eval-start", type=int, default=100)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--quiet", action="store_true")
    return ap


def v3_config(model_size: str, lr: float | None, wd: float, batch: int, seq_len: int):
    from simulusion.configs.dreamer_v3_config import DreamerV3Config

    c = DreamerV3Config(model_size=model_size)
    c.batch_size, c.train_seq_len, c.weight_decay = batch, seq_len, wd
    if lr is not None:
        c.learning_rate = lr
    c.buffer_size = 64  # unused (batches come from our episodes); keeps the buffer tiny
    c.cuda_graphs = False
    c.use_amp = False
    return c


def build_world_model(cfg_dict: dict, n_actions: int, device):
    from simulusion.models.dreamer_v3 import DreamerV3

    c = v3_config(cfg_dict["model_size"], cfg_dict["lr"], cfg_dict["wd"], cfg_dict["batch"], cfg_dict["seq_len"])
    return DreamerV3(c, (3, SIZE, SIZE), n_actions, device)


def render(grids: np.ndarray, cell_px: int) -> np.ndarray:
    """(..., H, W) grids -> (..., 3, 64, 64) uint8 frames, padded with black."""
    lead, (h, w) = grids.shape[:-2], grids.shape[-2:]
    img = P.encode_image(grids.reshape(-1, h, w), cell_px)  # (N, h*px, w*px, 3)
    ph, pw = SIZE - img.shape[1], SIZE - img.shape[2]
    assert ph >= 0 and pw >= 0, f"rendered frames {img.shape[1:3]} exceed {SIZE}"
    img = np.pad(img, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))
    return img.transpose(0, 3, 1, 2).reshape(*lead, 3, SIZE, SIZE)


def unrender(img: torch.Tensor, grid_hw: tuple[int, int], cell_px: int) -> np.ndarray:
    """(B, 3, 64, 64) decoder output in [0, 1] -> (B, H, W) cell indices."""
    h, w = grid_hw[0] * cell_px, grid_hw[1] * cell_px
    top, left = (SIZE - h) // 2, (SIZE - w) // 2
    x = (img[:, :, top:top + h, left:left + w].clamp(0, 1) * 255).round().to(torch.uint8)
    return P.decode_image(x.permute(0, 2, 3, 1).cpu().numpy(), cell_px, strict=False).astype(np.uint8)


def make_predictor(wm, n_actions: int, grid_hw: tuple[int, int], cell_px: int, batch: int = 256) -> M.Predictor:
    """``predict(frames, a, past)`` for ``M.call``: frames (B, K, H, W) or (B, H, W)."""
    dev = wm.device
    key = wm.image_keys[0]

    @torch.no_grad()
    def predict(s: np.ndarray, a: np.ndarray, past: np.ndarray | None = None):
        if s.ndim == 3:
            s = s[:, None]
        if past is None:
            past = np.full((len(s), s.shape[1] - 1), n_actions, dtype=np.int64)
        for m in wm.world_model_modules:
            m.eval()
        out = []
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(0)
            for i in range(0, len(s), batch):
                fr, ac, pa = s[i:i + batch], a[i:i + batch], past[i:i + batch]
                B, K = fr.shape[:2]
                # Context frames before the episode start repeat the first frame and
                # have past action ``none``: reset the state at the first real frame.
                first = (pa == n_actions).sum(1) if K > 1 else np.zeros(B, dtype=np.int64)
                obs = torch.as_tensor(render(fr, cell_px), device=dev).transpose(0, 1)  # (K, B, 3, 64, 64)
                prev = torch.zeros(K, B, n_actions, device=dev)
                if K > 1:
                    pa_t = torch.as_tensor(pa, device=dev).clamp(max=n_actions - 1)
                    prev[1:] = F.one_hot(pa_t, n_actions).float().transpose(0, 1)
                is_first = torch.as_tensor(np.arange(K)[:, None] <= first[None], device=dev).float().unsqueeze(-1)
                embed = wm.obs_encoder(wm.preprocess(obs))
                post, _ = wm.rssm.observe_rollout(embed, prev * (1 - is_first), is_first,
                                                  wm.rssm.init_state(B, dev))
                last = {k: v[-1] for k, v in post.items()}
                act = F.one_hot(torch.as_tensor(ac, device=dev).long(), n_actions).float()
                prior = wm.rssm.imagine_step(last, act)
                mode = F.one_hot(prior["logit"].argmax(-1), prior["logit"].shape[-1]).float()
                feat = wm.rssm.get_feat({**prior, "stoch": mode})
                out.append(unrender(wm.obs_decoder(feat)[key], grid_hw, cell_px))
        return {"grid": np.concatenate(out)}

    return predict


def save_ckpt(wm, path: Path, step: int, config: dict, opt: bool = False) -> None:
    state = {"modules": [m.state_dict() for m in wm.world_model_modules], "step": step, "config": config}
    if opt:
        state["opt"] = wm.world_model_opt.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_predictor(ckpt: Path, info, device) -> tuple[M.Predictor, int]:
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    c = ck["config"]
    wm = build_world_model(c, info.n_actions, device)
    for m, sd in zip(wm.world_model_modules, ck["modules"]):
        m.load_state_dict(sd)
    hw = (int(c["grid_hw"][0]), int(c["grid_hw"][1]))
    return make_predictor(wm, info.n_actions, hw, c["cell_px"]), ck["step"]


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    info = load_info(args.data)
    spec = read_manifest(args.data)["spec"]
    cell_px = int(spec["cell_px"])
    train, eval_splits, replay, swaps = load_data(args)
    hist = M.Hist(args.history, info.n_actions)
    n_ep, T = train.actions.shape
    grid_hw = (int(train.states.shape[2]), int(train.states.shape[3]))
    frames = render(train.states, cell_px)  # (N, T+1, 3, 64, 64) uint8, ~400 MB for n=1000
    L = min(args.seq_len, T + 1)

    config = {**vars(args), "model": "dreamer3", "env": info.name, "seq_len": L, "lr": args.lr,
              "cell_px": cell_px, "grid_hw": list(grid_hw),
              "policy": spec.get("policy"), "p_repeat": spec.get("p_repeat"), "p_bump": spec.get("p_bump", 0.0),
              "bump_mode": spec.get("bump_mode", "repeat"),
              "n_train_episodes": int(n_ep), "n_train_transitions": int(n_ep * T)}
    wm = build_world_model(config, info.n_actions, device)
    config["lr"] = float(wm.args.learning_rate)
    config["n_params"] = int(sum(p.numel() for p in wm.world_model_params))

    step = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        for m, sd in zip(wm.world_model_modules, ck["modules"]):
            m.load_state_dict(sd)
        wm.world_model_opt.load_state_dict(ck["opt"])
        step = ck["step"]
        rng = np.random.default_rng([args.seed, step])
        mp = out / "metrics.jsonl"
        if mp.exists():
            keep = [x for x in mp.read_text().splitlines() if x.strip() and json.loads(x)["step"] <= step]
            mp.write_text("".join(f"{x}\n" for x in keep))
    else:
        (out / "metrics.jsonl").write_text("")
    (out / "config.json").write_text(json.dumps(config, indent=1))

    eval_at = set(log_steps(args.steps, args.evals_per_decade, args.eval_start))
    ckpt_at = set(log_steps(args.steps, args.ckpts_per_decade, args.eval_start))
    predict = make_predictor(wm, info.n_actions, grid_hw, cell_px, batch=args.eval_batch)

    rewards = train.rewards.astype(np.float32)
    running: dict[str, float] = {}
    n_running, t0, last = 0, time.time(), {}
    while step < args.steps:
        ei = rng.integers(0, n_ep, args.batch)
        t0s = rng.integers(0, T + 2 - L, args.batch)
        ti = t0s[:, None] + np.arange(L)[None]  # (B, L) frame indices
        obs = torch.as_tensor(frames[ei[:, None], ti], device=device).transpose(0, 1)
        prev_a = np.where(np.arange(L)[None] > 0, train.actions[ei[:, None], np.clip(ti - 1, 0, None)], 0)
        prev = F.one_hot(torch.as_tensor(prev_a, device=device).long(), info.n_actions).float().transpose(0, 1)
        prev[0] = 0
        rew = torch.as_tensor(np.where(np.arange(L)[None] > 0, rewards[ei[:, None], np.clip(ti - 1, 0, None)], 0),
                              device=device).transpose(0, 1)
        is_first = torch.zeros(L, args.batch, device=device)
        is_first[0] = 1
        for m in wm.world_model_modules:
            m.train()
        loss, _ = wm.world_model_loss(obs, prev, rew, torch.zeros_like(rew), is_first)
        wm._optimize(loss, wm.world_model_opt, wm.world_model_scaler, wm.world_model_params, "world_model")
        step += 1
        parts = {"loss": float(loss.detach())} | {
            k.replace("wm/", "loss_"): float(v) for k, v in wm._metrics.items() if k.startswith("wm/")}
        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + v
        n_running += 1

        if step in eval_at:
            row = {"step": step, "time_s": round(time.time() - t0, 1),
                   **{k: v / n_running for k, v in running.items()}}
            row |= M.evaluate(eval_splits, predict, replay=replay[0], replay_null=replay[1], h=hist, swaps=swaps)
            running, n_running = {}, 0
            with open(out / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            last = row
            if not args.quiet:
                print(f"step {step:>6}  loss {row['loss']:.2f}  new {row['test_new/grid_acc']:.3f}  "
                      f"swap {row.get('test_new/swap/swap_acc', float('nan')):.3f}  "
                      f"habit {row.get('test_new/swap/habit_rate', float('nan')):.3f}  "
                      f"blocked {row.get('test_new/swap/blocked_acc', float('nan')):.3f}  "
                      f"{row['time_s']:.0f}s", flush=True)
        if step in ckpt_at:
            save_ckpt(wm, out / "ckpt" / f"step_{step:08d}.pt", step, config)
        if step in eval_at or step in ckpt_at or step % 1000 == 0:
            save_ckpt(wm, out / "last.pt", step, config, opt=True)
    save_ckpt(wm, out / "last.pt", step, config, opt=True)
    (out / "done.json").write_text(json.dumps({"step": step, "final": last}, indent=1))
    return last


if __name__ == "__main__":
    main()
