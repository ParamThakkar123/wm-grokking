"""Train a grid world model on next-step prediction (main and CNN tiers).

    python -m wm_grokking.train --data data/life --model transformer \
        --n-train 1000 --wd 0.1 --steps 100000 --out runs/life_tf_n1000_wd0.1_s0

Loss: cross-entropy over the next code of every cell, plus (Push-world) MSE on
the reward and BCE on "the level is solved after this step", which is the
episode-end signal of the env with ``terminate_on_solve=True``.

Optimiser: AdamW, linear warm-up then constant learning rate (grokking needs
long runs at a fixed rate). Weight decay applies to every weight matrix and
embedding, not to biases or LayerNorm parameters.

Outputs in ``--out``:
  config.json      the arguments and the dataset size actually used
  metrics.jsonl    one line per evaluation (log-spaced steps): losses,
                   parameter norm, and every metric from eval/metrics.py
  ckpt/step_*.pt   model weights at log-spaced steps
  last.pt          weights + optimiser + RNG state, for --resume
  done.json        written when the run finishes (the sweep skips such runs)

``--n-train`` takes the first n episodes of a fixed permutation of the train
split (``--data-seed``), so smaller datasets are subsets of larger ones. With
``--per-layout E`` it takes E episodes from each of ceil(n/E) layouts instead
(data diversity; the dataset needs at least E episodes per layout).

Evaluation splits: a train subset (memorisation); ``test_same``, generated
for this run from its own training layouts with the data policy (new action
sequences; the written test_same would mostly use layouts outside a small
subset); ``test_new``; ``rule_probe``; and the replay probe (``replay/*``):
training trajectories with the actions switched from ``--switch-at`` on,
with its null (``replay_null/*``: the same switch on unseen test_new
trajectories).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wm_grokking.data import generate as G
from wm_grokking.data.dataset import Split, load_info, load_split, read_manifest
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.models import build_model
from wm_grokking.models.augment import D4


def log_steps(total: int, per_decade: int, start: int = 1) -> list[int]:
    """Roughly ``per_decade`` integer steps per factor of 10, up to and including ``total``."""
    if total < start:
        return [total]
    n = max(2, int(math.ceil(per_decade * math.log10(total / start))) + 1)
    pts = np.unique(np.round(np.logspace(math.log10(start), math.log10(total), n)).astype(int))
    return sorted(set(pts.tolist()) | {total})


def param_groups(model: torch.nn.Module, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim >= 2 or name.endswith("pos") else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def param_norm(model: torch.nn.Module) -> float:
    return float(torch.stack([p.detach().float().pow(2).sum() for p in model.parameters()]).sum().sqrt())


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="split directory written by data.generate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=["transformer", "cnn"], default="transformer")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4, help="attention heads (transformer)")
    ap.add_argument("--kernel", type=int, default=3, help="conv kernel (cnn)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--history", type=int, default=1,
                    help="frames the model sees (K; K-1 previous ones), as Dreamer/IRIS condition on history")
    ap.add_argument("--past-actions", action="store_true",
                    help="also give the model the K-1 previous actions")
    ap.add_argument("--n-train", type=int, default=None, help="train episodes used (default: all)")
    ap.add_argument("--data-seed", type=int, default=0, help="permutation that picks the subset")
    ap.add_argument("--per-layout", type=int, default=None,
                    help="episodes per layout (data diversity); default: random episodes")
    ap.add_argument("--augment", action="store_true", help="random D4 rotation/flip per sample")
    ap.add_argument("--switch-at", type=int, default=16, help="replay probe: step where actions switch")
    ap.add_argument("--action-dropout", type=float, default=0.0,
                    help="probability that a sample's action is replaced by \"none\" (zero action planes)")
    ap.add_argument("--relabel", type=float, default=0.0,
                    help="probability that a sample gets a random action and targets from the exact rule "
                         "(Push-world; history frames stay real)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--head-weight", type=float, default=1.0, help="weight of reward/done losses")
    ap.add_argument("--evals-per-decade", type=int, default=10)
    ap.add_argument("--ckpts-per-decade", type=int, default=4)
    ap.add_argument("--eval-start", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=1000,
                    help="also write the resume point (last.pt) every this many steps; 0 = only at evals")
    ap.add_argument("--n-eval", type=int, default=256, help="episodes per eval split (train subset too)")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--eval-batch", type=int, default=256, help="batch size for evaluation (GPU memory)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--quiet", action="store_true")
    return ap


def drop_actions(a: torch.Tensor, p: float, none: int, gen: torch.Generator) -> torch.Tensor:
    """Each action becomes ``none`` with probability p; no RNG draw when p = 0."""
    if p <= 0:
        return a
    return torch.where(torch.rand(a.shape, device=a.device, generator=gen) < p, torch.full_like(a, none), a)


def relabel(s_cur: torch.Tensor, a: torch.Tensor, s1: torch.Tensor, rew: torch.Tensor,
            done: torch.Tensor, q: float, n_actions: int, gen: torch.Generator):
    """With probability q a sample gets a uniform random action and the exact-rule targets
    (next grid, reward, solved) for its current frame ``s_cur``; no RNG draw when q = 0."""
    if q <= 0:
        return a, s1, rew, done
    pick = torch.rand(a.shape, device=a.device, generator=gen) < q
    a2 = torch.randint(0, n_actions, a.shape, device=a.device, generator=gen)
    if not bool(pick.any()):
        return a, s1, rew, done
    cur = s_cur[pick].cpu().numpy()
    nxt = P.transition(cur, a2[pick].cpu().numpy())
    r_new = torch.as_tensor(P.step_reward(cur, nxt), device=rew.device, dtype=rew.dtype)
    d_new = torch.as_tensor(P.is_solved(nxt), device=done.device, dtype=done.dtype)
    a, s1, rew, done = a.clone(), s1.clone(), rew.clone(), done.clone()
    a[pick] = a2[pick]
    s1[pick] = torch.as_tensor(nxt, device=s1.device).to(s1.dtype)
    rew[pick], done[pick] = r_new, d_new
    return a, s1, rew, done


def select_train(full: Split, n: int | None, per_layout: int | None, seed: int) -> np.ndarray:
    """Indices of the training subset; nested in n for a fixed seed and per_layout."""
    rng = np.random.default_rng(seed)
    n = len(full) if n is None else min(n, len(full))
    if per_layout is None:
        return np.sort(rng.permutation(len(full))[:n])
    assert full.layouts is not None, "per-layout selection needs layout hashes in the manifest"
    groups: dict[str, list[int]] = {}
    for i, lay in enumerate(full.layouts):
        groups.setdefault(lay, []).append(i)
    names = sorted(groups)
    short = [k for k in names if len(groups[k]) < per_layout]
    if short:
        raise ValueError(f"{len(short)} layouts have fewer than {per_layout} episodes")
    picked: list[int] = []
    for j in rng.permutation(len(names)):
        eps = groups[names[j]]
        picked += [eps[i] for i in rng.permutation(len(eps))[:per_layout]]
        if len(picked) >= n:
            break
    return np.sort(np.array(picked[:n]))


def make_test_same(full: Split, train: Split, spec, n: int, seed: int) -> Split:
    """New action sequences from this run's own training layouts (data policy)."""
    rng = np.random.default_rng(seed + 7919)
    firsts, seen = [], set()
    for st in train.states[:, 0]:
        h = G.grid_hash(st)
        if h not in seen:
            seen.add(h)
            firsts.append(st)
    used = {G.seq_hash(st[0], a) for st, a in zip(full.states, full.actions)}
    layouts = np.stack([firsts[i % len(firsts)] for i in range(n)])
    r, ok = spec.rollout(layouts, rng)
    keep = ok & np.array([G.seq_hash(st[0], a) not in used for st, a in zip(r.states, r.actions)])
    st, ac = r.states[keep], r.actions[keep]
    extra = spec.extra_obs(st)
    return Split("test_same", st, ac, spec.rewards(st, ac).astype(np.float32),
                 extra.get("solved"), None, [f"gen_{i:06d}" for i in range(len(st))])


def load_data(args: argparse.Namespace):
    full = load_split(args.data, "train")
    spec = G.spec_from_manifest(read_manifest(args.data))
    train = full.take(select_train(full, args.n_train, args.per_layout, args.data_seed))
    ev = {
        "train": train.take(np.arange(min(args.n_eval, len(train)))),  # memorisation
        "test_same": make_test_same(full, train, spec, args.n_eval, args.data_seed),
        "test_new": load_split(args.data, "test_new", args.n_eval),
        "rule_probe": load_split(args.data, "rule_probe"),
    }
    info = load_info(args.data)
    h = M.Hist(getattr(args, "history", 1), info.n_actions)
    replay = M.make_replay_switch(ev["train"], spec, args.switch_at, seed=args.data_seed, h=h)
    null = M.make_replay_switch(ev["test_new"], spec, args.switch_at, seed=args.data_seed, h=h)
    swaps = {name: M.make_swap_set(ev[name], spec, h, info.n_actions, seed=args.data_seed)
             for name in ("train", "test_new")}
    return train, ev, (replay, null), swaps


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    use_bf16 = args.precision == "bf16" and device.type == "cuda"
    torch.manual_seed(args.seed)

    info = load_info(args.data)
    if not (0 <= args.action_dropout <= 1 and 0 <= args.relabel <= 1):
        raise ValueError("--action-dropout and --relabel are probabilities in [0, 1]")
    if args.action_dropout > 0 and args.model != "cnn":
        raise ValueError("--action-dropout needs the cnn model (the transformer has no \"none\" action)")
    if args.action_dropout > 0 and args.relabel > 0:
        print("warning: a relabelled sample can also lose its action (random-action target, no action input)")
    if (args.relabel > 0 or args.action_dropout > 0) and info.name != "pushworld":
        raise ValueError("--relabel and --action-dropout need Push-world data (Life's \"none\" would hit its no-op)")
    train, eval_splits, replay, swaps = load_data(args)
    hist = M.Hist(args.history, info.n_actions)
    # Episodes stay whole on the device; a sample is a flat (episode, step)
    # index, and its history frames are gathered in place.
    E = torch.as_tensor(train.states, device=device)  # (N, T+1, H, W)
    EA = torch.as_tensor(train.actions, device=device)  # (N, T)
    ER = torch.as_tensor(train.rewards, device=device)  # (N, T)
    ED = torch.as_tensor(train.solved, device=device).float() if train.solved is not None else None
    n_ep, T = EA.shape
    koff = torch.arange(args.history, device=device) - (args.history - 1)  # -(K-1) .. 0

    def gather(idx: torch.Tensor):
        i, t = idx // T, idx % T
        if args.history == 1:
            s_b = E[i, t]
            past = None
        else:
            fi = (t[:, None] + koff[None]).clamp(min=0)
            s_b = E[i[:, None], fi]  # (B, K, H, W)
            pi = t[:, None] + koff[None, :-1]
            past = torch.where(pi >= 0, EA[i[:, None], pi.clamp(min=0)],
                               torch.full_like(pi, info.n_actions))
            if not args.past_actions:
                past = None
        return s_b, EA[i, t], E[i, t + 1].long(), past, i, t

    model = build_model(args.model, info, args.width, args.layers, args.heads,
                        args.kernel, args.dropout, args.history, args.past_actions).to(device)
    opt = torch.optim.AdamW(param_groups(model, args.wd), lr=args.lr, betas=(0.9, args.beta2))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / max(1, args.warmup)))
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    fix_gen = torch.Generator(device=device)  # dropout/relabel draws; keeps `gen` (batches, augmentation) as without the flags
    fix_gen.manual_seed(args.seed + 1)

    aug = D4(info) if args.augment else None
    n_layouts = len({G.grid_hash(x) for x in train.states[:, 0]})
    dspec = read_manifest(args.data)["spec"]
    config = {**vars(args), "env": info.name,
              "policy": dspec.get("policy"), "p_repeat": dspec.get("p_repeat"),
              "p_bump": dspec.get("p_bump", 0.0), "bump_mode": dspec.get("bump_mode", "repeat"),
              "n_train_episodes": len(train),
              "n_train_layouts": n_layouts, "n_test_same": len(eval_splits["test_same"]),
              "n_train_transitions": int(n_ep * T),
              "n_params": sum(p.numel() for p in model.parameters())}
    step = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())  # map_location moved it; RNG state must be a CPU ByteTensor
        if "fix_gen" in ck:
            fix_gen.set_state(ck["fix_gen"].cpu())
        step = ck["step"]
        # drop rows logged after the saved state; they will be re-evaluated
        mp = out / "metrics.jsonl"
        if mp.exists():
            keep = [x for x in mp.read_text().splitlines() if x.strip() and json.loads(x)["step"] <= step]
            mp.write_text("".join(f"{x}\n" for x in keep))
    else:
        (out / "metrics.jsonl").write_text("")
    (out / "config.json").write_text(json.dumps(config, indent=1))

    eval_at = set(log_steps(args.steps, args.evals_per_decade, args.eval_start))
    ckpt_at = set(log_steps(args.steps, args.ckpts_per_decade, args.eval_start))
    predict = M.model_predictor(model, device, batch=args.eval_batch, autocast=use_bf16)

    def save_last() -> None:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "gen": gen.get_state(), "fix_gen": fix_gen.get_state(), "step": step, "config": config}, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")

    running: dict[str, float] = {}
    n_running = 0
    t0 = time.time()
    last: dict = {}
    model.train()
    while step < args.steps:
        idx = torch.randint(0, n_ep * T, (args.batch,), device=device, generator=gen)
        s_b, a_b, s1_b, past_b, ei, ti = gather(idx)
        r_b = ER[ei, ti]
        d_b = ED[ei, ti + 1] if ED is not None else None
        if args.relabel > 0:
            cur = s_b if s_b.dim() == 3 else s_b[:, -1]
            a_b, s1_b, r_b, d_b = relabel(cur, a_b, s1_b, r_b, d_b, args.relabel, info.n_actions, fix_gen)
        if aug is not None:
            if past_b is None:
                s_b, a_b, s1_b = aug.batch(s_b, a_b, s1_b, gen)
            else:
                s_b, a_b, s1_b, past_b = aug.batch(s_b, a_b, s1_b, gen, past_b)
        a_b = drop_actions(a_b, args.action_dropout, info.n_actions, fix_gen)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            o = model(s_b, a_b, past_b)
            cell = F.cross_entropy(o["logits"].float().reshape(-1, info.n_values), s1_b.reshape(-1))
            loss = cell
            parts = {"loss_cell": cell}
            if ED is not None:
                rew = F.mse_loss(o["reward"].float(), r_b)
                done = F.binary_cross_entropy_with_logits(o["done"].float(), d_b)
                loss = loss + args.head_weight * (rew + done)
                parts |= {"loss_reward": rew, "loss_done": done}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        sched.step()
        step += 1
        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + float(v.detach())
        n_running += 1

        if step in eval_at:
            row = {"step": step, "time_s": round(time.time() - t0, 1),
                   "lr": sched.get_last_lr()[0], "param_norm": param_norm(model),
                   **{k: v / n_running for k, v in running.items()}}
            row |= M.evaluate(eval_splits, predict, replay=replay[0], replay_null=replay[1],
                              h=hist, swaps=swaps)
            running, n_running = {}, 0
            with open(out / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            last = row
            if not args.quiet:
                print(f"step {step:>8}  loss {row['loss_cell']:.4f}  "
                      f"train {row['train/grid_acc']:.3f}  same {row['test_same/grid_acc']:.3f}  "
                      f"new {row['test_new/grid_acc']:.3f}  rule {row['rule_probe/rule_acc']:.3f}  "
                      f"copy {row['replay/copy_rate']:.3f}  "
                      f"swap {row.get('test_new/swap/swap_acc', float('nan')):.3f}  "
                      f"habit {row.get('test_new/swap/habit_rate', float('nan')):.3f}  "
                      f"roll@32 {row.get('test_new/rollout_grid_acc@32', float('nan')):.3f}  "
                      f"|w| {row['param_norm']:.1f}", flush=True)
        if step in ckpt_at:
            torch.save({"model": model.state_dict(), "step": step, "config": config},
                       out / "ckpt" / f"step_{step:08d}.pt")
        if step in eval_at or step in ckpt_at or (args.save_every and step % args.save_every == 0):
            save_last()  # log-spaced evals are far apart late on, so also save regularly
    save_last()
    (out / "done.json").write_text(json.dumps({"step": step, "final": last}, indent=1))
    return last


if __name__ == "__main__":
    main()
