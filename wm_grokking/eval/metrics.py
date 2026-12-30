"""Rule accuracy, copy rate and rollout accuracy for grid world models.

Everything works on a *predictor*: a function from a batch of states and
actions to the predicted next grid (plus, for Push-world, reward and whether
the level is solved). ``model_predictor`` wraps a trained model;
``exact_predictor`` wraps the true rule and must score perfectly (the sanity
check); ``copy_predictor`` always predicts "nothing changes".

Metrics
-------
one-step (per split)
    cell_acc          fraction of cells predicted right
    grid_acc          fraction of transitions with every cell right
    changed_cell_acc  accuracy on cells that do change (copying scores 0)
    identity_rate     of the cells that change, fraction predicted unchanged
    false_change_rate of the cells that stay, fraction predicted to change
    reward_acc / solved_acc  Push-world heads (|reward error| < 0.05)
rule probe
    rule_acc          accuracy on the scored cells of the held-out
                      configurations (``obs.probe_mask``), overall and per
                      probe kind; ``rule_exact`` = all scored cells right
    rule_identity_rate  identity rate restricted to scored cells that change
replay probe (the plan's copy rate)
    Start from a training trajectory at step k and switch to different
    actions. A memorising model keeps predicting the continuation it saw in
    training; a rule-learning model predicts what actually happens.
    copy_rate         over rollout steps where the memorised and the true
                      state differ, fraction where the prediction equals the
                      memorised state
    truth_rate        same steps, fraction equal to the true state
    copy_rate@1       the first step after the switch only
    replay_null/*     the same probe on test_new trajectories, which the model
                      never saw: their "memorised" continuation can only be
                      matched by chance, so this is the copy rate's null
swap probe (behaviour-policy habits; ``<split>/swap/*``)
    At steps where the behaviour policy repeated its previous move, swap in a
    different move whose effect differs. swap_acc = prediction equals the true
    effect of the swapped move; habit_rate = prediction equals the effect of
    repeating the previous move (the habit). Uses the real history context.
rollout (model fed its own predictions)
    rollout_grid_acc@k  fraction of episodes whose predicted state after k
                        steps equals the true one
    rollout_cell_acc@k  cell accuracy after k steps
    rollout_steps_correct mean number of leading steps with no error
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from wm_grokking.data.dataset import EnvInfo, Split, transitions
from wm_grokking.envs import life as L
from wm_grokking.envs import pushworld as P
from wm_grokking.envs import rules

Prediction = dict[str, np.ndarray]  # "grid" (B,H,W) uint8 [, "reward" (B,), "solved" (B,)]
# predict(s, a) with s (B,H,W); history models are called as predict(ctx, a, past)
# with ctx (B,K,H,W) frames (oldest first) and past (B,K-1) previous actions
# ("none" = n_actions where the episode has no history yet).
Predictor = Callable[..., Prediction]

HORIZONS = (1, 2, 4, 8, 16, 32)


# --------------------------------------------------------------------------
# Predictors
# --------------------------------------------------------------------------

def _last(s: np.ndarray) -> np.ndarray:
    return s[:, -1] if s.ndim == 4 else s


def exact_predictor(info: EnvInfo) -> Predictor:
    """The true rule; every metric must come out perfect."""

    def predict(s: np.ndarray, a: np.ndarray, past: np.ndarray | None = None) -> Prediction:
        s = _last(s)
        if info.name == "life":
            return {"grid": L.transition(s, a)}
        nxt = rules(info.name).transition(s, a)
        return {"grid": nxt, "reward": P.step_reward(s, nxt), "solved": P.is_solved(nxt)}

    return predict


def copy_predictor(info: EnvInfo) -> Predictor:
    """Predicts that nothing changes: the trivial baseline."""

    def predict(s: np.ndarray, a: np.ndarray, past: np.ndarray | None = None) -> Prediction:
        s = _last(s)
        out: Prediction = {"grid": s.copy()}
        if info.has_heads:
            out["reward"] = np.full(len(s), -0.1, np.float32)
            out["solved"] = P.is_solved(s)
        return out

    return predict


def model_predictor(model: torch.nn.Module, device: torch.device | str,
                    batch: int = 1024, autocast: bool = False, guidance: float = 1.0) -> Predictor:
    """Wrap a model returning ``{"logits", ["reward", "done"]}``; argmax per cell.

    ``guidance`` w != 1: logits = l_none + w (l_a - l_none), where l_none is the
    prediction with the action replaced by "none". Reward and done are not guided.
    """
    device = torch.device(device)

    @torch.no_grad()
    def predict(s: np.ndarray, a: np.ndarray, past: np.ndarray | None = None) -> Prediction:
        was_training = model.training
        model.eval()
        grids, rewards, solved = [], [], []
        for i in range(0, len(s), batch):
            st = torch.as_tensor(s[i:i + batch], device=device)
            at = torch.as_tensor(a[i:i + batch], device=device)
            pt = None if past is None else torch.as_tensor(past[i:i + batch], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
                out = model(st, at, pt)
                if guidance != 1.0:
                    l_none = model(st, torch.full_like(at, model.info.n_actions), pt)["logits"].float()
                    out = {**out, "logits": l_none + guidance * (out["logits"].float() - l_none)}
            grids.append(out["logits"].argmax(-1).to(torch.uint8).cpu().numpy())
            if "reward" in out:
                rewards.append(out["reward"].float().cpu().numpy())
                solved.append((out["done"].float() > 0).cpu().numpy())
        model.train(was_training)
        res: Prediction = {"grid": np.concatenate(grids)}
        if rewards:
            res["reward"] = np.concatenate(rewards)
            res["solved"] = np.concatenate(solved)
        return res

    return predict


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _safe_mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else float("nan")


@dataclass(frozen=True)
class Hist:
    """How much history the model sees: K frames (K-1 previous) and the index
    used for "no previous action" (n_actions)."""

    k: int = 1
    none: int = 0


def episode_contexts(states: np.ndarray, actions: np.ndarray, h: Hist):
    """Every step's context: frames (N*T, K, H, W) and past actions (N*T, K-1).
    Frames before the episode start repeat the first frame; past actions there
    are ``h.none``."""
    n, t1 = states.shape[:2]
    steps = t1 - 1
    t = np.arange(steps)
    fidx = np.clip(t[:, None] - (h.k - 1) + np.arange(h.k)[None], 0, None)
    frames = states[:, fidx].reshape(n * steps, h.k, *states.shape[2:])
    pidx = t[:, None] - (h.k - 1) + np.arange(h.k - 1)[None]
    past = np.where(pidx[None] >= 0, actions[:, np.clip(pidx, 0, None)], h.none)
    return frames, past.reshape(n * steps, h.k - 1).astype(np.int64)


def call(predict: Predictor, frames: np.ndarray, a: np.ndarray, past: np.ndarray | None,
         h: Hist) -> Prediction:
    """Single-frame models get (B,H,W) states, history models the full context."""
    if h.k == 1:
        return predict(frames[:, -1] if frames.ndim == 4 else frames, a)
    return predict(frames, a, past)


def start_context(first: np.ndarray, h: Hist):
    """Context at an episode start: the first frame repeated, no past actions."""
    frames = np.repeat(first[:, None], h.k, axis=1)
    return frames, np.full((len(first), h.k - 1), h.none, np.int64)


def cell_metrics(s: np.ndarray, s1: np.ndarray, pred: np.ndarray,
                 mask: np.ndarray | None = None) -> dict[str, float]:
    """Accuracy split by whether a cell changes. ``mask`` restricts the cells."""
    if mask is None:
        mask = np.ones(s.shape, bool)
    right = pred == s1
    changes = s1 != s
    ch, st = changes & mask, ~changes & mask
    return {
        "cell_acc": _safe_mean(right[mask]),
        "changed_cell_acc": _safe_mean(right[ch]),
        "identity_rate": _safe_mean((pred == s)[ch]),
        "false_change_rate": _safe_mean((pred != s)[st]),
        "changed_fraction": _safe_mean(changes[mask]),
    }


def one_step(split: Split, predict: Predictor, h: Hist = Hist()) -> dict[str, float]:
    t = transitions(split)
    if h.k == 1:
        out = predict(t["s"], t["a"])
    else:
        frames, past = episode_contexts(split.states, split.actions, h)
        out = predict(frames, t["a"], past)
    pred = out["grid"]
    res = cell_metrics(t["s"], t["s1"], pred)
    res["grid_acc"] = float((pred == t["s1"]).all(axis=(1, 2)).mean())
    if "reward" in out:
        res["reward_acc"] = float((np.abs(out["reward"] - t["r"]) < 0.05).mean())
        res["reward_mae"] = float(np.abs(out["reward"] - t["r"]).mean())
    if "solved" in out and "solved1" in t:
        res["solved_acc"] = float((out["solved"] == t["solved1"]).mean())
        pos = t["solved1"]
        res["solved_recall"] = _safe_mean(out["solved"][pos] == 1)
    return res


def rule_probe(split: Split, predict: Predictor, h: Hist = Hist()) -> dict[str, float]:
    """Accuracy on the scored cells of the rule-probe episodes (one step each;
    history models see an episode-start context)."""
    if split.probe_mask is None or split.kinds is None:
        raise ValueError("rule_probe split needs obs.probe_mask and the manifest kinds")
    s, a, s1 = split.states[:, 0], split.actions[:, 0], split.states[:, 1]
    mask = split.probe_mask[:, 1]
    frames, past = start_context(s, h)
    pred = call(predict, frames, a, past, h)["grid"]
    right = (pred == s1) | ~mask
    exact = right.all(axis=(1, 2))
    kinds = np.array(split.kinds)
    res: dict[str, float] = {}

    def add(prefix: str, sel: np.ndarray) -> None:
        m = cell_metrics(s[sel], s1[sel], pred[sel], mask[sel])
        res[f"{prefix}rule_acc"] = m["cell_acc"]
        res[f"{prefix}rule_identity_rate"] = m["identity_rate"]
        res[f"{prefix}rule_exact"] = float(exact[sel].mean())

    add("", np.ones(len(s), bool))
    for k in sorted(set(split.kinds)):
        add(f"{k}/", kinds == k)
    return res


def rule_probe_by_key(split: Split, predict: Predictor) -> dict[int, float]:
    """Exact-probe rate per held-out key (Push-world config, Life pattern code)."""
    assert split.probe_mask is not None and split.keys is not None
    s, a, s1 = split.states[:, 0], split.actions[:, 0], split.states[:, 1]
    mask = split.probe_mask[:, 1]
    pred = predict(s, a)["grid"]
    exact = ((pred == s1) | ~mask).all(axis=(1, 2))
    keys = np.array(split.keys)
    return {int(k): float(exact[keys == k].mean()) for k in np.unique(keys)}


def _roll(predict: Predictor, frames: np.ndarray, past: np.ndarray, actions: np.ndarray,
          h: Hist):
    """Yield each predicted frame, feeding predictions (and actions) back in."""
    frames, past = frames.copy(), past.copy()
    for j in range(actions.shape[1]):
        cur = call(predict, frames, actions[:, j], past, h)["grid"]
        yield cur
        frames = np.concatenate([frames[:, 1:], cur[:, None]], 1)
        if h.k > 1:
            past = np.concatenate([past[:, 1:], actions[:, j:j + 1]], 1)


def rollout(split: Split, predict: Predictor,
            horizons: tuple[int, ...] = HORIZONS, h: Hist = Hist()) -> dict[str, float]:
    """Feed the model its own predictions from the first state for T steps."""
    states, actions = split.states, split.actions
    n, steps = actions.shape
    ok = np.ones(n, bool)  # no error yet
    correct_steps = np.zeros(n, np.int64)
    res: dict[str, float] = {}
    frames0, past0 = start_context(states[:, 0], h)
    for t, cur in enumerate(_roll(predict, frames0, past0, actions, h)):
        same = (cur == states[:, t + 1]).all(axis=(1, 2))
        ok &= same
        correct_steps += ok
        k = t + 1
        if k in horizons:
            res[f"rollout_grid_acc@{k}"] = float(same.mean())
            res[f"rollout_cell_acc@{k}"] = float((cur == states[:, t + 1]).mean())
    res["rollout_steps_correct"] = float(correct_steps.mean())
    res["rollout_all_correct"] = float(ok.mean())
    return res


@dataclass
class ReplaySwitch:
    """Training trajectories with the actions switched from step ``k`` on."""

    start: np.ndarray  # (N, H, W) the training state at step k
    actions: np.ndarray  # (N, L) the new actions
    memorised: np.ndarray  # (N, L, H, W) the training continuation s_{k+1..k+L}
    truth: np.ndarray  # (N, L, H, W) what the new actions really produce
    frames: np.ndarray | None = None  # (N, K, H, W) context at the switch (history models)
    past: np.ndarray | None = None  # (N, K-1) previous actions at the switch


def make_replay_switch(train: Split, spec: Any, switch_at: int = 16,
                       seed: int = 0, h: Hist = Hist()) -> ReplaySwitch:
    """Switch every episode's actions from ``switch_at`` on. Each new action
    differs from the original one; Push-world never picks an action that
    creates a held-out configuration (those belong to the rule probe)."""
    rng = np.random.default_rng(seed)
    n, steps = train.actions.shape
    k = switch_at
    orig = train.actions[:, k:]
    new = np.empty_like(orig)
    cur = train.states[:, k].copy()
    truth = np.empty((n, steps - k, *cur.shape[1:]), np.uint8)
    for j in range(steps - k):
        if spec.name == "life":
            a = rng.integers(0, spec.size * spec.size, size=n)  # flip a cell
            a = np.where(a == orig[:, j], (a + 1) % (spec.size * spec.size), a)
        else:
            all_a = np.arange(4)
            a = np.empty(n, np.int64)
            for i in range(n):
                cfg = P.local_config(np.repeat(cur[i][None], 4, 0), all_a)
                ok = all_a[~np.isin(spec.encode(cfg), spec.holdout_enc) & (all_a != orig[i, j])]
                a[i] = rng.choice(ok) if len(ok) else (orig[i, j] + 1) % 4
        new[:, j] = a
        cur = spec.transition(cur, a)
        truth[:, j] = cur
    fidx = np.clip(k - (h.k - 1) + np.arange(h.k), 0, None)
    pidx = k - (h.k - 1) + np.arange(h.k - 1)
    past = np.where(pidx[None] >= 0, train.actions[:, np.clip(pidx, 0, None)], h.none)
    return ReplaySwitch(train.states[:, k].copy(), new, train.states[:, k + 1:].copy(), truth,
                        train.states[:, fidx].copy(), past.astype(np.int64))


def replay_probe(rs: ReplaySwitch, predict: Predictor, h: Hist = Hist()) -> dict[str, float]:
    """Roll the model out from the switch point under the new actions."""
    if h.k == 1 or rs.frames is None:
        h = Hist(1, h.none)
        frames, past = start_context(rs.start, h)
    else:
        frames, past = rs.frames, rs.past
        assert past is not None
    pred = np.stack(list(_roll(predict, frames, past, rs.actions, h)), 1)
    same = lambda x, y: (x == y).all(axis=(2, 3))  # noqa: E731
    differ = ~same(rs.memorised, rs.truth)  # steps where copying is detectable
    is_mem, is_true = same(pred, rs.memorised), same(pred, rs.truth)
    return {
        "copy_rate": _safe_mean(is_mem[differ]),
        "truth_rate": _safe_mean(is_true[differ]),
        "copy_rate@1": _safe_mean(is_mem[:, 0][differ[:, 0]]),
        "truth_rate@1": _safe_mean(is_true[:, 0][differ[:, 0]]),
        "detectable_fraction": float(differ.mean()),
    }


@dataclass
class SwapSet:
    """Counterfactual action swaps at habitual steps (a_t == a_{t-1}).

    The context is the real one; the action is replaced by a different move
    a' whose effect differs from repeating the previous move. A model that
    reads the action predicts ``truth``; one that follows the behaviour
    policy's habit predicts ``habit`` (the effect of repeating a_{t-1})."""

    frames: np.ndarray  # (M, K, H, W)
    past: np.ndarray  # (M, K-1)
    action: np.ndarray  # (M,) the swapped-in action a'
    truth: np.ndarray  # (M, H, W) T(s_t, a')
    habit: np.ndarray  # (M, H, W) T(s_t, a_{t-1})
    # (M,) the swapped-in move changes nothing (walks into a wall or pushes an
    # immovable box). Scored apart: a behaviour policy that never bumps into
    # walls leaves these unseen, which is a coverage gap, not a habit.
    blocked: np.ndarray | None = None


def make_swap_set(split: Split, spec: Any, h: Hist, n_actions: int, seed: int = 0,
                  max_items: int = 2048) -> SwapSet:
    rng = np.random.default_rng(seed)
    frames_all, past_all = episode_contexts(split.states, split.actions, h)
    n, steps = split.actions.shape
    a, s = split.actions, split.states
    cand = [(i, t) for i in range(n) for t in range(1, steps) if a[i, t] == a[i, t - 1]]
    keep_f, keep_p, keep_a, keep_t, keep_h, keep_b = [], [], [], [], [], []
    for j in rng.permutation(len(cand)):
        if len(keep_a) >= max_items:
            break
        i, t = cand[j]
        st, prev = s[i, t], int(a[i, t - 1])
        habit = spec.transition(st, prev)
        if spec.name == "life":
            opts = rng.permutation(n_actions)[:8]
        else:
            all_a = np.arange(n_actions)
            cfg = P.local_config(np.repeat(st[None], n_actions, 0), all_a)
            opts = rng.permutation(all_a[~np.isin(spec.encode(cfg), spec.holdout_enc)])
        for alt in opts:
            if int(alt) == prev:
                continue
            truth = spec.transition(st, int(alt))
            if not np.array_equal(truth, habit):
                keep_f.append(frames_all[i * steps + t])
                keep_p.append(past_all[i * steps + t])
                keep_a.append(int(alt))
                keep_t.append(truth)
                keep_h.append(habit)
                keep_b.append(bool(np.array_equal(truth, st)))
                break
    hw = s.shape[2:]
    if not keep_a:
        return SwapSet(np.zeros((0, h.k, *hw), np.uint8), np.zeros((0, h.k - 1), np.int64),
                       np.zeros(0, np.int64), np.zeros((0, *hw), np.uint8),
                       np.zeros((0, *hw), np.uint8), np.zeros(0, bool))
    return SwapSet(np.stack(keep_f), np.stack(keep_p), np.array(keep_a, np.int64),
                   np.stack(keep_t), np.stack(keep_h), np.array(keep_b, bool))


def swap_probe(ss: SwapSet, predict: Predictor, h: Hist = Hist()) -> dict[str, float]:
    if len(ss.action) == 0:
        return {"swap_acc": float("nan"), "habit_rate": float("nan"), "n": 0}
    pred = call(predict, ss.frames, ss.action, ss.past, h)["grid"]
    same = lambda x, y: (x == y).all(axis=(1, 2))  # noqa: E731
    ok, hab = same(pred, ss.truth), same(pred, ss.habit)
    out = {"swap_acc": float(ok.mean()), "habit_rate": float(hab.mean()),
           "n": int(len(ss.action))}
    if ss.blocked is not None:
        b = ss.blocked
        # moving: swaps whose effect is a walk or a push (the habit question);
        # blocked: swaps that change nothing (coverage of bump-into-wall moves)
        out |= {"moving_swap_acc": _safe_mean(ok[~b]), "moving_habit_rate": _safe_mean(hab[~b]),
                "blocked_acc": _safe_mean(ok[b]), "blocked_share": float(b.mean())}
    return out


def evaluate(splits: dict[str, Split], predict: Predictor,
             rollout_splits: tuple[str, ...] = ("test_same", "test_new"),
             horizons: tuple[int, ...] = HORIZONS,
             replay: ReplaySwitch | None = None,
             replay_null: ReplaySwitch | None = None,
             h: Hist = Hist(),
             swaps: dict[str, SwapSet] | None = None) -> dict[str, float]:
    """All metrics, flattened to ``"<split>/<metric>"`` keys."""
    out: dict[str, float] = {}
    for prefix, rs in (("replay", replay), ("replay_null", replay_null)):
        if rs is not None:
            for k, v in replay_probe(rs, predict, h).items():
                out[f"{prefix}/{k}"] = v
    for name, ss in (swaps or {}).items():
        for k, v in swap_probe(ss, predict, h).items():
            out[f"{name}/swap/{k}"] = v
    for name, sp in splits.items():
        if name == "rule_probe":
            for k, v in rule_probe(sp, predict, h).items():
                out[f"rule_probe/{k}"] = v
            continue
        for k, v in one_step(sp, predict, h).items():
            out[f"{name}/{k}"] = v
        if name in rollout_splits:
            for k, v in rollout(sp, predict, horizons, h).items():
                out[f"{name}/{k}"] = v
    return out
