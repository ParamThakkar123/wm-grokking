"""Habit experiments: momentum policy, history inputs, the counterfactual swap probe."""

import json

import numpy as np
import pytest
import torch

from wm_grokking import train as T
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import env_info, load_info, load_split, read_manifest
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.models import build_model
from wm_grokking.models.augment import D4

SMALL = G.SplitSizes(n_train_layouts=12, seqs_per_layout=2, n_test_same=6,
                     n_test_new_layouts=6, n_replay=2)


@pytest.fixture(scope="module")
def habit_dir(tmp_path_factory):
    spec = G.PushSpec(policy="habit", p_repeat=0.97, probe_per_config=3)
    out = tmp_path_factory.mktemp("habit")
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), out)
    return out


def habit_predictor(info):
    """Ignores the action: repeats the previous move (the behaviour habit)."""
    exact = M.exact_predictor(info)

    def predict(s, a, past=None):
        prev = a if past is None else np.where(past[:, -1] >= info.n_actions, a, past[:, -1])
        return exact(s, prev)

    return predict


# ------------------------------------------------------------------ policy

def test_momentum_policy():
    spec = G.PushSpec(policy="habit", p_repeat=0.97)
    r, ok = spec.rollout(spec.sample_layouts(np.random.default_rng(0), 100), np.random.default_rng(1))
    assert ok.all()
    moved = (r.states[:, 1:] != r.states[:, :-1]).any(axis=(2, 3))
    assert moved.all()  # bumping into walls is never a habit
    # where repeating the previous move would still move the agent, it repeats ~p_repeat
    free, rep = 0, 0
    for i in range(len(r)):
        for t in range(1, r.actions.shape[1]):
            prev = r.actions[i, t - 1]
            if not np.array_equal(P.transition(r.states[i, t], prev), r.states[i, t]):
                free += 1
                rep += r.actions[i, t] == prev
    assert 0.94 < rep / free <= 1.0


def test_bump_policy():
    """p_bump adds blocked moves that repeat the previous move, never two in a row."""
    spec = G.PushSpec(policy="habit", p_repeat=0.97, p_bump=0.5)
    r, ok = spec.rollout(spec.sample_layouts(np.random.default_rng(0), 200), np.random.default_rng(1))
    assert ok.all()
    blocked = (r.states[:, 1:] == r.states[:, :-1]).all(axis=(2, 3))
    assert not blocked[:, 0].any()  # no previous move to repeat yet
    assert (r.actions[:, 1:] == r.actions[:, :-1])[blocked[:, 1:]].all()  # the habit is kept
    assert not (blocked[:, 1:] & blocked[:, :-1]).any()
    assert set(r.actions[blocked].tolist()) == {0, 1, 2, 3}
    enc = np.stack([spec.encode(P.local_config(r.states[:, t], r.actions[:, t])) for t in range(spec.steps)], 1)
    assert not np.isin(enc, spec.holdout_enc).any()
    # chances to bump: the previous move is allowed, now blocked, and was not itself a bump
    chances = taken = 0
    for i in range(len(r)):
        for t in range(1, spec.steps):
            s, prev = r.states[i, t], r.actions[i, t - 1]
            held = np.isin(spec.encode(P.local_config(s[None], np.array([prev]))), spec.holdout_enc)[0]
            if not blocked[i, t - 1] and not held and np.array_equal(P.transition(s, prev), s):
                chances += 1
                taken += blocked[i, t]
    assert chances > 200 and 0.42 < taken / chances < 0.58


def test_repeat_and_turn_unchanged():
    """bump_mode="repeat" (the default) and "turn" reproduce the data the paper used, byte for byte."""
    import hashlib

    def digest(spec):
        r, _ = spec.rollout(spec.sample_layouts(np.random.default_rng(0), 50), np.random.default_rng(1))
        return hashlib.sha1(r.states.tobytes() + r.actions.astype(np.int64).tobytes()).hexdigest()

    for spec in (G.PushSpec(policy="habit", p_repeat=0.97, p_bump=0.5),
                 G.PushSpec(policy="habit", p_repeat=0.97, p_bump=0.5, bump_mode="repeat")):
        assert digest(spec) == "9d6e0fb4290b524cd6b1eea9dd80e8e90c2f1c15"
    for r, b, want in ((0.97, 0.5, "2e5628d1640f015ecb021b1faf8a95c782ef9a89"),
                       (0.997, 0.75, "bb82924ab4db75f64ce5115c4bff70172d7c006f"),
                       (0.5, 1.0, "36be13f7d8b81db02c5bcdbc0a82d55e199de13d")):
        assert digest(G.PushSpec(policy="habit", p_repeat=r, p_bump=b, bump_mode="turn")) == want


def test_turn_bump_policy():
    """bump_mode="turn": blocked moves happen, and never repeat the previous move."""
    spec = G.PushSpec(policy="habit", p_repeat=0.997, p_bump=1.0, bump_mode="turn")
    r, ok = spec.rollout(spec.sample_layouts(np.random.default_rng(0), 200), np.random.default_rng(1))
    assert ok.all()
    blocked = (r.states[:, 1:] == r.states[:, :-1]).all(axis=(2, 3))
    assert blocked.mean() > 0.01
    assert not blocked[:, 0].any()
    assert not (r.actions[:, 1:] == r.actions[:, :-1])[blocked[:, 1:]].any()  # the habit is broken
    assert not (blocked[:, 1:] & blocked[:, :-1]).any()
    enc = np.stack([spec.encode(P.local_config(r.states[:, t], r.actions[:, t])) for t in range(spec.steps)], 1)
    assert not np.isin(enc, spec.holdout_enc).any()


def test_side_mode_bumps_with_heading_free():
    """bump_mode="side": as "turn" with the heading blocked, plus side bumps with the heading free."""
    spec = G.PushSpec(policy="habit", p_repeat=0.997, p_bump=1.0, bump_mode="side")
    r, ok = spec.rollout(spec.sample_layouts(np.random.default_rng(0), 50), np.random.default_rng(1))
    assert ok.all()
    b, steps = r.actions.shape
    blocked = (r.states[:, 1:] == r.states[:, :-1]).all(axis=(2, 3))
    assert not blocked[:, 0].any()
    assert not (blocked[:, 1:] & blocked[:, :-1]).any()  # never right after another bump
    assert not (r.actions[:, 1:] == r.actions[:, :-1])[blocked[:, 1:]].any()  # never the previous move
    enc = np.stack([spec.encode(P.local_config(r.states[:, t], r.actions[:, t])) for t in range(steps)], 1)
    assert not np.isin(enc, spec.holdout_enc).any()

    all_a = np.arange(4)
    free_bumps = blocked_heading = chances = resumed = 0
    for i in range(b):
        for t in range(1, steps):
            s, prev = r.states[i, t], r.actions[i, t - 1]
            allowed = ~np.isin(spec.encode(P.local_config(np.repeat(s[None], 4, 0), all_a)), spec.holdout_enc)
            stuck = (P.transition(np.repeat(s[None], 4, 0), all_a) == s).all(axis=(1, 2))
            if not blocked[i, t - 1] and allowed[prev] and (allowed & stuck & (all_a != prev)).any():
                chances += 1
            if not blocked[i, t]:
                continue
            if stuck[prev]:
                blocked_heading += 1
            else:
                free_bumps += 1
                if t + 1 < steps:
                    resumed += r.actions[i, t + 1] == prev  # resumed with probability p_repeat
    assert free_bumps > 20 and blocked_heading > 5
    assert free_bumps + blocked_heading == chances  # p_bump 1.0 takes every chance
    assert resumed / free_bumps > 0.95  # p_repeat 0.997, so nearly always


def test_side_mode_p_bump_scales_blocked_share():
    shares = []
    for p in (0.1, 0.4):
        spec = G.PushSpec(policy="habit", p_repeat=0.997, p_bump=p, bump_mode="side")
        r, _ = spec.rollout(spec.sample_layouts(np.random.default_rng(0), 100), np.random.default_rng(1))
        shares.append((r.states[:, 1:] == r.states[:, :-1]).all(axis=(2, 3)).mean())
    assert 0.02 < shares[0] and shares[1] > 2.5 * shares[0]


def test_bump_mode_validated_and_round_trips(tmp_path):
    with pytest.raises(ValueError):
        G.PushSpec(policy="habit", bump_mode="sideways")
    for mode in ("turn", "side"):
        spec = G.PushSpec(policy="habit", p_repeat=0.97, p_bump=0.5, bump_mode=mode, probe_per_config=3)
        G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), tmp_path / mode)
        back = G.spec_from_manifest(read_manifest(tmp_path / mode))
        assert back.bump_mode == mode and back.p_bump == 0.5
    old = read_manifest(tmp_path / "turn")
    del old["spec"]["bump_mode"]  # manifests written before the option existed
    assert G.spec_from_manifest(old).bump_mode == "repeat"


def test_policy_round_trips_through_manifest(habit_dir):
    spec = G.spec_from_manifest(read_manifest(habit_dir))
    assert spec.policy == "habit" and spec.p_repeat == 0.97


# ----------------------------------------------------------------- models

@pytest.mark.parametrize("kind", ["transformer", "cnn"])
@pytest.mark.parametrize("env,h", [("life", 16), ("pushworld", 10)])
@pytest.mark.parametrize("past_actions", [False, True])
def test_history_model_shapes(kind, env, h, past_actions):
    info = env_info(env, h, h)
    m = build_model(kind, info, width=16, layers=2, heads=2, history=4, past_actions=past_actions)
    s = torch.randint(0, info.n_values, (3, 4, h, h))
    a = torch.randint(0, info.n_actions, (3,))
    past = torch.randint(0, info.n_actions + 1, (3, 3))
    o = m(s, a, past, return_features=True)
    assert o["logits"].shape == (3, h, h, info.n_values)
    assert o["features"][-1].shape[:2] == (3, h * h)
    assert m(s[:, -1], a)["logits"].shape == (3, h, h, info.n_values)  # single frame is padded


def test_single_frame_model_unchanged():
    info = env_info("pushworld", 10, 10)
    torch.manual_seed(0)
    m = build_model("transformer", info, width=16, layers=2, heads=2).eval()
    s = torch.randint(0, 7, (2, 10, 10))
    a = torch.tensor([0, 3])
    assert torch.equal(m(s, a)["logits"], m(torch.stack([s, s], 1), a)["logits"])
    assert set(m.state_dict()) == {k for k in m.state_dict() if not k.startswith(("frame_emb", "past"))}


def test_history_model_uses_history():
    info = env_info("pushworld", 10, 10)
    torch.manual_seed(0)
    m = build_model("cnn", info, width=16, layers=2, history=2, past_actions=True).eval()
    s = torch.randint(0, 7, (1, 2, 10, 10))
    a = torch.tensor([1])
    o1 = m(s, a, torch.tensor([[0]]))["logits"]
    o2 = m(s, a, torch.tensor([[3]]))["logits"]
    assert not torch.allclose(o1, o2)


# ---------------------------------------------------------------- metrics

def test_episode_contexts_padding():
    states = np.arange(2 * 4 * 1 * 1).reshape(2, 4, 1, 1).astype(np.uint8)
    actions = np.array([[5, 6, 7], [8, 9, 10]])
    frames, past = M.episode_contexts(states, actions, M.Hist(3, 99))
    assert frames.shape == (6, 3, 1, 1) and past.shape == (6, 2)
    assert frames[0, :, 0, 0].tolist() == [0, 0, 0] and past[0].tolist() == [99, 99]
    assert frames[2, :, 0, 0].tolist() == [0, 1, 2] and past[2].tolist() == [5, 6]
    assert frames[4, :, 0, 0].tolist() == [4, 4, 5] and past[4].tolist() == [99, 8]


def test_exact_model_scores_perfectly_with_history(habit_dir):
    info = load_info(habit_dir)
    spec = G.spec_from_manifest(read_manifest(habit_dir))
    h = M.Hist(4, info.n_actions)
    splits = {s: load_split(habit_dir, s) for s in ("train", "test_new", "rule_probe")}
    swaps = {"test_new": M.make_swap_set(splits["test_new"], spec, h, info.n_actions)}
    rs = M.make_replay_switch(splits["train"], spec, 16, h=h)
    res = M.evaluate(splits, M.exact_predictor(info), replay=rs, h=h, swaps=swaps)
    assert res["test_new/grid_acc"] == 1.0 and res["test_new/rollout_grid_acc@32"] == 1.0
    assert res["test_new/swap/swap_acc"] == 1.0 and res["test_new/swap/habit_rate"] == 0.0
    assert res["test_new/swap/n"] > 20
    assert res["replay/truth_rate"] == 1.0 and res["rule_probe/rule_exact"] == 1.0


def test_habit_model_fails_only_the_swap_probe(habit_dir):
    info = load_info(habit_dir)
    spec = G.spec_from_manifest(read_manifest(habit_dir))
    h = M.Hist(2, info.n_actions)
    split = load_split(habit_dir, "test_new")
    ss = M.make_swap_set(split, spec, h, info.n_actions)
    pred = habit_predictor(info)
    sw = M.swap_probe(ss, pred, h)
    assert sw["swap_acc"] == 0.0 and sw["habit_rate"] == 1.0
    # on the behaviour policy's own data it looks good: most moves are repeats
    assert M.one_step(split, pred, h)["grid_acc"] > 0.6
    # the swapped move never creates a held-out (rule-probe) configuration
    enc = spec.encode(P.local_config(ss.frames[:, -1], ss.action))
    assert not np.isin(enc, spec.holdout_enc).any()


def test_swap_probe_separates_blocked_moves(habit_dir):
    """A model that never predicts 'nothing changes' fails exactly the blocked
    swaps; the moving-swap score shows it still reads the action."""
    info = load_info(habit_dir)
    spec = G.spec_from_manifest(read_manifest(habit_dir))
    h = M.Hist(2, info.n_actions)
    ss = M.make_swap_set(load_split(habit_dir, "test_new"), spec, h, info.n_actions)
    cur = ss.frames[:, -1]
    assert ss.blocked.tolist() == [bool((t == c).all()) for t, c in zip(ss.truth, cur)]
    assert 0 < ss.blocked.mean() < 1
    exact = M.exact_predictor(info)

    def never_blocked(s, a, past=None):
        out = exact(s[:, -1] if s.ndim == 4 else s, a)
        g = out["grid"].copy()
        g[(g == (s[:, -1] if s.ndim == 4 else s)).all(axis=(1, 2)), 0, 0] ^= 1  # force a change
        return {**out, "grid": g}

    sw = M.swap_probe(ss, never_blocked, h)
    assert sw["moving_swap_acc"] == 1.0 and sw["blocked_acc"] == 0.0
    assert sw["swap_acc"] == pytest.approx(1 - sw["blocked_share"])
    sw = M.swap_probe(ss, exact, h)
    assert sw["moving_swap_acc"] == 1.0 and sw["blocked_acc"] == 1.0


def test_augmentation_with_history_preserves_the_rule():
    info = env_info("pushworld", 10, 10)
    aug = D4(info)
    rng = np.random.default_rng(0)
    s0 = np.stack([P.sample_layout(rng, (10, 10)) for _ in range(32)])
    a0 = rng.integers(0, 4, 32)
    s1 = P.transition(s0, a0)
    a1 = rng.integers(0, 4, 32)
    s2 = P.transition(s1, a1)
    ctx = torch.as_tensor(np.stack([s0, s1], 1))
    past = torch.as_tensor(np.stack([a0], 1))
    past[:4] = info.n_actions  # some "none"
    gen = torch.Generator().manual_seed(1)
    c, a, nxt, p = aug.batch(ctx, torch.as_tensor(a1), torch.as_tensor(s2), gen, past)
    c, a, nxt, p = c.numpy(), a.numpy(), nxt.numpy(), p.numpy()
    assert np.array_equal(P.transition(c[:, 1], a), nxt)
    assert (p[:4] == info.n_actions).all()
    assert np.array_equal(P.transition(c[4:, 0], p[4:, 0]), c[4:, 1])


# ---------------------------------------------------------------- training

@pytest.mark.parametrize("model", ["transformer", "cnn"])
def test_train_with_history(habit_dir, tmp_path, model):
    out = tmp_path / "run"
    T.main(["--data", str(habit_dir), "--out", str(out), "--model", model, "--width", "16",
            "--layers", "2", "--heads", "2", "--steps", "30", "--batch", "16", "--warmup", "5",
            "--eval-start", "10", "--evals-per-decade", "2", "--device", "cpu", "--quiet",
            "--history", "4", "--past-actions", "--augment"])
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert "test_new/swap/swap_acc" in rows[-1] and "train/swap/habit_rate" in rows[-1]
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["history"] == 4 and cfg["past_actions"] is True


def test_common_swap_scores_runs_on_the_same_swaps(habit_dir, tmp_path):
    from wm_grokking import common_swap

    weak = tmp_path / "weak"
    spec = G.PushSpec(policy="habit", p_repeat=0.5, p_bump=0.5, probe_per_config=3)
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=1), weak)
    runs = []
    for name, data, k in (("a", habit_dir, "4"), ("b", weak, "1")):
        runs.append(tmp_path / name)
        T.main(["--data", str(data), "--out", str(runs[-1]), "--model", "cnn", "--width", "16",
                "--layers", "2", "--steps", "10", "--batch", "16", "--warmup", "5", "--eval-start", "5",
                "--device", "cpu", "--quiet", "--history", k])
    common_swap.main([*map(str, runs), "--sets", str(habit_dir), str(weak), "--device", "cpu"])
    a, b = ([json.loads(x) for x in (r / "common_swap.jsonl").read_text().splitlines()] for r in runs)
    assert len(a) == len(list((runs[0] / "ckpt").glob("step_*.pt"))) and a[-1]["step"] == 10
    for d in (habit_dir.name, "weak"):  # same swaps whatever the run's data or history length
        assert a[-1][f"{d}/n"] == b[-1][f"{d}/n"] > 20
        assert a[-1][f"{d}/blocked_share"] == b[-1][f"{d}/blocked_share"]


def test_effective_repeat_stat():
    """Habit datasets record P(a_t == a_{t-1}) over moving steps, overall and with the heading free."""
    spec = G.PushSpec(policy="habit", p_repeat=0.9, p_bump=0.3, bump_mode="side")
    r, _ = spec.rollout(spec.sample_layouts(np.random.default_rng(0), 40), np.random.default_rng(1))
    st = G.effective_repeat(r, P.transition)
    assert 0.8 < st["heading_free"] <= 1.0 and 0.4 < st["all"] < st["heading_free"]
    assert "effective_repeat" in spec.data_stats(r, {"config": np.zeros(0, np.int64)})
    assert "effective_repeat" not in G.PushSpec().data_stats(r, {"config": np.zeros(0, np.int64)})
