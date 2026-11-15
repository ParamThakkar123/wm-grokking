"""Models, metrics and the training loop (step 2)."""

import json

import numpy as np
import pytest
import torch

from wm_grokking import train as T
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import Split, env_info, load_info, load_split, transitions
from wm_grokking.envs import life as L
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.models import build_model

SMALL = G.SplitSizes(n_train_layouts=12, seqs_per_layout=2, n_test_same=6,
                     n_test_new_layouts=6, n_replay=2)
SPECS = {
    "life": lambda: G.LifeSpec(probe3_all_per_code=1, probe5_count=8),
    "pushworld": lambda: G.PushSpec(probe_per_config=3),
}


@pytest.fixture(scope="module", params=list(SPECS))
def data_dir(request, tmp_path_factory):
    spec = SPECS[request.param]()
    out = tmp_path_factory.mktemp(request.param)
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), out)
    return out


def splits(root):
    return {s: load_split(root, s) for s in ("train", "test_same", "test_new", "rule_probe")}


# -------------------------------------------------------------------- data

def test_load_split_matches_rule(data_dir):
    info = load_info(data_dir)
    sp = load_split(data_dir, "train")
    t = transitions(sp)
    assert np.array_equal(M.exact_predictor(info)(t["s"], t["a"])["grid"], t["s1"])
    probe = load_split(data_dir, "rule_probe")
    assert probe.probe_mask is not None and probe.probe_mask[:, 1].any(axis=(1, 2)).all()
    assert probe.kinds is not None and len(probe.kinds) == len(probe)


# ----------------------------------------------------------------- metrics

def test_exact_predictor_scores_perfectly(data_dir):
    info = load_info(data_dir)
    res = M.evaluate(splits(data_dir), M.exact_predictor(info))
    for k, v in res.items():
        name = k.split("/")[-1]
        if name.startswith(("identity_rate", "rule_identity_rate", "false_change_rate",
                            "reward_mae", "changed_fraction")):
            assert v == 0 or np.isnan(v) or name == "changed_fraction", k
        elif name == "solved_recall" and np.isnan(v):
            continue  # no solved step in this tiny split
        elif name == "rollout_steps_correct":
            assert v == 32
        else:
            assert v == 1.0, (k, v)


def test_copy_predictor(data_dir):
    info = load_info(data_dir)
    res = M.evaluate(splits(data_dir), M.copy_predictor(info))
    for sp in ("train", "test_same", "test_new"):
        assert res[f"{sp}/identity_rate"] == 1.0
        assert res[f"{sp}/changed_cell_acc"] == 0.0
        assert res[f"{sp}/false_change_rate"] == 0.0
    assert res["rule_probe/rule_identity_rate"] == 1.0


def test_rollout_counts_leading_correct_steps():
    info = env_info("life", 16, 16)
    rng = np.random.default_rng(0)
    s0 = L.sample_layout(rng, (16, 16), 0.3)[None]
    acts = np.full((1, 32), 256)
    states = [s0[0]]
    for _ in range(32):
        states.append(L.transition(states[-1], 256))
    sp = Split("x", np.stack(states)[None].astype(np.uint8), acts,
               np.zeros((1, 32), np.float32), None, None, ["x"])
    exact = M.exact_predictor(info)
    calls = {"n": 0}

    def broken_at_5(s, a):  # wrong only on the 5th call
        calls["n"] += 1
        g = exact(s, a)["grid"].copy()
        if calls["n"] == 5:
            g[:, 0, 0] ^= 1
        return {"grid": g}

    res = M.rollout(sp, broken_at_5)
    assert res["rollout_steps_correct"] == 4 and res["rollout_grid_acc@4"] == 1.0
    assert res["rollout_all_correct"] == 0.0


# ------------------------------------------------------------------ models

@pytest.mark.parametrize("kind", ["transformer", "cnn"])
@pytest.mark.parametrize("env,h,w", [("life", 16, 16), ("pushworld", 10, 10)])
def test_model_shapes(kind, env, h, w):
    info = env_info(env, h, w)
    m = build_model(kind, info, width=32, layers=2, heads=2)
    s = torch.randint(0, info.n_values, (3, h, w))
    a = torch.randint(0, info.n_actions, (3,))
    o = m(s, a)
    assert o["logits"].shape == (3, h, w, info.n_values)
    assert ("reward" in o) == info.has_heads == ("done" in o)
    if info.has_heads:
        assert o["reward"].shape == (3,)


def test_cnn_padding_is_wall_and_local():
    """Push-world CNN: a cell outside the receptive field cannot change a prediction,
    and the edge of the grid looks exactly like a wall."""
    info = env_info("pushworld", 10, 10)
    torch.manual_seed(0)
    m = build_model("cnn", info, width=16, layers=2).eval()  # radius 2
    s = torch.zeros(1, 10, 10, dtype=torch.long)
    s[0, 5, 5] = P.AGENT
    a = torch.tensor([P.RIGHT])
    base = m(s, a)["logits"]
    s2 = s.clone()
    s2[0, 0, 9] = P.BOX  # far from cell (5, 5)
    assert torch.allclose(m(s2, a)["logits"][0, 5, 5], base[0, 5, 5])
    # an 8x8 grid ringed by walls must give the same interior as the bare 8x8 grid
    inner = torch.zeros(1, 8, 8, dtype=torch.long)
    inner[0, 3, 3] = P.AGENT
    ringed = torch.full((1, 10, 10), P.WALL, dtype=torch.long)
    ringed[0, 1:9, 1:9] = inner
    m8 = build_model("cnn", env_info("pushworld", 8, 8), width=16, layers=2).eval()
    m8.load_state_dict(m.state_dict())
    assert torch.allclose(m(ringed, a)["logits"][0, 1:9, 1:9], m8(inner, a)["logits"][0], atol=1e-5)


def test_transformer_uses_the_action():
    info = env_info("life", 16, 16)
    torch.manual_seed(0)
    m = build_model("transformer", info, width=32, layers=2, heads=2).eval()
    s = torch.zeros(1, 16, 16, dtype=torch.long)
    assert not torch.allclose(m(s, torch.tensor([0]))["logits"], m(s, torch.tensor([256]))["logits"])


def test_weight_decay_groups():
    m = build_model("transformer", env_info("life", 16, 16), width=32, layers=1, heads=2)
    decay, no_decay = T.param_groups(m, 0.1)
    names = {id(p): n for n, p in m.named_parameters()}
    assert all(p.ndim >= 2 or names[id(p)] == "pos" for p in decay["params"])
    assert all(p.ndim == 1 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(m.parameters()))


# ---------------------------------------------------------------- training

def test_log_steps():
    s = T.log_steps(100_000, 10, 10)
    assert s[0] == 10 and s[-1] == 100_000 and s == sorted(set(s))
    assert 35 <= len(s) <= 45
    assert T.log_steps(5, 10, 10) == [5]


@pytest.mark.parametrize("model", ["transformer", "cnn"])
def test_train_smoke_and_resume(data_dir, tmp_path, model):
    out = tmp_path / "run"

    def args(steps, *extra):
        return ["--data", str(data_dir), "--out", str(out), "--model", model, "--width", "32",
                "--layers", "2", "--heads", "2", "--steps", str(steps), "--batch", "32",
                "--warmup", "5", "--eval-start", "10", "--evals-per-decade", "2",
                "--ckpts-per-decade", "2", "--device", "cpu", "--quiet", "--n-train", "10", *extra]

    T.main(args(40))
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == T.log_steps(40, 2, 10)
    assert "rule_probe/rule_acc" in rows[-1] and "test_new/rollout_grid_acc@32" in rows[-1]
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["n_train_episodes"] == 10 and cfg["n_train_transitions"] == 320
    assert (out / "done.json").exists() and list((out / "ckpt").glob("step_*.pt"))
    # resume: continue the same run to 60 steps
    T.main(args(60, "--resume"))
    rows2 = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    # the earlier rows are kept; the longer run's schedule adds steps after 40
    assert rows2[: len(rows)] == rows and rows2[-1]["step"] == 60
    assert all(r["step"] > 40 for r in rows2[len(rows):])


def test_training_reduces_loss_on_life():
    """A small CNN learns most of the Life rule within a few hundred steps."""
    info = env_info("life", 16, 16)
    rng = np.random.default_rng(0)
    s = (rng.random((512, 16, 16)) < 0.35).astype(np.uint8)
    a = np.full(512, 256)
    s1 = L.transition(s, a)
    torch.manual_seed(0)
    m = build_model("cnn", info, width=32, layers=2)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    S, A, S1 = torch.as_tensor(s), torch.as_tensor(a), torch.as_tensor(s1).long()
    for _ in range(300):
        idx = torch.randint(0, 512, (64,))
        loss = torch.nn.functional.cross_entropy(m(S[idx], A[idx])["logits"].reshape(-1, 2),
                                                 S1[idx].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (M.model_predictor(m, "cpu")(s, a)["grid"] == s1).mean()
    assert acc > 0.95
