"""Training-side fixes: action dropout, exact-rule relabelling, guidance at prediction time."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from wm_grokking import runq
from wm_grokking import train as T
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import load_info
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M

SMALL = G.SplitSizes(n_train_layouts=12, seqs_per_layout=2, n_test_same=6,
                     n_test_new_layouts=6, n_replay=2)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    spec = G.PushSpec(policy="habit", p_repeat=0.97, probe_per_config=3)
    out = tmp_path_factory.mktemp("fixes")
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), out)
    return out


@pytest.fixture(autouse=True)
def no_eval(monkeypatch):
    """Training losses are what these tests read; skip the slow evaluation."""
    monkeypatch.setattr(T.M, "evaluate", lambda *a, **k: {})


def train_args(data, out, *extra, steps="3"):
    return ["--data", str(data), "--out", str(out), "--model", "cnn", "--width", "16", "--layers", "2",
            "--steps", steps, "--batch", "16", "--warmup", "5", "--eval-start", "1",
            "--evals-per-decade", "10", "--device", "cpu", "--quiet", "--seed", "3", *extra]


def losses(out):
    rows = [json.loads(x) for x in (Path(out) / "metrics.jsonl").read_text().splitlines()]
    return [(r["loss_cell"], r["loss_reward"], r["loss_done"]) for r in rows]


def test_defaults_unchanged(data_dir, tmp_path):
    base = ["--history", "4", "--past-actions", "--augment"]
    T.main(train_args(data_dir, tmp_path / "a", *base))
    T.main(train_args(data_dir, tmp_path / "b", *base, "--action-dropout", "0", "--relabel", "0"))
    T.main(train_args(data_dir, tmp_path / "c", *base, "--action-dropout", "0.5"))
    la, lb, lc = (losses(tmp_path / x) for x in "abc")
    assert len(la) == 3 and la == lb
    assert la != lc  # the comparison can tell a changed run apart
    cfg = json.loads((tmp_path / "b" / "config.json").read_text())
    assert cfg["action_dropout"] == 0 and cfg["relabel"] == 0


def test_dropout_none(data_dir, tmp_path, monkeypatch):
    info = load_info(data_dir)
    seen = []
    real = T.build_model

    def build(*a, **k):
        m = real(*a, **k)
        m.register_forward_pre_hook(lambda mod, args: seen.append(args[1].clone()) if mod.training else None)
        return m

    monkeypatch.setattr(T, "build_model", build)
    T.main(train_args(data_dir, tmp_path / "r", "--action-dropout", "1.0", "--history", "4"))
    assert seen and all((a == info.n_actions).all() for a in seen)


def test_relabel_targets(data_dir):
    split = T.load_split(str(data_dir), "train")
    n, t = split.actions.shape
    s = split.states[:8, :t][np.arange(8), 3]
    a = split.actions[:8, 3]
    s1 = split.states[:8, 4]
    rew, done = split.rewards[:8, 3], split.solved[:8, 4].astype(np.float32)
    gen = torch.Generator().manual_seed(0)
    a2, s12, r2, d2 = T.relabel(torch.as_tensor(s), torch.as_tensor(a), torch.as_tensor(s1),
                                torch.as_tensor(rew), torch.as_tensor(done), 1.0, 4, gen)
    a2, s12 = a2.numpy(), s12.numpy()
    exp = P.transition(s, a2)
    assert (s12 == exp).all()
    assert np.allclose(r2.numpy(), P.step_reward(s, exp))
    assert (d2.numpy() == P.is_solved(exp)).all()
    assert ((a2 >= 0) & (a2 < 4)).all()
    # q = 0: untouched and no RNG draw
    st = gen.get_state()
    out = T.relabel(torch.as_tensor(s), torch.as_tensor(a), torch.as_tensor(s1),
                    torch.as_tensor(rew), torch.as_tensor(done), 0.0, 4, gen)
    assert (out[0].numpy() == a).all() and (out[1].numpy() == s1).all()
    assert (gen.get_state() == st).all()


def test_relabel_wired_into_training(data_dir, tmp_path, monkeypatch):
    seen_in, seen_tgt = [], []
    real = T.build_model

    def build(*a, **k):
        m = real(*a, **k)
        m.register_forward_pre_hook(
            lambda mod, args: seen_in.append((args[0].clone(), args[1].clone())) if mod.training else None)
        return m

    monkeypatch.setattr(T, "build_model", build)
    ce = T.F.cross_entropy
    monkeypatch.setattr(T.F, "cross_entropy", lambda x, y, *a, **k: (seen_tgt.append(y.clone()), ce(x, y, *a, **k))[1])
    T.main(train_args(data_dir, tmp_path / "r", "--relabel", "1.0", "--history", "4", "--past-actions",
                      "--augment"))
    assert len(seen_in) == len(seen_tgt) == 3
    for (s, a), y in zip(seen_in, seen_tgt):
        cur = s[:, -1].numpy()
        assert (P.transition(cur, a.numpy()) == y.reshape(cur.shape).numpy()).all()


class Stub(torch.nn.Module):
    """Logits depend on the action; ``none`` gives a different value."""

    def __init__(self):
        super().__init__()
        self.info = type("I", (), {"n_actions": 4})()

    def forward(self, s, a, past=None):
        base = a.float()[:, None, None, None] * torch.arange(1, 4).float()
        return {"logits": base.expand(len(a), 2, 2, 3).clone(), "reward": a.float(), "done": a.float()}


def test_guidance_one_identity():
    s = np.zeros((5, 2, 2), np.uint8)
    a = np.array([0, 1, 2, 3, 4])
    p1 = M.model_predictor(Stub(), "cpu")(s, a)
    p1b = M.model_predictor(Stub(), "cpu", guidance=1.0)(s, a)
    assert (p1["grid"] == p1b["grid"]).all()
    assert (p1["reward"] == p1b["reward"]).all()
    direct = Stub()(torch.as_tensor(s), torch.as_tensor(a))["logits"].argmax(-1).to(torch.uint8).numpy()
    assert (p1["grid"] == direct).all() and (p1b["grid"] == direct).all()


def test_guidance_formula_exact():
    m = Stub()
    pred = M.model_predictor(m, "cpu", guidance=2.0)
    s = np.zeros((2, 2, 2), np.uint8)
    out = pred(s, np.array([1, 2]))
    # logits per class c: (a*(c+1)); none=4 -> 4*(c+1); guided = 4(c+1) + 2(a(c+1) - 4(c+1)) = (c+1)(2a-4)
    # a=1: (c+1)*(-2) -> argmax 0; a=2: 0 -> ties -> argmax 0
    assert (out["grid"] == 0).all()
    out = pred(s, np.array([3, 3]))  # (c+1)*2 -> argmax 2
    assert (out["grid"] == 2).all()


def test_jobs_file():
    jobs = runq.read_jobs("jobs/gpu_fixes.jsonl")
    assert len(jobs) == 12
    names = {j.name for j in jobs}
    assert "gate_cnn_r0.5_b0.5_K4_n1000_wd0.1_adrop0.2" in names
    assert "gate_cnn_r0.997_b0.5_K4_n1000_wd0.1_relabel0.25_s2" in names
    from wm_grokking import axis_results, paper_results
    for j in jobs:
        assert not paper_results.NAME.match(j.name) and not axis_results.NAME.match(j.name)
        assert j.history == 4 and ("--action-dropout" in j.args) != ("--relabel" in j.args)


def test_dropout_needs_cnn(data_dir, tmp_path):
    with pytest.raises(ValueError, match="cnn"):
        T.main(train_args(data_dir, tmp_path / "t", "--model", "transformer", "--action-dropout", "0.2"))


def test_flags_do_not_shift_batch_order(data_dir, tmp_path, monkeypatch):
    states = {}
    real = T.build_model

    def build(*a, **k):
        m = real(*a, **k)
        m.register_forward_pre_hook(lambda mod, args: states.setdefault(tag, []).append(args[0].clone())
                                    if mod.training else None)
        return m

    monkeypatch.setattr(T, "build_model", build)
    base = ["--history", "4", "--augment"]
    for tag, extra in (("plain", []), ("flags", ["--action-dropout", "0.5", "--relabel", "0.5"])):
        T.main(train_args(data_dir, tmp_path / tag, *base, *extra))
    assert len(states["plain"]) == 3
    assert all((x == y).all() for x, y in zip(states["plain"], states["flags"]))


def test_guidance_skips_unsuited_runs(data_dir, tmp_path, capsys):
    from wm_grokking import common_swap

    runs = []
    for name, cfg in (("nodrop", {"model": "cnn"}), ("tf", {"model": "transformer", "action_dropout": 0.2})):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"data": str(data_dir), "history": 1, **cfg}))
        runs.append(str(d))
    common_swap.main([*runs, "--sets", str(data_dir), "--guidance", "2", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "nodrop: skipped" in out and "tf: skipped" in out
    assert not list(tmp_path.glob("*/common_swap_g2.jsonl"))


@pytest.mark.parametrize("flag", ["--action-dropout", "--relabel"])
def test_fix_flags_reject_life(tmp_path, flag):
    spec = G.LifeSpec(probe3_all_per_code=1, probe5_count=8)
    data = tmp_path / "life"
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), data)
    with pytest.raises(ValueError, match="Push-world"):
        T.main(train_args(data, tmp_path / "r", flag, "0.2"))
