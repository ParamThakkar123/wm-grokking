"""Step 3 measurements: replay probe, subset selection, test_same, augmentation."""

import numpy as np
import pytest
import torch

from wm_grokking import train as T
from wm_grokking.data import generate as G
from wm_grokking.data.dataset import env_info, load_info, load_split, read_manifest
from wm_grokking.envs import life as L
from wm_grokking.envs import pushworld as P
from wm_grokking.eval import metrics as M
from wm_grokking.models.augment import D4

SMALL = G.SplitSizes(n_train_layouts=10, seqs_per_layout=3, n_test_same=6,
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


def memoriser(train):
    """Looks the state up in the training data and returns what followed it
    there, ignoring the action; falls back to the true rule for unseen states."""
    table = {}
    for st, a in zip(train.states, train.actions):
        for t in range(len(a)):
            table.setdefault(st[t].tobytes(), st[t + 1])
    exact = None

    def predict(s, a):
        nonlocal exact
        out = []
        for i in range(len(s)):
            hit = table.get(s[i].tobytes())
            if hit is None:
                exact = exact or M.exact_predictor(env_info(
                    "life" if s.shape[1] == 16 else "pushworld", *s.shape[1:]))
                hit = exact(s[i:i + 1], a[i:i + 1])["grid"][0]
            out.append(hit)
        return {"grid": np.stack(out)}

    return predict


def test_replay_probe_separates_memoriser_from_rule(data_dir):
    spec = G.spec_from_manifest(read_manifest(data_dir))
    train = load_split(data_dir, "train")
    rs = M.make_replay_switch(train, spec, switch_at=16, seed=0)
    assert (rs.actions != train.actions[:, 16:]).all()  # every action switched
    info = load_info(data_dir)
    exact = M.replay_probe(rs, M.exact_predictor(info))
    assert exact["copy_rate"] == 0.0 and exact["truth_rate"] == 1.0
    mem = M.replay_probe(rs, memoriser(train))
    if spec.name == "life":  # Life states do not repeat, so the lookup is unambiguous
        assert mem["copy_rate@1"] == 1.0 and mem["truth_rate@1"] == 0.0
        assert mem["copy_rate"] > 0.5
    else:  # Push-world states recur (bumping walls); the table keeps one continuation
        assert mem["copy_rate@1"] > 0.6 and mem["truth_rate@1"] < 0.4


def test_replay_switch_avoids_pushworld_holdout(data_dir):
    spec = G.spec_from_manifest(read_manifest(data_dir))
    if spec.name != "pushworld":
        pytest.skip("Push-world only")
    train = load_split(data_dir, "train")
    rs = M.make_replay_switch(train, spec, switch_at=16, seed=0)
    cur = rs.start
    for j in range(rs.actions.shape[1]):
        enc = spec.encode(P.local_config(cur, rs.actions[:, j]))
        assert not np.isin(enc, spec.holdout_enc).any()
        cur = P.transition(cur, rs.actions[:, j])


def test_spec_from_manifest_round_trip(data_dir):
    spec = G.spec_from_manifest(read_manifest(data_dir))
    assert spec.name == read_manifest(data_dir)["env"]


def test_select_train_nested_and_per_layout(data_dir):
    full = load_split(data_dir, "train")
    a = T.select_train(full, 10, None, 0)
    b = T.select_train(full, 20, None, 0)
    assert set(a) <= set(b) and len(a) == 10
    per = T.select_train(full, 9, 3, 0)
    lays = [full.layouts[i] for i in per]
    assert len(set(lays)) == 3 and all(lays.count(x) == 3 for x in set(lays))
    assert set(T.select_train(full, 6, 3, 0)) <= set(per)
    with pytest.raises(ValueError):
        T.select_train(full, 8, 4, 0)


def test_generated_test_same(data_dir):
    full = load_split(data_dir, "train")
    spec = G.spec_from_manifest(read_manifest(data_dir))
    train = full.take(T.select_train(full, 6, None, 0))
    ts = T.make_test_same(full, train, spec, 12, 0)
    tl = {G.grid_hash(s) for s in train.states[:, 0]}
    assert len(ts) > 0 and {G.grid_hash(s) for s in ts.states[:, 0]} <= tl
    used = {G.seq_hash(s[0], a) for s, a in zip(full.states, full.actions)}
    assert not used & {G.seq_hash(s[0], a) for s, a in zip(ts.states, ts.actions)}
    info = load_info(data_dir)
    assert M.one_step(ts, M.exact_predictor(info))["grid_acc"] == 1.0


@pytest.mark.parametrize("env,h", [("life", 16), ("pushworld", 10)])
def test_d4_augmentation_preserves_the_rule(env, h):
    info = env_info(env, h, h)
    aug = D4(info)
    rng = np.random.default_rng(0)
    if env == "life":
        s = (rng.random((40, h, h)) < 0.3).astype(np.uint8)
        a = rng.integers(0, h * h + 1, 40)
        step = L.transition
    else:
        s = np.stack([P.sample_layout(rng, (h, h)) for _ in range(40)])
        a = rng.integers(0, 4, 40)
        step = P.transition
    s1 = step(s, a)
    for t in range(8):
        ts, ta, ts1 = aug.apply_np(t, s, a, s1)
        assert np.array_equal(step(ts, ta), ts1), t
    gen = torch.Generator().manual_seed(0)
    bs, ba, bs1 = aug.batch(torch.as_tensor(s), torch.as_tensor(a), torch.as_tensor(s1), gen)
    assert np.array_equal(step(bs.numpy(), ba.numpy()), bs1.numpy())
    assert not np.array_equal(bs.numpy(), s)  # something was transformed


def test_split_cache_matches_files(data_dir):
    from pathlib import Path

    from wm_grokking.data.dataset import _cache_path, _load_files

    for split in ("train", "rule_probe"):
        first = load_split(data_dir, split)
        assert _cache_path(Path(data_dir), split).exists()
        cached = load_split(data_dir, split)
        files = _load_files(Path(data_dir), split, None)
        for k in ("states", "actions", "rewards", "solved", "probe_mask"):
            a, b, c = getattr(first, k), getattr(cached, k), getattr(files, k)
            assert (a is None and b is None and c is None) or (
                np.array_equal(a, b) and np.array_equal(b, c)), k
        assert cached.kinds == files.kinds and cached.layouts == files.layouts
        assert len(load_split(data_dir, split, limit=3)) == 3
