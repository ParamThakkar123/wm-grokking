import json

import numpy as np
import pytest

from wm_grokking.data import generate as G
from wm_grokking.data.episode_io import load_arrays
from wm_grokking.envs import life as L
from wm_grokking.envs import pushworld as P

SMALL = G.SplitSizes(n_train_layouts=24, seqs_per_layout=2, n_test_same=8,
                     n_test_new_layouts=8, n_replay=4)


SPECS = {
    "life": lambda: G.LifeSpec(probe3_all_per_code=1, probe5_count=16),
    # the optional 3x3 hold-out, as used before it was demoted
    "life_holdout3": lambda: G.LifeSpec(density=0.2, holdout3=(341, 495), probe3_per_code=4,
                                        probe3_all_per_code=1, probe5_count=16),
    "pushworld": lambda: G.PushSpec(probe_per_config=4),
}


@pytest.fixture(scope="module", params=list(SPECS))
def built(request):
    spec = SPECS[request.param]()
    return spec, G.build_splits(spec, SMALL, seed=0)


def test_counts(built):
    spec, b = built
    c = b["report"]["counts"]
    assert c["train"] == 48 and c["test_same"] == 8 and c["test_new"] == 8 and c["replay"] == 4


def test_zero_overlap(built):
    spec, b = built
    train, same, new = b["train"], b["test_same"], b["test_new"]
    tl = {G.grid_hash(s) for s in train.states[:, 0]}
    assert not tl & {G.grid_hash(s) for s in new.states[:, 0]}
    assert {G.grid_hash(s) for s in same.states[:, 0]} <= tl
    ts = {G.seq_hash(s[0], a) for s, a in zip(train.states, train.actions)}
    assert not ts & {G.seq_hash(s[0], a) for s, a in zip(same.states, same.actions)}
    for r in (train, same, new):
        assert spec.check_holdout(spec.local_keys(r)) == []
    assert spec.check_probes(b["probes"], spec.local_keys(train)) == []


def test_probes_hit_held_out_configs(built):
    spec, b = built
    for p in b["probes"]:
        assert p["mask"].any()
        if p["kind"] == "window3_heldout":
            codes = L.window_codes(p["state"])[p["mask"]]
            assert np.isin(codes, spec.holdout_codes).all()
        elif p["kind"] == "window3_all":
            assert p["mask"].sum() == 1
            assert L.window_codes(p["state"])[p["mask"]][0] == p["key"]
        elif p["kind"] == "config":
            k = spec.encode(P.local_config(p["state"], p["action"])[0])
            assert k in spec.holdout_enc


def test_overlap_check_catches_leaks(built):
    spec, b = built
    # inject probe configurations into the "train" keys: the checks must fail
    keys = spec.local_keys(b["train"])
    if spec.name == "life":
        p5 = next(p for p in b["probes"] if p["kind"] == "window5")
        leaked = L.window_codes_k(p5["state"], 5)[p5["mask"]]
        keys["window5"] = np.union1d(keys["window5"], leaked)
        if len(spec.holdout_codes):
            keys["window3"] = np.union1d(keys["window3"],
                                         spec.holdout_codes[:1].astype(np.uint64))
            assert spec.check_holdout(keys)
    else:
        keys["config"] = np.union1d(keys["config"], spec.holdout_enc[:1])
        assert spec.check_holdout(keys)
    assert spec.check_probes(b["probes"], keys)


def test_life_probe_kinds(built):
    spec, b = built
    if spec.name != "life":
        pytest.skip("Life only")
    kinds = b["report"]["probe_kinds"]
    assert kinds["window5"] == 16
    assert kinds["window3_all"] == 512  # every 3x3 pattern once
    assert kinds.get("window3_heldout", 0) == 4 * len(spec.holdout_codes)
    assert b["report"]["holdout"]["main_probe"] == "window5"


def test_deterministic(built):
    spec, b = built
    b2 = G.build_splits(spec, SMALL, seed=0)
    for k in ("train", "test_same", "test_new", "replay"):
        assert np.array_equal(b[k].states, b2[k].states)
        assert np.array_equal(b[k].actions, b2[k].actions)


def test_written_episodes(built, tmp_path):
    spec, b = built
    out = G.write_splits(spec, b, tmp_path / spec.name)
    man = json.loads((out / "manifest.json").read_text())
    assert man["checks"] == "passed"
    for split in G.SPLITS:
        files = sorted((out / split).glob("*.npz"))
        assert len(files) == len(man["index"][split])
        arr = load_arrays(files[0])
        T = len(arr["frames"])
        assert arr["obs.grid"].shape[0] == T and len(arr["actions"]) == T - 1
        # frames decode exactly to the stored grid; transitions follow the rule
        dec = (L if spec.name == "life" else P).decode_image(arr["frames"], spec.cell_px, strict=True)
        assert np.array_equal(dec, arr["obs.grid"])
        assert np.array_equal(spec.transition(arr["obs.grid"][:-1], arr["actions"]),
                              arr["obs.grid"][1:])
        if split == "rule_probe":
            assert arr["obs.probe_mask"][1].any() and not arr["obs.probe_mask"][0].any()
    # replay files are byte-identical in content to their train counterparts
    for row in man["index"]["replay"]:
        a = load_arrays(out / "replay" / row["file"])
        t = load_arrays(out / "train" / row["file"])
        assert all(np.array_equal(a[k], t[k]) for k in a)


def test_refuses_to_overwrite(built, tmp_path):
    spec, b = built
    G.write_splits(spec, b, tmp_path / "x")
    with pytest.raises(FileExistsError):
        G.write_splits(spec, b, tmp_path / "x")


def test_torchwm_episode_compat(built, tmp_path):
    episode = pytest.importorskip("simulusion.data.episode")
    spec, b = built
    out = G.write_splits(spec, b, tmp_path / "tw")
    f = sorted((out / "train").glob("*.npz"))[0]
    with np.load(f) as z:
        ep = episode.Episode.from_arrays(z)
    assert "grid" in ep.observations and ep.num_transitions == spec.steps
