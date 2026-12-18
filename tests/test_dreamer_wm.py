"""DreamerV3 world model (D5): pixel round trip, predictor contract, a tiny run scored by common_swap."""

import json

import numpy as np
import pytest

pytest.importorskip("simulusion")

from wm_grokking import common_swap  # noqa: E402
from wm_grokking import dreamer_wm as D  # noqa: E402
from wm_grokking.data import generate as G  # noqa: E402
from wm_grokking.envs import pushworld as P  # noqa: E402

from test_habits import SMALL  # noqa: E402


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    spec = G.PushSpec(policy="habit", p_repeat=0.97, p_bump=0.5, probe_per_config=3)
    out = tmp_path_factory.mktemp("habit_d3")
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), out)
    return out


def test_render_round_trip_is_exact():
    rng = np.random.default_rng(0)
    grids = rng.integers(0, len(P.CELL_NAMES), (5, 3, 10, 10)).astype(np.uint8)
    img = D.render(grids, 6)
    assert img.shape == (5, 3, 3, D.SIZE, D.SIZE) and img.dtype == np.uint8
    import torch

    back = D.unrender(torch.as_tensor(img.reshape(15, 3, D.SIZE, D.SIZE)).float() / 255, (10, 10), 6)
    assert np.array_equal(back.reshape(grids.shape), grids)


def test_tiny_run_is_scored_by_common_swap(data_dir, tmp_path):
    run = tmp_path / "d3"
    D.main(["--data", str(data_dir), "--out", str(run), "--steps", "6", "--batch", "2", "--seq-len", "6",
            "--eval-start", "3", "--evals-per-decade", "3", "--ckpts-per-decade", "3", "--n-eval", "8",
            "--device", "cpu", "--quiet"])
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["model"] == "dreamer3" and cfg["history"] == 4
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert rows and rows[-1]["step"] == 6 and 0.0 <= rows[-1]["test_new/grid_acc"] <= 1.0
    assert "test_new/swap/swap_acc" in rows[-1]
    assert (run / "done.json").exists()

    common_swap.main([str(run), "--sets", str(data_dir), "--device", "cpu"])
    swap = [json.loads(x) for x in (run / "common_swap.jsonl").read_text().splitlines()]
    assert len(swap) == len(list((run / "ckpt").glob("step_*.pt"))) and swap[-1]["step"] == 6
    assert swap[-1][f"{data_dir.name}/n"] > 0

    # predictions are deterministic and valid cells, for K=1 and for contexts at the episode start
    from wm_grokking.data.dataset import load_info, load_split

    info = load_info(data_dir)
    pred, _ = D.load_predictor(sorted((run / "ckpt").glob("step_*.pt"))[-1], info, "cpu")
    sp = load_split(data_dir, "test_new", 2)
    s = np.repeat(sp.states[:, :1], 4, axis=1)  # (2, 4, H, W): the first frame repeated
    past = np.full((2, 3), info.n_actions)
    a = sp.actions[:, 0]
    g1, g2 = pred(s, a, past)["grid"], pred(s, a, past)["grid"]
    assert g1.shape == (2, *sp.states.shape[2:]) and np.array_equal(g1, g2)
    assert g1.max() < len(P.CELL_NAMES)
    assert pred(sp.states[:, 0], a)["grid"].shape == g1.shape
