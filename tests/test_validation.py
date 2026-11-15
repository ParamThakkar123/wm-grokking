"""Validation tier (step 5b): torchwm IRIS / Dreamer world models on our episodes.

Skipped when simulusion (torchwm) is not importable. CPU only, tiny models.
"""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("simulusion")

from simulusion.data.folder import EpisodeFolder  # noqa: E402
from simulusion.data.sequence import SequenceDataset  # noqa: E402

from wm_grokking.data import generate as G  # noqa: E402
from wm_grokking.data.dataset import load_info, load_split  # noqa: E402
from wm_grokking.envs import life as L  # noqa: E402
from wm_grokking.envs import pushworld as P  # noqa: E402
from wm_grokking.eval import metrics as M  # noqa: E402
from wm_grokking.train import select_train  # noqa: E402
from wm_grokking.validation import run_torchwm as R  # noqa: E402
from wm_grokking.validation import score as S  # noqa: E402
from wm_grokking.validation.prepare import prepare_folder  # noqa: E402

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


@pytest.fixture(scope="module")
def push_dir(tmp_path_factory):
    spec = SPECS["pushworld"]()
    out = tmp_path_factory.mktemp("push_val")
    G.write_splits(spec, G.build_splits(spec, SMALL, seed=0), out)
    return out


# --------------------------------------------------------------- prepare

def test_prepare_loads_in_torchwm(data_dir, tmp_path):
    info = load_info(data_dir)
    eps = prepare_folder(data_dir, tmp_path / "eps", n_train=10, data_seed=3)
    folder = EpisodeFolder(eps)
    assert len(folder) == 10
    assert folder.meta.action_kind == "discrete" and folder.meta.action_dim == info.n_actions
    # same subset as the main tier's train.py
    full = load_split(data_dir, "train")
    want = {full.files[i] for i in select_train(full, 10, None, 3)}
    assert {p.name for p in eps.glob("ep_*.npz")} == want
    # torchwm's window loader (as iris-wm / dreamer-wm use it) at the model size
    ds = SequenceDataset(folder, 21, image_size=(64, 64), require_actions=True)
    item = ds[0]
    assert tuple(item["frames"].shape) == (21, 3, 64, 64) and item["frames"].dtype == torch.uint8
    assert item["actions"].shape == (20,)


def test_prepare_refuses_to_overwrite(data_dir, tmp_path):
    prepare_folder(data_dir, tmp_path / "eps", n_train=4)
    with pytest.raises(FileExistsError):
        prepare_folder(data_dir, tmp_path / "eps", n_train=4)
    prepare_folder(data_dir, tmp_path / "eps", n_train=5, overwrite=True)
    assert len(EpisodeFolder(tmp_path / "eps")) == 5


# ------------------------------------------------------------- frames

def test_frames_round_trip_through_model_size(data_dir):
    """render -> 64x64 (torchwm's resize) -> native -> decode_image is exact."""
    info = load_info(data_dir)
    g = load_split(data_dir, "test_new").states.reshape(-1, info.height, info.width)
    f = S.to_model_frames(S.render(g, info), torch.device("cpu"))
    assert tuple(f.shape[1:]) == (3, 64, 64)
    assert np.array_equal(S.to_grids(f.float() / 255.0, info), g)


class _ExactAdapter:
    """Pretends to be a world model: decodes frames, applies the true rule, renders."""

    def __init__(self, info):
        self.info, self.device = info, torch.device("cpu")

    def encode(self, frames):
        return S.to_grids(frames.float() / 255.0, self.info)

    def step(self, grids, actions):
        mod = L if self.info.name == "life" else P
        return mod.transition(grids, np.asarray(actions))

    def decode(self, grids):
        return S.to_model_frames(S.render(grids, self.info), self.device).float() / 255.0


def test_frame_predictor_is_exact_for_a_perfect_model(data_dir):
    info = load_info(data_dir)
    splits = {s: load_split(data_dir, s) for s in ("test_new", "rule_probe")}
    model = _ExactAdapter(info)
    res = M.evaluate(splits, S.frame_predictor(model, info), rollout_splits=("test_new",))
    for k, v in res.items():
        name = k.split("/")[-1]
        if "acc" in name or name.endswith("rule_exact") or name == "rollout_all_correct":
            assert v == 1.0, (k, v)
    lat = S.latent_rollout(splits["test_new"], model, info)
    assert lat["latent_rollout_grid_acc@32"] == 1.0
    assert lat["latent_rollout_steps_correct"] == 32


# ------------------------------------------------------------- training

TINY = {
    "iris": ["model.transformer_layers=1", "model.transformer_embed_dim=32", "model.transformer_heads=2",
             "model.encoder_channels=8", "model.decoder_depth=8", "model.token_embedding_dim=16",
             "model.vocab_size=32", "model.perceptual_weight=0", "model.autoencoder_batch_size=8",
             "model.transformer_timesteps=4", "model.use_amp=false",
             "model.gradient_checkpointing=false"],
    "dreamer": ["model.train_seq_len=8", "model.deter_size=32", "model.stoch_size=8",
                "model.num_units=32"],
    "dreamerv3": ["model.train_seq_len=8", "model.recurrent_units=64", "model.hidden_size=32",
                  "model.cnn_depth=8", "model.latent_classes=8", "model.latent_dim=8"],
}


@pytest.mark.parametrize("model", ["iris", "dreamer", "dreamerv3"])
def test_tiny_training_and_scoring(push_dir, tmp_path, model):
    eps = prepare_folder(push_dir, tmp_path / "eps", n_train=10)
    R.main(["train", "--model", model, "--episodes", str(eps), "--out", str(tmp_path / "runs"),
            "--name", "r", "--steps", "12", "--batch", "4", "--device", "cpu", "--wd", "0.1",
            "--ckpts-per-decade", "2", *TINY[model], "trainer.console=false"])
    run = tmp_path / "runs" / "r"
    steps = [s for s, _ in S.checkpoints(run)]
    assert 10 in steps and 12 in steps
    S.main(["--run", str(run), "--data", str(push_dir), "--n-train", "10", "--n-eval", "4",
            "--device", "cpu", "--only", "last"])
    row = json.loads((run / "wmg_scores.jsonl").read_text().splitlines()[-1])
    assert row["step"] == 12
    for key in ("test_new/grid_acc", "rule_probe/rule_acc", "replay/copy_rate",
                "test_new/rollout_grid_acc@32", "test_new/latent_rollout_grid_acc@32"):
        assert key in row and 0.0 <= row[key] <= 1.0, key


def test_dreamer_weight_decay_swaps_in_adamw(push_dir, tmp_path):
    from simulusion.training.run import resolve_run_config
    from simulusion.training.trainer import Trainer

    eps = prepare_folder(push_dir, tmp_path / "eps", n_train=10)
    o = R.overrides_for("dreamer", str(eps), str(tmp_path / "runs"), "r", 5, 0, "0.3", 4, "cpu",
                        0, TINY["dreamer"])
    cls, tc, cfg, _ = resolve_run_config(None, o, task=R.TASKS["dreamer"])
    trainer = Trainer(tc)
    task = cls(cfg)
    task.attach(trainer)
    task.setup(trainer)
    opt = task.dreamer.world_model_opt
    assert isinstance(opt, torch.optim.AdamW) and opt.param_groups[0]["weight_decay"] == 0.3
    assert task.dreamer.world_model_update.optimizer is opt
    # default: torchwm's Adam, untouched
    o = R.overrides_for("dreamer", str(eps), str(tmp_path / "runs"), "r2", 5, 0, "default", 4,
                        "cpu", 0, TINY["dreamer"])
    cls, tc, cfg, _ = resolve_run_config(None, o, task=R.TASKS["dreamer"])
    t2 = cls(cfg)
    t2.attach(Trainer(tc))
    t2.setup(t2.trainer)
    assert type(t2.dreamer.world_model_opt) is torch.optim.Adam


def test_iris_weight_decay_override():
    from simulusion.training.run import resolve_run_config

    for wd, want in (("default", 0.01), ("1.0", 1.0)):
        o = R.overrides_for("iris", "x", "o", "n", 10, 0, wd, None, "cpu", 4, [])
        _, _, cfg, _ = resolve_run_config(None, o, task=R.TASKS["iris"])
        assert cfg.model.weight_decay == want


def test_grid_lists_the_reduced_grid(capsys):
    R.main(["grid", "--data-dir", "data/sweep"])
    lines = capsys.readouterr().out.strip().splitlines()
    trains = [x for x in lines if " train " in x]
    # 2 envs x 2 sizes x 2 models x 2 weight decays x 2 seeds
    assert len(trains) == 32
    assert sum("validation.prepare" in x for x in lines) == 4
    assert sum("validation.score" in x for x in lines) == 32
