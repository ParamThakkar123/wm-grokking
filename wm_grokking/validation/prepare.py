"""Turn a training subset into a torchwm episode folder for iris-wm / dreamer-wm.

    python -m wm_grokking.validation.prepare --data data/pushworld --n-train 1000 \
        --out runs_val/data/pushworld_n1000

The subset is chosen exactly as ``wm_grokking.train`` chooses it
(``select_train``: ``--n-train``, ``--per-layout``, ``--data-seed``), so a
validation run and a main-tier run with the same flags see the same
episodes. The episode files are copied unchanged (they are already torchwm
``Episode`` ``.npz`` files) and a ``meta.json`` records the discrete action
space: torchwm's offline tasks need ``action_dim`` and would otherwise infer it
from the largest action present, which is wrong for small subsets.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from wm_grokking.data.dataset import load_info, load_split, read_manifest


def subset_indices(data_dir: str | Path, n_train: int | None, per_layout: int | None = None,
                   data_seed: int = 0) -> np.ndarray:
    """Indices into the manifest's train list, as ``wm_grokking.train`` selects them."""
    from wm_grokking.train import select_train

    full = load_split(data_dir, "train")
    return np.asarray(select_train(full, n_train, per_layout, data_seed))


def prepare_folder(data_dir: str | Path, out_dir: str | Path, n_train: int | None = None,
                   per_layout: int | None = None, data_seed: int = 0,
                   overwrite: bool = False) -> Path:
    from simulusion.data.folder import DatasetMeta, write_meta

    data_dir, out = Path(data_dir), Path(out_dir)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty; pass overwrite=True / --overwrite.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    info = load_info(data_dir)
    rows = read_manifest(data_dir)["index"]["train"]
    idx = subset_indices(data_dir, n_train, per_layout, data_seed)
    for i in idx:
        shutil.copyfile(data_dir / "train" / rows[i]["file"], out / rows[i]["file"])
    write_meta(out, DatasetMeta(
        action_kind="discrete", action_dim=info.n_actions,
        source=f"wm-grokking:{data_dir.as_posix()}",
        info={"env": info.name, "grid": [info.height, info.width], "n_train": int(len(idx)),
              "per_layout": per_layout, "data_seed": data_seed},
    ))
    (out / "wmg_subset.json").write_text(json.dumps(
        {"data": str(data_dir), "indices": [int(i) for i in idx]}, indent=1))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--per-layout", type=int, default=None)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    out = prepare_folder(a.data, a.out, a.n_train, a.per_layout, a.data_seed, a.overwrite)
    print(out)


if __name__ == "__main__":
    main()
