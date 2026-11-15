"""Internal measures (step 3.5): effective rank and linear probes for rule features.

Both read per-cell features from every layer (``model(..., return_features=True)``).

effective rank   exp(entropy of the normalised singular values) of the
                 centred cell features (Roy & Vetterli, 2007), per layer.
linear probes    ridge regression from a layer's cell features to a rule
                 feature, fitted on half of the probe transitions and scored
                 on the other half (transitions, not cells, are split):
  Life        ``neighbours``: live neighbours of the cell after the flip
              (0..8; accuracy of the rounded prediction, and R^2);
              ``alive``: the cell is live after the flip (the input the rule
              actually acts on; accuracy).
  Push-world  ``ahead``: the cell is the one in front of the agent in the
              action's direction (accuracy); ``changes``: the cell's code
              changes this step (accuracy).
Binary targets are regressed as +-1 and thresholded at 0 and scored by
balanced accuracy (mean of the true-positive and true-negative rates; chance
0.5), because "ahead" and "changes" are rare. The neighbour count reports plain
accuracy with its majority-class rate as ``chance``.
"""

from __future__ import annotations

import numpy as np
import torch

from wm_grokking.data.dataset import EnvInfo
from wm_grokking.envs import life as L
from wm_grokking.envs import pushworld as P


def effective_rank(x: np.ndarray) -> float:
    x = x - x.mean(0, keepdims=True)
    sv = np.linalg.svd(x, compute_uv=False)
    p = sv / max(sv.sum(), 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    """Mean of the true-positive and true-negative rates (chance = 0.5)."""
    rates = [float((pred[y == v] == v).mean()) for v in (True, False) if (y == v).any()]
    return float(np.mean(rates))


def rule_targets(info: EnvInfo, s: np.ndarray, a: np.ndarray, s1: np.ndarray) -> dict[str, np.ndarray]:
    """Per-cell targets, each (B, H*W)."""
    b = len(s)
    if info.name == "life":
        post = L.apply_action(s, a)
        nb = np.zeros_like(post, dtype=np.int64)
        for dr, dc in L.OFFSETS:
            if (dr, dc) != (0, 0):  # OFFSETS includes the centre cell
                nb += np.roll(post, (dr, dc), axis=(1, 2))
        return {"neighbours": nb.reshape(b, -1), "alive": post.reshape(b, -1).astype(bool)}
    ahead = np.zeros(s.shape, bool)
    rows, cols = P.agent_positions(s)
    for i in range(b):
        r, c = int(rows[i]), int(cols[i])
        rr, cc = r + int(P.DIRS[a[i], 0]), c + int(P.DIRS[a[i], 1])
        if 0 <= rr < s.shape[1] and 0 <= cc < s.shape[2]:
            ahead[i, rr, cc] = True
    return {"ahead": ahead.reshape(b, -1), "changes": (s1 != s).reshape(b, -1)}


@torch.no_grad()
def layer_features(model: torch.nn.Module, s: np.ndarray, a: np.ndarray,
                   device: torch.device | str, batch: int = 256) -> list[np.ndarray]:
    """Per-layer cell features, each (B, H*W, width) float32."""
    was = model.training
    model.eval()
    chunks: list[list[np.ndarray]] = []
    for i in range(0, len(s), batch):
        out = model(torch.as_tensor(s[i:i + batch], device=device),
                    torch.as_tensor(a[i:i + batch], device=device), return_features=True)
        chunks.append([f.float().cpu().numpy() for f in out["features"]])
    model.train(was)
    return [np.concatenate([c[j] for c in chunks]) for j in range(len(chunks[0]))]


def _ridge(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    xtr = np.hstack([xtr, np.ones((len(xtr), 1))])
    xte = np.hstack([xte, np.ones((len(xte), 1))])
    w = np.linalg.solve(xtr.T @ xtr + lam * len(xtr) * np.eye(xtr.shape[1]), xtr.T @ ytr)
    return xte @ w


def internals(model: torch.nn.Module, info: EnvInfo, s: np.ndarray, a: np.ndarray,
              s1: np.ndarray, device: torch.device | str, max_cells: int = 20000,
              seed: int = 0) -> dict[str, float]:
    feats = layer_features(model, s, a, device)
    targets = rule_targets(info, s, a, s1)
    rng = np.random.default_rng(seed)
    b = len(s)
    half = rng.permutation(b)
    tr, te = np.sort(half[: b // 2]), np.sort(half[b // 2:])

    def cells(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        flat = x[idx].reshape(len(idx) * x.shape[1], *x.shape[2:])
        if len(flat) > max_cells:
            flat = flat[np.random.default_rng(seed + 1).choice(len(flat), max_cells, replace=False)]
        return flat

    out: dict[str, float] = {}
    for j, f in enumerate(feats):
        tag = f"L{j}"
        out[f"erank/{tag}"] = effective_rank(cells(f, te))
        xtr, xte = cells(f, tr), cells(f, te)
        for name, y in targets.items():
            ytr, yte = cells(y, tr), cells(y, te)
            if y.dtype == bool:
                pred = _ridge(xtr, np.where(ytr, 1.0, -1.0), xte) > 0
                out[f"probe/{name}/{tag}"] = balanced_accuracy(pred, yte)
                out[f"probe/{name}/chance"] = 0.5
            else:
                pred = _ridge(xtr, ytr.astype(float), xte)
                out[f"probe/{name}/{tag}"] = float((np.rint(pred) == yte).mean())
                ss = ((yte - yte.mean()) ** 2).sum()
                out[f"probe/{name}_r2/{tag}"] = float(1 - ((pred - yte) ** 2).sum() / max(ss, 1e-12))
                _, counts = np.unique(yte, return_counts=True)
                out[f"probe/{name}/chance"] = float(counts.max() / counts.sum())
    out["n_layers_probed"] = len(feats)
    return out
