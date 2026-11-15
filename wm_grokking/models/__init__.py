"""World models over exact grid states: the dynamics core s' = f(s, a)."""

from __future__ import annotations

from torch import nn

from wm_grokking.data.dataset import EnvInfo
from wm_grokking.models.cnn import GridCNN
from wm_grokking.models.transformer import GridTransformer

__all__ = ["GridCNN", "GridTransformer", "build_model"]


def build_model(kind: str, info: EnvInfo, width: int, layers: int, heads: int = 4,
                kernel: int = 3, dropout: float = 0.0, history: int = 1,
                past_actions: bool = False) -> nn.Module:
    if kind == "transformer":
        return GridTransformer(info, width=width, layers=layers, heads=heads, dropout=dropout,
                               history=history, past_actions=past_actions)
    if kind == "cnn":
        return GridCNN(info, width=width, layers=layers, kernel=kernel, history=history,
                       past_actions=past_actions)
    raise ValueError(f"Unknown model {kind!r}; choose transformer or cnn.")
