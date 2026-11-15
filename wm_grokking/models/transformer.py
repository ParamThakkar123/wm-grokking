"""Main tier: IRIS-style dynamics transformer with a perfect tokenizer.

Every grid cell is one token (its cell code), plus one action token. A
bidirectional transformer reads the tokens and predicts the next code of every
cell in parallel. IRIS decodes the next frame's tokens one by one; here the
transition is deterministic and the state is exact, so predicting all cells at
once loses nothing and is H*W times cheaper per step.

History (``history=K > 1``): the model also sees the K-1 previous frames (cell
tokens with a frame embedding) and, with ``past_actions=True``, the K-1
previous actions as extra tokens, as Dreamer and IRIS condition on history.
This is what makes a behaviour-policy shortcut possible: the next move can be
guessed from the recent motion instead of read from the action input. Missing
history at an episode start is padded with the first frame and the "none"
action (index ``n_actions``).

Push-world adds small MLP heads for reward and episode end (the level is
solved) on the action token's output.
"""

from __future__ import annotations

import torch
from torch import nn

from wm_grokking.data.dataset import EnvInfo


def mlp_head(d: int, out: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))


def as_history(state: torch.Tensor, past: torch.Tensor | None, k: int, none: int):
    """Normalise inputs to (B, K, H, W) frames and (B, K-1) past actions."""
    if state.dim() == 3:  # a single frame: no motion seen yet
        state = state[:, None].expand(-1, k, -1, -1)
    elif state.shape[1] != k:
        state = state[:, -k:] if state.shape[1] > k else torch.cat(
            [state[:, :1].expand(-1, k - state.shape[1], -1, -1), state], 1)
    b = state.shape[0]
    if past is None:
        past = torch.full((b, k - 1), none, dtype=torch.long, device=state.device)
    elif past.shape[1] != k - 1:
        past = past[:, past.shape[1] - (k - 1):] if past.shape[1] >= k - 1 else torch.cat(
            [torch.full((b, k - 1 - past.shape[1]), none, dtype=torch.long, device=state.device),
             past.long()], 1)
    return state, past.long()


class GridTransformer(nn.Module):
    def __init__(self, info: EnvInfo, width: int = 128, layers: int = 4, heads: int = 4,
                 mlp_ratio: int = 4, dropout: float = 0.0, history: int = 1,
                 past_actions: bool = False) -> None:
        super().__init__()
        self.info = info
        self.history = history
        self.past_actions = past_actions and history > 1
        n = info.n_cells
        self.cell_emb = nn.Embedding(info.n_values, width)
        self.act_emb = nn.Embedding(info.n_actions, width)
        self.pos = nn.Parameter(torch.zeros(1, n + 1, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        if history > 1:
            self.frame_emb = nn.Parameter(torch.zeros(history, width))
            nn.init.trunc_normal_(self.frame_emb, std=0.02)
        if self.past_actions:
            self.past_emb = nn.Embedding(info.n_actions + 1, width)  # + "none"
            self.past_pos = nn.Parameter(torch.zeros(history - 1, width))
            nn.init.trunc_normal_(self.past_pos, std=0.02)
        block = nn.TransformerEncoderLayer(width, heads, mlp_ratio * width, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.cell_head = nn.Linear(width, info.n_values)
        if info.has_heads:
            self.reward_head = mlp_head(width)
            self.done_head = mlp_head(width)

    def forward(self, state: torch.Tensor, action: torch.Tensor,
                past: torch.Tensor | None = None, return_features: bool = False) -> dict:
        """state (B, H, W) or (B, K, H, W) int; action (B,); past (B, K-1) or None.
        Returns logits (B, H, W, V) for the next frame [+ reward, done]
        [+ ``features``: per-layer outputs of the current frame's cell tokens,
        each (B, H*W, width)]."""
        hw = self.info.n_cells
        k = self.history
        if k == 1:
            if state.dim() == 4:
                state = state[:, -1]
            b = state.shape[0]
            x = torch.cat([self.cell_emb(state.reshape(b, hw).long()),
                           self.act_emb(action.long())[:, None]], dim=1) + self.pos
        else:
            state, past = as_history(state, past, k, self.info.n_actions)
            b = state.shape[0]
            cells = self.cell_emb(state.reshape(b, k, hw).long()) + self.pos[:, None, :hw] \
                + self.frame_emb[None, :, None]
            parts = [cells.reshape(b, k * hw, -1)]
            if self.past_actions:
                parts.append(self.past_emb(past) + self.past_pos)
            parts.append((self.act_emb(action.long()) + self.pos[0, hw])[:, None])
            x = torch.cat(parts, dim=1)
        cur = slice((k - 1) * hw, k * hw)  # the current frame's cell tokens
        feats = []
        for layer in self.blocks.layers:
            x = layer(x)
            feats.append(x[:, cur])
        x = self.norm(x)
        h, w = self.info.height, self.info.width
        out = {"logits": self.cell_head(x[:, cur]).reshape(b, h, w, -1)}
        if self.info.has_heads:
            a = x[:, -1]
            out["reward"] = self.reward_head(a).squeeze(-1)
            out["done"] = self.done_head(a).squeeze(-1)
        if return_features:
            out["features"] = feats
        return out
