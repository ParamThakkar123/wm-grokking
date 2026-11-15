"""Comparison tier: small residual CNN, i.e. a local inductive bias.

The question it answers: does building locality into the architecture remove
grokking (the model learns the rule early) or not?

Inputs are one-hot cell codes plus action planes:
  * Life: one plane with a 1 at the flipped cell (all zeros for the no-op);
  * Push-world: the direction one-hot, broadcast to 4 planes.
With ``history=K > 1`` the K-1 previous frames are stacked as extra one-hot
channels and, with ``past_actions=True``, the K-1 previous actions as extra
action planes (all zeros for the "none" padding at an episode start).
Life convolutions wrap (circular padding). Push-world pads the grid with wall
cells by the receptive-field radius and crops back, so "off-grid = wall" is
seen exactly as in the rule. Receptive field = layers * (kernel - 1) + 1.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from wm_grokking.data.dataset import EnvInfo
from wm_grokking.models.transformer import as_history


class GridCNN(nn.Module):
    def __init__(self, info: EnvInfo, width: int = 64, layers: int = 4, kernel: int = 3,
                 history: int = 1, past_actions: bool = False) -> None:
        super().__init__()
        if layers < 1 or kernel % 2 == 0:
            raise ValueError("need layers >= 1 and an odd kernel")
        self.info = info
        self.history = history
        self.past_actions = past_actions and history > 1
        self.radius = layers * (kernel // 2)
        self.act_ch = 1 if info.name == "life" else info.n_actions
        n_past = (history - 1) if self.past_actions else 0
        mode = "circular" if info.wrap else "zeros"
        conv = lambda cin, cout: nn.Conv2d(cin, cout, kernel, padding=kernel // 2,  # noqa: E731
                                           padding_mode=mode)
        self.stem = conv(history * info.n_values + (1 + n_past) * self.act_ch, width)
        self.blocks = nn.ModuleList(conv(width, width) for _ in range(layers - 1))
        self.out = nn.Conv2d(width, info.n_values, 1)
        if info.has_heads:
            self.reward_head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
            self.done_head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def _action_planes(self, action: torch.Tensor, b: int, h: int, w: int) -> torch.Tensor:
        """(B, act_ch, H, W) planes; indices >= n_actions ("none") give zeros."""
        none = action.long() >= self.info.n_actions
        a = action.long().clamp(max=self.info.n_actions - 1)
        if self.info.name == "life":
            plane = torch.zeros(b, h * w + 1, device=action.device)
            plane[torch.arange(b, device=action.device), a] = 1.0
            act = plane[:, : h * w].reshape(b, 1, h, w)  # the no-op column is dropped
        else:
            act = F.one_hot(a, self.act_ch).float()[:, :, None, None].expand(-1, -1, h, w)
        return act * (~none).float()[:, None, None, None]

    def forward(self, state: torch.Tensor, action: torch.Tensor,
                past: torch.Tensor | None = None, return_features: bool = False) -> dict:
        """state (B, H, W) or (B, K, H, W) int; action (B,); past (B, K-1) or None.
        Returns logits (B, H, W, V) [+ reward, done] [+ ``features``: the per-cell
        hidden state after the stem and every block, each (B, H*W, width)]."""
        k = self.history
        if k == 1:
            frames = (state[:, -1] if state.dim() == 4 else state)[:, None]
        else:
            frames, past = as_history(state, past, k, self.info.n_actions)
        r = 0 if self.info.wrap else self.radius
        if r:
            frames = F.pad(frames.long(), (r, r, r, r), value=self.info.pad_value)
        b, _, h, w = frames.shape
        x = F.one_hot(frames.long(), self.info.n_values).permute(0, 1, 4, 2, 3).reshape(b, -1, h, w).float()
        # Action planes are built on the padded grid. Push-world's direction is
        # broadcast over the padding too, so a padded cell is indistinguishable
        # from an on-grid wall: off-grid = wall exactly. (Life has no padding.)
        planes = [x, self._action_planes(action, b, h, w)]
        if self.past_actions:
            assert past is not None
            planes += [self._action_planes(past[:, j], b, h, w) for j in range(k - 1)]
        hcur = self.stem(torch.cat(planes, dim=1))
        hidden = [hcur]
        for conv in self.blocks:
            hcur = hcur + conv(F.gelu(hcur))
            hidden.append(hcur)
        hcur = F.gelu(hcur)
        if r:
            hcur = hcur[:, :, r:-r, r:-r]
        out = {"logits": self.out(hcur).permute(0, 2, 3, 1)}
        if self.info.has_heads:
            pooled = torch.cat([hcur.mean((2, 3)), hcur.amax((2, 3))], dim=1)
            out["reward"] = self.reward_head(pooled).squeeze(-1)
            out["done"] = self.done_head(pooled).squeeze(-1)
        if return_features:
            crop = (lambda z: z[:, :, r:-r, r:-r]) if r else (lambda z: z)  # noqa: E731
            out["features"] = [crop(z).flatten(2).transpose(1, 2) for z in hidden]
        return out
