from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class WLStructuralEncoder(nn.Module):


    def __init__(self, num_colors: int | Sequence[int], emb_dim: int, fusion: str = "learnable"):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.fusion = fusion

        if isinstance(num_colors, int):
            self.multi_scale = False
            self.embedding = nn.Embedding(int(num_colors), self.emb_dim)
            nn.init.xavier_uniform_(self.embedding.weight)
        else:
            num_colors = [int(x) for x in num_colors]
            if len(num_colors) == 0:
                raise ValueError("num_colors for multi-scale WL cannot be empty")
            self.multi_scale = True
            self.num_scales = len(num_colors)
            self.embeddings = nn.ModuleList([
                nn.Embedding(nc, self.emb_dim) for nc in num_colors
            ])
            for emb in self.embeddings:
                nn.init.xavier_uniform_(emb.weight)
            if fusion not in {"learnable", "mean"}:
                raise ValueError(f"Unsupported fusion mode: {fusion}")
            if fusion == "learnable":
                self.scale_logits = nn.Parameter(torch.zeros(self.num_scales))
            else:
                self.register_parameter("scale_logits", None)

    def forward(self, wl_colors: torch.Tensor) -> torch.Tensor:
        if not self.multi_scale:
            if wl_colors.dim() == 2:
                wl_colors = wl_colors[:, -1]
            return self.embedding(wl_colors)

        if wl_colors.dim() != 2:
            raise ValueError(f"Multi-scale WL encoder expects [N, S], got shape={tuple(wl_colors.shape)}")
        if wl_colors.size(1) != self.num_scales:
            raise ValueError(
                f"Scale count mismatch: encoder expects {self.num_scales}, got {wl_colors.size(1)}"
            )

        embs = [emb(wl_colors[:, s]) for s, emb in enumerate(self.embeddings)]
        stack = torch.stack(embs, dim=1)

        if self.fusion == "mean":
            return stack.mean(dim=1)

        weights = F.softmax(self.scale_logits, dim=0).view(1, self.num_scales, 1)
        return (stack * weights).sum(dim=1)
