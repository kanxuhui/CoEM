import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGCNLayer(nn.Module):


    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=True)
        self._topo_cache_key = None
        self._topo_cache = None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.device != x.device:
            edge_index = edge_index.to(x.device)

        n = x.size(0)
        device = x.device

        topo_key = (edge_index.data_ptr(), edge_index.numel(), n, device)
        if self._topo_cache_key != topo_key:
            row, col = edge_index
            self_loop = torch.arange(n, device=device)
            self_loop = torch.stack([self_loop, self_loop], dim=0)
            edge_index_looped = torch.cat([edge_index, self_loop], dim=1)
            row, col = edge_index_looped
            deg = torch.bincount(row, minlength=n).float()
            deg_inv_sqrt = deg.pow(-0.5)
            deg_inv_sqrt[~torch.isfinite(deg_inv_sqrt)] = 0.0
            norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
            self._topo_cache = (row, col, norm)
            self._topo_cache_key = topo_key
        row, col, norm = self._topo_cache

        out = torch.zeros_like(x)
        out.index_add_(0, row, x[col] * norm.unsqueeze(-1))
        return self.lin(out)


class PaperGCNEncoder(nn.Module):


    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.gcn = SimpleGCNLayer(in_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Identity() if hidden_dim == out_dim else nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.gcn(x, edge_index)
        h = F.relu(h)
        h = self.drop(h)
        return self.proj(h)


class PathTransformerEncoder(nn.Module):


    def __init__(
        self,
        num_taxo_nodes: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_path_len: int = 16,
        pooling: str = "cls",
        use_cls: bool = True,
        norm_first: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_path_len = int(max_path_len)
        self.pooling = pooling.lower()
        self.use_cls = bool(use_cls)


        self.pad_idx = int(num_taxo_nodes)
        self.node_emb = nn.Embedding(num_taxo_nodes + 1, d_model, padding_idx=self.pad_idx)

        pos_size = self.max_path_len + (1 if self.use_cls else 0)
        self.pos_emb = nn.Embedding(pos_size, d_model)

        if self.use_cls:
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls, mean=0.0, std=0.02)
        else:
            self.cls = None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        if self.pooling not in {"cls", "mean", "first", "last"}:
            raise ValueError(f"pooling must be one of: cls/mean/first/last, got {pooling}")

    def forward(self, path_idx: torch.Tensor) -> torch.Tensor:

        if path_idx.dim() != 1:
            raise ValueError(f"path_idx must be 1D, got {tuple(path_idx.shape)}")
        L = int(path_idx.size(0))
        if L > self.max_path_len:
            raise ValueError(f"path length {L} > max_path_len={self.max_path_len}")

        path_idx_pad = path_idx.unsqueeze(0)

        return self.forward_batch(path_idx_pad, key_padding_mask=None)[0]

    def forward_batch(
        self,
        path_idx_pad: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if path_idx_pad.dim() != 2:
            raise ValueError(f"path_idx_pad must be 2D, got {tuple(path_idx_pad.shape)}")
        B, Lmax = path_idx_pad.shape
        if Lmax > self.max_path_len:
            raise ValueError(f"Lmax {Lmax} > max_path_len={self.max_path_len}")

        device = path_idx_pad.device

        if key_padding_mask is None:
            key_padding_mask = (path_idx_pad == self.pad_idx)
        else:
            key_padding_mask = key_padding_mask.to(device=device, dtype=torch.bool)


        x = self.node_emb(path_idx_pad)

        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        x = x + self.pos_emb(pos)

        if self.use_cls:
            cls = self.cls.to(device=device).expand(B, -1, -1)
            x = torch.cat([cls, x], dim=1)
            cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
            key_padding_mask = torch.cat([cls_mask, key_padding_mask], dim=1)

        out = self.encoder(x, src_key_padding_mask=key_padding_mask)


        if self.pooling == "cls":
            return out[:, 0, :] if self.use_cls else out[:, 0, :]

        if self.pooling == "first":
            idx = 1 if self.use_cls else 0
            return out[:, idx, :]

        if self.pooling == "last":
            valid = (~key_padding_mask).to(torch.long)
            last_pos = (valid.sum(dim=1) - 1).clamp_min(0)
            return out[torch.arange(B, device=device), last_pos, :]


        valid = (~key_padding_mask).float().unsqueeze(-1)
        if self.use_cls:
            valid[:, 0, :] = 0.0
        denom = valid.sum(dim=1).clamp_min(1.0)
        return (out * valid).sum(dim=1) / denom


class SemanticEnergyHead(nn.Module):


    def __init__(
        self,
        dim_z: int,
        dim_r: int,
        num_leaves: int,
        dim_mu: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.dim_z = dim_z
        self.dim_r = dim_r
        self.dim_mu = dim_mu
        self.mu_emb = nn.Embedding(num_leaves, dim_mu)

        in_dim = dim_z + dim_r + dim_mu
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, z: torch.Tensor, r: torch.Tensor, leaf_idx: torch.Tensor) -> torch.Tensor:
        mu = self.mu_emb(leaf_idx)
        x = torch.cat([z, r, mu], dim=-1)
        x = self.fc1(x)
        x = self.ln1(x)
        x = self.act(x)
        return self.fc2(x).squeeze(-1)


class StructuralEnergyHead(nn.Module):


    def __init__(
        self,
        dim_h: int,
        dim_s: int,
        dim_r: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        in_dim = dim_h + dim_s + dim_r
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, h_ref: torch.Tensor, h_struct: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_ref, h_struct, r], dim=-1)
        x = self.fc1(x)
        x = self.ln1(x)
        x = self.act(x)
        return self.fc2(x).squeeze(-1)


def compute_leaf_attribute_prototypes(
    graphs,
    paper_x: torch.Tensor,
    leaf_raw_ids: List[int],
    paper_filter_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:


    device = paper_x.device
    if paper_filter_mask is not None:
        paper_filter_mask = paper_filter_mask.to(device=device, dtype=torch.bool)

    leaf2papers: Dict[int, List[int]] = {rid: [] for rid in leaf_raw_ids}
    for pid, leaves in enumerate(graphs.paper2leaves):
        if paper_filter_mask is not None and not bool(paper_filter_mask[pid].item()):
            continue
        for rid in leaves:
            if rid in leaf2papers:
                leaf2papers[rid].append(pid)

    global_mean = paper_x.mean(dim=0, keepdim=True)[0]
    mu_list = []
    for rid in leaf_raw_ids:
        idx = leaf2papers.get(rid, [])
        if idx:
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            mu_list.append(paper_x[idx_t].mean(dim=0))
        else:
            mu_list.append(global_mean)

    return torch.stack(mu_list, dim=0)


def reconstruct_attributes(probs: torch.Tensor, mu_attr: torch.Tensor) -> torch.Tensor:

    return probs @ mu_attr
