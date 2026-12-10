from __future__ import annotations

from typing import List, Tuple, Dict

import torch
import torch.nn.functional as F


def _is_edge_index_bidirectional(edge_index: torch.Tensor, max_check_edges: int = 200_000) -> bool:

    if edge_index.numel() == 0:
        return True

    row, col = edge_index
    E = int(row.numel())
    if E > max_check_edges:
        k = max_check_edges
        row_s = row[:k].tolist()
        col_s = col[:k].tolist()
        edge_set = set(zip(row_s, col_s))
        hit = 0
        for u, v in zip(row_s, col_s):
            if (v, u) in edge_set:
                hit += 1
        return (hit / max(1, k)) > 0.90

    row_l = row.tolist()
    col_l = col.tolist()
    edge_set = set(zip(row_l, col_l))
    k = min(E, 50_000)
    hit = 0
    for u, v in zip(row_l[:k], col_l[:k]):
        if (v, u) in edge_set:
            hit += 1
    return (hit / max(1, k)) > 0.90


def _build_neighbors(edge_index: torch.Tensor, num_nodes: int) -> List[List[int]]:
    row, col = edge_index
    row = row.long()
    col = col.long()

    bidir = _is_edge_index_bidirectional(edge_index)
    neighbors: List[List[int]] = [[] for _ in range(num_nodes)]
    if bidir:
        for u, v in zip(row.tolist(), col.tolist()):
            if 0 <= u < num_nodes and 0 <= v < num_nodes:
                neighbors[u].append(v)
    else:
        for u, v in zip(row.tolist(), col.tolist()):
            if 0 <= u < num_nodes and 0 <= v < num_nodes:
                neighbors[u].append(v)
                neighbors[v].append(u)
    return neighbors


def _compress_colors(raw_labels: torch.Tensor) -> torch.Tensor:
    uniq = raw_labels.unique(sorted=True).tolist()
    val2cid: Dict[int, int] = {int(v): i for i, v in enumerate(uniq)}
    return torch.tensor([val2cid[int(v.item())] for v in raw_labels], dtype=torch.long)


def compute_wl_colors(
    edge_index: torch.Tensor,
    num_nodes: int,
    num_iters: int = 2,
    return_all_scales: bool = False,
    include_initial: bool = True,
) -> torch.Tensor:


    if num_nodes <= 0:
        if return_all_scales:
            return torch.zeros((0, 0), dtype=torch.long)
        return torch.zeros((0,), dtype=torch.long)

    if edge_index.is_cuda:
        edge_index = edge_index.cpu()

    neighbors = _build_neighbors(edge_index, num_nodes)

    deg = torch.tensor([len(neighbors[u]) for u in range(num_nodes)], dtype=torch.long)
    colors = _compress_colors(deg)

    scales: List[torch.Tensor] = []
    if return_all_scales and include_initial:
        scales.append(colors.clone())

    for _ in range(int(num_iters)):
        sig2new: Dict[Tuple[int, Tuple[int, ...]], int] = {}
        new_colors = torch.empty_like(colors)
        next_id = 0

        for i in range(num_nodes):
            nei_cols = [int(colors[n].item()) for n in neighbors[i]]
            nei_cols.sort()
            sig = (int(colors[i].item()), tuple(nei_cols))
            cid = sig2new.get(sig)
            if cid is None:
                cid = next_id
                sig2new[sig] = cid
                next_id += 1
            new_colors[i] = cid

        colors = new_colors
        if return_all_scales:
            scales.append(colors.clone())

    if return_all_scales:
        if len(scales) == 0:
            scales.append(colors.clone())
        return torch.stack(scales, dim=1)
    return colors


def _wl_struct_energy_single(
    z: torch.Tensor,
    edge_index: torch.Tensor,
    wl_colors: torch.Tensor,
    margin: float = 0.8,
    lambda_pos: float = 0.1,
    lambda_neg: float = 1.0,
) -> torch.Tensor:
    if edge_index.numel() == 0 or z.numel() == 0:
        return torch.zeros((), device=z.device)

    row, col = edge_index
    if wl_colors.device != z.device:
        wl_colors = wl_colors.to(z.device)

    same = (wl_colors[row] == wl_colors[col])
    diff = ~same

    if same.any():
        dist_pos = torch.norm(z[row[same]] - z[col[same]], dim=1)
        pos_loss = (dist_pos ** 2).mean()
    else:
        pos_loss = torch.zeros((), device=z.device)

    if diff.any():
        dist_neg = torch.norm(z[row[diff]] - z[col[diff]], dim=1)
        neg_loss = F.relu(margin - dist_neg).pow(2).mean()
    else:
        neg_loss = torch.zeros((), device=z.device)

    return (lambda_pos * pos_loss) + (lambda_neg * neg_loss)


def wl_struct_energy(
    z: torch.Tensor,
    edge_index: torch.Tensor,
    wl_colors: torch.Tensor,
    margin: float = 0.8,
    lambda_pos: float = 0.1,
    lambda_neg: float = 1.0,
) -> torch.Tensor:


    if wl_colors.dim() == 1:
        return _wl_struct_energy_single(
            z=z,
            edge_index=edge_index,
            wl_colors=wl_colors,
            margin=margin,
            lambda_pos=lambda_pos,
            lambda_neg=lambda_neg,
        )

    if wl_colors.dim() != 2:
        raise ValueError(f"wl_colors must be [N] or [N, S], got shape={tuple(wl_colors.shape)}")

    losses = []
    for s in range(wl_colors.size(1)):
        losses.append(
            _wl_struct_energy_single(
                z=z,
                edge_index=edge_index,
                wl_colors=wl_colors[:, s],
                margin=margin,
                lambda_pos=lambda_pos,
                lambda_neg=lambda_neg,
            )
        )

    if not losses:
        return torch.zeros((), device=z.device)
    return torch.stack(losses).mean()
