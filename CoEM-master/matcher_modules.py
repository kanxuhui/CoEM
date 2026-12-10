import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def struct_bias_default(
    graphs,
    z: torch.Tensor,
    leaf_repr: torch.Tensor,
    leaf_raw_ids: List[int],
    paper2leaves: Optional[List[List[int]]] = None,
    pos_bias: float = 1.0,
) -> torch.Tensor:


    device = z.device
    num_nodes = z.size(0)
    L = len(leaf_raw_ids)

    if paper2leaves is None:
        paper2leaves = getattr(graphs, "paper2leaves", None)
    if paper2leaves is None:
        return torch.zeros(num_nodes, L, device=device)


    key = tuple(int(x) for x in leaf_raw_ids)
    cache = getattr(graphs, "_leaf_raw2col_cache", None)
    if cache is None or cache[0] != key:
        raw2col = {leaf_raw: j for j, leaf_raw in enumerate(key)}
        setattr(graphs, "_leaf_raw2col_cache", (key, raw2col))
    else:
        raw2col = cache[1]

    cache_key = (key, id(paper2leaves))
    pairs_cache = getattr(graphs, "_paper_leaf_pairs_cache", None)
    if pairs_cache is None or pairs_cache[0] != cache_key:
        row_idx: List[int] = []
        col_idx: List[int] = []
        for i, leaves in enumerate(paper2leaves):
            if not leaves:
                continue
            for leaf_raw in leaves:
                j = raw2col.get(int(leaf_raw))
                if j is not None:
                    row_idx.append(i)
                    col_idx.append(j)
        row_t = torch.tensor(row_idx, dtype=torch.long)
        col_t = torch.tensor(col_idx, dtype=torch.long)
        setattr(graphs, "_paper_leaf_pairs_cache", (cache_key, row_t, col_t))
    else:
        row_t, col_t = pairs_cache[1], pairs_cache[2]

    if row_t.numel() == 0:
        return torch.zeros(num_nodes, L, device=device)

    if row_t.device != device:
        row_t = row_t.to(device)
        col_t = col_t.to(device)

    delta = torch.zeros(num_nodes, L, device=device)
    delta[row_t, col_t] = pos_bias
    return delta


class HierarchicalPathMatcher(nn.Module):


    def __init__(
        self,
        dim_z: int,
        dim_r: int,
        num_heads: int = 4,
        dim_out: Optional[int] = None,
    ):
        super().__init__()
        if dim_out is None:
            dim_out = dim_z

        assert dim_out % num_heads == 0, (
            f"dim_out={dim_out} 必须能被 num_heads={num_heads} 整除"
        )

        self.dim_z = dim_z
        self.dim_r = dim_r
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads


        self.W_q = nn.Linear(dim_z, dim_out, bias=False)
        self.W_k = nn.Linear(dim_r, dim_out, bias=False)
        self.W_v = nn.Linear(dim_r, dim_out, bias=False)


        self.out_proj = nn.Linear(dim_z + dim_out, dim_out)

    def forward(
        self,
        paper_z: torch.Tensor,
        leaf_repr: torch.Tensor,
        leaf_raw_ids: Optional[List[int]] = None,
        paper2leaves: Optional[List[List[int]]] = None,
        struct_bias: Optional[torch.Tensor] = None,
        tau: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = paper_z.device
        N = paper_z.size(0)
        L = leaf_repr.size(0)
        assert leaf_repr.dim() == 2


        Q = self.W_q(paper_z)
        K = self.W_k(leaf_repr)
        V = self.W_v(leaf_repr)


        H = self.num_heads
        Dh = self.head_dim
        Qh = Q.view(N, H, Dh)
        Kh = K.view(L, H, Dh)
        Vh = V.view(L, H, Dh)


        scores = torch.einsum("nhd,lhd->nhl", Qh, Kh) / math.sqrt(Dh)

        if struct_bias is not None:
            if scores.dim() == 3:
                assert scores.size(0) == struct_bias.size(0), (scores.shape, struct_bias.shape)
                assert scores.size(-1) == struct_bias.size(1), (scores.shape, struct_bias.shape)
                scores = scores + struct_bias.to(scores.device).unsqueeze(1)
            elif scores.dim() == 2:
                assert scores.size(0) == struct_bias.size(0) and scores.size(1) == struct_bias.size(1)
                scores = scores + struct_bias.to(scores.device)


        tau_safe = max(float(tau), 1e-6)
        logits = scores / tau_safe


        if paper2leaves is not None and leaf_raw_ids is not None:
            raw_ids_key = tuple(int(raw) for raw in leaf_raw_ids)
            cached = getattr(self, "_candidate_mask_cache", None)
            if (
                cached is not None
                and cached[0] is paper2leaves
                and cached[1] == raw_ids_key
                and cached[2] == N
                and cached[3] == L
                and cached[4] == device
            ):
                allowed_mask = cached[5]
            else:
                raw2col = {raw: j for j, raw in enumerate(raw_ids_key)}
                row_idx: List[int] = []
                col_idx: List[int] = []
                allow_all_host = [False] * N
                for i, leaves in enumerate(paper2leaves):
                    if i >= N:
                        break
                    if leaves is None or len(leaves) == 0:
                        allow_all_host[i] = True
                        continue
                    found = False
                    for leaf_raw in leaves:
                        j = raw2col.get(int(leaf_raw))
                        if j is not None:
                            row_idx.append(i)
                            col_idx.append(j)
                            found = True
                    if not found:
                        allow_all_host[i] = True
                if row_idx:
                    allowed_host = torch.zeros((N, L), dtype=torch.bool)
                    allowed_host[
                        torch.tensor(row_idx, dtype=torch.long),
                        torch.tensor(col_idx, dtype=torch.long),
                    ] = True
                    allowed_host[torch.tensor(allow_all_host, dtype=torch.bool)] = True
                    allowed_mask = allowed_host.to(device=device)
                else:
                    allowed_mask = None
                self._candidate_mask_cache = (
                    paper2leaves, raw_ids_key, N, L, device, allowed_mask
                )
            if allowed_mask is not None:
                logits = logits.masked_fill(~allowed_mask.unsqueeze(1), -1e9)

        probs_h = torch.softmax(logits, dim=-1)


        probs = probs_h.mean(dim=1)


        context_h = torch.einsum("nhl,lhd->nhd", probs_h, Vh)
        context = context_h.reshape(N, H * Dh)


        z_cat = torch.cat([paper_z, context], dim=-1)
        z_fused = self.out_proj(z_cat)

        return z_fused, context, probs


class WLConstrainedSimilarityAggregator(nn.Module):


    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.value_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )


        self.residual_gate = nn.Sequential(
            nn.Linear(dim * 3 + 1, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        nn.init.zeros_(self.residual_gate[-1].weight)
        nn.init.constant_(self.residual_gate[-1].bias, -1.5)

    @staticmethod
    def _exact_wl_match(
        query_idx: torch.Tensor,
        candidate_idx: torch.Tensor,
        wl_colors: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:

        if wl_colors is None:
            return None

        if wl_colors.dim() == 1:
            q = wl_colors[query_idx].unsqueeze(1)
            c = wl_colors[candidate_idx]
            return (q == c).to(torch.float32)

        if wl_colors.dim() == 2:
            q = wl_colors[query_idx].unsqueeze(1)
            c = wl_colors[candidate_idx]
            return (q == c).to(torch.float32).mean(dim=-1)

        raise ValueError(
            f"wl_colors must have shape [N] or [N,S], got {tuple(wl_colors.shape)}"
        )

    def forward(
        self,
        z_attr: torch.Tensor,
        z_struct: Optional[torch.Tensor],
        donor_mask: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
        wl_colors: Optional[torch.Tensor] = None,
        candidate_topk: int = 64,
        aggregate_topk: int = 16,
        semantic_tau: float = 0.20,
        wl_tau: float = 0.20,
        wl_threshold: float = 0.0,
        exact_color_bonus: float = 0.20,
        chunk_size: int = 512,
        detach_bank: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:


        if z_attr.dim() != 2:
            raise ValueError(f"z_attr must be [N,D], got {tuple(z_attr.shape)}")

        device = z_attr.device
        num_nodes, dim = z_attr.shape
        donor_mask = donor_mask.to(device=device, dtype=torch.bool)
        if donor_mask.numel() != num_nodes:
            raise ValueError(
                f"donor_mask has {donor_mask.numel()} elements, expected {num_nodes}"
            )

        if query_mask is None:
            query_mask = torch.ones(num_nodes, dtype=torch.bool, device=device)
        else:
            query_mask = query_mask.to(device=device, dtype=torch.bool)

        donor_idx = torch.nonzero(donor_mask, as_tuple=False).view(-1)
        query_idx_all = torch.nonzero(query_mask, as_tuple=False).view(-1)

        context = torch.zeros((num_nodes, dim), device=device, dtype=z_attr.dtype)
        confidence = torch.zeros((num_nodes, 1), device=device, dtype=z_attr.dtype)
        if donor_idx.numel() == 0 or query_idx_all.numel() == 0:
            return context, confidence

        semantic_tau = max(float(semantic_tau), 1e-6)
        wl_tau = max(float(wl_tau), 1e-6)
        chunk_size = max(int(chunk_size), 1)

        bank_attr = z_attr[donor_idx]
        bank_struct = z_struct[donor_idx] if z_struct is not None else None
        if detach_bank:
            bank_attr = bank_attr.detach()
            if bank_struct is not None:
                bank_struct = bank_struct.detach()

        bank_attr_norm = F.normalize(bank_attr, p=2, dim=1, eps=1e-12)
        bank_struct_norm = (
            F.normalize(bank_struct, p=2, dim=1, eps=1e-12)
            if bank_struct is not None else None
        )
        bank_value = self.value_proj(bank_attr)

        candidate_k = min(max(int(candidate_topk), 1), int(donor_idx.numel()))
        aggregate_k = min(max(int(aggregate_topk), 1), candidate_k)

        for start in range(0, int(query_idx_all.numel()), chunk_size):
            q_idx = query_idx_all[start:start + chunk_size]
            q_attr = z_attr[q_idx]
            q_attr_norm = F.normalize(q_attr, p=2, dim=1, eps=1e-12)


            semantic_sim = q_attr_norm @ bank_attr_norm.t()


            self_match = q_idx.unsqueeze(1) == donor_idx.unsqueeze(0)
            semantic_sim = semantic_sim.masked_fill(self_match, -1e4)

            semantic_top, candidate_pos = torch.topk(
                semantic_sim, k=candidate_k, dim=1, largest=True
            )
            candidate_nodes = donor_idx[candidate_pos]


            if z_struct is not None and bank_struct_norm is not None:
                q_struct = z_struct[q_idx]
                q_struct_norm = F.normalize(q_struct, p=2, dim=1, eps=1e-12)
                candidate_struct = bank_struct_norm[candidate_pos]
                wl_sim = torch.einsum("bd,bkd->bk", q_struct_norm, candidate_struct)

                wl_gate = torch.sigmoid((wl_sim - float(wl_threshold)) / wl_tau)
            else:
                wl_gate = torch.ones_like(semantic_top)

            exact_match = self._exact_wl_match(q_idx, candidate_nodes, wl_colors)
            if exact_match is not None and float(exact_color_bonus) != 0.0:
                wl_gate = torch.clamp(
                    wl_gate + float(exact_color_bonus) * exact_match.to(wl_gate.dtype),
                    min=1e-6,
                    max=1.0,
                )


            joint_logits = semantic_top / semantic_tau + torch.log(wl_gate.clamp_min(1e-6))
            selected_logits, selected_pos = torch.topk(
                joint_logits, k=aggregate_k, dim=1, largest=True
            )
            selected_candidate_pos = candidate_pos.gather(1, selected_pos)
            selected_values = bank_value[selected_candidate_pos]
            selected_gate = wl_gate.gather(1, selected_pos)

            weights = torch.softmax(selected_logits, dim=1)
            neigh = torch.sum(weights.unsqueeze(-1) * selected_values, dim=1)
            wl_conf = torch.sum(weights * selected_gate, dim=1, keepdim=True)
            context_raw = self.out_proj(torch.cat([q_attr, neigh], dim=-1))
            gate_input = torch.cat(
                [q_attr, neigh, torch.abs(q_attr - neigh), wl_conf], dim=-1
            )
            residual_gate = torch.sigmoid(self.residual_gate(gate_input))
            context[q_idx] = residual_gate * context_raw
            confidence[q_idx] = wl_conf

        return context, confidence


class StructureAwareRefineGCN(nn.Module):


    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self._topo_cache_key = None
        self._topo_cache = None

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        device = z.device
        N = z.size(0)
        edge_index = edge_index.to(device)
        topo_key = (edge_index.data_ptr(), edge_index.numel(), N, device)
        if self._topo_cache_key != topo_key:
            row, col = edge_index
            deg = torch.bincount(row, minlength=N).float()
            deg_inv_sqrt = (deg + 1e-6).pow(-0.5)
            norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
            self._topo_cache = (row, col, norm)
            self._topo_cache_key = topo_key
        row, col, norm = self._topo_cache

        h = self.lin(z)
        out = torch.zeros_like(h)
        out.index_add_(0, row, h[col] * norm.unsqueeze(-1))

        out = F.relu(out)
        out = self.dropout(out)

        return z + out
