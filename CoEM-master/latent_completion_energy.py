from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class LatentCompletionOutput:


    x_hat: torch.Tensor
    energy_distribution_loss: torch.Tensor
    mean_entropy: torch.Tensor
    mean_semantic_reliability: torch.Tensor
    mean_wl_reliability: torch.Tensor


class _EnergyMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LatentCompletionEnergyModel(nn.Module):


    def __init__(
        self,
        dim_h: int,
        dim_struct: int,
        dim_path: int,
        attr_dim: int,
        hidden_dim: int = 192,
        dropout: float = 0.10,
        reliability_hidden_dim: int = 128,
        gate_hidden_dim: int = 192,
        single_evidence_penalty: float = 0.05,
        standardize_expert_energies: bool = True,
        include_single_evidence_explanations: bool = True,
        detach_donor_bank: bool = True,
        activation_checkpoint: bool = True,
        prefetch_candidates: bool = False,
    ):
        super().__init__()
        self.dim_h = int(dim_h)
        self.dim_struct = int(dim_struct)
        self.dim_path = int(dim_path)
        self.attr_dim = int(attr_dim)
        self.single_evidence_penalty = float(single_evidence_penalty)
        self.standardize_expert_energies = bool(standardize_expert_energies)
        self.include_single_evidence_explanations = bool(include_single_evidence_explanations)
        self.detach_donor_bank = bool(detach_donor_bank)
        self.activation_checkpoint = bool(activation_checkpoint)
        self.prefetch_candidates = bool(prefetch_candidates)


        self.h_sem_proj = nn.Linear(self.dim_h, hidden_dim)
        self.path_proj = nn.Linear(self.dim_path, hidden_dim)
        self.value_sem_proj = nn.Linear(self.attr_dim, hidden_dim)

        self.h_wl_proj = nn.Linear(self.dim_struct, hidden_dim)
        self.donor_struct_proj = nn.Linear(self.dim_struct, hidden_dim)
        self.value_wl_proj = nn.Linear(self.attr_dim, hidden_dim)


        gate_in_dim = self.dim_h + self.dim_struct + self.dim_path + self.dim_struct + 2

        self.value_gate = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden_dim),
            nn.LayerNorm(gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden_dim, self.attr_dim),
        )


        semantic_in_dim = hidden_dim * 7 + 3

        self.semantic_energy = _EnergyMLP(semantic_in_dim, hidden_dim, dropout)


        wl_in_dim = hidden_dim * 5 + 3
        self.wl_energy = _EnergyMLP(wl_in_dim, hidden_dim, dropout)


        reliability_in_dim = self.dim_h + self.dim_struct + 3

        self.reliability_net = nn.Sequential(
            nn.Linear(reliability_in_dim, reliability_hidden_dim),
            nn.LayerNorm(reliability_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(reliability_hidden_dim, 2),
        )


        self.null_path = nn.Parameter(torch.zeros(1, 1, self.dim_path))
        self.null_donor_struct = nn.Parameter(torch.zeros(1, 1, self.dim_struct))
        nn.init.normal_(self.null_path, mean=0.0, std=0.02)
        nn.init.normal_(self.null_donor_struct, mean=0.0, std=0.02)


        with torch.no_grad():
            last = self.reliability_net[-1]
            if isinstance(last, nn.Linear):
                last.bias.copy_(torch.tensor([0.40, -0.40]))

    def _run_checkpoint(self, function, *args: torch.Tensor) -> torch.Tensor:


        use_ckpt = (
            self.activation_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and any(t.requires_grad for t in args if isinstance(t, torch.Tensor))
        )
        if use_ckpt:
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    @staticmethod
    def _masked_standardize(energy: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_f = valid.to(dtype=energy.dtype)
        count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (energy * valid_f).sum(dim=1, keepdim=True) / count
        var = ((energy - mean).pow(2) * valid_f).sum(dim=1, keepdim=True) / count
        normalized = (energy - mean) / torch.sqrt(var + 1e-6)
        return torch.where(valid, normalized, torch.zeros_like(normalized))

    @staticmethod
    def _confidence_from_top_scores(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:

        masked = scores.masked_fill(~valid, -1e9)
        p = torch.softmax(masked, dim=1)
        p = p * valid.to(p.dtype)
        p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-12)
        entropy = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(dim=1)
        count = valid.sum(dim=1).clamp_min(1).to(scores.dtype)
        max_entropy = count.log().clamp_min(1e-6)
        confidence = 1.0 - entropy / max_entropy
        confidence = torch.where(count <= 1.0, torch.ones_like(confidence), confidence)
        return confidence.clamp(0.0, 1.0).unsqueeze(1)

    @staticmethod
    def _prepare_observed_leaf_columns(
        leaf_raw_ids: Sequence[int],
        paper2leaves: Optional[Sequence[Sequence[int]]],
    ) -> Optional[List[List[int]]]:
        if paper2leaves is None:
            return None
        raw2col = {int(raw): j for j, raw in enumerate(leaf_raw_ids)}
        result: List[List[int]] = []
        for leaves in paper2leaves:
            cols: List[int] = []
            seen = set()
            for raw in leaves or []:
                col = raw2col.get(int(raw))
                if col is not None and col not in seen:
                    seen.add(col)
                    cols.append(col)
            result.append(cols)
        return result

    @staticmethod
    def _dense_struct_bias_rows(
        struct_bias: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]],
        rows: torch.Tensor,
        num_leaves: int,
    ) -> Optional[torch.Tensor]:
        if struct_bias is None:
            return None
        if isinstance(struct_bias, tuple):
            idx, val = struct_bias
            idx = idx.to(rows.device)
            val = val.to(rows.device)
            dense = torch.zeros((rows.numel(), num_leaves), device=rows.device, dtype=val.dtype)
            dense.scatter_(1, idx[rows], val[rows])
            return dense
        return struct_bias.to(rows.device)[rows]

    def _select_semantic_candidates(
        self,
        h_q: torch.Tensor,
        q_idx: torch.Tensor,
        leaf_repr: torch.Tensor,
        leaf_norm: torch.Tensor,
        observed_leaf_cols: Optional[List[List[int]]],
        use_candidate_mask: bool,
        topk: int,
        struct_bias: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]],
        candidate_idx_cached: Optional[torch.Tensor] = None,
        candidate_count_cached: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = h_q.size(0)
        L = leaf_repr.size(0)
        K = min(max(int(topk), 1), int(L))
        h_norm = F.normalize(h_q, p=2, dim=1, eps=1e-12)
        retrieval = h_norm @ leaf_norm.t()
        bias_rows = self._dense_struct_bias_rows(struct_bias, q_idx, L)


        retrieval_for_topk = retrieval if bias_rows is None else retrieval + bias_rows
        fallback = torch.topk(retrieval_for_topk, k=K, dim=1, largest=True).indices

        idx = fallback.clone()
        valid = torch.ones((B, K), dtype=torch.bool, device=h_q.device)
        if use_candidate_mask and observed_leaf_cols is not None:
            if candidate_idx_cached is not None and candidate_count_cached is not None:
                known_count = candidate_count_cached[q_idx].unsqueeze(1)
                slot = torch.arange(K, device=h_q.device).unsqueeze(0)
                use_known_slot = slot < known_count
                idx = torch.where(use_known_slot, candidate_idx_cached[q_idx], fallback)
                valid = (known_count == 0) | use_known_slot
            else:
                valid.zero_()
                for local, node_id in enumerate(q_idx.tolist()):
                    known = observed_leaf_cols[node_id] if 0 <= node_id < len(observed_leaf_cols) else []
                    if known:
                        selected = known[:K]
                        n = len(selected)
                        idx[local, :n] = torch.tensor(selected, device=h_q.device, dtype=torch.long)
                        valid[local, :n] = True
                    else:
                        valid[local] = True

        score = retrieval.gather(1, idx)
        struct_score = torch.zeros_like(score) if bias_rows is None else bias_rows.gather(1, idx)
        repr_ = leaf_repr[idx]
        return {
            "idx": idx,
            "valid": valid,
            "score": score,
            "struct_score": struct_score,
            "repr": repr_,
        }

    def _select_wl_donors(
        self,
        h_struct: torch.Tensor,
        q_idx: torch.Tensor,
        paper_x: torch.Tensor,
        donor_node_mask: Optional[torch.Tensor],
        donor_observed_entries: Optional[torch.Tensor],
        wl_colors: Optional[torch.Tensor],
        topk: int,
        exact_color_bonus: float,
        donor_idx_all_cached: Optional[torch.Tensor] = None,
        hs_norm_cached: Optional[torch.Tensor] = None,
        donor_struct_bank_cached: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = h_struct.device
        B = q_idx.numel()
        D = paper_x.size(1)

        if donor_node_mask is None:
            donor_node_mask = torch.zeros(h_struct.size(0), dtype=torch.bool, device=device)
        donor_node_mask = donor_node_mask.to(device=device, dtype=torch.bool)
        donor_idx_all = (donor_idx_all_cached if donor_idx_all_cached is not None
                         else torch.nonzero(donor_node_mask, as_tuple=False).view(-1))

        if donor_idx_all.numel() == 0:
            return {
                "node_idx": torch.empty((B, 0), dtype=torch.long, device=device),
                "valid": torch.empty((B, 0), dtype=torch.bool, device=device),
                "score": torch.empty((B, 0), dtype=h_struct.dtype, device=device),
                "role_match": torch.empty((B, 0), dtype=h_struct.dtype, device=device),
                "struct": torch.empty((B, 0, h_struct.size(1)), dtype=h_struct.dtype, device=device),
                "value": torch.empty((B, 0, D), dtype=paper_x.dtype, device=device),
                "availability": torch.empty((B, 0, D), dtype=torch.bool, device=device),
            }

        hs_norm = (hs_norm_cached if hs_norm_cached is not None
                   else F.normalize(h_struct, p=2, dim=1, eps=1e-12))
        donor_struct_bank = (donor_struct_bank_cached if donor_struct_bank_cached is not None
                             else hs_norm[donor_idx_all])
        if self.detach_donor_bank:
            donor_struct_bank = donor_struct_bank.detach()
        sim = hs_norm[q_idx] @ donor_struct_bank.t()

        if wl_colors is not None:
            wl = wl_colors.to(device)
            if wl.dim() == 1:
                role = (wl[q_idx].unsqueeze(1) == wl[donor_idx_all].unsqueeze(0)).to(sim.dtype)
            elif wl.dim() == 2:
                role = (
                    wl[q_idx].unsqueeze(1) == wl[donor_idx_all].unsqueeze(0)
                ).to(sim.dtype).mean(dim=2)
            else:
                raise ValueError(f"wl_colors must be [N] or [N,S], got {tuple(wl.shape)}")
            retrieval = sim + float(exact_color_bonus) * role
            del role
        else:
            retrieval = sim
        retrieval = retrieval.masked_fill(q_idx.unsqueeze(1) == donor_idx_all.unsqueeze(0), -1e9)
        K = min(max(int(topk), 1), int(donor_idx_all.numel()))
        top_score, top_pos = torch.topk(retrieval, k=K, dim=1, largest=True)
        valid = top_score > -1e8
        node_idx = donor_idx_all[top_pos]

        donor_struct = h_struct[node_idx]
        donor_value = paper_x[node_idx]
        if self.detach_donor_bank:
            donor_struct = donor_struct.detach()
            donor_value = donor_value.detach()

        if donor_observed_entries is None:
            availability = torch.ones((B, K, D), dtype=torch.bool, device=device)
        else:
            observed = donor_observed_entries.to(device=device, dtype=torch.bool)
            if observed.shape != paper_x.shape:
                raise ValueError("donor_observed_entries must have shape [N,D]")
            availability = observed[node_idx]

        if wl_colors is None:
            selected_role = torch.zeros_like(top_score)
        elif wl.dim() == 1:
            selected_role = (wl[q_idx].unsqueeze(1) == wl[node_idx]).to(sim.dtype)
        else:
            selected_role = (
                wl[q_idx].unsqueeze(1) == wl[node_idx]
            ).to(sim.dtype).mean(dim=2)
        return {
            "node_idx": node_idx,
            "valid": valid,
            "score": top_score,
            "role_match": selected_role,
            "struct": donor_struct,
            "value": donor_value,
            "availability": availability,
        }

    def _build_explanations(
        self,
        h_q: torch.Tensor,
        hs_q: torch.Tensor,
        sem: Dict[str, torch.Tensor],
        mu_attr: torch.Tensor,
        donors: Dict[str, torch.Tensor],
        max_explanations: int = 32,
    ) -> Dict[str, torch.Tensor]:


        B = h_q.size(0)
        D = mu_attr.size(1)
        device = h_q.device

        sem_idx = sem["idx"]
        sem_repr = sem["repr"]
        sem_value = mu_attr[sem_idx]
        sem_valid = sem["valid"]
        sem_score = sem["score"]
        sem_struct_score = sem["struct_score"]
        sem_present = sem_valid.clone()

        donor_struct = donors["struct"]
        donor_value = donors["value"]
        donor_valid = donors["valid"]
        donor_score = donors["score"]
        donor_role = donors["role_match"]
        donor_availability = donors["availability"]
        donor_present = donor_valid.clone()

        if self.include_single_evidence_explanations:
            null_sem_repr = self.null_path.expand(B, 1, -1)
            sem_repr = torch.cat([sem_repr, null_sem_repr], dim=1)
            sem_value = torch.cat(
                [sem_value, torch.zeros((B, 1, D), dtype=mu_attr.dtype, device=device)], dim=1
            )
            sem_present = torch.cat(
                [sem_present, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1
            )
            sem_valid = torch.cat(
                [sem_valid, torch.ones((B, 1), dtype=torch.bool, device=device)], dim=1
            )
            sem_score = torch.cat(
                [sem_score, torch.zeros((B, 1), dtype=sem_score.dtype, device=device)], dim=1
            )
            sem_struct_score = torch.cat(
                [
                    sem_struct_score,
                    torch.zeros((B, 1), dtype=sem_struct_score.dtype, device=device),
                ],
                dim=1,
            )

            null_donor_struct = self.null_donor_struct.expand(B, 1, -1)
            donor_struct = torch.cat([donor_struct, null_donor_struct], dim=1)
            donor_value = torch.cat(
                [donor_value, torch.zeros((B, 1, D), dtype=mu_attr.dtype, device=device)], dim=1
            )
            donor_present = torch.cat(
                [donor_present, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1
            )
            donor_valid = torch.cat(
                [donor_valid, torch.ones((B, 1), dtype=torch.bool, device=device)], dim=1
            )
            donor_score = torch.cat(
                [donor_score, torch.zeros((B, 1), dtype=h_q.dtype, device=device)], dim=1
            )
            donor_role = torch.cat(
                [donor_role, torch.zeros((B, 1), dtype=h_q.dtype, device=device)], dim=1
            )
            donor_availability = torch.cat(
                [
                    donor_availability,
                    torch.zeros((B, 1, D), dtype=torch.bool, device=device),
                ],
                dim=1,
            )

        Ks = sem_repr.size(1)
        Kw = donor_struct.size(1)
        if Kw == 0:
            donor_struct = self.null_donor_struct.expand(B, 1, -1)
            donor_value = torch.zeros((B, 1, D), dtype=mu_attr.dtype, device=device)
            donor_present = torch.zeros((B, 1), dtype=torch.bool, device=device)
            donor_valid = torch.ones((B, 1), dtype=torch.bool, device=device)
            donor_score = torch.zeros((B, 1), dtype=h_q.dtype, device=device)
            donor_role = torch.zeros((B, 1), dtype=h_q.dtype, device=device)
            donor_availability = torch.zeros((B, 1, D), dtype=torch.bool, device=device)
            Kw = 1


        pair_valid = (
            sem_valid.unsqueeze(2)
            & donor_valid.unsqueeze(1)
            & (sem_present.unsqueeze(2) | donor_present.unsqueeze(1))
        )
        pair_prior = (
            sem_score.unsqueeze(2)
            + donor_score.unsqueeze(1)
            + 0.25 * sem_struct_score.unsqueeze(2)
            + 0.25 * donor_role.unsqueeze(1)
        )
        total_pairs = int(Ks * Kw)
        keep = total_pairs if int(max_explanations) <= 0 else min(int(max_explanations), total_pairs)
        keep = max(1, keep)

        flat_valid = pair_valid.reshape(B, total_pairs)
        flat_prior = pair_prior.reshape(B, total_pairs).masked_fill(~flat_valid, -1e9)
        selected = torch.topk(flat_prior, k=keep, dim=1, largest=True).indices


        if self.include_single_evidence_explanations and keep > 0:
            sem_only = (
                sem_present.unsqueeze(2)
                & ~donor_present.unsqueeze(1)
                & pair_valid
            ).reshape(B, total_pairs)
            donor_only = (
                ~sem_present.unsqueeze(2)
                & donor_present.unsqueeze(1)
                & pair_valid
            ).reshape(B, total_pairs)

            def reserve_category(mask: torch.Tensor, slot: int) -> None:
                if slot < 0:
                    return
                category_score = flat_prior.masked_fill(~mask, -1e9)
                best = category_score.argmax(dim=1)
                exists = mask.any(dim=1)
                already = (selected == best.unsqueeze(1)).any(dim=1)
                replace = exists & ~already
                selected[:, slot] = torch.where(replace, best, selected[:, slot])

            reserve_category(sem_only, keep - 1)
            reserve_category(donor_only, keep - 2)

        sem_pick = torch.div(selected, Kw, rounding_mode="floor")
        donor_pick = selected.remainder(Kw)

        def gather_candidates(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            if x.dim() == 2:
                return torch.gather(x, 1, idx)
            tail = x.shape[2:]
            gather_idx = idx.view(B, keep, *([1] * len(tail))).expand(B, keep, *tail)
            return torch.gather(x, 1, gather_idx)

        sem_repr_e = gather_candidates(sem_repr, sem_pick)
        sem_value_e = gather_candidates(sem_value, sem_pick)
        sem_present_e = gather_candidates(sem_present, sem_pick)
        sem_valid_e = gather_candidates(sem_valid, sem_pick)
        sem_score_e = gather_candidates(sem_score, sem_pick)
        sem_struct_score_e = gather_candidates(sem_struct_score, sem_pick)

        donor_struct_e = gather_candidates(donor_struct, donor_pick)
        donor_value_e = gather_candidates(donor_value, donor_pick)
        donor_present_e = gather_candidates(donor_present, donor_pick)
        donor_valid_e = gather_candidates(donor_valid, donor_pick)
        donor_score_e = gather_candidates(donor_score, donor_pick)
        donor_role_e = gather_candidates(donor_role, donor_pick)
        donor_availability_e = gather_candidates(donor_availability, donor_pick)

        valid_e = sem_valid_e & donor_valid_e & (sem_present_e | donor_present_e)
        h_e = h_q.unsqueeze(1).expand(B, keep, -1)
        hs_e = hs_q.unsqueeze(1).expand(B, keep, -1)
        sem_flag = sem_present_e.to(h_q.dtype).unsqueeze(-1)
        donor_flag = donor_present_e.to(h_q.dtype).unsqueeze(-1)

        def value_gate_block(
            h_in: torch.Tensor,
            hs_in: torch.Tensor,
            path_in: torch.Tensor,
            donor_in: torch.Tensor,
            sem_flag_in: torch.Tensor,
            donor_flag_in: torch.Tensor,
        ) -> torch.Tensor:
            gate_input = torch.cat(
                [h_in, hs_in, path_in, donor_in, sem_flag_in, donor_flag_in], dim=-1
            )
            return self.value_gate(gate_input)

        gate = torch.sigmoid(
            self._run_checkpoint(
                value_gate_block,
                h_e,
                hs_e,
                sem_repr_e,
                donor_struct_e,
                sem_flag,
                donor_flag,
            )
        )

        gate = torch.where(
            sem_present_e.unsqueeze(-1) & ~donor_present_e.unsqueeze(-1),
            torch.ones_like(gate),
            gate,
        )
        gate = torch.where(
            ~sem_present_e.unsqueeze(-1) & donor_present_e.unsqueeze(-1),
            torch.zeros_like(gate),
            gate,
        )
        gate = torch.where(
            sem_present_e.unsqueeze(-1) & ~donor_availability_e,
            torch.ones_like(gate),
            gate,
        )

        value_e = gate * sem_value_e + (1.0 - gate) * donor_value_e
        availability_e = sem_present_e.unsqueeze(-1) | (
            donor_present_e.unsqueeze(-1) & donor_availability_e
        )

        return {
            "h": h_e,
            "h_struct": hs_e,
            "sem_repr": sem_repr_e,
            "donor_struct": donor_struct_e,
            "value": value_e,
            "availability": availability_e,
            "valid": valid_e,
            "sem_present": sem_present_e,
            "donor_present": donor_present_e,
            "sem_score": sem_score_e,
            "sem_struct_score": sem_struct_score_e,
            "donor_score": donor_score_e,
            "donor_role": donor_role_e,
            "raw_sem_valid": sem["valid"],
            "raw_sem_score": sem["score"],
            "raw_donor_valid": donors["valid"],
            "raw_donor_score": donors["score"],
        }

    def _score_explanations(
        self,
        explanations: Dict[str, torch.Tensor],
        missing_strength: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h = explanations["h"]
        hs = explanations["h_struct"]
        path = explanations["sem_repr"]
        donor_struct = explanations["donor_struct"]
        value = explanations["value"]
        sem_present = explanations["sem_present"]
        donor_present = explanations["donor_present"]
        valid = explanations["valid"]

        sem_flag = sem_present.to(h.dtype).unsqueeze(-1)
        donor_flag = donor_present.to(h.dtype).unsqueeze(-1)
        sem_score = explanations["sem_score"].unsqueeze(-1)
        sem_struct_score = explanations["sem_struct_score"].unsqueeze(-1)
        donor_score = explanations["donor_score"].unsqueeze(-1)
        donor_role = explanations["donor_role"].unsqueeze(-1)

        def semantic_block(
            h_in: torch.Tensor,
            path_in: torch.Tensor,
            value_in: torch.Tensor,
            score_in: torch.Tensor,
            struct_score_in: torch.Tensor,
            present_in: torch.Tensor,
        ) -> torch.Tensor:
            q_sem = self.h_sem_proj(h_in)
            p_sem = self.path_proj(path_in)
            v_sem = self.value_sem_proj(value_in)
            features = torch.cat(
                [
                    q_sem,
                    p_sem,
                    v_sem,
                    q_sem * p_sem,
                    torch.abs(q_sem - p_sem),
                    p_sem * v_sem,
                    torch.abs(p_sem - v_sem),
                    score_in,
                    struct_score_in,
                    present_in,
                ],
                dim=-1,
            )
            return self.semantic_energy(features)

        def wl_block(
            hs_in: torch.Tensor,
            donor_in: torch.Tensor,
            value_in: torch.Tensor,
            score_in: torch.Tensor,
            role_in: torch.Tensor,
            present_in: torch.Tensor,
        ) -> torch.Tensor:
            q_wl = self.h_wl_proj(hs_in)
            d_wl = self.donor_struct_proj(donor_in)
            v_wl = self.value_wl_proj(value_in)
            features = torch.cat(
                [
                    q_wl,
                    d_wl,
                    v_wl,
                    q_wl * d_wl,
                    torch.abs(q_wl - d_wl),
                    score_in,
                    role_in,
                    present_in,
                ],
                dim=-1,
            )
            return self.wl_energy(features)

        E_sem = self._run_checkpoint(
            semantic_block,
            h,
            path,
            value,
            sem_score,
            sem_struct_score,
            sem_flag,
        )
        E_wl = self._run_checkpoint(
            wl_block,
            hs,
            donor_struct,
            value,
            donor_score,
            donor_role,
            donor_flag,
        )

        if self.standardize_expert_energies:
            E_sem_n = self._masked_standardize(E_sem, valid & sem_present)
            E_wl_n = self._masked_standardize(E_wl, valid & donor_present)
        else:
            E_sem_n = E_sem
            E_wl_n = E_wl

        raw_sem_valid = explanations["raw_sem_valid"]
        raw_sem_score = explanations["raw_sem_score"]
        raw_donor_valid = explanations["raw_donor_valid"]
        raw_donor_score = explanations["raw_donor_score"]
        sem_conf = self._confidence_from_top_scores(raw_sem_score, raw_sem_valid)
        if raw_donor_score.size(1) == 0:
            wl_conf = torch.zeros_like(sem_conf)
        else:
            wl_conf = self._confidence_from_top_scores(raw_donor_score, raw_donor_valid)

        h_node = h[:, 0, :]
        hs_node = hs[:, 0, :]
        reliability_input = torch.cat(
            [h_node, hs_node, missing_strength, sem_conf, wl_conf], dim=-1
        )
        rho = torch.softmax(self.reliability_net(reliability_input), dim=-1)
        rho_sem = rho[:, 0:1]
        rho_wl = rho[:, 1:2]

        sem_f = sem_present.to(E_sem.dtype)
        wl_f = donor_present.to(E_wl.dtype)
        active_weight = rho_sem * sem_f + rho_wl * wl_f
        expert_energy = (
            rho_sem * sem_f * E_sem_n + rho_wl * wl_f * E_wl_n
        ) / active_weight.clamp_min(1e-6)

        single = (sem_present ^ donor_present).to(E_sem.dtype)
        joint = expert_energy + self.single_evidence_penalty * single
        joint = joint.masked_fill(~valid, 1e9)

        return {
            "joint": joint,
            "semantic": E_sem,
            "wl": E_wl,
            "rho_sem": rho_sem,
            "rho_wl": rho_wl,
        }

    @staticmethod
    def _energy_supervision_loss(
        joint_energy: torch.Tensor,
        values: torch.Tensor,
        availability: torch.Tensor,
        valid: torch.Tensor,
        target_x: torch.Tensor,
        supervision_mask: torch.Tensor,
        energy_tau: float,
        target_tau: float,
    ) -> Tuple[torch.Tensor, int]:
        supervised = supervision_mask.to(dtype=torch.bool)
        rows = supervised.any(dim=1)
        if not rows.any():
            return joint_energy.new_zeros(()), 0

        values_r = values[rows]
        avail_r = availability[rows]
        valid_r = valid[rows]
        target_r = target_x[rows]
        mask_r = supervised[rows]
        energy_r = joint_energy[rows]

        usable = avail_r & mask_r.unsqueeze(1)
        denom = usable.sum(dim=2)
        sqerr = ((values_r - target_r.unsqueeze(1)).pow(2) * usable.to(values_r.dtype)).sum(dim=2)
        error = sqerr / denom.clamp_min(1).to(values_r.dtype)
        candidate_valid = valid_r & (denom > 0)
        error = error.masked_fill(~candidate_valid, 1e9)


        q = torch.softmax((-error.detach() / max(float(target_tau), 1e-6)).clamp(-60.0, 60.0), dim=1)
        q = q * candidate_valid.to(q.dtype)
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)

        log_p = F.log_softmax(
            (-energy_r / max(float(energy_tau), 1e-6)).clamp(-60.0, 60.0), dim=1
        )
        kl = (q * (q.clamp_min(1e-12).log() - log_p)).sum(dim=1)
        valid_rows = candidate_valid.any(dim=1)
        if not valid_rows.any():
            return joint_energy.new_zeros(()), 0
        return kl[valid_rows].mean(), int(valid_rows.sum().item())

    def forward(
        self,
        h_ref: torch.Tensor,
        h_struct: Optional[torch.Tensor],
        leaf_repr: torch.Tensor,
        leaf_raw_ids: Sequence[int],
        mu_attr: torch.Tensor,
        paper_x: torch.Tensor,
        query_mask: torch.Tensor,
        missing_strength: Optional[torch.Tensor] = None,
        paper2leaves: Optional[Sequence[Sequence[int]]] = None,
        use_taxonomy_candidate_mask: bool = True,
        semantic_topk: int = 16,
        donor_node_mask: Optional[torch.Tensor] = None,
        donor_observed_entries: Optional[torch.Tensor] = None,
        wl_colors: Optional[torch.Tensor] = None,
        wl_topk: int = 8,
        wl_exact_color_bonus: float = 0.20,
        struct_bias: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]] = None,
        energy_tau: float = 0.55,
        chunk_size: int = 32,
        max_explanations: int = 32,
        target_x: Optional[torch.Tensor] = None,
        supervision_mask: Optional[torch.Tensor] = None,
        target_distribution_tau: float = 0.20,
    ) -> LatentCompletionOutput:

        device = h_ref.device
        N, D = paper_x.shape
        if D != self.attr_dim:
            raise ValueError(f"Expected attr_dim={self.attr_dim}, got D={D}")
        if h_struct is None:
            h_struct = torch.zeros((N, self.dim_struct), dtype=h_ref.dtype, device=device)
            donor_node_mask = torch.zeros(N, dtype=torch.bool, device=device)
        else:
            h_struct = h_struct.to(device)

        paper_x = paper_x.to(device)
        leaf_repr = leaf_repr.to(device)
        mu_attr = mu_attr.to(device)
        query_mask = query_mask.to(device=device, dtype=torch.bool)
        query_idx = torch.nonzero(query_mask, as_tuple=False).view(-1)
        x_hat = torch.zeros((N, D), dtype=paper_x.dtype, device=device)

        zero = h_ref.new_zeros(())
        if query_idx.numel() == 0:
            return LatentCompletionOutput(x_hat, zero, zero, zero, zero)

        if missing_strength is None:
            missing_strength = query_mask.to(h_ref.dtype).unsqueeze(1)
        else:
            missing_strength = missing_strength.to(device=device, dtype=h_ref.dtype)
            if missing_strength.dim() == 1:
                missing_strength = missing_strength.unsqueeze(1)

        if target_x is not None:
            target_x = target_x.to(device)
        if supervision_mask is not None:
            supervision_mask = supervision_mask.to(device=device, dtype=torch.bool)
            if supervision_mask.shape != paper_x.shape:
                raise ValueError("supervision_mask must have shape [N,D]")

        observed_leaf_cols = self._prepare_observed_leaf_columns(leaf_raw_ids, paper2leaves)
        leaf_norm = F.normalize(leaf_repr, p=2, dim=1, eps=1e-12)
        chunk_size = max(int(chunk_size), 1)

        candidate_idx_shared = None
        candidate_count_shared = None
        if use_taxonomy_candidate_mask and observed_leaf_cols is not None:
            K = min(max(int(semantic_topk), 1), int(leaf_repr.size(0)))
            rows = []
            counts = []
            for known in observed_leaf_cols:
                selected = known[:K]
                n = len(selected)
                rows.append(selected + [0] * (K - n))
                counts.append(n)
            candidate_idx_shared = torch.tensor(rows, dtype=torch.long, device=device)
            candidate_count_shared = torch.tensor(counts, dtype=torch.long, device=device)

        donor_idx_shared = (torch.nonzero(donor_node_mask, as_tuple=False).view(-1)
                            if donor_node_mask is not None else
                            torch.empty(0, dtype=torch.long, device=device))
        if donor_idx_shared.numel() > 0:
            hs_norm_shared = F.normalize(h_struct, p=2, dim=1, eps=1e-12)
            donor_bank_shared = hs_norm_shared[donor_idx_shared]
            if self.detach_donor_bank:
                donor_bank_shared = donor_bank_shared.detach()
        else:
            hs_norm_shared = None
            donor_bank_shared = None

        prefetched_sem = None
        prefetched_donors = None
        if self.prefetch_candidates:
            prefetched_sem = self._select_semantic_candidates(
                h_q=h_ref[query_idx], q_idx=query_idx,
                leaf_repr=leaf_repr, leaf_norm=leaf_norm,
                observed_leaf_cols=observed_leaf_cols,
                use_candidate_mask=bool(use_taxonomy_candidate_mask),
                topk=int(semantic_topk), struct_bias=struct_bias,
                candidate_idx_cached=candidate_idx_shared,
                candidate_count_cached=candidate_count_shared,
            )
            prefetched_donors = self._select_wl_donors(
                h_struct=h_struct, q_idx=query_idx,
                paper_x=paper_x, donor_node_mask=donor_node_mask,
                donor_observed_entries=donor_observed_entries,
                wl_colors=wl_colors, topk=int(wl_topk),
                exact_color_bonus=float(wl_exact_color_bonus),
                donor_idx_all_cached=donor_idx_shared,
                hs_norm_cached=hs_norm_shared,
                donor_struct_bank_cached=donor_bank_shared,
            )

        loss_weighted_sum = zero
        loss_count = 0
        entropy_weighted_sum = zero
        entropy_count = 0
        rho_sem_weighted_sum = zero
        rho_wl_weighted_sum = zero

        for start in range(0, int(query_idx.numel()), chunk_size):
            q_idx = query_idx[start : start + chunk_size]
            B = q_idx.numel()
            h_q = h_ref[q_idx]
            hs_q = h_struct[q_idx]

            if prefetched_sem is not None:
                sem = {k: v[start:start + B] for k, v in prefetched_sem.items()}
                donors = {k: v[start:start + B] for k, v in prefetched_donors.items()}
            else:
                sem = self._select_semantic_candidates(
                    h_q=h_q,
                    q_idx=q_idx,
                    leaf_repr=leaf_repr,
                    leaf_norm=leaf_norm,
                    observed_leaf_cols=observed_leaf_cols,
                    use_candidate_mask=bool(use_taxonomy_candidate_mask),
                    topk=int(semantic_topk),
                    struct_bias=struct_bias,
                    candidate_idx_cached=candidate_idx_shared,
                    candidate_count_cached=candidate_count_shared,
                )
                donors = self._select_wl_donors(
                    h_struct=h_struct,
                    q_idx=q_idx,
                    paper_x=paper_x,
                    donor_node_mask=donor_node_mask,
                    donor_observed_entries=donor_observed_entries,
                    wl_colors=wl_colors,
                    topk=int(wl_topk),
                    exact_color_bonus=float(wl_exact_color_bonus),
                    donor_idx_all_cached=donor_idx_shared,
                    hs_norm_cached=hs_norm_shared,
                    donor_struct_bank_cached=donor_bank_shared,
                )
            explanations = self._build_explanations(
                h_q, hs_q, sem, mu_attr, donors, max_explanations=max_explanations
            )
            scores = self._score_explanations(explanations, missing_strength[q_idx])

            joint = scores["joint"]
            valid = explanations["valid"]
            log_weights = F.log_softmax(
                (-joint / max(float(energy_tau), 1e-6)).clamp(-60.0, 60.0), dim=1
            )
            weights = log_weights.exp() * valid.to(log_weights.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)

            weighted_avail = weights.unsqueeze(-1) * explanations["availability"].to(weights.dtype)
            denom = weighted_avail.sum(dim=1).clamp_min(1e-12)
            pred = (weighted_avail * explanations["value"]).sum(dim=1) / denom
            x_hat[q_idx] = pred

            entropy = -(weights.clamp_min(1e-12) * weights.clamp_min(1e-12).log()).sum(dim=1)
            entropy_weighted_sum = entropy_weighted_sum + entropy.sum()
            entropy_count += int(B)
            rho_sem_weighted_sum = rho_sem_weighted_sum + scores["rho_sem"].sum()
            rho_wl_weighted_sum = rho_wl_weighted_sum + scores["rho_wl"].sum()

            if target_x is not None and supervision_mask is not None:
                chunk_loss, n_rows = self._energy_supervision_loss(
                    joint_energy=joint,
                    values=explanations["value"],
                    availability=explanations["availability"],
                    valid=valid,
                    target_x=target_x[q_idx],
                    supervision_mask=supervision_mask[q_idx],
                    energy_tau=float(energy_tau),
                    target_tau=float(target_distribution_tau),
                )
                if n_rows > 0:
                    loss_weighted_sum = loss_weighted_sum + chunk_loss * float(n_rows)
                    loss_count += n_rows

        energy_loss = loss_weighted_sum / max(loss_count, 1)
        mean_entropy = entropy_weighted_sum / max(entropy_count, 1)
        mean_rho_sem = rho_sem_weighted_sum / max(entropy_count, 1)
        mean_rho_wl = rho_wl_weighted_sum / max(entropy_count, 1)
        return LatentCompletionOutput(
            x_hat=x_hat,
            energy_distribution_loss=energy_loss,
            mean_entropy=mean_entropy,
            mean_semantic_reliability=mean_rho_sem,
            mean_wl_reliability=mean_rho_wl,
        )
