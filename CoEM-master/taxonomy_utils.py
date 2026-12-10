from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


def _build_leaf_path_from_c2p(leaf_raw_id: int, c2p: Dict[int, int]) -> List[int]:

    path = [int(leaf_raw_id)]
    cur = int(leaf_raw_id)
    seen = {cur}
    while cur in c2p:
        parent = int(c2p[cur])
        if parent in seen:
            break
        path.append(parent)
        seen.add(parent)
        cur = parent
    return list(reversed(path))


def encode_all_leaf_paths(graphs, path_encoder: nn.Module, device: torch.device):


    id2idx = graphs.taxo_id2idx

    leaf2path_raw = {}
    if hasattr(graphs, "leaf_ids") and hasattr(graphs, "taxo_c2p"):
        for leaf_raw_id in sorted(int(x) for x in graphs.leaf_ids):
            leaf2path_raw[leaf_raw_id] = _build_leaf_path_from_c2p(
                leaf_raw_id, graphs.taxo_c2p
            )
    else:
        for _, leaf_raw_id, path_raw_ids in graphs.paper_leaf_paths:
            leaf2path_raw.setdefault(int(leaf_raw_id), list(path_raw_ids))

    idx_seqs: List[List[int]] = []
    kept_raw: List[int] = []
    for raw_id in sorted(leaf2path_raw):
        seq = [id2idx[x] for x in leaf2path_raw[raw_id] if x in id2idx]
        if seq:
            idx_seqs.append(seq)
            kept_raw.append(raw_id)

    if not idx_seqs:
        raise RuntimeError("encode_all_leaf_paths: no usable leaf paths")

    if (
        hasattr(path_encoder, "forward_batch")
        and hasattr(path_encoder, "pad_idx")
        and hasattr(path_encoder, "max_path_len")
    ):
        longest = max(len(seq) for seq in idx_seqs)
        max_len = int(getattr(path_encoder, "max_path_len"))
        if longest > max_len:
            raise ValueError(f"path length {longest} > max_path_len={max_len}")

        pad_idx = int(getattr(path_encoder, "pad_idx"))
        batch_size = len(idx_seqs)
        padded = torch.full(
            (batch_size, longest), pad_idx, dtype=torch.long, device=device
        )
        padding_mask = torch.ones(
            (batch_size, longest), dtype=torch.bool, device=device
        )
        for row, seq in enumerate(idx_seqs):
            length = len(seq)
            padded[row, :length] = torch.tensor(seq, dtype=torch.long, device=device)
            padding_mask[row, :length] = False

        leaf_repr = path_encoder.forward_batch(
            padded, key_padding_mask=padding_mask
        )
        return kept_raw, leaf_repr

    leaf_repr = []
    for seq in idx_seqs:
        path_idx = torch.tensor(seq, dtype=torch.long, device=device)
        leaf_repr.append(path_encoder(path_idx))
    return kept_raw, torch.stack(leaf_repr, dim=0)


def build_node_leaf_positive_index(
    paper2leaves: Sequence[Sequence[int]],
    leaf_raw_ids: Sequence[int],
    *,
    num_nodes: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:


    raw_to_col = {int(raw_id): col for col, raw_id in enumerate(leaf_raw_ids)}
    num_leaves = len(leaf_raw_ids)

    pair_pids: List[int] = []
    pair_lids: List[int] = []
    seen_pairs = set()
    for pid, raw_leaves in enumerate(paper2leaves):
        if pid >= num_nodes:
            break
        for raw_id in raw_leaves:
            col = raw_to_col.get(int(raw_id))
            if col is None:
                continue
            pair = (pid, col)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            pair_pids.append(pid)
            pair_lids.append(col)

    pid_t = torch.tensor(pair_pids, dtype=torch.long, device=device)
    lid_t = torch.tensor(pair_lids, dtype=torch.long, device=device)
    positive_mask = torch.zeros(
        (num_nodes, num_leaves), dtype=torch.bool, device=device
    )
    if pid_t.numel() > 0:
        positive_mask[pid_t, lid_t] = True
    return pid_t, lid_t, positive_mask
