import os
import json
from typing import Dict, List, Tuple

import numpy as np
import torch


class DatasetGraphs:
    def __init__(
        self,
        paper_x: torch.Tensor,
        paper_y: torch.Tensor,
        paper_edge_index: torch.Tensor,
        taxo_edge_index: torch.Tensor,
        taxo_id2idx: Dict[int, int],
        taxo_idx2id: List[int],
        leaf_ids: List[int],
        paper2leaves: List[List[int]],
        paper_leaf_paths: List[Tuple[int, int, List[int]]],
        taxo_c2p: Dict[int, int],
    ):
        self.paper_x = paper_x
        self.paper_y = paper_y
        self.paper_edge_index = paper_edge_index

        self.taxo_edge_index = taxo_edge_index
        self.taxo_id2idx = taxo_id2idx
        self.taxo_idx2id = taxo_idx2id

        self.leaf_ids = leaf_ids
        self.paper2leaves = paper2leaves
        self.paper_leaf_paths = paper_leaf_paths
        self.taxo_c2p = taxo_c2p


def _load_paper_features_and_labels(root: str) -> Tuple[torch.Tensor, torch.Tensor]:


    feat_path = os.path.join(root, "features.npy")
    label_path = os.path.join(root, "node-labels.txt")

    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"未找到特征文件: {feat_path}")
    if not os.path.exists(label_path):
        raise FileNotFoundError(f"未找到标签文件: {label_path}")

    x = np.load(feat_path)
    if x.ndim != 2:
        raise ValueError(f"features.npy 期望是二维矩阵，实际形状: {x.shape}")


    labels = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            node_id = int(parts[0])
            y = list(map(int, parts[1:]))
            labels.append((node_id, y))


    labels.sort(key=lambda t: t[0])
    node_ids = [t[0] for t in labels]
    ys = [t[1] for t in labels]

    if len(node_ids) != x.shape[0]:
        raise ValueError(
            f"features.npy 行数 {x.shape[0]} 与 node-labels.txt 中节点数 {len(node_ids)} 不一致"
        )


    if node_ids[0] != 0 or node_ids[-1] != x.shape[0] - 1:
        raise ValueError(
            f"node-labels.txt 中 node_id 不是从 0 到 N-1 的连续编号: "
            f"最小={node_ids[0]}, 最大={node_ids[-1]}, N={x.shape[0]}"
        )

    y = np.array(ys, dtype=np.int64)
    paper_x = torch.from_numpy(x).float()
    paper_y = torch.from_numpy(y).long()
    return paper_x, paper_y


def _load_paper_edges(root: str, num_papers: int) -> torch.Tensor:


    edge_path = os.path.join(root, "edges.txt")
    if not os.path.exists(edge_path):
        raise FileNotFoundError(f"未找到边文件: {edge_path}")

    edges = []
    with open(edge_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            u_str, v_str = line.strip().split()
            u = int(u_str)
            v = int(v_str)
            edges.append((u, v))

    edges = np.array(edges, dtype=np.int64)

    if edges.size == 0:
        raise ValueError("edges.txt 中没有任何边")
    if edges.min() < 0 or edges.max() >= num_papers:
        raise ValueError(
            f"edges.txt 中存在越界节点 id: 最小={edges.min()}, 最大={edges.max()}, num_papers={num_papers}"
        )


    rev_edges = edges[:, [1, 0]]
    edges_undirected = np.concatenate([edges, rev_edges], axis=0)
    edges_undirected = np.unique(edges_undirected, axis=0)

    edge_index = torch.from_numpy(edges_undirected.T).long()
    return edge_index


def _load_taxonomy_tree(
    root: str,
) -> Tuple[torch.Tensor, Dict[int, int], List[int], List[int], Dict[int, int]]:


    c2p_path = os.path.join(root, "taxo-tree-c2p.json")
    if not os.path.exists(c2p_path):
        raise FileNotFoundError(f"未找到 taxonomy child->parent 映射文件: {c2p_path}")

    with open(c2p_path, "r", encoding="utf-8") as f:
        raw = json.load(f)


    c2p: Dict[int, int] = {int(k): int(v) for k, v in raw.items()}


    child_ids = set(c2p.keys())
    parent_ids = set(c2p.values())
    all_ids = child_ids | parent_ids


    taxo_idx2id = sorted(list(all_ids))
    taxo_id2idx = {raw_id: i for i, raw_id in enumerate(taxo_idx2id)}


    edges = []
    for child_raw, parent_raw in c2p.items():
        parent_idx = taxo_id2idx[parent_raw]
        child_idx = taxo_id2idx[child_raw]
        edges.append((parent_idx, child_idx))

    taxo_edge_index = torch.tensor(edges, dtype=torch.long).T


    leaf_raw_ids = sorted(list(child_ids - parent_ids))

    return taxo_edge_index, taxo_id2idx, taxo_idx2id, leaf_raw_ids, c2p


def _load_paper_taxo_paths(root: str, c2p: Dict[int, int]):


    path_path = os.path.join(root, "taxo-path.txt")
    paper2leaves: Dict[int, List[int]] = {}
    paper_leaf_paths: List[Tuple[int, int, List[int]]] = []

    with open(path_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()


            if len(parts) < 3:
                raise ValueError(f"taxo-path 行格式错误（字段数 < 3）: {line}")

            try:
                path_id = int(parts[0])
                paper_id = int(parts[1])
                leaf_id = int(parts[2])
            except ValueError:
                raise ValueError(f"taxo-path 行中存在非整数字段: {line}")


            path = [leaf_id]
            cur = leaf_id
            seen = {cur}
            while cur in c2p:
                parent = c2p[cur]
                if parent in seen:

                    break
                path.append(parent)
                seen.add(parent)
                cur = parent
            path = list(reversed(path))


            paper2leaves.setdefault(paper_id, []).append(leaf_id)

            paper_leaf_paths.append((paper_id, leaf_id, path))


    if paper2leaves:
        num_papers = max(paper2leaves.keys()) + 1
        dense_paper2leaves: List[List[int]] = [[] for _ in range(num_papers)]
        for pid, leaves in paper2leaves.items():
            dense_paper2leaves[pid] = leaves
    else:
        dense_paper2leaves = []

    return dense_paper2leaves, paper_leaf_paths


def load_dataset_graphs(root: str) -> DatasetGraphs:
    paper_x, paper_y = _load_paper_features_and_labels(root)
    num_papers = paper_x.size(0)

    paper_edge_index = _load_paper_edges(root, num_papers)


    taxo_edge_index, taxo_id2idx, taxo_idx2id, leaf_ids, c2p = _load_taxonomy_tree(root)


    paper2leaves, paper_leaf_paths = _load_paper_taxo_paths(root, c2p)


    if len(paper2leaves) < num_papers:
        paper2leaves = paper2leaves + [[] for _ in range(num_papers - len(paper2leaves))]
    elif len(paper2leaves) > num_papers:
        paper2leaves = paper2leaves[:num_papers]

    graphs = DatasetGraphs(
        paper_x=paper_x,
        paper_y=paper_y,
        paper_edge_index=paper_edge_index,
        taxo_edge_index=taxo_edge_index,
        taxo_id2idx=taxo_id2idx,
        taxo_idx2id=taxo_idx2id,
        leaf_ids=leaf_ids,
        paper2leaves=paper2leaves,
        paper_leaf_paths=paper_leaf_paths,
        taxo_c2p=c2p,
    )
    return graphs
