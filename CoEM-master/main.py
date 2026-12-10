import os
import csv
import random
import argparse
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from build_graph import load_dataset_graphs
from encoders_struct_energy import (
    PaperGCNEncoder,
    PathTransformerEncoder,
    SemanticEnergyHead,
    StructuralEnergyHead,
)
from wl_struct import compute_wl_colors, wl_struct_energy
from taxonomy_utils import encode_all_leaf_paths, build_node_leaf_positive_index
from matcher_modules import (
    struct_bias_default,
    HierarchicalPathMatcher,
    WLConstrainedSimilarityAggregator,
    StructureAwareRefineGCN,
)
from splits_and_labels import prepare_labels, load_nc_split
from wl_struct_encoder import WLStructuralEncoder
from latent_completion_energy import LatentCompletionEnergyModel


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _resolve_tau_schedule_args(args):
    if args.tau_final is None:
        args.tau_final = args.tau
    if args.energy_tau_final is None:
        args.energy_tau_final = args.energy_tau
    return args

def _anneal_value(epoch: int, init: float, final: float, anneal_epochs: int, schedule: str) -> float:

    if schedule == "none" or anneal_epochs <= 0:
        return float(init)
    t = (epoch - 1) / float(anneal_epochs)
    if t <= 0.0:
        return float(init)
    if t >= 1.0:
        return float(final)
    if schedule == "linear":
        return float(init + (final - init) * t)

    import math
    cos_t = 0.5 * (1.0 + math.cos(math.pi * t))
    return float(final + (init - final) * cos_t)

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _multilabel_hamming_accuracy(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    y_true = y_true.long()
    y_pred = y_pred.long()
    return float((y_true == y_pred).float().mean().item())

def _evaluate_predictions(y_true: torch.Tensor, logits: torch.Tensor, idx: torch.Tensor, task_type: str, threshold: float = 0.5):
    if task_type == "multilabel":
        prob = torch.sigmoid(logits[idx])
        pred = (prob >= float(threshold)).long()
        yt = y_true[idx].long()
        acc = _multilabel_hamming_accuracy(yt, pred)
        macro_f1 = f1_score(yt.cpu().numpy(), pred.cpu().numpy(), average="macro", zero_division=0)
        return acc, float(macro_f1), pred

    pred = logits[idx].argmax(dim=1)
    yt = y_true[idx].long()
    acc = float((pred == yt).float().mean().item())
    macro_f1 = f1_score(yt.cpu().numpy(), pred.cpu().numpy(), average="macro", zero_division=0)
    return acc, float(macro_f1), pred

@torch.no_grad()
def save_logits_payload(
    args,
    graphs,
    epoch: int,
    logits_eval: torch.Tensor,
    y: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    test_idx: torch.Tensor,
    val_acc: float,
    test_acc: float,
    val_f1: float,
    test_f1: float,
    tag: str = "final_best",
):


    outdir = os.path.join(
        args.logits_outdir,
        f"{args.dataset}_mr{args.missing_ratio}_{args.missing_mode}",
        f"split{args.split_id}_seed{args.seed}_mseed{args.missing_seed}"
    )
    _ensure_dir(outdir)
    save_path = os.path.join(outdir, f"logits_{tag}_epoch{int(epoch)}.pt")

    edge_index = graphs.paper_edge_index
    if isinstance(edge_index, torch.Tensor):
        edge_index_cpu = edge_index.detach().cpu()
    else:
        edge_index_cpu = torch.as_tensor(edge_index, dtype=torch.long).cpu()

    payload = {
        "logits": logits_eval.detach().cpu(),
        "y": y.detach().cpu(),
        "train_idx": train_idx.detach().cpu(),
        "val_idx": val_idx.detach().cpu(),
        "test_idx": test_idx.detach().cpu(),
        "edge_index": edge_index_cpu,
        "epoch": int(epoch),
        "val_acc": float(val_acc),
        "test_acc": float(test_acc),
        "val_f1": float(val_f1),
        "test_f1": float(test_f1),
        "meta": {
            "dataset": args.dataset,
            "missing_ratio": float(args.missing_ratio),
            "missing_mode": args.missing_mode,
            "missing_scope": args.missing_scope,
            "seed": int(args.seed),
            "missing_seed": int(args.missing_seed),
            "split_id": int(args.split_id),
            "selection_metric": str(args.selection_metric),
        }
    }
    torch.save(payload, save_path)
    print(f"[Save] logits -> {save_path}")

class FusionGate(nn.Module):

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, z_attr: torch.Tensor, z_struct_q: torch.Tensor, z_struct: torch.Tensor, z_sem: torch.Tensor) -> torch.Tensor:
        g = self.net(torch.cat([z_attr, z_struct_q, z_struct, z_sem], dim=-1))
        return torch.sigmoid(g)

def compute_path_energy(
    h_ref: torch.Tensor,
    leaf_repr: torch.Tensor,
    leaf_idx: torch.Tensor,
    sem_head: nn.Module,
    struct_head: Optional[nn.Module] = None,
    h_struct: Optional[torch.Tensor] = None,
    lambda_struct_energy: float = 0.0,
):

    e_sem = sem_head(h_ref, leaf_repr, leaf_idx)
    e_str = None
    e_total = e_sem
    if (struct_head is not None) and (h_struct is not None) and (float(lambda_struct_energy) != 0.0):
        e_str = struct_head(h_ref, h_struct, leaf_repr)
        e_total = e_total + float(lambda_struct_energy) * e_str
    return e_total, e_sem, e_str


def _resolve_effective_struct_alpha(args, struct_alpha_cur: float, use_eval_override: bool = False) -> float:
    alpha = float(struct_alpha_cur)
    if use_eval_override:
        struct_alpha_eval = float(getattr(args, "struct_alpha_eval", -1.0))
        if struct_alpha_eval >= 0.0:
            alpha = struct_alpha_eval
    return alpha


class StrongMLPClassifier(nn.Module):


    def __init__(self, in_dim: int, num_classes: int, hidden: int = 256, dropout: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, num_classes)
        self.dp = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dp(F.relu(self.ln1(self.fc1(x))))
        x = self.dp(F.relu(self.ln2(self.fc2(x))))
        return self.out(x)


def train_joint_end2end(graphs, device, args):
    N, d_attr = graphs.paper_x.shape
    edge_index = graphs.paper_edge_index.to(device)


    wl_colors = compute_wl_colors(
        edge_index=edge_index.cpu(),
        num_nodes=N,
        num_iters=args.wl_iters,
        return_all_scales=bool(args.wl_multiscale),
        include_initial=bool(args.wl_include_initial_scale),
    ).to(device)
    if wl_colors.dim() == 1:
        num_wl_colors = int(wl_colors.max().item()) + 1
        print(f"[Joint] WL colors computed: num_nodes={N}, num_colors={num_wl_colors}")
    else:
        num_wl_colors = [int(wl_colors[:, s].max().item()) + 1 for s in range(wl_colors.size(1))]
        print(
            f"[Joint] Multi-scale WL colors computed: num_nodes={N}, num_scales={wl_colors.size(1)}, "
            f"num_colors_per_scale={num_wl_colors}"
        )


    use_wl_gcn_struct = not args.disable_wl_gcn_struct
    if use_wl_gcn_struct:
        wl_struct_enc = WLStructuralEncoder(
            num_wl_colors,
            args.z_dim,
            fusion=str(getattr(args, "wl_scale_fusion", "learnable")),
        ).to(device)
        struct_enc = PaperGCNEncoder(
            in_dim=args.z_dim,
            hidden_dim=args.hidden_dim,
            out_dim=args.z_dim,
            dropout=args.dropout,
        ).to(device)
        print(f"[Joint] WL->GCN struct branch enabled.")
    else:
        wl_struct_enc = None
        struct_enc = None
        print("[Joint] WL->GCN struct branch disabled.")

    if bool(getattr(args, "use_wl_neighbor_imputer", True)):
        if not use_wl_gcn_struct:
            print("[Joint][Warning] WL explanations requested but the WL-GCN branch is disabled; inference falls back to semantic-only explanations.")
        else:
            print(
                f"[Joint] Latent explanation candidates: semantic_topk={args.latent_semantic_topk}, "
                f"wl_topk={args.latent_wl_topk}, max_explanations={args.latent_max_explanations}, "
                f"bank_scope={args.wl_neighbor_bank_scope}"
            )


    y, num_classes, task_type = prepare_labels(graphs, device)
    train_idx, val_idx, test_idx = load_nc_split(
        data_dir=args.data_root,
        dataset=args.dataset,
        split_id=args.split_id,
        device=device,
    )
    print(
        f"[Joint] Dataset={args.dataset}, N={N}, d_attr={d_attr}, #classes={num_classes}, task={task_type}, "
        f"|train|={len(train_idx)}, |val|={len(val_idx)}, |test|={len(test_idx)}"
    )
    if task_type == "multilabel":
        print(f"[Joint] Multi-label mode enabled: loss=BCEWithLogitsLoss, threshold={args.multilabel_threshold}, acc=Hamming accuracy, f1=Macro-F1")


    paper_enc = PaperGCNEncoder(
        in_dim=d_attr,
        hidden_dim=args.hidden_dim,
        out_dim=args.z_dim,
        dropout=args.dropout,
    ).to(device)

    num_taxo_nodes = len(graphs.taxo_idx2id)
    path_enc = PathTransformerEncoder(
        num_taxo_nodes=num_taxo_nodes,
        d_model=args.z_dim,
        nhead=args.num_heads,
        num_layers=args.path_layers,
        dim_feedforward=args.path_ffn_dim,
        dropout=args.path_dropout,
    ).to(device)


    taxonomy_scope = str(getattr(args, "taxonomy_observed_scope", "train")).lower()

    def _build_visible_paper2leaves(
        missing_mask_node: Optional[torch.Tensor] = None,
        missing_entry_mask_in: Optional[torch.Tensor] = None,
        *,
        log: bool = False,
    ):


        keep = torch.zeros((N,), dtype=torch.bool, device=device)
        if taxonomy_scope == "all":
            keep[:] = True
        elif taxonomy_scope == "trainval":
            keep[train_idx] = True
            keep[val_idx] = True
        else:
            keep[train_idx] = True

        if bool(getattr(args, "hide_missing_taxonomy_assignments", True)):
            if missing_entry_mask_in is not None:


                feature_complete = ~missing_entry_mask_in.bool().any(dim=1)
            elif missing_mask_node is not None:
                feature_complete = ~missing_mask_node.bool()
            else:
                feature_complete = torch.ones((N,), dtype=torch.bool, device=device)
            keep = keep & feature_complete

        keep_host = keep.detach().cpu().tolist()
        visible = []
        visible_nodes = 0
        visible_edges = 0
        for pid, leaves in enumerate(graphs.paper2leaves):
            if keep_host[pid]:
                cur = list(leaves)
                if cur:
                    visible_nodes += 1
                    visible_edges += len(cur)
            else:
                cur = []
            visible.append(cur)

        if bool(getattr(args, "hide_missing_taxonomy_assignments", True)):
            current_missing = None
            if missing_entry_mask_in is not None:
                current_missing = missing_entry_mask_in.bool().any(dim=1)
            elif missing_mask_node is not None:
                current_missing = missing_mask_node.bool()
            if current_missing is not None:
                leaked = [pid for pid in torch.nonzero(current_missing, as_tuple=False).view(-1).tolist() if visible[pid]]
                if leaked:
                    raise RuntimeError(
                        "Feature-missing nodes unexpectedly retain taxonomy assignments: "
                        f"examples={leaked[:10]}"
                    )

        if log:
            print(
                f"[Joint] taxonomy_observed_scope={taxonomy_scope}, "
                f"hide_missing_assignments={bool(getattr(args, 'hide_missing_taxonomy_assignments', True))}, "
                f"visible_nodes={visible_nodes}/{N}, visible_assignments={visible_edges}"
            )
        return visible


    _build_visible_paper2leaves(log=True)

    leaf_repr_cached = None

    if args.cache_leaf_repr:
        path_enc.eval()
        with torch.no_grad():
            leaf_raw_ids, leaf_repr_cached = encode_all_leaf_paths(graphs, path_enc, device=device)
        leaf_repr_cached = leaf_repr_cached.detach()

        for p in path_enc.parameters():
            p.requires_grad_(False)
        path_enc.eval()
    else:

        path_enc.train()
        with torch.no_grad():
            leaf_raw_ids, _ = encode_all_leaf_paths(graphs, path_enc, device=device)

    num_leaves = len(leaf_raw_ids)
    print(f"[Joint] Total taxonomy leaves used = {num_leaves}")
    print(f"[Joint] cache_leaf_repr={args.cache_leaf_repr}")

    sem_head = SemanticEnergyHead(
        dim_z=args.z_dim,
        dim_r=args.z_dim,
        num_leaves=num_leaves,
        dim_mu=args.sem_mu_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)

    struct_energy_head = None
    if bool(getattr(args, "use_struct_energy_head", False)):
        struct_energy_head = StructuralEnergyHead(
            dim_h=args.z_dim,
            dim_s=args.z_dim,
            dim_r=args.z_dim,
            hidden_dim=args.hidden_dim,
        ).to(device)
        print(f"[Joint] Explicit structural energy head enabled: lambda={float(getattr(args, 'energy_lambda_struct', 0.0))}")
    else:
        print("[Joint] Explicit structural energy head disabled.")

    latent_energy_model = LatentCompletionEnergyModel(
        dim_h=args.z_dim,
        dim_struct=args.z_dim,
        dim_path=args.z_dim,
        attr_dim=d_attr,
        hidden_dim=args.latent_energy_hidden_dim,
        dropout=args.latent_energy_dropout,
        reliability_hidden_dim=args.latent_reliability_hidden_dim,
        gate_hidden_dim=args.latent_gate_hidden_dim,
        single_evidence_penalty=args.latent_single_evidence_penalty,
        standardize_expert_energies=args.latent_standardize_expert_energies,
        include_single_evidence_explanations=args.latent_include_single_evidence,
        detach_donor_bank=args.latent_detach_donor_bank,
        activation_checkpoint=args.latent_activation_checkpoint,
        prefetch_candidates=args.latent_prefetch_candidates,
    ).to(device)
    print(
        "[Joint] Two-expert latent completion energy enabled: "
        f"semantic_topk={args.latent_semantic_topk}, wl_topk={args.latent_wl_topk}, "
        f"max_explanations={args.latent_max_explanations}, "
        f"chunk_size={args.latent_energy_chunk_size}, "
        f"checkpoint={args.latent_activation_checkpoint}, "
        f"prefetch_candidates={args.latent_prefetch_candidates}."
    )

    matcher_struct = HierarchicalPathMatcher(dim_z=args.z_dim, dim_r=args.z_dim, num_heads=args.num_heads).to(device)
    matcher_sem = HierarchicalPathMatcher(dim_z=args.z_dim, dim_r=args.z_dim, num_heads=args.num_heads).to(device)

    sim_neighbor_agg = None
    if bool(getattr(args, "use_wl_constrained_similarity", False)):
        sim_neighbor_agg = WLConstrainedSimilarityAggregator(
            dim=args.z_dim,
            dropout=float(getattr(args, "sim_neighbor_dropout", 0.10)),
        ).to(device)
        if use_wl_gcn_struct:
            print(
                "[Joint] WL-constrained similar-node evidence enabled: "
                f"candidate_topk={args.sim_neighbor_candidate_topk}, "
                f"aggregate_topk={args.sim_neighbor_topk}, "
                f"bank_scope={args.sim_neighbor_bank_scope}"
            )
        else:
            print(
                "[Joint][Warning] WL-constrained similar-node evidence was requested, "
                "but the WL structural branch is disabled; the module will be skipped."
            )

    attn_fuse = nn.Sequential(
        nn.Linear(args.z_dim * 4, args.z_dim),
        nn.ReLU(),
        nn.Dropout(args.dropout),
        nn.Linear(args.z_dim, args.z_dim),
        nn.LayerNorm(args.z_dim),
    ).to(device)

    fuse_gate = None
    if getattr(args, "use_fuse_gate", False):
        fuse_gate = FusionGate(args.z_dim, dropout=getattr(args, "gate_dropout", 0.0)).to(device)

    if fuse_gate is not None:
        with torch.no_grad():
            try:
                fuse_gate.net[-1].bias.fill_(float(getattr(args, "gate_bias_init", -2.5)))
            except Exception:
                pass


    struct2z = None
    if bool(getattr(args, "struct_prefuse", False)):
        struct2z = nn.Sequential(
            nn.Linear(args.z_dim, args.z_dim),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.z_dim, args.z_dim),
            nn.LayerNorm(args.z_dim),
        ).to(device)


    struct_alpha_cur = float(getattr(args, "struct_alpha", 0.0))
    struct_query_beta_cur = float(getattr(args, "struct_query_beta", 0.0))


    sim_neighbor_scale_cur = 0.0

    refine_gcn = StructureAwareRefineGCN(dim=args.z_dim).to(device)
    clf = StrongMLPClassifier(args.z_dim, num_classes, hidden=args.cls_hidden, dropout=args.cls_dropout).to(device)

    def _make_struct_query(z_base: torch.Tensor, struct_z: Optional[torch.Tensor], beta_q: float) -> torch.Tensor:

        if struct_z is None:
            return z_base
        struct_z_q = struct_z.detach() if bool(args.struct_query_detach) else struct_z
        mode = getattr(args, "struct_query_mode", "struct")
        if mode == "attr":
            return z_base
        if mode == "struct":
            return struct_z_q
        beta = float(beta_q)
        return (1.0 - beta) * z_base + beta * struct_z_q

    def _build_similarity_masks(
        missing_mask_node: Optional[torch.Tensor],
        missing_entry_mask_in: Optional[torch.Tensor],
    ):

        if missing_entry_mask_in is not None:
            observed_ratio = (~missing_entry_mask_in).float().mean(dim=1)
            min_ratio = float(getattr(args, "sim_neighbor_min_observed_ratio", 1.0))
            donor_mask_ = observed_ratio >= min_ratio
            missing_query_ = observed_ratio < 1.0
        elif missing_mask_node is not None:
            donor_mask_ = ~missing_mask_node.bool()
            missing_query_ = missing_mask_node.bool()
        else:
            donor_mask_ = torch.ones((N,), dtype=torch.bool, device=device)
            missing_query_ = torch.zeros((N,), dtype=torch.bool, device=device)

        if str(getattr(args, "sim_neighbor_bank_scope", "train")) == "train":
            donor_mask_ = donor_mask_ & train_bool

        if bool(getattr(args, "sim_neighbor_missing_only", True)):
            query_mask_ = missing_query_
        else:
            query_mask_ = torch.ones((N,), dtype=torch.bool, device=device)
        return donor_mask_, query_mask_

    def _make_semantic_query(
        z_retrieval: torch.Tensor,
        z_base_query: torch.Tensor,
        struct_z: Optional[torch.Tensor],
        miss_strength: Optional[torch.Tensor],
        missing_mask_node: Optional[torch.Tensor],
        missing_entry_mask_in: Optional[torch.Tensor],
    ) -> torch.Tensor:


        if sim_neighbor_agg is None or struct_z is None:
            return z_base_query

        donor_mask_, query_mask_ = _build_similarity_masks(
            missing_mask_node=missing_mask_node,
            missing_entry_mask_in=missing_entry_mask_in,
        )
        if not donor_mask_.any() or not query_mask_.any():
            return z_base_query

        struct_for_sim = (
            struct_z.detach()
            if bool(getattr(args, "sim_neighbor_struct_detach", True))
            else struct_z
        )
        sim_context_, sim_confidence_ = sim_neighbor_agg(
            z_attr=z_retrieval,
            z_struct=struct_for_sim,
            donor_mask=donor_mask_,
            query_mask=query_mask_,
            wl_colors=wl_colors,
            candidate_topk=int(getattr(args, "sim_neighbor_candidate_topk", 64)),
            aggregate_topk=int(getattr(args, "sim_neighbor_topk", 16)),
            semantic_tau=float(getattr(args, "sim_neighbor_sem_tau", 0.20)),
            wl_tau=float(getattr(args, "sim_neighbor_wl_tau", 0.20)),
            wl_threshold=float(getattr(args, "sim_neighbor_wl_threshold", 0.0)),
            exact_color_bonus=float(getattr(args, "sim_neighbor_exact_color_bonus", 0.20)),
            chunk_size=int(getattr(args, "sim_neighbor_chunk_size", 512)),
            detach_bank=bool(getattr(args, "sim_neighbor_detach_bank", True)),
        )

        scale = float(sim_neighbor_scale_cur)
        if bool(getattr(args, "sim_neighbor_use_confidence", True)):
            min_conf = float(getattr(args, "sim_neighbor_min_confidence", 0.55))
            min_conf = min(max(min_conf, 0.0), 0.99)
            reliable_conf = ((sim_confidence_ - min_conf) / (1.0 - min_conf)).clamp(0.0, 1.0)
            sim_context_ = sim_context_ * reliable_conf
        if miss_strength is not None and bool(getattr(args, "sim_neighbor_missing_only", True)):
            sim_context_ = sim_context_ * miss_strength
        return z_base_query + scale * sim_context_

    def _make_structural_path_prior(struct_probs: Optional[torch.Tensor]) -> Optional[torch.Tensor]:

        beta = float(getattr(args, "path_struct_prior_beta", 0.50))
        if struct_probs is None or beta == 0.0:
            return None
        probs = struct_probs.detach() if bool(getattr(args, "path_struct_prior_detach", True)) else struct_probs
        return beta * torch.log(probs.clamp_min(1e-8))

    def forward_representation(x_in: torch.Tensor, leaf_repr_in: torch.Tensor, tau_val: float,
                              missing_mask_node: Optional[torch.Tensor] = None,
                              missing_entry_mask_in: Optional[torch.Tensor] = None,
                              use_eval_struct_alpha: bool = False):
        z_attr_ = paper_enc(x_in, edge_index)

        if (missing_mask_node is None) and (missing_entry_mask_in is None):
            miss_strength_ = None
        else:
            if missing_entry_mask_in is None:
                miss_strength_ = missing_mask_node.float().unsqueeze(1)
            else:
                miss_strength_ = missing_entry_mask_in.float().mean(dim=1, keepdim=True)

        wl_struct_z_ = None
        if use_wl_gcn_struct:
            struct_x_ = wl_struct_enc(wl_colors)
            wl_struct_z_ = struct_enc(struct_x_, edge_index)

        struct_alpha_eff_ = _resolve_effective_struct_alpha(
            args, struct_alpha_cur, use_eval_override=use_eval_struct_alpha
        )

        z_base_ = z_attr_
        if (miss_strength_ is not None) and bool(getattr(args, "struct_prefuse", False)) and (wl_struct_z_ is not None) and (struct2z is not None):
            prefuse_scale = float(getattr(args, "struct_prefuse_scale", 0.5))
            alpha_prefuse = struct_alpha_eff_ * prefuse_scale
            s_ = wl_struct_z_.detach() if bool(args.struct_query_detach) else wl_struct_z_
            s_ = struct2z(s_)
            z_base_ = z_attr_ + (alpha_prefuse * miss_strength_) * s_

        paper2leaves_visible_ = _build_visible_paper2leaves(
            missing_mask_node=missing_mask_node,
            missing_entry_mask_in=missing_entry_mask_in,
        )
        matcher_paper2leaves_ = (
            paper2leaves_visible_
            if bool(getattr(args, "matcher_use_candidate_mask", True))
            else None
        )

        struct_bias_ = None
        if args.use_struct_bias:
            struct_bias_ = struct_bias_default(
                graphs=graphs,
                z=z_base_,
                leaf_repr=leaf_repr_in,
                leaf_raw_ids=leaf_raw_ids,
                paper2leaves=paper2leaves_visible_,
            )

        z_struct_q_ = _make_struct_query(z_base_, wl_struct_z_, struct_query_beta_cur)

        z_struct_out_, _, struct_path_probs_ = matcher_struct(
            paper_z=z_struct_q_,
            leaf_repr=leaf_repr_in,
            leaf_raw_ids=leaf_raw_ids,
            paper2leaves=matcher_paper2leaves_,
            struct_bias=struct_bias_,
            tau=tau_val,
        )

        if miss_strength_ is not None:
            struct_scale_ = struct_alpha_eff_ * float(getattr(args, "struct_post_scale", 1.0))
            z_struct_out_ = z_struct_out_ * (struct_scale_ * miss_strength_)

        z_sem_query_ = _make_semantic_query(
            z_retrieval=z_attr_,
            z_base_query=z_base_ + z_struct_out_,
            struct_z=wl_struct_z_,
            miss_strength=miss_strength_,
            missing_mask_node=missing_mask_node,
            missing_entry_mask_in=missing_entry_mask_in,
        )
        struct_path_prior_ = _make_structural_path_prior(struct_path_probs_)
        z_sem_, _, _ = matcher_sem(
            paper_z=z_sem_query_,
            leaf_repr=leaf_repr_in,
            leaf_raw_ids=leaf_raw_ids,
            paper2leaves=matcher_paper2leaves_,
            struct_bias=struct_path_prior_,
            tau=tau_val,
        )

        if fuse_gate is not None:
            g = fuse_gate(z_base_, z_struct_q_, z_struct_out_, z_sem_)
            if (miss_strength_ is not None) and (not getattr(args, "disable_gate_missing_only", False)):
                g = g * miss_strength_
            z_mix = g * z_struct_out_ + (1.0 - g) * z_sem_
            z_diff = z_struct_out_ - z_sem_
            z_fused_ = z_base_ + attn_fuse(torch.cat([z_base_, z_struct_q_, z_mix, z_diff], dim=-1))
        else:
            z_fused_ = z_base_ + attn_fuse(torch.cat([z_base_, z_struct_q_, z_struct_out_, z_sem_], dim=-1))
        z_final_ = refine_gcn(z_fused_, edge_index)
        return z_final_, struct_bias_, wl_struct_z_


    model_modules: Dict[str, nn.Module] = {
        "paper_enc": paper_enc,
        "path_enc": path_enc,
        "sem_head": sem_head,
        "latent_energy_model": latent_energy_model,
        "matcher_struct": matcher_struct,
        "matcher_sem": matcher_sem,
        "attn_fuse": attn_fuse,
        "refine_gcn": refine_gcn,
        "classifier": clf,
    }
    if sim_neighbor_agg is not None:
        model_modules["sim_neighbor_agg"] = sim_neighbor_agg
    if struct_energy_head is not None:
        model_modules["struct_energy_head"] = struct_energy_head
    if fuse_gate is not None:
        model_modules["fuse_gate"] = fuse_gate
    if struct2z is not None:
        model_modules["struct2z"] = struct2z
    if use_wl_gcn_struct:
        model_modules["wl_struct_enc"] = wl_struct_enc
        model_modules["struct_enc"] = struct_enc

    params, seen = [], set()
    for m in model_modules.values():
        for p in m.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            params.append(p)

    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd) if args.optimizer == "adamw" \
        else torch.optim.Adam(params, lr=args.lr, weight_decay=args.wd)

    scheduler = None
    if args.scheduler == "cosine":
        import math
        warmup = max(int(args.warmup_epochs), 0)

        def lr_lambda(ep):
            if warmup > 0 and ep < warmup:
                return float(ep + 1) / float(warmup)
            t = (ep - warmup) / max(1, (args.epochs - warmup))
            return 0.5 * (1.0 + math.cos(math.pi * t))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)


    x_full = graphs.paper_x.to(device).float()
    y = y.to(device)
    train_idx, val_idx, test_idx = train_idx.to(device), val_idx.to(device), test_idx.to(device)

    feat_var_train = (x_full[train_idx].var(unbiased=False) + 1e-12).detach()

    train_bool = torch.zeros((N,), dtype=torch.bool, device=device)
    train_bool[train_idx] = True
    nontrain_bool = ~train_bool


    rng_eval = np.random.RandomState(int(args.missing_seed))

    def _build_fixed_masks(cand_np: np.ndarray, rng: np.random.RandomState):
        cand_np = np.unique(cand_np.astype(np.int64))
        if args.missing_mode == "node":
            miss = torch.zeros((N,), dtype=torch.bool, device=device)
            if float(args.missing_ratio) > 0 and cand_np.size > 0:
                num_missing = int(round(float(args.missing_ratio) * float(cand_np.size)))
                num_missing = max(0, min(int(cand_np.size), num_missing))
                if num_missing > 0:
                    miss_nodes = rng.choice(cand_np, size=num_missing, replace=False)
                    miss[torch.from_numpy(miss_nodes).to(device=device, dtype=torch.long)] = True
            return miss, None
        else:
            miss_np = np.zeros((N, d_attr), dtype=np.bool_)
            if float(args.missing_ratio) > 0 and cand_np.size > 0:
                miss_np[cand_np] = (rng.rand(int(cand_np.size), d_attr) < float(args.missing_ratio))
            miss_entry = torch.from_numpy(miss_np).to(device=device, dtype=torch.bool)
            miss_node = miss_entry.any(dim=1)
            return miss_node, miss_entry

    if args.missing_scope == "all":
        cand_eval = np.arange(N, dtype=np.int64)
    elif args.missing_scope == "eval":
        cand_eval = np.concatenate([val_idx.cpu().numpy(), test_idx.cpu().numpy()]).astype(np.int64)
    else:
        cand_eval = test_idx.cpu().numpy().astype(np.int64)

    missing_mask_eval, missing_entry_mask_eval = _build_fixed_masks(cand_eval, rng_eval)

    missing_mask = missing_mask_eval
    missing_entry_mask = missing_entry_mask_eval

    if missing_entry_mask_eval is None:
        missing_mask_nontrain_fixed = missing_mask_eval & nontrain_bool
        missing_entry_mask_nontrain_fixed = None
    else:
        missing_entry_mask_nontrain_fixed = missing_entry_mask_eval & nontrain_bool.unsqueeze(1)
        missing_mask_nontrain_fixed = missing_entry_mask_nontrain_fixed.any(dim=1)

    num_missing_nodes_eval = int(missing_mask_eval.sum().item())
    num_missing_nodes_nontrain_fixed = int(missing_mask_nontrain_fixed.sum().item())
    print(
        f"[Joint] fixed missing (eval): mode={args.missing_mode}, ratio={args.missing_ratio}, "
        f"missing_seed={args.missing_seed}, missing_nodes={num_missing_nodes_eval}/{N}"
    )
    print(f"[Joint] fixed missing reused in train for non-train nodes: {num_missing_nodes_nontrain_fixed}/{N}")


    graphs.paper_has_taxo_original = torch.tensor(
        [len(leaves) > 0 for leaves in graphs.paper2leaves],
        dtype=torch.bool,
        device=device,
    )
    if not (hasattr(graphs, "_p2l_pid") and hasattr(graphs, "_p2l_lid") and getattr(graphs, "_p2l_key", None) == tuple(int(x) for x in leaf_raw_ids)):
        raw2col = {int(r): j for j, r in enumerate(leaf_raw_ids)}
        pid_list, lid_list = [], []
        for pid, leaves in enumerate(graphs.paper2leaves):
            for rid in leaves:
                col = raw2col.get(int(rid), None)
                if col is not None:
                    pid_list.append(pid)
                    lid_list.append(col)
        graphs._p2l_pid = torch.tensor(pid_list, dtype=torch.long, device=device)
        graphs._p2l_lid = torch.tensor(lid_list, dtype=torch.long, device=device)
        graphs._p2l_key = tuple(int(x) for x in leaf_raw_ids)

    p2l_pid = graphs._p2l_pid
    p2l_lid = graphs._p2l_lid
    L = len(leaf_raw_ids)

    positive_pair_pid, positive_pair_lid, positive_leaf_mask = build_node_leaf_positive_index(
        graphs.paper2leaves,
        leaf_raw_ids,
        num_nodes=N,
        device=device,
    )
    positive_leaf_count = positive_leaf_mask.sum(dim=1)
    print(
        f"[Joint] Ranking positives: assignments={positive_pair_pid.numel()}, "
        f"multi-leaf nodes={int((positive_leaf_count > 1).sum().item())}"
    )

    def _sample_uniform_negative_leaves(node_ids: torch.Tensor, num_neg: int) -> torch.Tensor:

        batch_size = int(node_ids.numel())
        if batch_size == 0:
            return torch.empty((0, num_neg), dtype=torch.long, device=device)

        valid_count = L - positive_leaf_count[node_ids]
        if bool((valid_count <= 0).any().item()):
            bad_nodes = node_ids[valid_count <= 0][:10].tolist()
            raise RuntimeError(
                "Ranking requires at least one non-positive taxonomy leaf per node; "
                f"invalid nodes={bad_nodes}"
            )

        neg = torch.randint(0, L, (batch_size, num_neg), device=device)
        invalid = positive_leaf_mask[node_ids].gather(1, neg)
        attempts = 0
        while invalid.any() and attempts < 32:
            neg[invalid] = torch.randint(
                0, L, (int(invalid.sum().item()),), device=device
            )
            invalid = positive_leaf_mask[node_ids].gather(1, neg)
            attempts += 1

        if invalid.any():

            bad_rows = torch.nonzero(invalid.any(dim=1), as_tuple=False).view(-1)
            for row in bad_rows.tolist():
                valid = torch.nonzero(
                    ~positive_leaf_mask[node_ids[row]], as_tuple=False
                ).view(-1)
                slots = torch.nonzero(invalid[row], as_tuple=False).view(-1)
                neg[row, slots] = valid[
                    torch.arange(slots.numel(), device=device) % valid.numel()
                ]
        return neg

    def _sample_ranking_negatives(
        node_ids: torch.Tensor,
        node_repr: torch.Tensor,
        leaf_repr_in: torch.Tensor,
        num_neg: int,
    ) -> torch.Tensor:
        uniform_neg = _sample_uniform_negative_leaves(node_ids, num_neg)
        if not bool(getattr(args, "rank_hard_neg", False)):
            return uniform_neg
        if int(getattr(args, "rank_hard_topk", 0)) <= 0:
            return uniform_neg

        candidate_k = min(
            L, max(num_neg, int(getattr(args, "rank_hard_topk", num_neg)))
        )
        with torch.no_grad():
            similarity = node_repr @ leaf_repr_in.t()
            similarity = similarity.masked_fill(positive_leaf_mask[node_ids], -torch.inf)
            hard_values, hard_ids = torch.topk(
                similarity, k=candidate_k, dim=1, largest=True
            )
            hard_valid = torch.isfinite(hard_values)

        hard_neg = uniform_neg.clone()
        for col in range(num_neg):
            source_col = col % candidate_k
            use_hard = hard_valid[:, source_col]
            hard_neg[use_hard, col] = hard_ids[use_hard, source_col]

        mix = min(max(float(getattr(args, "rank_hard_mix", 1.0)), 0.0), 1.0)
        if mix >= 1.0:
            return hard_neg
        if mix <= 0.0:
            return uniform_neg
        choose_hard = torch.rand((node_ids.numel(), num_neg), device=device) < mix
        return torch.where(choose_hard, hard_neg, uniform_neg)

    def _sample_train_dynamic_mask(epoch: int):

        if not bool(args.train_dynamic_mask):
            if hasattr(_sample_train_dynamic_mask, "_static_cache"):
                return _sample_train_dynamic_mask._static_cache

            ratio = float(args.train_mask_ratio) if float(args.train_mask_ratio) >= 0 else float(args.missing_ratio)
            ratio = max(0.0, min(1.0, ratio))

            rng = np.random.RandomState(int(args.seed) + 10007 * int(args.split_id) + 99991)
            cand = train_idx.detach().cpu().numpy().astype(np.int64)

            if args.missing_mode == "node":
                miss = torch.zeros((N,), dtype=torch.bool, device=device)
                if ratio > 0 and cand.size > 0:
                    miss[cand] = torch.from_numpy(rng.rand(int(cand.size)) < ratio).to(device=device)
                _sample_train_dynamic_mask._static_cache = (miss, None)
                return miss, None
            else:
                miss_np = np.zeros((N, d_attr), dtype=np.bool_)
                if ratio > 0 and cand.size > 0:
                    miss_np[cand] = (rng.rand(int(cand.size), d_attr) < ratio)
                miss_entry = torch.from_numpy(miss_np).to(device=device, dtype=torch.bool)
                miss_node = miss_entry.any(dim=1)
                _sample_train_dynamic_mask._static_cache = (miss_node, miss_entry)
                return miss_node, miss_entry


        ratio = float(args.train_mask_ratio) if float(args.train_mask_ratio) >= 0 else float(args.missing_ratio)
        if args.train_mask_warmup_epochs and args.train_mask_warmup_epochs > 0:
            ratio = ratio * min(1.0, float(epoch) / float(args.train_mask_warmup_epochs))
        ratio = max(0.0, min(1.0, ratio))

        rng = np.random.RandomState(int(args.seed) + 10007 * int(args.split_id) + int(epoch))
        cand = train_idx.detach().cpu().numpy().astype(np.int64)

        if args.missing_mode == "node":
            miss = torch.zeros((N,), dtype=torch.bool, device=device)
            if ratio > 0 and cand.size > 0:
                miss[cand] = torch.from_numpy(rng.rand(int(cand.size)) < ratio).to(device=device)
            return miss, None
        else:
            miss_np = np.zeros((N, d_attr), dtype=np.bool_)
            if ratio > 0 and cand.size > 0:
                miss_np[cand] = (rng.rand(int(cand.size), d_attr) < ratio)
            miss_entry = torch.from_numpy(miss_np).to(device=device, dtype=torch.bool)
            miss_node = miss_entry.any(dim=1)
            return miss_node, miss_entry

    def _compute_mu_attr_masked(
        paper_x: torch.Tensor,
        paper_filter_mask: torch.Tensor,
        missing_mask_train: torch.Tensor | None,
        missing_entry_mask_train: torch.Tensor | None,
    ) -> torch.Tensor:
        pf = paper_filter_mask.to(device=device, dtype=torch.bool)
        keep = pf[p2l_pid]

        if args.missing_mode == "node":
            if missing_mask_train is not None:
                keep = keep & (~missing_mask_train[p2l_pid])
            sum_x = torch.zeros((L, d_attr), device=device, dtype=paper_x.dtype)
            cnt = torch.zeros((L, 1), device=device, dtype=paper_x.dtype)
            if keep.any():
                pid_sel = p2l_pid[keep]
                lid_sel = p2l_lid[keep]
                sum_x.index_add_(0, lid_sel, paper_x[pid_sel])
                cnt.index_add_(0, lid_sel, torch.ones((lid_sel.numel(), 1), device=device, dtype=paper_x.dtype))

            kept_papers = pf
            if missing_mask_train is not None:
                kept_papers = kept_papers & (~missing_mask_train)
            if kept_papers.any():
                gmean = paper_x[kept_papers].mean(dim=0)
            else:
                gmean = paper_x.mean(dim=0)

            mu = sum_x / cnt.clamp(min=1.0)
            empty = (cnt.squeeze(1) == 0)
            if empty.any():
                mu[empty] = gmean
            return mu

        sum_x = torch.zeros((L, d_attr), device=device, dtype=paper_x.dtype)
        cnt = torch.zeros((L, d_attr), device=device, dtype=paper_x.dtype)

        if missing_entry_mask_train is None:
            w = keep.to(paper_x.dtype).unsqueeze(1)
            sum_x.index_add_(0, p2l_lid, paper_x[p2l_pid] * w)
            cnt.index_add_(0, p2l_lid, w.expand(-1, d_attr))
            if pf.any():
                gmean = paper_x[pf].mean(dim=0)
            else:
                gmean = paper_x.mean(dim=0)
            mu = sum_x / cnt.clamp(min=1.0)
            mu = torch.where(cnt > 0, mu, gmean.unsqueeze(0))
            return mu


        complete_train_node = ~missing_entry_mask_train.bool().any(dim=1)
        keep = keep & complete_train_node[p2l_pid]
        w = keep.to(paper_x.dtype).unsqueeze(1)
        sum_x.index_add_(0, p2l_lid, paper_x[p2l_pid] * w)
        cnt.index_add_(0, p2l_lid, w.expand(-1, d_attr))

        kept_papers = pf & complete_train_node
        if kept_papers.any():
            gmean = paper_x[kept_papers].mean(dim=0)
        else:
            gmean = paper_x[pf].mean(dim=0) if pf.any() else paper_x.mean(dim=0)

        mu = torch.where(cnt > 0, sum_x / cnt.clamp(min=1.0), gmean.unsqueeze(0))
        return mu


    mu_attr = None

    selection_metric = str(args.selection_metric).lower()
    if selection_metric == "auto":
        selection_metric = "macro_f1" if task_type == "multilabel" else "accuracy"
    print(f"[Joint] Single-checkpoint selection metric: validation {selection_metric}")

    best_selection_score = float("-inf")
    best_checkpoint = None
    no_improve = 0
    last_eval_epoch = 0

    def _capture_model_state() -> Dict[str, Dict[str, torch.Tensor]]:
        return {
            name: {
                key: value.detach().cpu().clone()
                for key, value in module.state_dict().items()
            }
            for name, module in model_modules.items()
        }

    def _restore_model_state(state: Dict[str, Dict[str, torch.Tensor]]) -> None:
        missing_names = set(model_modules) - set(state)
        extra_names = set(state) - set(model_modules)
        if missing_names or extra_names:
            raise RuntimeError(
                "Checkpoint/module registry mismatch: "
                f"missing={sorted(missing_names)}, extra={sorted(extra_names)}"
            )
        for name, module in model_modules.items():
            module.load_state_dict(state[name], strict=True)

    def _set_requires_grad(m, flag: bool):
        if m is None:
            return
        for p in m.parameters():
            p.requires_grad = bool(flag)

    def _set_module_mode(m, training: bool):
        if m is None:
            return
        if training:
            m.train()
        else:
            m.eval()

    _struct_frozen = False

    def _set_path_enc_mode(training: bool):
        if args.cache_leaf_repr:
            path_enc.eval()
        else:
            _set_module_mode(path_enc, training)

    def _maybe_freeze_struct(epoch: int):
        nonlocal _struct_frozen
        if bool(args.disable_wl_gcn_struct):
            return
        freeze = (int(epoch) <= int(args.struct_freeze_epochs))
        if freeze != _struct_frozen:
            _set_requires_grad(wl_struct_enc, not freeze)
            _set_requires_grad(struct_enc, not freeze)
            _set_module_mode(wl_struct_enc, not freeze)
            _set_module_mode(struct_enc, not freeze)
            _struct_frozen = freeze

    def _set_all_eval() -> None:
        for module in model_modules.values():
            module.eval()
        _set_path_enc_mode(training=False)

    @torch.no_grad()
    def _evaluate_current_model(
        tau_val: float,
        energy_tau_val: float,
        *,
        include_test: bool,
    ):

        _set_all_eval()

        x_eval = x_full.clone()
        if missing_entry_mask is None:
            x_eval[missing_mask] = 0.0
        else:
            x_eval[missing_entry_mask] = 0.0

        leaf_repr_eval = (
            leaf_repr_cached
            if args.cache_leaf_repr
            else encode_all_leaf_paths(graphs, path_enc, device=device)[1]
        )


        proto_filter_eval = train_bool & graphs.paper_has_taxo_original
        if missing_entry_mask is None:
            eval_missing_train_node = missing_mask & train_bool
            eval_missing_train_entry = None
        else:
            eval_missing_train_node = missing_entry_mask.any(dim=1) & train_bool
            eval_missing_train_entry = missing_entry_mask & train_bool.unsqueeze(1)
        mu_attr_eval = _compute_mu_attr_masked(
            x_full,
            proto_filter_eval,
            missing_mask_train=eval_missing_train_node,
            missing_entry_mask_train=eval_missing_train_entry,
        )

        paper2leaves_visible_eval = _build_visible_paper2leaves(
            missing_mask_node=missing_mask,
            missing_entry_mask_in=missing_entry_mask,
        )
        matcher_paper2leaves_eval = (
            paper2leaves_visible_eval
            if bool(getattr(args, "matcher_use_candidate_mask", True))
            else None
        )

        z_eval = None
        for _ in range(args.refine_steps):
            z_attr_e = paper_enc(x_eval, edge_index)
            if missing_entry_mask is None:
                miss_strength_e = missing_mask.float().unsqueeze(1)
            else:
                miss_strength_e = missing_entry_mask.float().mean(dim=1, keepdim=True)

            struct_z_e = None
            if use_wl_gcn_struct:
                struct_x_e = wl_struct_enc(wl_colors)
                struct_z_e = struct_enc(struct_x_e, edge_index)

            struct_alpha_eff_e = _resolve_effective_struct_alpha(
                args, struct_alpha_cur, use_eval_override=True
            )
            z_base_e = z_attr_e
            if (
                bool(getattr(args, "struct_prefuse", False))
                and struct_z_e is not None
                and struct2z is not None
            ):
                alpha_prefuse_e = (
                    struct_alpha_eff_e
                    * float(getattr(args, "struct_prefuse_scale", 0.5))
                )
                struct_prefuse_e = (
                    struct_z_e.detach()
                    if bool(args.struct_query_detach)
                    else struct_z_e
                )
                z_base_e = z_attr_e + (
                    alpha_prefuse_e * miss_strength_e
                ) * struct2z(struct_prefuse_e)

            struct_bias_e = None
            if args.use_struct_bias:
                struct_bias_e = struct_bias_default(
                    graphs=graphs,
                    z=z_base_e,
                    leaf_repr=leaf_repr_eval,
                    leaf_raw_ids=leaf_raw_ids,
                    paper2leaves=paper2leaves_visible_eval,
                )

            z_struct_q_e = _make_struct_query(
                z_base_e, struct_z_e, struct_query_beta_cur
            )
            z_struct_e, _, struct_path_probs_e = matcher_struct(
                paper_z=z_struct_q_e,
                leaf_repr=leaf_repr_eval,
                leaf_raw_ids=leaf_raw_ids,
                paper2leaves=matcher_paper2leaves_eval,
                struct_bias=struct_bias_e,
                tau=tau_val,
            )
            struct_scale_e = struct_alpha_eff_e * float(
                getattr(args, "struct_post_scale", 1.0)
            )
            z_struct_e = z_struct_e * (struct_scale_e * miss_strength_e)

            z_sem_query_e = _make_semantic_query(
                z_retrieval=z_attr_e,
                z_base_query=z_base_e + z_struct_e,
                struct_z=struct_z_e,
                miss_strength=miss_strength_e,
                missing_mask_node=missing_mask,
                missing_entry_mask_in=missing_entry_mask,
            )
            struct_path_prior_e = _make_structural_path_prior(
                struct_path_probs_e
            )
            z_sem_e, _, _ = matcher_sem(
                paper_z=z_sem_query_e,
                leaf_repr=leaf_repr_eval,
                leaf_raw_ids=leaf_raw_ids,
                paper2leaves=matcher_paper2leaves_eval,
                struct_bias=struct_path_prior_e,
                tau=tau_val,
            )

            if fuse_gate is not None:
                gate_e = fuse_gate(
                    z_base_e, z_struct_q_e, z_struct_e, z_sem_e
                )
                if not getattr(args, "disable_gate_missing_only", False):
                    gate_e = gate_e * miss_strength_e
                z_mix_e = gate_e * z_struct_e + (1.0 - gate_e) * z_sem_e
                z_diff_e = z_struct_e - z_sem_e
                z_fused_e = z_base_e + attn_fuse(
                    torch.cat(
                        [z_base_e, z_struct_q_e, z_mix_e, z_diff_e], dim=-1
                    )
                )
            else:
                z_fused_e = z_base_e + attn_fuse(
                    torch.cat(
                        [z_base_e, z_struct_q_e, z_struct_e, z_sem_e], dim=-1
                    )
                )
            z_eval = refine_gcn(z_fused_e, edge_index)

            struct_bias_energy_e = None
            if bool(args.energy_use_struct_bias) and struct_bias_e is not None:
                if args.struct_bias_topk and int(args.struct_bias_topk) > 0:
                    topk = min(int(args.struct_bias_topk), int(struct_bias_e.size(1)))
                    sb_val_e, sb_idx_e = torch.topk(
                        struct_bias_e, k=topk, dim=1, largest=True
                    )
                    struct_bias_energy_e = (sb_idx_e, sb_val_e)
                else:
                    struct_bias_energy_e = struct_bias_e

            bank_scope = str(getattr(args, "wl_neighbor_bank_scope", "train"))
            if missing_entry_mask is None:
                visible_nodes_e = ~missing_mask
                donor_node_mask_e = (
                    visible_nodes_e
                    if bank_scope == "all_observed"
                    else train_bool & visible_nodes_e
                )
                donor_observed_entries_e = None
            else:
                observed_entries_e = ~missing_entry_mask
                if bank_scope == "train":
                    observed_entries_e = observed_entries_e & train_bool.unsqueeze(1)
                donor_node_mask_e = observed_entries_e.any(dim=1)
                donor_observed_entries_e = observed_entries_e

            if (
                not bool(getattr(args, "use_wl_neighbor_imputer", True))
                or struct_z_e is None
            ):
                donor_node_mask_e = torch.zeros(
                    (N,), dtype=torch.bool, device=device
                )
                donor_observed_entries_e = None

            latent_eval_out = latent_energy_model(
                h_ref=z_eval,
                h_struct=struct_z_e,
                leaf_repr=leaf_repr_eval,
                leaf_raw_ids=leaf_raw_ids,
                mu_attr=mu_attr_eval,
                paper_x=x_full,
                query_mask=missing_mask,
                missing_strength=miss_strength_e,
                paper2leaves=paper2leaves_visible_eval,
                use_taxonomy_candidate_mask=args.energy_use_candidate_mask,
                semantic_topk=args.latent_semantic_topk,
                donor_node_mask=donor_node_mask_e,
                donor_observed_entries=donor_observed_entries_e,
                wl_colors=wl_colors,
                wl_topk=args.latent_wl_topk,
                wl_exact_color_bonus=args.wl_neighbor_exact_color_bonus,
                struct_bias=struct_bias_energy_e,
                energy_tau=energy_tau_val,
                chunk_size=args.latent_energy_chunk_size,
                max_explanations=args.latent_max_explanations,
            )
            x_hat_eval = latent_eval_out.x_hat
            if missing_entry_mask is None:
                x_eval[missing_mask] = x_hat_eval[missing_mask]
            else:
                x_eval[missing_entry_mask] = x_hat_eval[missing_entry_mask]

        z_eval_final, _, _ = forward_representation(
            x_eval,
            leaf_repr_eval,
            tau_val,
            missing_mask_node=missing_mask,
            missing_entry_mask_in=missing_entry_mask,
            use_eval_struct_alpha=True,
        )
        logits_eval = clf(z_eval_final)

        train_acc, train_f1, _ = _evaluate_predictions(
            y, logits_eval, train_idx, task_type, args.multilabel_threshold
        )
        val_acc, val_f1, _ = _evaluate_predictions(
            y, logits_eval, val_idx, task_type, args.multilabel_threshold
        )
        result = {
            "logits": logits_eval,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "val_acc": val_acc,
            "val_f1": val_f1,
        }
        if include_test:
            test_acc, test_f1, _ = _evaluate_predictions(
                y, logits_eval, test_idx, task_type, args.multilabel_threshold
            )
            result["test_acc"] = test_acc
            result["test_f1"] = test_f1
        return result

    for epoch in range(1, args.epochs + 1):
        tau_cur = _anneal_value(epoch, args.tau, args.tau_final, args.tau_anneal_epochs, args.tau_schedule)
        energy_tau_cur = _anneal_value(epoch, args.energy_tau, args.energy_tau_final, args.tau_anneal_epochs,
                                       args.tau_schedule)

        if bool(args.disable_wl_gcn_struct):
            struct_alpha_cur = 0.0
            struct_query_beta_cur = 0.0
            sim_neighbor_scale_cur = 0.0
        else:
            _maybe_freeze_struct(epoch)
            w_a = 1.0
            if int(args.struct_alpha_warmup_epochs) > 0:
                w_a = min(1.0, float(epoch) / float(args.struct_alpha_warmup_epochs))
            struct_alpha_cur = float(args.struct_alpha_init) + (float(args.struct_alpha) - float(args.struct_alpha_init)) * w_a

            w_b = 1.0
            if int(args.struct_query_beta_warmup_epochs) > 0:
                w_b = min(1.0, float(epoch) / float(args.struct_query_beta_warmup_epochs))
            struct_query_beta_cur = float(args.struct_query_beta) * w_b


            sim_start = max(int(getattr(args, "sim_neighbor_start_epoch", 150)), 0)
            sim_warmup = max(int(getattr(args, "sim_neighbor_warmup_epochs", 200)), 0)
            sim_target = float(getattr(args, "sim_neighbor_scale", 0.20))
            if epoch <= sim_start:
                sim_neighbor_scale_cur = 0.0
            elif sim_warmup <= 0:
                sim_neighbor_scale_cur = sim_target
            else:
                sim_progress = min(1.0, float(epoch - sim_start) / float(sim_warmup))
                sim_neighbor_scale_cur = sim_target * sim_progress

        paper_enc.train()
        sem_head.train()
        latent_energy_model.train()
        matcher_struct.train()
        matcher_sem.train()
        if sim_neighbor_agg is not None:
            sim_neighbor_agg.train()
        attn_fuse.train()
        refine_gcn.train()
        clf.train()
        _set_path_enc_mode(training=True)
        if use_wl_gcn_struct:
            if _struct_frozen:
                wl_struct_enc.eval()
                struct_enc.eval()
            else:
                wl_struct_enc.train()
                struct_enc.train()

        optim.zero_grad()

        missing_mask_train, missing_entry_mask_train = _sample_train_dynamic_mask(epoch)

        if args.missing_mode == "node":
            missing_mask_in = (missing_mask_nontrain_fixed | missing_mask_train)
            missing_entry_in = None
        else:
            if missing_entry_mask_train is None:
                missing_entry_in = missing_entry_mask_nontrain_fixed
            else:
                missing_entry_in = (missing_entry_mask_nontrain_fixed | missing_entry_mask_train)
            missing_mask_in = missing_entry_in.any(dim=1)

        with torch.no_grad():
            proto_filter = train_bool & graphs.paper_has_taxo_original
            mu_new = _compute_mu_attr_masked(
                x_full, proto_filter,
                missing_mask_train=missing_mask_train,
                missing_entry_mask_train=missing_entry_mask_train,
            )


            use_safe_ema = bool(args.use_ema_proto) and (not bool(args.train_dynamic_mask))
            if use_safe_ema and mu_attr is not None:
                mu_attr = float(args.ema_beta) * mu_attr + (1.0 - float(args.ema_beta)) * mu_new
            else:
                mu_attr = mu_new

        paper2leaves_visible_train = _build_visible_paper2leaves(
            missing_mask_node=missing_mask_in,
            missing_entry_mask_in=missing_entry_in,
        )
        matcher_paper2leaves_train = (
            paper2leaves_visible_train
            if bool(getattr(args, "matcher_use_candidate_mask", True))
            else None
        )

        x_cur = x_full.clone()
        if missing_entry_in is None:
            x_cur[missing_mask_in] = 0.0
        else:
            x_cur[missing_entry_in] = 0.0

        leaf_repr = leaf_repr_cached if args.cache_leaf_repr else encode_all_leaf_paths(graphs, path_enc, device=device)[1]

        last_z = None
        last_x_hat = None
        latent_energy_losses = []
        latent_entropy_values = []
        latent_rho_sem_values = []
        latent_rho_wl_values = []

        if args.missing_mode == "node":
            energy_supervision_mask = (
                missing_mask_train & train_bool
            ).unsqueeze(1).expand(N, d_attr)
        else:
            if missing_entry_mask_train is None:
                energy_supervision_mask = torch.zeros((N, d_attr), dtype=torch.bool, device=device)
            else:
                energy_supervision_mask = missing_entry_mask_train & train_bool.unsqueeze(1)

        for step in range(args.refine_steps):
            z_attr = paper_enc(x_cur, edge_index)


            if missing_entry_in is None:
                miss_strength = missing_mask_in.float().unsqueeze(1)
            else:
                miss_strength = missing_entry_in.float().mean(dim=1, keepdim=True)

            struct_z = None
            if use_wl_gcn_struct:
                struct_x = wl_struct_enc(wl_colors)
                struct_z = struct_enc(struct_x, edge_index)

            struct_alpha_eff = _resolve_effective_struct_alpha(args, struct_alpha_cur, use_eval_override=False)


            z_base = z_attr
            if bool(getattr(args, "struct_prefuse", False)) and (struct_z is not None) and (struct2z is not None):
                prefuse_scale = float(getattr(args, "struct_prefuse_scale", 0.5))
                alpha_prefuse = struct_alpha_eff * prefuse_scale
                s = struct_z.detach() if bool(args.struct_query_detach) else struct_z
                s = struct2z(s)
                z_base = z_attr + (alpha_prefuse * miss_strength) * s

            struct_bias = None
            if args.use_struct_bias:
                struct_bias = struct_bias_default(
                    graphs=graphs,
                    z=z_base,
                    leaf_repr=leaf_repr,
                    leaf_raw_ids=leaf_raw_ids,
                    paper2leaves=paper2leaves_visible_train,
                )

            z_struct_query = _make_struct_query(z_base, struct_z, struct_query_beta_cur)

            z_struct_out, _, struct_path_probs = matcher_struct(
                paper_z=z_struct_query,
                leaf_repr=leaf_repr,
                leaf_raw_ids=leaf_raw_ids,
                paper2leaves=matcher_paper2leaves_train,
                struct_bias=struct_bias,
                tau=tau_cur,
            )

            if float(args.struct_dropout) > 0:
                z_struct_out = F.dropout(z_struct_out, p=float(args.struct_dropout), training=matcher_struct.training)

            struct_scale = struct_alpha_eff * float(getattr(args, "struct_post_scale", 1.0))
            z_struct_out = z_struct_out * (struct_scale * miss_strength)
            if getattr(args, "struct_fuse_detach", False):
                z_struct_out = z_struct_out.detach()

            z_sem_in = _make_semantic_query(
                z_retrieval=z_attr,
                z_base_query=z_base + z_struct_out,
                struct_z=struct_z,
                miss_strength=miss_strength,
                missing_mask_node=missing_mask_in,
                missing_entry_mask_in=missing_entry_in,
            )
            struct_path_prior = _make_structural_path_prior(struct_path_probs)
            z_sem_out, _, _ = matcher_sem(
                paper_z=z_sem_in,
                leaf_repr=leaf_repr,
                leaf_raw_ids=leaf_raw_ids,
                paper2leaves=matcher_paper2leaves_train,
                struct_bias=struct_path_prior,
                tau=tau_cur,
            )

            if fuse_gate is not None:
                g = fuse_gate(z_base, z_struct_query, z_struct_out, z_sem_out)
                if not getattr(args, "disable_gate_missing_only", False):
                    g = g * miss_strength
                z_mix = g * z_struct_out + (1.0 - g) * z_sem_out
                z_diff = z_struct_out - z_sem_out
                z_fused = z_base + attn_fuse(torch.cat([z_base, z_struct_query, z_mix, z_diff], dim=-1))
            else:
                z_fused = z_base + attn_fuse(torch.cat([z_base, z_struct_query, z_struct_out, z_sem_out], dim=-1))
            z_refined = refine_gcn(z_fused, edge_index)

            struct_bias_energy = None
            if bool(args.energy_use_struct_bias) and (struct_bias is not None):
                if args.struct_bias_topk and int(args.struct_bias_topk) > 0:
                    Ksb = min(int(args.struct_bias_topk), int(struct_bias.size(1)))
                    sb_val, sb_idx = torch.topk(struct_bias, k=Ksb, dim=1, largest=True)
                    struct_bias_energy = (sb_idx, sb_val)
                else:
                    struct_bias_energy = struct_bias


            bank_scope = str(getattr(args, "wl_neighbor_bank_scope", "train"))
            if missing_entry_in is None:
                visible_nodes = ~missing_mask_in
                donor_node_mask = visible_nodes if bank_scope == "all_observed" else (train_bool & visible_nodes)
                donor_observed_entries = None
            else:
                observed_entries = ~missing_entry_in
                if bank_scope == "train":
                    observed_entries = observed_entries & train_bool.unsqueeze(1)
                donor_node_mask = observed_entries.any(dim=1)
                donor_observed_entries = observed_entries

            if not bool(getattr(args, "use_wl_neighbor_imputer", True)) or struct_z is None:
                donor_node_mask = torch.zeros((N,), dtype=torch.bool, device=device)
                donor_observed_entries = None

            is_final_refinement = (step == args.refine_steps - 1)
            latent_kwargs = dict(
                h_ref=z_refined,
                h_struct=struct_z,
                leaf_repr=leaf_repr,
                leaf_raw_ids=leaf_raw_ids,
                mu_attr=mu_attr,
                paper_x=x_full,
                query_mask=missing_mask_in,
                missing_strength=miss_strength,
                paper2leaves=paper2leaves_visible_train,
                use_taxonomy_candidate_mask=args.energy_use_candidate_mask,
                semantic_topk=args.latent_semantic_topk,
                donor_node_mask=donor_node_mask,
                donor_observed_entries=donor_observed_entries,
                wl_colors=wl_colors,
                wl_topk=args.latent_wl_topk,
                wl_exact_color_bonus=args.wl_neighbor_exact_color_bonus,
                struct_bias=struct_bias_energy,
                energy_tau=energy_tau_cur,
                chunk_size=args.latent_energy_chunk_size,
                max_explanations=args.latent_max_explanations,
                target_x=(
                    x_full
                    if is_final_refinement and args.lambda_energy_dist > 0
                    else None
                ),
                supervision_mask=(
                    energy_supervision_mask
                    if is_final_refinement and args.lambda_energy_dist > 0
                    else None
                ),
                target_distribution_tau=args.energy_target_tau,
            )


            if (not is_final_refinement) and args.latent_intermediate_no_grad:
                with torch.no_grad():
                    latent_out = latent_energy_model(**latent_kwargs)
            else:
                latent_out = latent_energy_model(**latent_kwargs)

            x_hat = latent_out.x_hat
            if is_final_refinement:
                latent_energy_losses.append(latent_out.energy_distribution_loss)
                latent_entropy_values.append(latent_out.mean_entropy.detach())
                latent_rho_sem_values.append(latent_out.mean_semantic_reliability.detach())
                latent_rho_wl_values.append(latent_out.mean_wl_reliability.detach())

            last_z = z_refined
            last_x_hat = x_hat

            x_upd = x_hat.detach() if (step < args.refine_steps - 1) else x_hat
            if missing_entry_in is None:
                m2d = missing_mask_in.unsqueeze(1).expand_as(x_cur)
            else:
                m2d = missing_entry_in
            x_cur = torch.where(m2d, x_upd, x_cur)

        z_train_final, _, struct_z_train_final = forward_representation(
            x_cur, leaf_repr, tau_cur,
            missing_mask_node=missing_mask_in,
            missing_entry_mask_in=missing_entry_in,
            use_eval_struct_alpha=False,
        )
        last_z = z_train_final
        logits = clf(z_train_final)

        attr_loss_raw = torch.zeros([], device=device)
        if args.lambda_attr > 0:
            if args.missing_mode == "node":
                miss_train_nodes = (missing_mask_train & train_bool)
                if miss_train_nodes.any():
                    attr_loss_raw = F.mse_loss(last_x_hat[miss_train_nodes], x_full[miss_train_nodes])
            else:
                if missing_entry_mask_train is not None:
                    m2d = missing_entry_mask_train & train_bool.unsqueeze(1)
                    if m2d.any():
                        attr_loss_raw = F.mse_loss(last_x_hat[m2d], x_full[m2d])

        if getattr(args, "attr_loss_normalize", True):
            attr_loss = attr_loss_raw / feat_var_train
        else:
            attr_loss = attr_loss_raw

        if args.lambda_struct > 0:
            struct_loss = wl_struct_energy(
                z=last_z,
                edge_index=edge_index,
                wl_colors=wl_colors,
                margin=args.wl_margin,
                lambda_pos=args.wl_lambda_pos,
                lambda_neg=args.wl_lambda_neg,
            )
        else:
            struct_loss = torch.zeros([], device=device)

        if task_type == "multilabel":
            cls_loss = F.binary_cross_entropy_with_logits(logits[train_idx], y[train_idx].float())
        else:
            cls_loss = F.cross_entropy(logits[train_idx], y[train_idx])


        if args.lambda_rank > 0:
            if missing_entry_mask_train is None:
                rank_visible = ~missing_mask_train.bool()
            else:
                rank_visible = ~missing_entry_mask_train.bool().any(dim=1)

            eligible_nodes = (
                train_bool
                & rank_visible
                & (positive_leaf_count > 0)
                & (positive_leaf_count < L)
            )
            rank_nodes = torch.nonzero(eligible_nodes, as_tuple=False).view(-1)
            if (
                args.rank_max_nodes
                and int(args.rank_max_nodes) > 0
                and rank_nodes.numel() > int(args.rank_max_nodes)
            ):
                perm = torch.randperm(rank_nodes.numel(), device=device)[
                    : int(args.rank_max_nodes)
                ]
                rank_nodes = rank_nodes[perm]

            selected_node_mask = torch.zeros((N,), dtype=torch.bool, device=device)
            selected_node_mask[rank_nodes] = True
            pair_keep = selected_node_mask[positive_pair_pid]
            rank_pair_nodes = positive_pair_pid[pair_keep]
            rank_pos_lid = positive_pair_lid[pair_keep]

            if rank_pair_nodes.numel() > 0:
                pair_count = rank_pair_nodes.numel()
                num_neg = max(1, int(args.rank_num_neg))
                h_pos = last_z[rank_pair_nodes]
                neg_lid = _sample_ranking_negatives(
                    node_ids=rank_pair_nodes,
                    node_repr=h_pos.detach(),
                    leaf_repr_in=leaf_repr.detach(),
                    num_neg=num_neg,
                )

                r_pos = leaf_repr[rank_pos_lid]
                use_total_rank_energy = (
                    bool(getattr(args, "rank_use_total_energy", True))
                    and struct_energy_head is not None
                    and struct_z_train_final is not None
                    and float(getattr(args, "energy_lambda_struct", 0.0)) != 0.0
                )
                if use_total_rank_energy:
                    E_pos, _, _ = compute_path_energy(
                        h_ref=h_pos,
                        leaf_repr=r_pos,
                        leaf_idx=rank_pos_lid,
                        sem_head=sem_head,
                        struct_head=struct_energy_head,
                        h_struct=struct_z_train_final[rank_pair_nodes],
                        lambda_struct_energy=float(args.energy_lambda_struct),
                    )
                else:
                    E_pos = sem_head(h_pos, r_pos, rank_pos_lid)

                h_neg = h_pos.unsqueeze(1).expand(
                    pair_count, num_neg, -1
                ).reshape(pair_count * num_neg, -1)
                flat_neg_lid = neg_lid.reshape(-1)
                r_neg = leaf_repr[flat_neg_lid]
                if use_total_rank_energy:
                    h_struct_neg = struct_z_train_final[rank_pair_nodes].unsqueeze(1).expand(
                        pair_count, num_neg, -1
                    ).reshape(pair_count * num_neg, -1)
                    E_neg, _, _ = compute_path_energy(
                        h_ref=h_neg,
                        leaf_repr=r_neg,
                        leaf_idx=flat_neg_lid,
                        sem_head=sem_head,
                        struct_head=struct_energy_head,
                        h_struct=h_struct_neg,
                        lambda_struct_energy=float(args.energy_lambda_struct),
                    )
                    E_neg = E_neg.view(pair_count, num_neg)
                else:
                    E_neg = sem_head(h_neg, r_neg, flat_neg_lid).view(
                        pair_count, num_neg
                    )

                rank_loss = F.relu(
                    float(args.rank_margin) + E_pos.unsqueeze(1) - E_neg
                ).mean()
            else:
                rank_loss = torch.zeros([], device=device)
        else:
            rank_loss = torch.zeros([], device=device)

        if latent_energy_losses:
            energy_dist_loss = torch.stack(latent_energy_losses).mean()
            latent_entropy = torch.stack(latent_entropy_values).mean()
            latent_rho_sem = torch.stack(latent_rho_sem_values).mean()
            latent_rho_wl = torch.stack(latent_rho_wl_values).mean()
        else:
            energy_dist_loss = torch.zeros([], device=device)
            latent_entropy = torch.zeros([], device=device)
            latent_rho_sem = torch.zeros([], device=device)
            latent_rho_wl = torch.zeros([], device=device)

        total_loss = (
            cls_loss
            + args.lambda_attr * attr_loss
            + args.lambda_struct * struct_loss
            + args.lambda_rank * rank_loss
            + args.lambda_energy_dist * energy_dist_loss
        )

        if torch.isfinite(total_loss):
            total_loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(params, max_norm=args.grad_clip)
            optim.step()
            if scheduler is not None:
                scheduler.step()
        else:
            print(f"[Joint][Epoch {epoch:03d}] total_loss is NaN/Inf, skip step.")


        eval_every = max(1, int(args.eval_every))
        if epoch % eval_every != 0 and epoch != args.epochs:
            continue
        eval_result = _evaluate_current_model(
            tau_cur, energy_tau_cur, include_test=False
        )
        train_acc = eval_result["train_acc"]
        train_f1 = eval_result["train_f1"]
        val_acc = eval_result["val_acc"]
        val_f1 = eval_result["val_f1"]

        print(
            f"[Joint][Epoch {epoch:03d}] "
            f"Total={float(total_loss.detach()):.4f} | "
            f"Attr={float(attr_loss.detach()):.4f} "
            f"(raw={float(attr_loss_raw.detach()):.2e}) | "
            f"Struct={float(struct_loss.detach()):.4f} | "
            f"Rank={float(rank_loss.detach()):.4f} | "
            f"EDist={float(energy_dist_loss.detach()):.4f} | "
            f"H(z)={float(latent_entropy.detach()):.3f} "
            f"rho_sem/wl={float(latent_rho_sem.detach()):.3f}/"
            f"{float(latent_rho_wl.detach()):.3f} || "
            f"train_acc={train_acc * 100:.2f}% "
            f"val_acc={val_acc * 100:.2f}% || "
            f"train_f1={train_f1 * 100:.2f}% "
            f"val_f1={val_f1 * 100:.2f}%"
        )

        selection_score = val_acc if selection_metric == "accuracy" else val_f1
        epochs_since_last_eval = epoch - last_eval_epoch
        last_eval_epoch = epoch
        if selection_score > best_selection_score:
            best_selection_score = float(selection_score)
            best_checkpoint = {
                "epoch": int(epoch),
                "selection_metric": selection_metric,
                "selection_score": float(selection_score),
                "val_acc": float(val_acc),
                "val_f1": float(val_f1),
                "tau": float(tau_cur),
                "energy_tau": float(energy_tau_cur),
                "struct_alpha": float(struct_alpha_cur),
                "struct_query_beta": float(struct_query_beta_cur),
                "sim_neighbor_scale": float(sim_neighbor_scale_cur),
                "model_state": _capture_model_state(),
            }
            no_improve = 0
        else:
            no_improve += epochs_since_last_eval
            if args.patience > 0 and no_improve >= args.patience:
                print(
                    f"[Joint] Early stopping at epoch {epoch:03d} "
                    f"(patience={args.patience}, selected_by=val_{selection_metric})."
                )
                break

    if best_checkpoint is None:
        raise RuntimeError("Training ended without a valid validation checkpoint.")

    _restore_model_state(best_checkpoint["model_state"])
    tau_cur = float(best_checkpoint["tau"])
    energy_tau_cur = float(best_checkpoint["energy_tau"])
    struct_alpha_cur = float(best_checkpoint["struct_alpha"])
    struct_query_beta_cur = float(best_checkpoint["struct_query_beta"])
    sim_neighbor_scale_cur = float(best_checkpoint["sim_neighbor_scale"])


    final_result = _evaluate_current_model(
        tau_cur, energy_tau_cur, include_test=True
    )
    best_epoch = int(best_checkpoint["epoch"])
    print(
        f"[Joint] Restored epoch {best_epoch:03d} selected by "
        f"val_{selection_metric}={best_checkpoint['selection_score'] * 100:.2f}%."
    )
    print(
        f"[Joint] Final same-checkpoint results: "
        f"val_acc={final_result['val_acc'] * 100:.2f}%, "
        f"val_f1={final_result['val_f1'] * 100:.2f}%, "
        f"test_acc={final_result['test_acc'] * 100:.2f}%, "
        f"test_f1={final_result['test_f1'] * 100:.2f}%."
    )

    if bool(args.save_checkpoint):
        checkpoint_dir = os.path.join(
            args.checkpoint_outdir,
            f"{args.dataset}_mr{args.missing_ratio}_{args.missing_mode}",
        )
        _ensure_dir(checkpoint_dir)
        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"split{args.split_id}_seed{args.seed}_mseed{args.missing_seed}.pt",
        )
        torch.save(
            {
                **best_checkpoint,
                "args": vars(args),
                "final_metrics": {
                    key: float(value)
                    for key, value in final_result.items()
                    if key != "logits"
                },
            },
            checkpoint_path,
        )
        print(f"[Save] checkpoint -> {checkpoint_path}")

    if bool(args.save_logits):
        save_logits_payload(
            args=args,
            graphs=graphs,
            epoch=best_epoch,
            logits_eval=final_result["logits"],
            y=y,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            val_acc=final_result["val_acc"],
            test_acc=final_result["test_acc"],
            val_f1=final_result["val_f1"],
            test_f1=final_result["test_f1"],
            tag=f"best_val_{selection_metric}",
        )

    return {
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "selection_score": float(best_checkpoint["selection_score"]),
        "val_acc": float(final_result["val_acc"]),
        "val_f1": float(final_result["val_f1"]),
        "test_acc": float(final_result["test_acc"]),
        "test_f1": float(final_result["test_f1"]),
    }


def parse_args():
    p = argparse.ArgumentParser("Joint End2End Training (CLEAN)")

    dataset_choices = ["Aminer", "Patent", "PubMed", "Yelp"]
    p.add_argument("--dataset", type=str, default=None, choices=dataset_choices,
                   help="Single-dataset compatibility option.")
    p.add_argument("--datasets", nargs="+", choices=dataset_choices, default=None,
                   help="Run multiple datasets sequentially.")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--split_id", type=int, default=0,
                   help="Single-split compatibility option.")
    p.add_argument("--split_ids", nargs="+", type=int, default=None,
                   help="Run and aggregate multiple split ids, e.g. 0 1 ... 9.")
    p.add_argument("--seed", type=int, default=None,
                   help="Training seed. Defaults to the current split_id when omitted.")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="Optional training seeds for repeated runs; overrides split-matched seeds.")
    p.add_argument("--missing_seed", type=int, default=None,
                   help="Missing-mask seed. Defaults to the current split_id when omitted.")
    p.add_argument("--missing_seeds", nargs="+", type=int, default=None,
                   help="Optional missing-mask seeds for repeated runs; overrides split-matched seeds.")
    p.add_argument("--device", type=str, default="cuda:0",
                   help="auto, cpu, cuda, cuda:0, cuda:1, ...")
    p.add_argument("--save_results", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--result_outdir", type=str, default="results_e2e_simple_test")
    p.add_argument("--result_prefix", type=str, default="coem_e2e_simple_test")

    p.add_argument("--epochs", type=int, default=None,
                   help="Default is per dataset (PubMed/Patent: 1500, Aminer/Yelp: 900); CLI override allowed.")
    p.add_argument("--patience", type=int, default=None,
                   help="Default is per dataset (PubMed/Patent: 400, Aminer/Yelp: 200); CLI override allowed.")
    p.add_argument("--eval_every", type=int, default=1,
                   help="Run full validation every N epochs (default=1 preserves original selection).");


    p.add_argument("--selection_metric", type=str, default="accuracy", choices=["auto", "accuracy", "macro_f1"],
                   help="Validation metric for the single best checkpoint; auto uses Macro-F1 for multilabel and Accuracy otherwise.")
    p.add_argument("--save_checkpoint", action=argparse.BooleanOptionalAction, default=True,
                   help="Save the single validation-selected model checkpoint.")
    p.add_argument("--checkpoint_outdir", type=str, default="saved_checkpoints")
    p.add_argument("--save_logits", action=argparse.BooleanOptionalAction, default=True,
                   help="Save logits once, after restoring the best checkpoint and running the final test.")
    p.add_argument("--logits_outdir", type=str, default="saved_logits", help="Output directory for final logits .pt files.")


    p.add_argument("--missing_ratio", type=float, default=0.3)
    p.add_argument("--missing_mode", type=str, default="node", choices=["node", "entry"])
    p.add_argument("--missing_scope", type=str, default="all", choices=["all", "eval", "test"])

    p.add_argument("--train_dynamic_mask", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--train_mask_ratio", type=float, default=-1.0)
    p.add_argument("--train_mask_warmup_epochs", type=int, default=0)


    p.add_argument("--hidden_dim", type=int, default=192)
    p.add_argument("--z_dim", type=int, default=192)
    p.add_argument("--dropout", type=float, default=0.25)

    p.add_argument("--use_fuse_gate", action="store_true")
    p.add_argument("--gate_dropout", type=float, default=0.0)
    p.add_argument("--gate_bias_init", type=float, default=-2.5)
    p.add_argument("--disable_gate_missing_only", action="store_true")
    p.add_argument("--struct_alpha_eval", type=float, default=-1.0)
    p.add_argument("--struct_fuse_detach", action="store_true")


    p.add_argument("--path_layers", type=int, default=2)
    p.add_argument("--path_ffn_dim", type=int, default=384)
    p.add_argument("--path_dropout", type=float, default=0.1)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--cache_leaf_repr", action=argparse.BooleanOptionalAction, default=False)

    p.add_argument("--refine_steps", type=int, default=2)


    p.add_argument("--tau", type=float, default=0.8)
    p.add_argument("--energy_tau", type=float, default=0.3)
    p.add_argument("--tau_schedule", type=str, default="none", choices=["none", "linear", "cosine"])
    p.add_argument("--tau_final", type=float, default=0.55)
    p.add_argument("--energy_tau_final", type=float, default=0.3)
    p.add_argument("--tau_anneal_epochs", type=int, default=300)


    p.add_argument("--wl_iters", type=int, default=1)
    p.add_argument("--wl_multiscale", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--wl_include_initial_scale", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wl_scale_fusion", type=str, default="learnable", choices=["learnable", "mean"])
    p.add_argument("--wl_margin", type=float, default=0.8)
    p.add_argument("--wl_lambda_pos", type=float, default=0.1)
    p.add_argument("--wl_lambda_neg", type=float, default=1.0)

    p.add_argument("--struct_freeze_epochs", type=int, default=150)
    p.add_argument("--struct_alpha_init", type=float, default=0.0)
    p.add_argument("--struct_alpha_warmup_epochs", type=int, default=200)

    p.add_argument("--struct_query_mode", type=str, default="hybrid", choices=["attr", "struct", "hybrid"],
                   help="Hybrid preserves the original attribute-structure query and is the stable default.")
    p.add_argument("--struct_query_beta", type=float, default=0.30)
    p.add_argument("--struct_query_beta_warmup_epochs", type=int, default=200)
    p.add_argument("--struct_query_detach", action=argparse.BooleanOptionalAction, default=True)


    p.add_argument("--use_wl_constrained_similarity", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--sim_neighbor_candidate_topk", type=int, default=32,
                   help="Coarse candidates retrieved only by GNN representation similarity.")
    p.add_argument("--sim_neighbor_topk", type=int, default=8,
                   help="Final neighbors retained after WL reliability gating.")
    p.add_argument("--sim_neighbor_bank_scope", type=str, default="train",
                   choices=["train", "all_observed"],
                   help="Eligible donor nodes for similar-node semantic evidence.")
    p.add_argument("--sim_neighbor_min_observed_ratio", type=float, default=1.0,
                   help="Minimum observed-feature ratio required for a donor node.")
    p.add_argument("--sim_neighbor_sem_tau", type=float, default=0.35)
    p.add_argument("--sim_neighbor_wl_tau", type=float, default=0.25)
    p.add_argument("--sim_neighbor_wl_threshold", type=float, default=0.10)
    p.add_argument("--sim_neighbor_exact_color_bonus", type=float, default=0.10)
    p.add_argument("--sim_neighbor_scale", type=float, default=0.20,
                   help="Maximum residual scale after delayed warmup; the learned node-wise gate further attenuates it.")
    p.add_argument("--sim_neighbor_start_epoch", type=int, default=150,
                   help="Keep the new donor branch off before this epoch.")
    p.add_argument("--sim_neighbor_warmup_epochs", type=int, default=200,
                   help="Linearly warm the donor residual after sim_neighbor_start_epoch.")
    p.add_argument("--sim_neighbor_dropout", type=float, default=0.10)
    p.add_argument("--sim_neighbor_chunk_size", type=int, default=512)
    p.add_argument("--sim_neighbor_missing_only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sim_neighbor_use_confidence", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sim_neighbor_min_confidence", type=float, default=0.55,
                   help="Suppress donor evidence whose WL reliability is below this value.")
    p.add_argument("--sim_neighbor_detach_bank", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sim_neighbor_struct_detach", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--path_struct_prior_beta", type=float, default=0.0,
                   help="Optional extra WL path log-prior. Default 0 avoids double-counting structure already present in z_struct_out and structural energy.")
    p.add_argument("--path_struct_prior_detach", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--use_struct_bias", action="store_true")
    p.add_argument("--taxonomy_observed_scope", type=str, default="train", choices=["all", "train", "trainval"])
    p.add_argument(
        "--hide_missing_taxonomy_assignments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Hide ground-truth paper-to-leaf assignments for every feature-missing node, "
            "including artificially masked training nodes. Missing nodes then retrieve "
            "candidate paths only from the shared global taxonomy path set."
        ),
    )
    p.add_argument("--energy_use_candidate_mask", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--matcher_use_candidate_mask", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--energy_use_struct_bias", action="store_true")
    p.add_argument("--use_struct_energy_head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--energy_lambda_struct", type=float, default=0.2)
    p.add_argument("--rank_use_total_energy", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--struct_bias_topk", type=int, default=64)


    p.add_argument("--use_wl_neighbor_imputer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wl_neighbor_exact_color_bonus", type=float, default=0.20,
                   help="WL retrieval bonus for matching discrete structural roles.")
    p.add_argument("--wl_neighbor_bank_scope", type=str, default="train",
                   choices=["train", "all_observed"],
                   help="Eligible observed nodes used as WL attribute candidates.")

    p.add_argument("--latent_semantic_topk", type=int, default=16)
    p.add_argument("--latent_wl_topk", type=int, default=8)
    p.add_argument("--latent_energy_hidden_dim", type=int, default=192)
    p.add_argument("--latent_reliability_hidden_dim", type=int, default=128)
    p.add_argument("--latent_gate_hidden_dim", type=int, default=192)
    p.add_argument("--latent_energy_dropout", type=float, default=0.10)
    p.add_argument("--latent_single_evidence_penalty", type=float, default=0.0)
    p.add_argument("--latent_standardize_expert_energies", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--latent_include_single_evidence", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--latent_detach_donor_bank", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--latent_activation_checkpoint", action=argparse.BooleanOptionalAction, default=False,
                   help="Recompute wide latent-energy MLP features during backward to reduce CUDA memory.")
    p.add_argument("--latent_intermediate_no_grad", action=argparse.BooleanOptionalAction, default=False,
                   help="Run non-final refinement imputation without autograd; disabled by the default experiment configuration.")
    p.add_argument("--latent_max_explanations", type=int, default=32,
                   help="Maximum retained taxonomy-path/WL-donor explanation pairs per missing node; <=0 keeps all pairs.")
    p.add_argument("--latent_energy_chunk_size", type=int, default=64,
                   help="Number of missing nodes processed per latent-energy chunk.")
    p.add_argument("--latent_prefetch_candidates", action=argparse.BooleanOptionalAction, default=False,
                   help="Prefetch semantic and WL donor top-k for all missing nodes, keeping energy computation chunked. CUDA may require more peak memory.")
    p.add_argument("--fast_tf32", action=argparse.BooleanOptionalAction, default=False,
                   help="Use TF32 tensor-core math on CUDA for faster matmul; floating-point rounding can change numerical results.")
    p.add_argument("--lambda_energy_dist", type=float, default=0.0)
    p.add_argument("--energy_target_tau", type=float, default=0.20)

    p.add_argument("--use_ema_proto", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema_beta", type=float, default=0.9)

    p.add_argument("--lambda_rank", type=float, default=0.04)
    p.add_argument("--rank_margin", type=float, default=0.2)
    p.add_argument("--rank_num_neg", type=int, default=5)
    p.add_argument("--rank_max_nodes", type=int, default=2048)
    p.add_argument("--rank_hard_neg", action="store_true")
    p.add_argument("--rank_hard_topk", type=int, default=64)
    p.add_argument("--rank_hard_mix", type=float, default=1.0)

    p.add_argument("--lambda_attr", type=float, default=0.20)
    p.add_argument("--lambda_struct", type=float, default=3e-4)
    p.add_argument("--attr_loss_normalize", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--sem_mu_dim", type=int, default=64)

    p.add_argument("--cls_hidden", type=int, default=256)
    p.add_argument("--multilabel_threshold", type=float, default=0.5)
    p.add_argument("--cls_dropout", type=float, default=0.35)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=2e-4)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adam", "adamw"])
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine"])
    p.add_argument("--warmup_epochs", type=int, default=30)

    p.add_argument("--disable_wl_gcn_struct", action="store_true")
    p.add_argument("--struct_alpha", type=float, default=0.03)
    p.add_argument("--struct_prefuse", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--struct_prefuse_scale", type=float, default=0.5)
    p.add_argument("--struct_post_scale", type=float, default=1.0)
    p.add_argument("--struct_dropout", type=float, default=0.30)

    return p.parse_args()

def _resolve_device(device_arg: str) -> torch.device:
    requested = str(device_arg).strip().lower()
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device '{device_arg}' was requested, but CUDA is unavailable."
        )
    device = torch.device(requested)
    if device.type == "cuda" and device.index is not None:
        count = torch.cuda.device_count()
        if device.index < 0 or device.index >= count:
            raise ValueError(
                f"Invalid CUDA index {device.index}; available device count={count}."
            )
    return device


def _write_result_tables(run_results, args) -> None:
    if not run_results or not bool(args.save_results):
        return
    _ensure_dir(args.result_outdir)
    run_path = os.path.join(args.result_outdir, f"{args.result_prefix}_runs.csv")
    summary_path = os.path.join(
        args.result_outdir, f"{args.result_prefix}_summary.csv"
    )

    run_fields = [
        "dataset",
        "split_id",
        "seed",
        "missing_seed",
        "best_epoch",
        "selection_metric",
        "selection_score",
        "val_acc",
        "val_f1",
        "test_acc",
        "test_f1",
    ]
    with open(run_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=run_fields)
        writer.writeheader()
        for row in run_results:
            writer.writerow({field: row[field] for field in run_fields})

    summary_rows = []
    datasets = sorted({row["dataset"] for row in run_results})
    for dataset in datasets:
        rows = [row for row in run_results if row["dataset"] == dataset]
        summary = {"dataset": dataset, "num_runs": len(rows)}
        for metric in ["val_acc", "val_f1", "test_acc", "test_f1"]:
            values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(
                values.std(ddof=1) if values.size > 1 else 0.0
            )
        summary_rows.append(summary)

    summary_fields = [
        "dataset",
        "num_runs",
        "val_acc_mean",
        "val_acc_std",
        "val_f1_mean",
        "val_f1_std",
        "test_acc_mean",
        "test_acc_std",
        "test_f1_mean",
        "test_f1_std",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"[Save] per-run results -> {run_path}")
    print(f"[Save] summary results -> {summary_path}")
    for row in summary_rows:
        print(
            f"[Summary][{row['dataset']}] n={row['num_runs']} | "
            f"test_acc={row['test_acc_mean'] * 100:.2f}±"
            f"{row['test_acc_std'] * 100:.2f}% | "
            f"test_f1={row['test_f1_mean'] * 100:.2f}±"
            f"{row['test_f1_std'] * 100:.2f}%"
        )


EPOCH_BUDGET = {"Aminer": 900, "Patent": 1500, "PubMed": 1500, "Yelp": 900}
PATIENCE_BUDGET = {"Aminer": 200, "Patent": 400, "PubMed": 400, "Yelp": 200}


def main():
    args = _resolve_tau_schedule_args(parse_args())
    device = _resolve_device(args.device)
    print(f"[Main] Using device: {device}")

    datasets = list(args.datasets) if args.datasets else []
    if args.dataset is not None and args.dataset not in datasets:
        datasets.insert(0, args.dataset)
    if not datasets:
        raise ValueError("Provide --dataset or --datasets.")

    split_ids = list(args.split_ids) if args.split_ids else [int(args.split_id)]

    run_specs = []
    for dataset in datasets:
        for split_id in split_ids:
            seed_values = (
                list(args.seeds)
                if args.seeds
                else [int(args.seed) if args.seed is not None else int(split_id)]
            )
            missing_seed_values = (
                list(args.missing_seeds)
                if args.missing_seeds
                else [
                    int(args.missing_seed)
                    if args.missing_seed is not None
                    else int(split_id)
                ]
            )
            for seed in seed_values:
                for missing_seed in missing_seed_values:
                    run_specs.append((dataset, int(split_id), int(seed), int(missing_seed)))

    run_results = []
    total_runs = len(run_specs)
    for run_no, (dataset, split_id, seed, missing_seed) in enumerate(run_specs, start=1):
        run_args = argparse.Namespace(**vars(args))
        run_args.dataset = dataset
        run_args.split_id = split_id
        run_args.seed = seed
        run_args.missing_seed = missing_seed
        run_args.epochs = int(args.epochs) if args.epochs is not None else EPOCH_BUDGET[dataset]
        run_args.patience = int(args.patience) if args.patience is not None else PATIENCE_BUDGET[dataset]
        print("[Protocol][CURRENT_FAST] " + " ".join(
            f"{key}={getattr(run_args, key)}" for key in (
                "dataset", "split_id", "seed", "missing_seed", "epochs", "patience",
                "missing_mode", "missing_scope", "missing_ratio",
                "taxonomy_observed_scope", "hide_missing_taxonomy_assignments",
                "wl_iters", "wl_multiscale", "tau_schedule", "tau",
                "energy_tau", "energy_tau_final", "struct_alpha", "struct_query_beta",
                "lambda_rank", "refine_steps", "selection_metric", "eval_every",
                "latent_energy_chunk_size", "latent_activation_checkpoint",
                "latent_prefetch_candidates", "fast_tf32"
            )
        ))

        print(
            f"\n[Main] Run {run_no}/{total_runs}: dataset={dataset}, "
            f"split={split_id}, seed={seed}, missing_seed={missing_seed}"
        )
        set_random_seed(run_args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = bool(run_args.fast_tf32)
            torch.backends.cudnn.allow_tf32 = bool(run_args.fast_tf32)
            print(f"[FAST60] CUDA TF32 matmul={bool(run_args.fast_tf32)}")
        graph_root = os.path.join(run_args.data_root, dataset)
        graphs = load_dataset_graphs(graph_root)
        graphs.name = dataset

        metrics = train_joint_end2end(graphs, device, run_args)
        metrics.update(
            {
                "dataset": dataset,
                "split_id": split_id,
                "seed": seed,
                "missing_seed": missing_seed,
            }
        )
        run_results.append(metrics)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_result_tables(run_results, args)


if __name__ == "__main__":
    main()
