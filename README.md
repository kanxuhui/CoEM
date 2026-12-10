# CoEM

**Official code for the paper:** *TODO: insert paper title*

**Paper / arXiv:** TODO &nbsp;&nbsp;|&nbsp;&nbsp; **Contact:** TODO

Taxonomy-aware node classification on citation graphs where a node may be **incomplete**:
its attributes are partially unobserved *and* its taxonomy (root-to-leaf) assignment is
unavailable. CoEM couples (i) a taxonomy path matcher, (ii) a WL-induced structural-role
encoder, and (iii) a **latent completion energy model** that reconstructs the unobserved
attributes from two independent evidence sources under an energy-based, co-evidential
inference rule.

---

## Method overview

![CoEM architecture](assets/method_overview.png)

**Notation.** A citation graph $\mathcal{G}=(\mathcal{V},\mathcal{E})$ with attributes
$X\in\mathbb{R}^{N\times d}$, an external taxonomy $\mathcal{T}$ with leaf set
$\mathcal{L}$, node representations $H$, root-to-leaf path representations $R$, and multi-scale
WL structural representations $H^{\mathrm{str}}$. A node is *feature-missing* when part of its
attribute vector is unobserved **and** its taxonomy assignment is withheld; the figures mark
observed and missing feature entries as ○ and ● respectively.

CoEM is organised into the four stages labelled (1)–(4) in the figure.

### (1) Knowledge-derived hierarchical semantic evidence

Both evidence sources are derived from the external taxonomy and are **independent of any
individual node's assignment**.

- Every root-to-leaf path of $\mathcal{T}$ is encoded once by a path Transformer
  $f_{\mathrm{path}}$ with CLS pooling, giving a path representation matrix
  $R\in\mathbb{R}^{|\mathcal{L}|\times z}$. $R$ is the shared candidate space that both
  cross-attention readers below attend to.
- Each leaf additionally receives an attribute prototype $\mu^{\mathrm{attr}}$: the mean
  attribute vector of the *visible* training papers assigned to that leaf. Leaves with no
  visible training paper fall back to the mean of the visible training attributes. Prototypes
  are re-estimated every epoch from the currently observed training entries, so they never
  absorb a masked value.

### (2) Context-aware structural role evidence

- A paper GCN encoder produces $H$, i.e. per-node attribute representations $h_i$.
- **Multi-scale WL refinement.** 1-WL colours at several scales (WL-0, WL-1, WL-2, …) are
  computed from graph structure only — no attributes, no labels — mapped to learnable
  embeddings, and passed through the structural encoder to give $H^{\mathrm{str}}$ with
  per-node $h_i^{\mathrm{str}}$. The multi-scale fusion is optional
  (`--wl_multiscale`); the released protocol uses a single scale.
- **Query blending.** The structural query mixes the two representations,
  $q_i^{\mathrm{str}} = (1-\beta)\,h_i + \beta\,h_i^{\mathrm{str}}$, with $\beta$ warmed up
  linearly over the first 200 epochs. $h_i^{\mathrm{str}}$ is detached from this mixing path by
  default, so structural evidence cannot back-propagate into the attribute encoder through the
  query alone.

### (3) Evidential energy-based joint inference

Two cross-attention readers attend to the same path matrix $R$:

| Reader | Query | Output |
|---|---|---|
| Structural reader | $q_i^{\mathrm{str}} = (1-\beta)h_i + \beta h_i^{\mathrm{str}}$ | structural path evidence |
| Semantic reader | $u_i^{\mathrm{str}} = h_i$ enriched with the structural path evidence | semantic path evidence |

Both use $K,V = R$. A candidate mask restricts the attention softmax to the taxonomy
assignments that are actually visible for that node, so the readers cannot select a path that
the node's own withheld assignment would have revealed. The two reader outputs, the base
representation, and their difference are fused by the refinement encoder to give
$h_i^{\mathrm{ref}}$.

For each feature-missing node, CoEM then builds and scores *explanations*:

- **Semantic candidates** — the top-$k$ leaves under $\cos(h_i^{\mathrm{ref}}, R)$, scored
  against their prototypes $\mu^{\mathrm{attr}}$ (semantic compatibility).
- **Structural candidates (donors)** — the top-$k$ observed nodes whose structural role is
  compatible, verified jointly by cosine similarity in $H^{\mathrm{str}}$ and by multi-scale WL
  agreement (a pair matching at scale $s$ is pulled together, a pair differing at scale $s$ is
  pushed apart).
- **Explanations** are path–donor pairs. Two separately parameterised energy heads score the
  semantic and the structural side of each explanation, and a node-wise reliability gate
  $(\rho_{\mathrm{sem}}, \rho_{\mathrm{wl}})$ combines them into a joint energy $E$.
  Single-evidence explanations are retained as explicit null-partner cases, so the model can
  express "path evidence only" and "donor evidence only" instead of being forced to fuse.
- **Gibbs-weighted completion.** Candidate weights follow
  $p \propto \exp(-E/\tau_{\mathrm{energy}})$. The completion $\hat{x}$ is the
  Gibbs-weighted expectation of the candidate attribute vectors, written back into the missing
  entries of the feature matrix and fed into the graph encoder again — this feedback loop is
  what `refine_steps` controls.

### (4) Unified optimization objective

$$\mathcal{L} = \mathcal{L}_{\mathrm{task}} + \lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}}
+ \lambda_{\mathrm{rec}}\mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{wl}}\mathcal{L}_{\mathrm{wl}}$$

| Term | Definition |
|---|---|
| $\mathcal{L}_{\mathrm{task}}$ | Cross-entropy (or BCE for multi-label targets) on the labelled training nodes |
| $\mathcal{L}_{\mathrm{rank}}$ | Hinge ranking of a node's true leaves against sampled negatives, margin 0.2, 5 negatives per anchor |
| $\mathcal{L}_{\mathrm{rec}}$ | MSE between $\hat{x}$ and the masked entries of $X$, divided by the training attribute variance |
| $\mathcal{L}_{\mathrm{wl}}$ | WL-consistency regulariser over edges: same-colour pairs are attracted, different-colour pairs are pushed past margin 0.8 |

An additional KL term that aligns the Gibbs distribution with reconstruction quality is
available via `--lambda_energy_dist` and is off in the released protocol.

### From paper symbols to code

| Symbol | Code | Location |
|---|---|---|
| $f_{\mathrm{path}}$, $R$ | `PathTransformerEncoder`, `leaf_repr` | [`encoders_struct_energy.py`](encoders_struct_energy.py), [`taxonomy_utils.py`](taxonomy_utils.py) |
| $\mu^{\mathrm{attr}}$ | `mu_attr` | `_compute_mu_attr_masked` in [`main.py`](main.py) |
| $H$, $h_i$ | `z_attr` | `PaperGCNEncoder` |
| $H^{\mathrm{str}}$, $h_i^{\mathrm{str}}$ | `wl_struct_z_` | `WLStructuralEncoder` + structural GCN |
| $\beta$, $q_i^{\mathrm{str}}$ | `struct_query_beta`, `z_struct_query` | `_make_struct_query` in [`main.py`](main.py) |
| $u_i^{\mathrm{str}}$ | `z_sem_query` | `_make_semantic_query` in [`main.py`](main.py) |
| Cross-attention reader | `HierarchicalPathMatcher` | [`matcher_modules.py`](matcher_modules.py) |
| Refinement encoder | `attn_fuse` + `StructureAwareRefineGCN` | `forward_representation` in [`main.py`](main.py) |
| $h_i^{\mathrm{ref}}$ | `h_ref` | `LatentCompletionEnergyModel(h_ref=...)` |
| Semantic / structural / joint energy, $\rho$ | `semantic_energy`, `wl_energy`, `expert_energy` | `_score_explanations` in [`latent_completion_energy.py`](latent_completion_energy.py) |
| Gibbs-weighted completion | softmax of $-E/\tau_{\mathrm{energy}}$ | `LatentCompletionEnergyModel.forward` |

---

## Repository layout

| File | Role |
|---|---|
| [`main.py`](main.py) | Training script: argument surface, fusion gate, completion loop, objective, validation-selected checkpointing, multi-dataset × multi-split driver, result tables |
| [`build_graph.py`](build_graph.py) | Dataset container: undirected paper graph, taxonomy tree, paper→leaf path materialisation |
| [`encoders_struct_energy.py`](encoders_struct_energy.py) | `PaperGCNEncoder`, `PathTransformerEncoder`, `SemanticEnergyHead`, `StructuralEnergyHead` |
| [`matcher_modules.py`](matcher_modules.py) | `HierarchicalPathMatcher`, `WLConstrainedSimilarityAggregator`, `StructureAwareRefineGCN` |
| [`wl_struct.py`](wl_struct.py) | 1-WL color computation and the WL-consistency structural objective |
| [`wl_struct_encoder.py`](wl_struct_encoder.py) | WL color embeddings with optional multi-scale fusion |
| [`latent_completion_energy.py`](latent_completion_energy.py) | `LatentCompletionEnergyModel`: candidate retrieval, explanation enumeration, dual energy networks, reliability gating, Gibbs-weighted reconstruction |
| [`taxonomy_utils.py`](taxonomy_utils.py) | Global leaf-path encoding and positive node–leaf index construction |
| [`splits_and_labels.py`](splits_and_labels.py) | Label-format inference (multiclass / multilabel) and split loading |
| [`summarize_candidate_study.py`](summarize_candidate_study.py) | Aggregates candidate-count ablation runs into per-split and summary CSVs |
| [`test_prefetch_parity.py`](test_prefetch_parity.py) | Parity test: fused candidate prefetching must match the chunked reference in forward output and gradients |
| [`current_protocol.json`](current_protocol.json) | Frozen experimental protocol and documented deviations from the historical benchmark |

---

## Requirements

Verified with Python 3.12 and PyTorch 2.5.1 (CUDA 12.x). There is no DGL / PyTorch-Geometric
dependency: all graph operators are implemented directly with scatter-add.

```
python >= 3.10
torch   >= 2.0
numpy
scikit-learn
```

```bash
pip install -r requirements.txt
```

---

## Data

Datasets are **not** included. Each dataset lives in its own directory and must provide the
following files; the names are fixed.

```
data/<dataset>/
├── features.npy          # [N, d] float, row i == node i
├── node-labels.txt       # one line per node: "<node_id> <label> [<label> ...]"
├── edges.txt             # one line per edge: "<u> <v>"
├── taxo-tree-c2p.json    # {"<child_id>": <parent_id>, ...}
├── taxo-path.txt         # one line per path: "<path_id> <paper_id> <leaf_id>"
└── split/                # either this ...
    ├── {split_id}_train.npy
    ├── {split_id}_val.npy
    └── {split_id}_test.npy
        # ... or splits/{train,val,test}_idx_nc_{split_id}.txt
```

Format notes:

- `node-labels.txt` must sort to the contiguous id range `0 … N-1`. A line may carry a single
  integer label (multiclass) or several (multi-label); the task type and the number of classes
  are inferred from the label matrix.
- `edges.txt` is treated as an undirected edge list; it is symmetrised and de-duplicated.
- `taxo-path.txt` attaches each paper to one or more leaves. The path prefix is reconstructed
  by walking `taxo-tree-c2p.json` upward from the leaf, so every leaf id must appear in the
  child→parent map.
- Split files contain node ids. A paper may belong to several leaves, in which case the
  matcher ranks among its valid paths; a paper with no leaf entry is treated as having an open
  candidate space.
- The missing pattern is generated from `missing_seed` and is independent of the labels.

Supported dataset names: `Aminer`, `Patent`, `PubMed`, `Yelp`.

---

## Quick start

```bash
# one dataset, one split
python -u main.py --datasets PubMed --split_ids 0 --data_root ./data --device cuda:0
```

```bash
# full protocol: 4 datasets x 10 splits, aggregated into mean ± std
python -u main.py \
  --datasets Aminer Patent PubMed Yelp \
  --split_ids 0 1 2 3 4 5 6 7 8 9 \
  --data_root ./data --device cuda:0
```

Training budgets are resolved per dataset, so no extra flag is needed:

| Dataset | Epochs | Patience |
|---|---|---|
| PubMed | 1500 | 400 |
| Patent | 1500 | 400 |
| Aminer | 900 | 200 |
| Yelp | 900 | 200 |

Passing `--epochs` or `--patience` overrides the table for every run in that invocation.

`--epochs` also sets the horizon of the cosine learning-rate schedule, so changing it changes the
training trajectory rather than merely appending epochs. Do not pool results obtained with
different epoch budgets into a single table.

Apart from these two per-dataset budgets, the second command **is** the released protocol: every
hyperparameter takes its default, and those defaults are the values frozen in
[`current_protocol.json`](current_protocol.json). To reproduce the paper's setting, run the
command as stated rather than re-specifying individual flags.

A CPU-only parity check of the fused-retrieval path runs in seconds:

```bash
python test_prefetch_parity.py
```

---

## Default configuration

| Group | Value |
|---|---|
| Training budget | PubMed and Patent: `1500` epochs; Aminer and Yelp: `900` (built-in, per dataset) |
| Optimisation | AdamW, lr `1e-3`, weight decay `2e-4`, cosine schedule, 30 warmup epochs, grad clip `1.0` |
| Width | `hidden_dim = z_dim = 192`, dropout `0.25` |
| Refinement | `refine_steps = 2` |
| Taxonomy matcher | 4 heads; path Transformer 2 layers, ffn 384, max path length 16 |
| Temperatures | path `tau = 0.8`, energy `energy_tau = 0.3`, `tau_schedule = none` |
| Structural branch | `struct_alpha = 0.03`, `struct_query_beta = 0.30`, `wl_iters = 1`, branch frozen for the first 150 epochs |
| Completion | `semantic_topk = 16`, `wl_topk = 8`, `max_explanations = 32`, chunk size 64 |
| Ranking | hinge margin `0.2`, 5 negatives, `lambda_rank = 0.04` |
| Loss weights | `lambda_attr = 0.2`, `lambda_struct = 3e-4` |
| Classifier | 2-layer MLP, hidden 256, dropout 0.35 |
| Selection | validation accuracy, `eval_every = 1`; patience `400` for PubMed and Patent, `200` for Aminer and Yelp (pass `--patience 0` to disable early stopping) |

### Optional components

The released protocol keeps these switches off; they are exposed for ablations.

| Flag | Enables | Default |
|---|---|---|
| `--use_fuse_gate` | Learned gate mixing structural and semantic matcher outputs | off |
| `--use_struct_bias` | Additive taxonomy-assignment prior on matcher logits | off |
| `--energy_use_struct_bias` | Carries the same prior into explanation scoring | off |
| `--use_wl_constrained_similarity` | WL-constrained donor aggregation as an extra semantic-query residual | off |
| `--lambda_energy_dist` | KL supervision of the Gibbs distribution against reconstruction quality | `0.0` |
| `--latent_standardize_expert_energies` | Per-node standardisation of the two expert energies | off |
| `--wl_multiscale` | Multi-scale WL signatures with learnable scale fusion | off |
| `--latent_prefetch_candidates` | Fused candidate retrieval (more CUDA memory, identical numerics) | off |
| `--latent_activation_checkpoint` | Gradient checkpointing inside the energy MLPs | off |
| `--cache_leaf_repr` | Freeze the path Transformer and cache leaf representations | off |
| `--train_dynamic_mask` | Re-sample the training-time missing mask every epoch | **on** |

---

## Outputs

Artefacts are written to `--result_outdir`, `--checkpoint_outdir` and `--logits_outdir`:

```
<result_outdir>/<prefix>_runs.csv        # one row per (dataset, split, seed, missing_seed)
<result_outdir>/<prefix>_summary.csv     # per-dataset mean ± std (ddof = 1)
<checkpoint_outdir>/<dataset>_mr<ratio>_<mode>/split<id>_seed<s>_mseed<m>.pt
<logits_outdir>/<dataset>_mr<ratio>_<mode>/split<id>_seed<s>_mseed<m>/logits_best_val_<metric>_epoch<e>.pt
```

The logits payload stores `logits`, `y`, the three split index tensors, `edge_index` and the
run metadata, so downstream analysis never has to re-run the model.

---

## Reproducibility and evaluation protocol

- **Single validation-selected checkpoint.** Each epoch is evaluated on the validation split
  only; the test split is touched exactly once, after the validation-best state has been
  restored. Test performance is never used for model selection.
- **Seeding.** `seed` and `missing_seed` both default to the current `split_id`, so split *k*
  runs with seed *k* and missing pattern *k*. Use `--seeds` / `--missing_seeds` to measure seed
  variance separately from split variance.
- **Determinism.** The Python, NumPy and PyTorch RNGs plus cuDNN are pinned before every run
  (`cudnn.deterministic = True`, `benchmark = False`). `--fast_tf32` is off by default because
  it perturbs numerical results.
- **Missing-data simulation.** Incomplete nodes are drawn uniformly at random from the
  configured scope, independent of labels. The *evaluation* mask is generated once from
  `missing_seed` and reused, so all compared methods are scored on the same incomplete graph;
  only the training-time mask over training nodes is re-sampled per epoch
  (`--train_dynamic_mask`, on by default).
- **Leakage controls.** Leaf prototypes and all normalisation statistics are estimated on
  training nodes only; taxonomy candidates are restricted to the training-observed scope; and
  the taxonomy assignment of an incomplete node is hidden from every module that consumes
  assignments. These invariants are what the reported numbers rely on.

---

## Ablations

`summarize_candidate_study.py` aggregates a grid of candidate-count ablations
(`semantic_topk` × `wl_topk` × `max_explanations`) from per-configuration result directories:

```bash
python summarize_candidate_study.py --root candidate_study_results
```

It writes `candidate_per_split.csv` and `candidate_summary.csv` under the same root, and
refuses to invent rows for runs that did not finish.

---

## Citation

```bibtex
@inproceedings{todo2026coem,
  title     = {TODO: insert paper title},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2026}
}
```

## Licence

TODO
