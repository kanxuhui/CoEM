# CoEM

**Official code for the paper:** *CoEM: Co-Evidential Energy Modeling for Robust Graph Learning with Incomplete Features*

Taxonomy-aware node classification on citation graphs where a node may be **incomplete**:
its attributes are partially unobserved *and* its taxonomy (root-to-leaf) assignment is
unavailable. CoEM couples (i) a taxonomy path matcher, (ii) a WL-induced structural-role
encoder, and (iii) a **latent completion energy model** that reconstructs the unobserved
attributes from two independent evidence sources under an energy-based, co-evidential
inference rule.

---

## Method overview

![CoEM architecture](assets/method_overview.png)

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

