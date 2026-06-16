# DAH-GCN

Reference implementation of **DAH-GCN** — *Dual Adaptive Higher-Order Graph
Convolutional Network for Attributed Graph Clustering*.

The model decomposes an attributed graph into a **structure view** and an
**attribute view**, processes each with an **Adaptive Higher-Order GCN**
(higher-order hypergraph prior + adaptive adjacency learned on a sparse
support), fuses the two views with a **scalar-gated** mechanism, and refines the
result with a **self-supervised DEC** clustering head — all trained end-to-end.

Every graph operator is implemented from scratch with `torch.sparse` (no
`torch-geometric`/DGL needed for the core model), so the full pipeline is
auditable. The adaptive adjacency is computed **only** on the higher-order
support `Ω^v` (`O(n·k_h)` edges), so no dense `n×n` matrix is ever materialised.

---

## Project layout

```
dah_gcn_project/
├── README.md
├── pyproject.toml            # installable package metadata
├── requirements.txt          # runtime dependencies
├── configs/
│   ├── default.yaml          # synthetic smoke-test config
│   └── cora.yaml             # real-dataset example (needs torch-geometric)
├── dah_gcn/
│   ├── __init__.py           # public API
│   ├── config.py             # DAHGCNConfig dataclass + YAML I/O
│   ├── utils.py              # set_seed (reproducibility) + logging
│   ├── metrics.py            # NMI, ARI, Hungarian ACC (Eqs. 19-21)
│   ├── data.py               # datasets + dual-view / hypergraph construction
│   ├── model.py              # AH-GCN, gated fusion, DEC head, full model
│   └── trainer.py            # Algorithm 1: training/eval pipeline
├── scripts/
│   └── train.py              # CLI entry point
└── tests/
    └── test_dah_gcn.py       # pytest unit/integration tests
```

## Equation → code map

| Paper | Location |
|-------|----------|
| Eq. 1 (normalised adjacency)              | `data.AttributedGraph.adjacency_csr` + `model._sym_normalize` |
| Eq. 5 (cosine k-NN attribute view)        | `data.cosine_knn_incidence` |
| Eq. 6 (higher-order hypergraph adjacency) | `data.higher_order_from_incidence` |
| Eq. 7 (sparse support `Ω^v`)              | `data.higher_order_from_incidence` (top-`k_h`, symmetrised) |
| Eqs. 8-9 (adaptive adjacency)             | `model.AdaptiveHigherOrderGCN.adaptive_adjacency` |
| Eq. 10 (consistency loss)                 | `model.AdaptiveHigherOrderGCN.consistency_loss` |
| Eq. 11 (two-layer GCN propagation)        | `model.AdaptiveHigherOrderGCN.forward` |
| Eqs. 12-13 (gated fusion + reg.)          | `model.GatedFusion` |
| Eqs. 14-16 (DEC clustering)               | `model.ClusteringLayer` |
| Eq. 17 (joint objective)                  | `trainer.Trainer._total_loss` |
| Algorithm 1 (training loop)               | `trainer.Trainer.fit` |
| Eqs. 19-21 (NMI/ARI/ACC)                  | `metrics.cluster_metrics` |

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# editable install (optional):
pip install -e .
# real datasets (optional): pip install torch-geometric ogb
```

## Quick start (no downloads)

```bash
# Built-in synthetic attributed graph — verifies the whole pipeline in seconds.
python -m scripts.train --config configs/default.yaml

# Override any field on the command line:
python -m scripts.train --dataset synthetic --syn_num_nodes 600 --lr 5e-4 --seed 7
```

## Real benchmarks

```bash
pip install torch-geometric                # Cora / Citeseer / PubMed
python -m scripts.train --config configs/cora.yaml
# Citeseer / PubMed: copy cora.yaml and set `dataset:` and `num_classes:`.
# ArXiv: pip install ogb ; --dataset arxiv --num_classes 40
# Wiki / ACM: place <name>.npz (features/edge_index/labels) under data_root.
```

## Tests

```bash
pip install pytest
pytest -q
```

## Reproducibility

* All RNGs are seeded via `dah_gcn.utils.set_seed` (Python, NumPy, Torch, cuDNN).
* A run is fully specified by its `DAHGCNConfig`; the resolved config is dumped to
  `runs/<experiment_name>/config.yaml` and metrics to `results.json`.
* Paper protocol: average over the 10 seeds `0..9` and report mean ± std, e.g.

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do
  python -m scripts.train --config configs/cora.yaml --seed $s \
         --experiment_name cora_seed$s
done
```

## Notes / assumptions

Several implementation details are under-specified in the paper. The most
important resolved choices (documented in the accompanying report's
*Implementation Assumption Table*) are:

1. **Loss reduction** — the consistency loss (Eq. 10) is reduced by **mean** over
   the support, not a raw sum, so the fixed loss weights `λ1..λ4` balance the
   four objectives across datasets of different sizes.
2. **Fusion target** — Eq. 13 is reconstructed toward the same-scale **mean**
   `(Z^s+Z^t)/2` by default (`fusion_target="mean"`); the verbatim sum is
   available via `fusion_target="sum"` but inflates the embedding scale.
3. **DEC target schedule** — the self-training target `p` is refreshed on the
   centroid-update interval (not every step) to avoid degenerate collapse.
4. **Model selection** — for this unsupervised objective the most *stable*
   assignment is returned (lower loss ≠ better partition).
5. **`k'` vs `d'`** — anchor/latent dim (`k'`) and output embedding dim (`d'`)
   are exposed separately (both default 128).
