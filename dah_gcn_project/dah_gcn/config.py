"""Configuration objects for DAH-GCN.

All hyperparameters are exposed through a single frozen-by-default dataclass so
that an experiment is fully described by one serialisable object. Defaults
reproduce the values reported in the paper (Implementation Details, RQ3).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from typing import Optional, List

import yaml


@dataclass
class DAHGCNConfig:
    """Complete configuration for a DAH-GCN run.

    Attributes are grouped into: data, architecture, higher-order/adaptive
    graph construction, optimisation, clustering, and bookkeeping. Every value
    has a paper-faithful default; see the ``Implementation Assumption Table`` in
    the accompanying report for items the paper left unspecified.
    """

    # ----------------------------- data -----------------------------------
    dataset: str = "synthetic"          # synthetic | cora | citeseer | pubmed | arxiv | wiki | acm
    data_root: str = "./data"           # download/cache directory for real datasets
    num_classes: Optional[int] = None   # inferred from labels if None

    # synthetic-graph controls (only used when dataset == "synthetic")
    syn_num_nodes: int = 600
    syn_num_classes: int = 6
    syn_num_features: int = 64
    syn_p_intra: float = 0.04           # intra-community edge probability
    syn_p_inter: float = 0.002          # inter-community edge probability
    syn_feature_sep: float = 1.2        # class-mean separation of Gaussian features

    # ------------------------- architecture -------------------------------
    hidden_dim: int = 256               # W1 output dim (Eq. 11, first GCN layer)
    embedding_dim: int = 128            # d': fused/output embedding dim (Eq. 11, W2)
    latent_dim: int = 128               # k': dim of adaptive anchor vectors s_i^v (Eq. 8)
    dropout: float = 0.2

    # -------------------- higher-order / adaptive graph -------------------
    knn_k: int = 10                     # k: cosine k-NN size for attribute view (Eq. 5/6)
    hyper_kh: int = 20                  # k_h: retained higher-order neighbours per row (Eq. 6)
    hops_r: int = 2                     # r: hop radius for structure-view hyperedges (Eq. 6)
    lambda_sp: float = 0.01             # sparsity weight in the consistency loss (Eq. 10)
    add_self_loops: bool = True         # add self-loops before normalising A_a (Eq. 11)
    fusion_target: str = "mean"         # consistency target in Eq. 13: "mean" (stable) or "sum" (verbatim)

    # ---------------------------- losses ----------------------------------
    lambda1: float = 1.0                # structure consistency  L^s  (Eq. 17)
    lambda2: float = 1.0                # attribute consistency  L^t  (Eq. 17)
    lambda3: float = 0.5                # fusion reconstruction L_fusion (Eq. 17)
    lambda4: float = 1.0                # clustering KL          L_cluster (Eq. 17)

    # ------------------------ optimisation --------------------------------
    lr: float = 1e-3
    weight_decay: float = 5e-4
    max_epochs: int = 200
    centroid_update_interval: int = 10  # μ update period (Algorithm 1, line 10)
    early_stop_patience: int = 50       # epochs without total-loss improvement
    convergence_tol: float = 1e-3       # assignment-change stop (<0.1%, Algorithm 1 line 12)
    min_epochs: int = 20                # do not stop before this many epochs

    # ---------------------------- clustering ------------------------------
    student_t_alpha: float = 1.0        # degrees of freedom in Eq. 14 (alpha=1 => paper)
    kmeans_n_init: int = 10

    # --------------------------- bookkeeping ------------------------------
    seed: int = 0
    device: str = "auto"                # auto | cpu | cuda
    log_dir: str = "./runs"
    ckpt_dir: str = "./checkpoints"
    eval_interval: int = 10             # epochs between metric evaluations
    experiment_name: str = "dah_gcn"

    # ------------------------------------------------------------------ #
    def resolved_device(self) -> str:
        """Return a concrete device string, resolving ``auto``."""
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    # --------------------------- (de)serialisation ------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict) -> "DAHGCNConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - valid
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str) -> "DAHGCNConfig":
        with open(path, "r", encoding="utf-8") as fh:
            d = yaml.safe_load(fh) or {}
        return cls.from_dict(d)
