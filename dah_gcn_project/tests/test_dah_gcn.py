"""Unit / integration tests for DAH-GCN.

Run with:  pytest -q
These tests are CPU-only and finish in seconds; they verify correctness of the
metrics, the graph operators (dimensional consistency, symmetry), the model
forward pass (finite losses, gradient flow) and that a few optimisation steps
reduce the training objective.
"""
from __future__ import annotations

import numpy as np
import torch

from dah_gcn import (
    DAHGCN,
    DAHGCNConfig,
    Trainer,
    build_view_support,
    cluster_metrics,
    clustering_accuracy,
    load_dataset,
    set_seed,
)
from dah_gcn.model import ClusteringLayer


# --------------------------------------------------------------------------- #
def _small_cfg(**kw) -> DAHGCNConfig:
    base = dict(
        dataset="synthetic", syn_num_nodes=120, syn_num_classes=3,
        syn_num_features=16, hidden_dim=32, embedding_dim=16, latent_dim=16,
        max_epochs=15, eval_interval=5, min_epochs=5, kmeans_n_init=2, seed=0,
        device="cpu",
    )
    base.update(kw)
    return DAHGCNConfig(**base)


# ----------------------------- metrics ------------------------------------- #
def test_accuracy_perfect_with_permutation():
    y = np.array([0, 0, 1, 1, 2, 2])
    perm = np.array([2, 2, 0, 0, 1, 1])  # relabelled clusters
    assert clustering_accuracy(y, perm) == 1.0


def test_metric_keys_and_ranges():
    y = np.array([0, 1, 0, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = cluster_metrics(y, p)
    assert set(m) == {"nmi", "ari", "acc"}
    assert 0.0 <= m["nmi"] <= 1.0 and 0.0 <= m["acc"] <= 1.0


# --------------------------- graph operators ------------------------------- #
def test_support_symmetry_and_reverse_index():
    cfg = _small_cfg()
    g = load_dataset(cfg)
    ei, prior, rev = build_view_support(g, "structure", cfg)
    # reverse index must point at the transposed edge
    assert torch.equal(ei[0], ei[1][rev])
    assert torch.equal(ei[1], ei[0][rev])
    # prior must be symmetric on the support
    assert torch.allclose(prior, prior[rev], atol=1e-5)
    # no self-loops in the support
    assert (ei[0] != ei[1]).all()


def test_attribute_support_nonempty():
    cfg = _small_cfg()
    g = load_dataset(cfg)
    ei, prior, _ = build_view_support(g, "attribute", cfg)
    assert ei.shape[0] == 2 and ei.shape[1] > 0
    assert torch.isfinite(prior).all()


# ----------------------------- DEC head ------------------------------------ #
def test_soft_and_target_distribution_normalised():
    head = ClusteringLayer(num_clusters=4, embed_dim=8)
    head.centroids.copy_(torch.randn(4, 8))
    z = torch.randn(20, 8)
    q = head.soft_assign(z)
    p = head.target_distribution(q)
    assert torch.allclose(q.sum(1), torch.ones(20), atol=1e-5)
    assert torch.allclose(p.sum(1), torch.ones(20), atol=1e-5)
    assert head.kl_loss(q, p).item() >= -1e-6


# ------------------------------ model -------------------------------------- #
def test_forward_shapes_and_finite_losses():
    set_seed(0)
    cfg = _small_cfg()
    g = load_dataset(cfg)
    sup_s = build_view_support(g, "structure", cfg)
    sup_t = build_view_support(g, "attribute", cfg)
    model = DAHGCN(g.num_nodes, g.num_features, g.num_classes, sup_s, sup_t, cfg)
    model.cluster.initialise(model.embed(g.features)["z_fused"], 2, 0)
    out = model(g.features)
    assert out["z_fused"].shape == (g.num_nodes, cfg.embedding_dim)
    assert out["q"].shape == (g.num_nodes, g.num_classes)
    for key in ("l_s", "l_t", "l_fusion"):
        assert torch.isfinite(out[key]).all()


def test_gradients_flow_to_anchors():
    set_seed(0)
    cfg = _small_cfg()
    g = load_dataset(cfg)
    sup_s = build_view_support(g, "structure", cfg)
    sup_t = build_view_support(g, "attribute", cfg)
    model = DAHGCN(g.num_nodes, g.num_features, g.num_classes, sup_s, sup_t, cfg)
    model.cluster.initialise(model.embed(g.features)["z_fused"], 2, 0)
    out = model(g.features)
    loss = out["l_s"] + out["l_t"] + out["l_fusion"]
    loss.backward()
    # The adaptive anchor vectors must receive gradients.
    assert model.view_s.anchors.grad is not None
    assert model.view_s.anchors.grad.abs().sum() > 0


def test_training_reduces_loss_and_runs_end_to_end():
    cfg = _small_cfg(max_epochs=30, min_epochs=30)  # disable early convergence
    trainer = Trainer(cfg)
    results = trainer.fit()
    hist = results["history"]
    assert hist[-1]["total"] <= hist[0]["total"] + 1e-6  # objective did not diverge
    assert 0.0 <= results["final_metrics"]["nmi"] <= 1.0
    assert results["predictions"].shape[0] == trainer.graph.num_nodes
