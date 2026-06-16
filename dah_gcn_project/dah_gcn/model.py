"""DAH-GCN neural modules.

Implements, with explicit references to the paper's equations:

* :class:`AdaptiveHigherOrderGCN` -- per-view adaptive adjacency on the sparse
  support (Eqs. 8-9), its consistency regulariser (Eq. 10) and the two-layer
  sparse GCN propagation (Eq. 11).
* :class:`GatedFusion` -- scalar-gated cross-view fusion (Eq. 12) and its
  reconstruction regulariser (Eq. 13).
* :class:`ClusteringLayer` -- the self-supervised DEC head (Eqs. 14-16).
* :class:`DAHGCN` -- the full end-to-end model (Eq. 17).

Every adaptive computation is restricted to ``Omega^v`` (``O(n*k_h)`` edges),
so no dense ``n x n`` matrix is ever materialised (Section IV-C, Eq. 18).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

_EPS = 1e-12


# ===========================================================================
# Sparse helpers
# ===========================================================================
def _spmm(edge_index: torch.Tensor, value: torch.Tensor, n: int,
          x: torch.Tensor) -> torch.Tensor:
    """Sparse-dense matmul ``A @ x`` where ``A`` is given by (edge_index, value).

    Differentiable w.r.t. ``value`` (and therefore w.r.t. the anchor vectors
    that produce it), which is essential for end-to-end training of the
    adaptive adjacency.
    """
    a = torch.sparse_coo_tensor(edge_index, value, (n, n)).coalesce()
    return torch.sparse.mm(a, x)


def _sym_normalize(edge_index: torch.Tensor, value: torch.Tensor, n: int,
                   add_self_loops: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric GCN normalisation ``hat A = D^{-1/2} A D^{-1/2}`` (Eq. 11).

    Optionally augments ``A`` with self-loops first. ``value`` may carry grad.
    """
    if add_self_loops:
        loops = torch.arange(n, device=edge_index.device)
        loop_index = torch.stack([loops, loops], dim=0)
        edge_index = torch.cat([edge_index, loop_index], dim=1)
        value = torch.cat([value, value.new_ones(n)], dim=0)
    row, col = edge_index[0], edge_index[1]
    deg = torch.zeros(n, device=value.device, dtype=value.dtype)
    deg.index_add_(0, row, value)
    dinv_sqrt = deg.clamp_min(_EPS).pow(-0.5)
    norm_val = dinv_sqrt[row] * value * dinv_sqrt[col]
    return edge_index, norm_val


# ===========================================================================
# Adaptive Higher-Order GCN (one view)
# ===========================================================================
class AdaptiveHigherOrderGCN(nn.Module):
    """AH-GCN for a single view (Eqs. 8-11).

    The higher-order prior support ``Omega^v`` and prior weights ``A_H^v`` are
    fixed buffers (built once from the data); the adaptive adjacency is learned
    through anchor vectors ``S^v`` and a two-layer GCN.
    """

    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        latent_dim: int,
        edge_index: torch.Tensor,
        prior: torch.Tensor,
        rev_index: torch.Tensor,
        dropout: float = 0.2,
        lambda_sp: float = 0.01,
        add_self_loops: bool = True,
    ) -> None:
        super().__init__()
        self.n = num_nodes
        self.dropout = dropout
        self.lambda_sp = lambda_sp
        self.add_self_loops = add_self_loops

        # Fixed higher-order prior on the sparse support Omega^v.
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("prior", prior)
        self.register_buffer("rev_index", rev_index)

        # Learnable anchor vectors S^v (Eq. 8) and GCN weights (Eq. 11).
        self.anchors = nn.Parameter(torch.empty(num_nodes, latent_dim))
        self.lin1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.lin2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.anchors)
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)

    # --------------------------------------------------------------------- #
    def adaptive_adjacency(self) -> torch.Tensor:
        """Compute the adaptive edge weights on ``Omega^v`` (Eqs. 8-9).

        Eq. 8:  tilde A_a[i,j] = ReLU(<s_i, s_j>)  for (i,j) in Omega.
        Eq. 9:  A_a = 1/2 ( RowNorm(tilde A_a) + RowNorm(tilde A_a)^T ).
        Returns the per-edge values aligned with ``self.edge_index``.
        """
        row, col = self.edge_index[0], self.edge_index[1]
        # Eq. 8 -- pairwise ReLU dot-product on the support only.
        raw = F.relu((self.anchors[row] * self.anchors[col]).sum(dim=-1))
        # Row-wise L1 normalisation (RowNorm).
        row_sum = torch.zeros(self.n, device=raw.device, dtype=raw.dtype)
        row_sum.index_add_(0, row, raw)
        rownorm = raw / row_sum[row].clamp_min(_EPS)
        # Symmetrise on the same support using the precomputed reverse index.
        a_val = 0.5 * (rownorm + rownorm[self.rev_index])
        return a_val

    def consistency_loss(self, a_val: torch.Tensor) -> torch.Tensor:
        """Consistency + sparsity regulariser over ``Omega^v`` (Eq. 10).

        ``L^v = mean_{(i,j) in Omega} (A_a - A_H)^2 + lambda_sp * mean|A_a|``.

        The paper writes Eq. 10 with a raw sum, but keeps the loss weights
        ``lambda_1..4`` *fixed across datasets of very different sizes*. A raw
        sum scales as ``O(n*k_h)`` and would make those fixed weights meaningless
        across scales (and would dwarf the O(1) fusion/clustering terms). We
        therefore reduce by the support size (mean), which makes the four
        objectives of Eq. 17 comparable in magnitude and dataset-transferable.
        See the Implementation Assumption Table.
        """
        denom = a_val.numel() if a_val.numel() > 0 else 1
        fidelity = ((a_val - self.prior) ** 2).sum() / denom
        sparsity = self.lambda_sp * a_val.abs().sum() / denom
        return fidelity + sparsity

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return view embedding ``Z^v`` (Eq. 11) and consistency loss ``L^v``."""
        a_val = self.adaptive_adjacency()
        loss = self.consistency_loss(a_val)

        edge_index, norm_val = _sym_normalize(
            self.edge_index, a_val, self.n, self.add_self_loops
        )
        # Two-layer GCN: Z = phi( hatA * phi( hatA F W1 ) W2 )   (Eq. 11)
        h = self.lin1(features)
        h = _spmm(edge_index, norm_val, self.n, h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        h = _spmm(edge_index, norm_val, self.n, h)
        z = F.relu(h)
        return z, loss


# ===========================================================================
# Gated cross-view fusion
# ===========================================================================
class GatedFusion(nn.Module):
    """Scalar-gated fusion of the two view embeddings (Eqs. 12-13)."""

    def __init__(self, embed_dim: int, target: str = "mean") -> None:
        super().__init__()
        # u in R^{2 d'}: gate parameter (Eq. 12).
        self.gate = nn.Linear(2 * embed_dim, 1, bias=False)
        if target not in {"mean", "sum"}:
            raise ValueError("fusion_target must be 'mean' or 'sum'")
        self.target = target
        nn.init.xavier_uniform_(self.gate.weight)

    def forward(
        self, z_s: torch.Tensor, z_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(Z_fused, beta, L_fusion)``.

        Eq. 12:  beta = sigma(u^T [mean(Z^s); mean(Z^t)]);  Z_fused = beta Z^s + (1-beta) Z^t.
        Eq. 13:  L_fusion = || Z_fused - sg(target) ||_F^2.

        The paper writes ``target = Z^s + Z^t``; because ``Z_fused`` is a convex
        combination, reconstructing it toward the *sum* inflates the embedding
        scale and destabilises training. We default to the same-scale mean
        ``(Z^s + Z^t)/2`` (see Implementation Assumption Table); set
        ``fusion_target="sum"`` for the verbatim formulation.
        """
        summary = torch.cat([z_s.mean(dim=0), z_t.mean(dim=0)], dim=-1)
        beta = torch.sigmoid(self.gate(summary)).squeeze()  # scalar gate
        z_fused = beta * z_s + (1.0 - beta) * z_t
        if self.target == "mean":
            target = (0.5 * (z_s + z_t)).detach()
        else:
            target = (z_s + z_t).detach()
        l_fusion = ((z_fused - target) ** 2).sum(dim=-1).mean()
        return z_fused, beta, l_fusion


# ===========================================================================
# Self-supervised clustering head (DEC)
# ===========================================================================
class ClusteringLayer(nn.Module):
    """DEC-style self-training clustering head (Eqs. 14-16).

    Centroids are held as a non-trainable buffer and refreshed periodically by
    the soft-assignment-weighted mean (Algorithm 1, line 10). Gradients of the
    KL loss flow into the embedding network through ``q`` (the target ``p`` is
    detached), shaping the latent space to be cluster-friendly.
    """

    def __init__(self, num_clusters: int, embed_dim: int, alpha: float = 1.0) -> None:
        super().__init__()
        self.num_clusters = num_clusters
        self.alpha = alpha
        self.register_buffer("centroids", torch.zeros(num_clusters, embed_dim))
        self.initialised: bool = False

    @torch.no_grad()
    def initialise(self, z: torch.Tensor, n_init: int, seed: int) -> np.ndarray:
        """Initialise centroids with k-means++ on the fused embeddings."""
        km = KMeans(
            n_clusters=self.num_clusters,
            init="k-means++",
            n_init=n_init,
            random_state=seed,
        )
        labels = km.fit_predict(z.detach().cpu().numpy())
        self.centroids.copy_(
            torch.as_tensor(km.cluster_centers_, dtype=z.dtype, device=z.device)
        )
        self.initialised = True
        return labels

    def soft_assign(self, z: torch.Tensor) -> torch.Tensor:
        """Student's t soft assignment ``q`` (Eq. 14)."""
        dist = torch.cdist(z, self.centroids) ** 2
        q = (1.0 + dist / self.alpha).pow(-(self.alpha + 1.0) / 2.0)
        return q / q.sum(dim=1, keepdim=True).clamp_min(_EPS)

    @staticmethod
    def target_distribution(q: torch.Tensor) -> torch.Tensor:
        """Sharpened target distribution ``p`` (Eq. 15)."""
        weight = (q ** 2) / q.sum(dim=0, keepdim=True).clamp_min(_EPS)
        return weight / weight.sum(dim=1, keepdim=True).clamp_min(_EPS)

    @staticmethod
    def kl_loss(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Clustering KL divergence ``KL(P || Q)`` (Eq. 16), averaged over nodes."""
        return (p * (torch.log(p.clamp_min(_EPS)) - torch.log(q.clamp_min(_EPS)))).sum(dim=1).mean()

    @torch.no_grad()
    def update_centroids(self, z: torch.Tensor, q: torch.Tensor) -> None:
        """Refresh centroids by the soft-assignment-weighted mean (Algorithm 1)."""
        w = q / q.sum(dim=0, keepdim=True).clamp_min(_EPS)  # (n, K) column-normalised
        self.centroids.copy_(w.t() @ z)


# ===========================================================================
# Full model
# ===========================================================================
class DAHGCN(nn.Module):
    """Dual Adaptive Higher-Order Graph Convolutional Network (Eq. 17).

    Parameters mirror :class:`DAHGCNConfig`; the per-view supports are passed in
    pre-built (see :func:`dah_gcn.data.build_view_support`).
    """

    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        num_clusters: int,
        structure_support,
        attribute_support,
        cfg,
    ) -> None:
        super().__init__()
        ei_s, pr_s, rev_s = structure_support
        ei_t, pr_t, rev_t = attribute_support

        self.view_s = AdaptiveHigherOrderGCN(
            num_nodes, in_dim, cfg.hidden_dim, cfg.embedding_dim, cfg.latent_dim,
            ei_s, pr_s, rev_s, cfg.dropout, cfg.lambda_sp, cfg.add_self_loops,
        )
        self.view_t = AdaptiveHigherOrderGCN(
            num_nodes, in_dim, cfg.hidden_dim, cfg.embedding_dim, cfg.latent_dim,
            ei_t, pr_t, rev_t, cfg.dropout, cfg.lambda_sp, cfg.add_self_loops,
        )
        self.fusion = GatedFusion(cfg.embedding_dim, getattr(cfg, "fusion_target", "mean"))
        self.cluster = ClusteringLayer(num_clusters, cfg.embedding_dim, cfg.student_t_alpha)

    def embed(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward through the two views and fusion (no clustering loss)."""
        z_s, l_s = self.view_s(features)
        z_t, l_t = self.view_t(features)
        z_fused, beta, l_fusion = self.fusion(z_s, z_t)
        return {
            "z_s": z_s, "z_t": z_t, "z_fused": z_fused,
            "beta": beta, "l_s": l_s, "l_t": l_t, "l_fusion": l_fusion,
        }

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Full forward including soft assignments ``q`` (Eq. 14)."""
        out = self.embed(features)
        out["q"] = self.cluster.soft_assign(out["z_fused"])
        return out
