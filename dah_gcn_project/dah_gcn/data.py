"""Datasets and graph operators for DAH-GCN.

This module provides

* :class:`AttributedGraph` -- a lightweight container (features, edges, labels).
* :func:`load_dataset` -- a synthetic generator (default, dependency-free) plus
  optional loaders for the real benchmarks used in the paper.
* graph operators implementing the dual-view construction (Eqs. 1, 5) and the
  higher-order hypergraph prior (Eq. 6) together with its sparse top-``k_h``
  support :math:`\\Omega^v` (Eq. 7).

All heavy construction is sparse (``scipy.sparse``) so the operators scale to
the large ArXiv graph, in line with the linear-in-``n`` complexity claimed in
Eq. (18).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

_EPS = 1e-12


# ===========================================================================
# Container
# ===========================================================================
@dataclass
class AttributedGraph:
    """An attributed graph ``G = (V, E, F)``.

    Attributes
    ----------
    features:
        Dense node-attribute matrix ``F`` of shape ``(n, d)`` (``float32``).
    edge_index:
        Undirected edge list ``(2, |E|)`` (``int64``); both directions present.
    labels:
        Ground-truth community labels ``(n,)`` (used **only** for evaluation).
    num_classes:
        Number of clusters ``K``.
    name:
        Dataset identifier.
    """

    features: torch.Tensor
    edge_index: torch.Tensor
    labels: torch.Tensor
    num_classes: int
    name: str = "graph"

    @property
    def num_nodes(self) -> int:
        return int(self.features.shape[0])

    @property
    def num_features(self) -> int:
        return int(self.features.shape[1])

    def adjacency_csr(self) -> sp.csr_matrix:
        """Return the binary, symmetric adjacency as a CSR matrix."""
        n = self.num_nodes
        ei = self.edge_index.cpu().numpy()
        data = np.ones(ei.shape[1], dtype=np.float32)
        a = sp.coo_matrix((data, (ei[0], ei[1])), shape=(n, n)).tocsr()
        a = a + a.T
        a.data[:] = 1.0
        a.setdiag(0.0)
        a.eliminate_zeros()
        return a


# ===========================================================================
# Dataset loaders
# ===========================================================================
def _make_synthetic(
    n: int,
    k: int,
    d: int,
    p_intra: float,
    p_inter: float,
    sep: float,
    rng: np.random.Generator,
) -> AttributedGraph:
    """Generate a planted-partition (SBM) attributed graph.

    Communities are balanced; edges follow intra/inter Bernoulli probabilities;
    features are class-conditional Gaussians whose means are ``sep`` apart. This
    yields a homophilous attributed graph with a known ground truth, suitable
    for smoke-testing the full pipeline without external downloads.
    """
    labels = np.repeat(np.arange(k), int(np.ceil(n / k)))[:n]
    rng.shuffle(labels)

    # --- structure: symmetric SBM ---
    rows, cols = [], []
    same = labels[:, None] == labels[None, :]
    prob = np.where(same, p_intra, p_inter)
    iu, ju = np.triu_indices(n, k=1)
    draw = rng.random(iu.shape[0]) < prob[iu, ju]
    rows = iu[draw]
    cols = ju[draw]
    edge_index = np.vstack(
        [np.concatenate([rows, cols]), np.concatenate([cols, rows])]
    ).astype(np.int64)

    # --- attributes: class-conditional Gaussians ---
    means = rng.normal(scale=sep, size=(k, d)).astype(np.float32)
    feats = means[labels] + rng.normal(scale=1.0, size=(n, d)).astype(np.float32)

    return AttributedGraph(
        features=torch.from_numpy(feats),
        edge_index=torch.from_numpy(edge_index),
        labels=torch.from_numpy(labels.astype(np.int64)),
        num_classes=k,
        name="synthetic",
    )


def _load_planetoid(name: str, root: str) -> AttributedGraph:
    """Load Cora/Citeseer/PubMed via torch-geometric (optional dependency)."""
    try:
        from torch_geometric.datasets import Planetoid
    except ImportError as exc:  # pragma: no cover - optional path
        raise ImportError(
            "Loading Planetoid datasets requires torch-geometric. "
            "Install it with `pip install torch-geometric`."
        ) from exc
    ds = Planetoid(root=root, name=name.capitalize())
    data = ds[0]
    return AttributedGraph(
        features=data.x.float(),
        edge_index=data.edge_index.long(),
        labels=data.y.long(),
        num_classes=int(ds.num_classes),
        name=name,
    )


def _load_ogbn_arxiv(root: str) -> AttributedGraph:
    """Load ogbn-arxiv via the OGB package (optional dependency)."""
    try:
        from ogb.nodeproppred import PygNodePropPredDataset
    except ImportError as exc:  # pragma: no cover - optional path
        raise ImportError(
            "Loading ArXiv requires the `ogb` package (`pip install ogb`)."
        ) from exc
    ds = PygNodePropPredDataset(name="ogbn-arxiv", root=root)
    data = ds[0]
    return AttributedGraph(
        features=data.x.float(),
        edge_index=data.edge_index.long(),
        labels=data.y.view(-1).long(),
        num_classes=int(data.y.max().item()) + 1,
        name="arxiv",
    )


def _load_npz(name: str, root: str) -> AttributedGraph:
    """Load Wiki/ACM from a local ``<name>.npz`` produced by the user.

    Expected arrays: ``features`` (n,d dense or via ``feat_data/feat_indices/
    feat_indptr/feat_shape`` for sparse), ``edge_index`` (2,|E|) and ``labels``
    (n,). This keeps non-Planetoid datasets reproducible without bundling data.
    """
    import os

    path = os.path.join(root, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Expected '{path}'. Provide a .npz with 'features', 'edge_index' "
            f"and 'labels' to use dataset '{name}'."
        )
    z = np.load(path, allow_pickle=True)
    feats = np.asarray(z["features"], dtype=np.float32)
    edge_index = np.asarray(z["edge_index"], dtype=np.int64)
    labels = np.asarray(z["labels"], dtype=np.int64).ravel()
    return AttributedGraph(
        features=torch.from_numpy(feats),
        edge_index=torch.from_numpy(edge_index),
        labels=torch.from_numpy(labels),
        num_classes=int(labels.max()) + 1,
        name=name,
    )


def load_dataset(cfg) -> AttributedGraph:
    """Dispatch to the appropriate loader given a :class:`DAHGCNConfig`."""
    name = cfg.dataset.lower()
    if name == "synthetic":
        rng = np.random.default_rng(cfg.seed)
        return _make_synthetic(
            cfg.syn_num_nodes,
            cfg.syn_num_classes,
            cfg.syn_num_features,
            cfg.syn_p_intra,
            cfg.syn_p_inter,
            cfg.syn_feature_sep,
            rng,
        )
    if name in {"cora", "citeseer", "pubmed"}:
        return _load_planetoid(name, cfg.data_root)
    if name in {"arxiv", "ogbn-arxiv"}:
        return _load_ogbn_arxiv(cfg.data_root)
    if name in {"wiki", "acm"}:
        return _load_npz(name, cfg.data_root)
    raise ValueError(f"Unknown dataset '{cfg.dataset}'.")


# ===========================================================================
# Graph operators
# ===========================================================================
def cosine_knn_incidence(
    features: torch.Tensor, k: int, include_self: bool = True
) -> sp.csr_matrix:
    """Build a cosine k-NN incidence/adjacency matrix (Eq. 5 / attribute view).

    Returns a sparse ``(n, n)`` matrix whose column ``i`` is the indicator of
    the k nearest neighbours of node ``i`` under cosine similarity. Used both as
    the attribute view and as the attribute-view hyperedge incidence ``B^t``.
    """
    x = features.detach().cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    xn = x / np.maximum(norm, _EPS)
    n = xn.shape[0]
    k_eff = min(k + (0 if include_self else 1), n)

    rows = np.empty(n * k_eff, dtype=np.int64)
    cols = np.empty(n * k_eff, dtype=np.int64)
    # Block the similarity computation to bound memory on large graphs.
    block = 2048
    ptr = 0
    for start in range(0, n, block):
        end = min(start + block, n)
        sim = xn[start:end] @ xn.T  # (b, n) cosine similarities
        # top-(k_eff) neighbours per row (indices, unordered)
        idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        for r in range(end - start):
            node = start + r
            neigh = idx[r]
            if not include_self:
                neigh = neigh[neigh != node][:k]
                if neigh.shape[0] < k:  # pad defensively (tiny graphs)
                    extra = np.setdiff1d(np.arange(n), neigh)[: k - neigh.shape[0]]
                    neigh = np.concatenate([neigh, extra])
            m = neigh.shape[0]
            rows[ptr : ptr + m] = neigh   # vertex (row of incidence)
            cols[ptr : ptr + m] = node    # hyperedge centred on `node`
            ptr += m
    rows, cols = rows[:ptr], cols[:ptr]
    inc = sp.coo_matrix(
        (np.ones(ptr, dtype=np.float32), (rows, cols)), shape=(n, n)
    ).tocsr()
    return inc


def rhop_incidence(adj_csr: sp.csr_matrix, r: int) -> sp.csr_matrix:
    """Build the r-hop hyperedge incidence ``B^s`` for the structure view.

    Hyperedge ``i`` collects every node reachable from ``i`` within ``r`` hops.
    Computed from binary reachability ``(A + I)^r`` (symmetric), so the incidence
    is symmetric and ``B^s_{ji}=1`` iff ``j`` lies in node ``i``'s r-hop ball.
    """
    n = adj_csr.shape[0]
    a = (adj_csr > 0).astype(np.float32)
    a = a + sp.eye(n, dtype=np.float32, format="csr")
    reach = a.copy()
    for _ in range(max(r - 1, 0)):
        reach = (reach @ a)
        reach.data[:] = 1.0  # binarise to keep it sparse and bounded
    reach = (reach > 0).astype(np.float32).tocsr()
    return reach  # symmetric incidence


def higher_order_from_incidence(
    inc: sp.csr_matrix, k_h: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the normalised higher-order adjacency (Eq. 6) and its top-``k_h``
    symmetric support (Eq. 7).

    Eq. (6):  ``A_H = D_v^{-1/2} B W D_e^{-1} B^T D_v^{-1/2}``  with ``W = I``.
    ``A_H`` is symmetric; we keep the largest ``k_h`` entries per row, take the
    union with the transpose to restore symmetry, drop the diagonal (self-loops
    are added explicitly during propagation), and return the support as an edge
    list with its (symmetric) prior weights.

    Returns
    -------
    edge_index : np.ndarray, shape (2, |Omega|)
    weight     : np.ndarray, shape (|Omega|,)  -- prior values [A_H]_{ij}
    """
    b = inc.tocsr().astype(np.float32)
    n = b.shape[0]
    dv = np.asarray(b.sum(axis=1)).ravel()          # vertex degrees (B 1)
    de = np.asarray(b.sum(axis=0)).ravel()          # hyperedge degrees (1^T B)
    de_inv = 1.0 / np.maximum(de, _EPS)
    dv_inv_sqrt = 1.0 / np.sqrt(np.maximum(dv, _EPS))

    # M = B De^{-1} B^T  (W = I)
    b_scaled = b.multiply(sp.csr_matrix(de_inv[None, :]))   # scale columns
    m = (b_scaled @ b.T).tocsr()
    # Row/column scaling by Dv^{-1/2}
    m = m.multiply(sp.csr_matrix(dv_inv_sqrt[:, None]))
    m = m.multiply(sp.csr_matrix(dv_inv_sqrt[None, :]))
    m = m.tocsr()
    m.setdiag(0.0)
    m.eliminate_zeros()

    # --- top-k_h per row ---
    rows, cols = [], []
    indptr, indices, data = m.indptr, m.indices, m.data
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        idx, val = indices[s:e], data[s:e]
        if idx.size == 0:
            continue
        if idx.size > k_h:
            sel = np.argpartition(val, -k_h)[-k_h:]
            idx = idx[sel]
        rows.append(np.full(idx.size, i, dtype=np.int64))
        cols.append(idx.astype(np.int64))
    if not rows:  # isolated graph edge-case
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)

    # --- symmetrise support by union with transpose ---
    sup = sp.coo_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n, n)
    )
    sup = (sup + sup.T).tocoo()
    ei = np.vstack([sup.row, sup.col]).astype(np.int64)
    mask = ei[0] != ei[1]
    ei = ei[:, mask]
    weight = np.asarray(m[ei[0], ei[1]]).ravel().astype(np.float32)
    return ei, weight


def build_view_support(
    graph: AttributedGraph, view: str, cfg
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct the higher-order support for one view.

    Parameters
    ----------
    view : {"structure", "attribute"}

    Returns
    -------
    edge_index : LongTensor (2, |Omega|) -- symmetric support Omega^v
    prior      : FloatTensor (|Omega|,)  -- prior weights [A_H^v]_{ij}
    rev_index  : LongTensor (|Omega|,)   -- position of the reverse edge (j, i)
    """
    if view == "structure":
        inc = rhop_incidence(graph.adjacency_csr(), cfg.hops_r)
    elif view == "attribute":
        inc = cosine_knn_incidence(graph.features, cfg.knn_k, include_self=True)
    else:  # pragma: no cover - guarded by caller
        raise ValueError(view)

    ei, w = higher_order_from_incidence(inc, cfg.hyper_kh)
    rev = _reverse_edge_index(ei, graph.num_nodes)
    return (
        torch.from_numpy(ei).long(),
        torch.from_numpy(w).float(),
        torch.from_numpy(rev).long(),
    )


def _reverse_edge_index(edge_index: np.ndarray, n: int) -> np.ndarray:
    """For a symmetric edge set, return indices mapping (i,j) -> (j,i).

    Uses a sort + searchsorted on the linearised keys; every reverse edge is
    guaranteed to exist because the support is symmetric.
    """
    i, j = edge_index[0].astype(np.int64), edge_index[1].astype(np.int64)
    key = i * n + j
    rev_key = j * n + i
    order = np.argsort(key, kind="stable")
    pos = np.searchsorted(key[order], rev_key)
    return order[pos].astype(np.int64)
