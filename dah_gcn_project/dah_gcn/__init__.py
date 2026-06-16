"""DAH-GCN: Dual Adaptive Higher-Order Graph Convolutional Network.

Reference implementation for attributed graph clustering.
"""
import warnings as _warnings

# Harmless CPU sparse-tensor invariant notice emitted by torch.sparse on coalesce.
_warnings.filterwarnings(
    "ignore", message="Sparse invariant checks are implicitly disabled.*"
)

from .config import DAHGCNConfig
from .data import AttributedGraph, build_view_support, load_dataset
from .metrics import cluster_metrics, clustering_accuracy
from .model import (
    AdaptiveHigherOrderGCN,
    ClusteringLayer,
    DAHGCN,
    GatedFusion,
)
from .trainer import Trainer
from .utils import get_logger, set_seed

__all__ = [
    "DAHGCNConfig",
    "AttributedGraph",
    "load_dataset",
    "build_view_support",
    "cluster_metrics",
    "clustering_accuracy",
    "AdaptiveHigherOrderGCN",
    "GatedFusion",
    "ClusteringLayer",
    "DAHGCN",
    "Trainer",
    "set_seed",
    "get_logger",
]

__version__ = "1.0.0"
