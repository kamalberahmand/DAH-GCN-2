"""Training / validation / evaluation pipeline for DAH-GCN (Algorithm 1)."""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

import numpy as np
import torch

from .config import DAHGCNConfig
from .data import AttributedGraph, build_view_support, load_dataset
from .metrics import cluster_metrics
from .model import DAHGCN
from .utils import get_logger, set_seed


class Trainer:
    """End-to-end trainer realising the optimisation of Eq. (17).

    Usage
    -----
    >>> cfg = DAHGCNConfig(dataset="synthetic", max_epochs=50)
    >>> trainer = Trainer(cfg)
    >>> results = trainer.fit()
    """

    def __init__(self, cfg: DAHGCNConfig, graph: Optional[AttributedGraph] = None) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.resolved_device())
        os.makedirs(cfg.log_dir, exist_ok=True)
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
        self.logger = get_logger(
            "dah_gcn",
            log_file=os.path.join(cfg.log_dir, f"{cfg.experiment_name}.log"),
        )

        set_seed(cfg.seed)
        self.graph = graph if graph is not None else load_dataset(cfg)
        self.num_clusters = int(cfg.num_classes or self.graph.num_classes)

        self.features = self.graph.features.to(self.device)
        self.labels = self.graph.labels.cpu().numpy()

        self.logger.info(
            "Dataset=%s | n=%d, d=%d, K=%d, |E|=%d",
            self.graph.name, self.graph.num_nodes, self.graph.num_features,
            self.num_clusters, self.graph.edge_index.shape[1] // 2,
        )

        self.model = self._build_model().to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

    # ------------------------------------------------------------------ #
    def _build_model(self) -> DAHGCN:
        self.logger.info("Building higher-order supports (Omega^s, Omega^t)...")
        t0 = time.time()
        sup_s = tuple(t.to(self.device) for t in build_view_support(self.graph, "structure", self.cfg))
        sup_t = tuple(t.to(self.device) for t in build_view_support(self.graph, "attribute", self.cfg))
        self.logger.info(
            "Support built in %.2fs | |Omega^s|=%d, |Omega^t|=%d",
            time.time() - t0, sup_s[0].shape[1], sup_t[0].shape[1],
        )
        return DAHGCN(
            num_nodes=self.graph.num_nodes,
            in_dim=self.graph.num_features,
            num_clusters=self.num_clusters,
            structure_support=sup_s,
            attribute_support=sup_t,
            cfg=self.cfg,
        )

    # ------------------------------------------------------------------ #
    def _total_loss(
        self, out: Dict[str, torch.Tensor], target_p: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Compose Eq. (17) and the clustering term (Eqs. 14-16).

        ``target_p`` is the cached, detached self-training target (Eq. 15). It
        is refreshed on the centroid-update schedule rather than every step;
        chasing a target recomputed every iteration makes the KL self-training
        collapse to a degenerate assignment (a well-known DEC failure mode).
        """
        q = out["q"]
        l_cluster = self.model.cluster.kl_loss(q, target_p)
        total = (
            self.cfg.lambda1 * out["l_s"]
            + self.cfg.lambda2 * out["l_t"]
            + self.cfg.lambda3 * out["l_fusion"]
            + self.cfg.lambda4 * l_cluster
        )
        return {"total": total, "l_cluster": l_cluster}

    @torch.no_grad()
    def _evaluate(self) -> Dict[str, float]:
        self.model.eval()
        out = self.model(self.features)
        pred = out["q"].argmax(dim=1).cpu().numpy()
        return cluster_metrics(self.labels, pred)

    # ------------------------------------------------------------------ #
    def fit(self) -> Dict[str, object]:
        """Run Algorithm 1 and return final metrics, predictions and history."""
        cfg = self.cfg

        # --- Initialise centroids via k-means++ on a first forward pass. ---
        self.model.eval()
        with torch.no_grad():
            z0 = self.model.embed(self.features)["z_fused"]
        self.model.cluster.initialise(z0, cfg.kmeans_n_init, cfg.seed)
        q0 = self.model.cluster.soft_assign(z0)
        target_p = self.model.cluster.target_distribution(q0).detach()
        prev_pred = q0.argmax(dim=1)

        history = []
        ckpt_path = os.path.join(cfg.ckpt_dir, f"{cfg.experiment_name}_final.pt")
        best_delta = float("inf")
        best_state = None
        best_metrics: Dict[str, float] = {}

        for epoch in range(1, cfg.max_epochs + 1):
            self.model.train()
            self.optimizer.zero_grad()
            out = self.model(self.features)
            losses = self._total_loss(out, target_p)
            losses["total"].backward()
            self.optimizer.step()

            # Refresh centroids AND the cached self-training target together
            # (Algorithm 1, line 10): keeps the KL target fixed between updates.
            if epoch % cfg.centroid_update_interval == 0:
                with torch.no_grad():
                    emb = self.model.embed(self.features)["z_fused"]
                    q = self.model.cluster.soft_assign(emb)
                    self.model.cluster.update_centroids(emb, q)
                    q = self.model.cluster.soft_assign(emb)
                    target_p = self.model.cluster.target_distribution(q).detach()

            # Assignment-change convergence check (Algorithm 1, line 12).
            with torch.no_grad():
                cur_pred = self.model(self.features)["q"].argmax(dim=1)
                changed = (cur_pred != prev_pred).float().mean().item()
                prev_pred = cur_pred

            total = float(losses["total"].item())
            record = {"epoch": epoch, "total": total,
                      "l_cluster": float(losses["l_cluster"].item()),
                      "delta_assign": changed}
            if epoch % cfg.eval_interval == 0 or epoch == 1:
                m = self._evaluate()
                record.update(m)
                self.logger.info(
                    "epoch %3d | loss %.4f | NMI %.4f ARI %.4f ACC %.4f | dassign %.4f",
                    epoch, total, m["nmi"], m["ari"], m["acc"], changed,
                )
            history.append(record)

            # Model selection for an *unsupervised* objective: pick the most
            # stable assignment (smallest change), not the lowest loss -- a lower
            # total loss does not imply a better partition.
            if epoch >= cfg.min_epochs and changed <= best_delta:
                best_delta = changed
                best_metrics = self._evaluate()
                best_state = {k: v.detach().cpu().clone()
                              for k, v in self.model.state_dict().items()}

            # Convergence: assignment stabilised.
            if epoch >= cfg.min_epochs and changed < cfg.convergence_tol:
                self.logger.info("Converged at epoch %d (assignment change < tol).", epoch)
                break

        # Use the most stable checkpoint as the final model.
        if best_state is not None:
            self.model.load_state_dict(best_state)
        final = self._evaluate()
        with torch.no_grad():
            pred = self.model(self.features)["q"].argmax(dim=1).cpu().numpy()
        torch.save({"model": self.model.state_dict(), "config": cfg.to_dict(),
                    "metrics": final}, ckpt_path)

        self.logger.info(
            "DONE | final NMI %.4f ARI %.4f ACC %.4f",
            final["nmi"], final["ari"], final["acc"],
        )
        return {
            "best_metrics": best_metrics or final,
            "final_metrics": final,
            "predictions": pred,
            "history": history,
            "checkpoint": ckpt_path,
        }
