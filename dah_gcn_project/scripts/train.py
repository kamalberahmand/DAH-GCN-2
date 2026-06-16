#!/usr/bin/env python3
"""Command-line entry point for training/evaluating DAH-GCN.

Examples
--------
# Smoke test on the built-in synthetic graph (no downloads required):
python -m scripts.train --dataset synthetic --max_epochs 100

# Train on Cora (requires torch-geometric):
python -m scripts.train --config configs/cora.yaml

# Override any field on the command line:
python -m scripts.train --dataset synthetic --lr 5e-4 --seed 7
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

# Allow running as a script from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dah_gcn.config import DAHGCNConfig  # noqa: E402
from dah_gcn.trainer import Trainer  # noqa: E402


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train DAH-GCN.")
    p.add_argument("--config", type=str, default=None, help="Path to a YAML config.")
    # Auto-expose every config field as an optional CLI override.
    for f in dataclasses.fields(DAHGCNConfig):
        if f.type is bool or f.type == "bool":
            p.add_argument(f"--{f.name}", type=lambda x: x.lower() in {"1", "true", "yes"}, default=None)
        else:
            p.add_argument(f"--{f.name}", type=type(f.default) if f.default is not None else str, default=None)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    cfg = DAHGCNConfig.from_yaml(args.config) if args.config else DAHGCNConfig()

    # Apply CLI overrides (anything explicitly provided).
    overrides = {
        f.name: getattr(args, f.name)
        for f in dataclasses.fields(DAHGCNConfig)
        if getattr(args, f.name, None) is not None
    }
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)

    trainer = Trainer(cfg)
    results = trainer.fit()

    out_dir = os.path.join(cfg.log_dir, cfg.experiment_name)
    os.makedirs(out_dir, exist_ok=True)
    cfg.save(os.path.join(out_dir, "config.yaml"))
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {"best_metrics": results["best_metrics"],
             "final_metrics": results["final_metrics"]},
            fh, indent=2,
        )
    print("\nFinal metrics:", json.dumps(results["final_metrics"], indent=2))


if __name__ == "__main__":
    main()
