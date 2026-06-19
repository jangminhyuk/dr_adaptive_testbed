"""Train one adapter on synthetic data from a chosen mismatch regime.

Example:
    python experiments/train.py --regime all --epochs 40 --out runs/adapter_all.pt
"""

import argparse
import os
import sys

import torch
torch.set_num_threads(1)   # tiny matrices: 1 thread is far faster than many

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from drekf import (SystemConfig, REGIMES, make_dataset, AdapterConfig,
                   GRUAdapter, build_feature_dim, default_log_R,
                   TrainConfig, train_adapter)


def build_adapter(system: SystemConfig, hidden=64):
    cfg = AdapterConfig(
        feat_dim=build_feature_dim(len(system.anchors)),
        hidden=hidden,
        log_R_default=default_log_R(system.sigma_r_nom),
        sigma_a=system.sigma_a,
    )
    return GRUAdapter(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=list(REGIMES), default="all")
    ap.add_argument("--n_train", type=int, default=16)
    ap.add_argument("--n_val", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/adapter.pt")
    args = ap.parse_args()

    system = SystemConfig()
    mismatch = REGIMES[args.regime]
    train_seqs = make_dataset(args.n_train, system, mismatch, seed0=args.seed)
    val_seqs = make_dataset(args.n_val, system, mismatch, seed0=args.seed + 1000)

    adapter = build_adapter(system, hidden=args.hidden)
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr)
    train_adapter(adapter, train_seqs, val_seqs, cfg)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "model_state": adapter.state_dict(),
        "adapter_cfg": adapter.cfg,
        "system": system,
        "regime": args.regime,
    }, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
