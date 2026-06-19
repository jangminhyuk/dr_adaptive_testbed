"""Minimal DR-MMSE + adaptive-filter testbed on synthetic mismatch data."""

from .synthetic import (
    SystemConfig, MismatchConfig, REGIMES,
    generate_sequence, make_dataset,
)
from .adapter import AdapterConfig, GRUAdapter, build_feature_dim, default_log_R
from .filter import run_filter, rmse, mean_nis, get_solver, add_solver_to_path
from .trainer import TrainConfig, train_adapter

__all__ = [
    "SystemConfig", "MismatchConfig", "REGIMES",
    "generate_sequence", "make_dataset",
    "AdapterConfig", "GRUAdapter", "build_feature_dim", "default_log_R",
    "run_filter", "rmse", "mean_nis", "get_solver", "add_solver_to_path",
    "TrainConfig", "train_adapter",
]
