"""Adaptive noise-parameter module (a minimal theta-MUSE template).

Given a causal stream of per-measurement features, the adapter predicts, for the
*current* measurement, two corrections:

    mu_v   : measurement-noise MEAN correction (subtracted from the innovation)
    log_R  : log measurement-noise VARIANCE used in the update

It is an online module: one GRU step per measurement, carrying hidden state, so
it can run inside the differentiable filter loop during training and inside the
numpy filter at deployment.

Design choices copied from the production theta-MUSE adapter:
  * heads are ZERO-INITIALISED, so at the start of training the adapter emits
    mu_v = 0 and log_R = log_R_default -> the filter behaves exactly like the
    vanilla baseline, and gradients pull it toward better regimes.
  * predictions are offsets from sensible defaults, not absolute values.

Replace this class with your own module; keep the (feat) -> (mu_v, log_R)
contract and the filter/trainer will not change.
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn


@dataclass
class AdapterConfig:
    feat_dim: int = 10            # set by the filter (see build_feature_dim)
    hidden: int = 64
    log_R_default: float = 0.0    # set to log(sigma_r_nom**2) by the caller
    log_R_min: float = -8.0       # R in [3e-4, ...]
    log_R_max: float = 4.0


def build_feature_dim(n_anchors):
    """Feature layout produced by drekf.filter.make_features (keep in sync)."""
    return 6 + n_anchors


class GRUAdapter(nn.Module):
    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = nn.LayerNorm(cfg.feat_dim)
        self.cell = nn.GRUCell(cfg.feat_dim, cfg.hidden)
        self.head_mu_v = nn.Linear(cfg.hidden, 1)
        self.head_log_R = nn.Linear(cfg.hidden, 1)
        # Zero-init heads: start at (mu_v=0, log_R=log_R_default).
        for head in (self.head_mu_v, self.head_log_R):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def init_hidden(self, batch=1, device=None, dtype=torch.float32):
        return torch.zeros(batch, self.cfg.hidden, device=device, dtype=dtype)

    def forward(self, feat, hidden):
        """One online step.

        feat   : (B, feat_dim)
        hidden : (B, hidden)
        returns mu_v (B,), log_R (B,), hidden (B, hidden)
        """
        h = self.cell(self.norm(feat), hidden)
        mu_v = self.head_mu_v(h).squeeze(-1)
        log_R = self.cfg.log_R_default + self.head_log_R(h).squeeze(-1)
        log_R = torch.clamp(log_R, self.cfg.log_R_min, self.cfg.log_R_max)
        return mu_v, log_R, h


def default_log_R(sigma_r_nom):
    return math.log(sigma_r_nom ** 2)
