"""Adaptive noise-parameter module (a minimal theta-MUSE template).

Given a causal stream of per-measurement features, the adapter predicts four
noise corrections, matching the production theta-MUSE head set:

    mu_v   : measurement-noise MEAN correction (subtracted from the innovation)
    log_R  : log measurement-noise VARIANCE used in the update
    mu_w   : process MEAN correction (acceleration bias, added in predict)
    Q_acc  : process-noise COVARIANCE in the reduced acceleration space (2x2 PSD)

Measurement-side heads (mu_v, log_R) act in the UPDATE step; process-side heads
(mu_w, Q_acc) act in the PREDICT step. It is an online module: one GRU step per
measurement, carrying hidden state.

Design choices copied from the production theta-MUSE adapter:
  * heads are ZERO-INITIALISED, so at the start of training the adapter emits the
    defaults (mu_v=0, log_R=log_R_default, mu_w=0, Q_acc=nominal) -> the filter
    behaves exactly like the vanilla baseline, and gradients pull it away.
  * predictions are offsets from sensible defaults, not absolute values.
  * Q_acc is built from a positive-definite parametrisation (per-axis log-std +
    bounded correlation) so it is always a valid covariance.

Replace this class with your own module; keep the
(feat) -> (mu_v, log_R, mu_w, Q_acc) contract and the rest does not change.
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn


@dataclass
class AdapterConfig:
    feat_dim: int = 10            # set by the filter (see build_feature_dim)
    hidden: int = 64
    log_R_default: float = 0.0    # log(sigma_r_nom**2); set by the caller
    log_R_min: float = -8.0
    log_R_max: float = 4.0
    sigma_a: float = 0.1          # nominal process accel std (Q_acc default)
    mu_w_max: float = 2.0         # bound on |accel bias| (m/s^2)
    q_log_lim: float = 4.0        # bound on the Q log-scale factor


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
        self.head_mu_w = nn.Linear(cfg.hidden, 2)   # accel bias (2,)
        self.head_Q = nn.Linear(cfg.hidden, 3)      # [log-std x2, corr] -> 2x2 PSD
        # Zero-init every head: start at the defaults (== baseline filter).
        for head in (self.head_mu_v, self.head_log_R, self.head_mu_w, self.head_Q):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def init_hidden(self, batch=1, device=None, dtype=torch.float32):
        return torch.zeros(batch, self.cfg.hidden, device=device, dtype=dtype)

    def _build_Q(self, raw):
        """raw: (B, 3) -> Q_acc: (B, 2, 2) PSD; zero raw -> nominal sigma_a^2 I."""
        lim = self.cfg.q_log_lim
        a0 = torch.clamp(raw[..., 0], -lim, lim)
        a1 = torch.clamp(raw[..., 1], -lim, lim)
        s0 = self.cfg.sigma_a * torch.exp(0.5 * a0)         # per-axis std (B,)
        s1 = self.cfg.sigma_a * torch.exp(0.5 * a1)
        rho = 0.95 * torch.tanh(raw[..., 2])                # correlation in (-0.95, 0.95)
        q00, q11 = s0 ** 2, s1 ** 2
        q01 = rho * s0 * s1
        row0 = torch.stack([q00, q01], dim=-1)
        row1 = torch.stack([q01, q11], dim=-1)
        return torch.stack([row0, row1], dim=-2)            # (B, 2, 2)

    def forward(self, feat, hidden):
        """One online step.

        feat   : (B, feat_dim)
        hidden : (B, hidden)
        returns mu_v (B,), log_R (B,), mu_w (B, 2), Q_acc (B, 2, 2), hidden
        """
        h = self.cell(self.norm(feat), hidden)
        mu_v = self.head_mu_v(h).squeeze(-1)
        log_R = self.cfg.log_R_default + self.head_log_R(h).squeeze(-1)
        log_R = torch.clamp(log_R, self.cfg.log_R_min, self.cfg.log_R_max)
        mu_w = self.cfg.mu_w_max * torch.tanh(self.head_mu_w(h))   # (B, 2)
        Q_acc = self._build_Q(self.head_Q(h))                      # (B, 2, 2)
        return mu_v, log_R, mu_w, Q_acc, h


def default_log_R(sigma_r_nom):
    return math.log(sigma_r_nom ** 2)
