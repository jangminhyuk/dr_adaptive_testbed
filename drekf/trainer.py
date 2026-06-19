"""Train the adapter through the differentiable EKF.

Loss (per sequence, over post-warmup steps), mirroring the production trainer:

    pos_loss = mean ||est_pos - gt_pos||^2          # tracks ground truth
    cal_loss = (mean(NIS) - 1)^2                     # calibrates R_hat (NIS->1)
    reg      = lam_mu_v*mean(mu_v^2)                 # keep mu_v small unless useful
             + lam_R*mean((log_R - log_R_default)^2) # keep R near nominal
             + lam_mu_w*mean(||mu_w||^2)             # keep process bias small "
             + lam_Q*mean(||Q_acc - Q_nominal||_F^2) # keep Q near nominal "
    loss     = pos_loss + lam_cal*cal_loss + reg

All four heads sit behind small regularizers anchored at the defaults, so the
adapter only moves a head off-default when it earns its keep on pos/cal loss.

DR is never used here -- it is test-time only.
"""

from dataclasses import dataclass
import torch

from .filter import run_filter


@dataclass
class TrainConfig:
    epochs: int = 40
    lr: float = 3e-3
    lam_cal: float = 0.1
    lam_mu_v: float = 1e-3
    lam_R: float = 1e-4
    lam_mu_w: float = 1e-2
    lam_Q: float = 1e-1
    grad_clip: float = 1.0
    warmup: int = 20
    device: str = "cpu"
    verbose: bool = True


def _seq_loss(adapter, seq, cfg: TrainConfig):
    out = run_filter(seq, adapter=adapter, dr=None,
                     device=cfg.device, warmup=cfg.warmup)
    m = out["mask"]
    msum = m.sum().clamp(min=1.0)

    pos_err = ((out["est_pos"] - out["gt_pos"]) ** 2).sum(dim=1)   # (N,)
    pos_loss = (pos_err * m).sum() / msum

    nis_mean = (out["nis"] * m).sum() / msum
    cal_loss = (nis_mean - 1.0) ** 2

    log_R_default = adapter.cfg.log_R_default
    mu_w_sq = (out["mu_w"] ** 2).sum(dim=1)                          # (N,)
    Q_dev = ((out["Q_acc"] - out["Q_acc_nom"]) ** 2).sum(dim=(1, 2))  # (N,)
    reg = (cfg.lam_mu_v * ((out["mu_v"] ** 2) * m).sum() / msum
           + cfg.lam_R * (((out["log_R"] - log_R_default) ** 2) * m).sum() / msum
           + cfg.lam_mu_w * (mu_w_sq * m).sum() / msum
           + cfg.lam_Q * (Q_dev * m).sum() / msum)

    loss = pos_loss + cfg.lam_cal * cal_loss + reg
    return loss, {"pos": float(pos_loss.detach()),
                  "cal": float(cal_loss.detach()),
                  "nis": float(nis_mean.detach())}


def train_adapter(adapter, train_seqs, val_seqs=None, cfg: TrainConfig = None):
    cfg = cfg or TrainConfig()
    adapter = adapter.to(cfg.device)
    opt = torch.optim.Adam(adapter.parameters(), lr=cfg.lr)

    for ep in range(cfg.epochs):
        adapter.train()
        ep_loss = 0.0
        for seq in train_seqs:
            opt.zero_grad()
            loss, _ = _seq_loss(adapter, seq, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), cfg.grad_clip)
            opt.step()
            ep_loss += float(loss.detach())
        ep_loss /= len(train_seqs)

        if cfg.verbose and (ep % 5 == 0 or ep == cfg.epochs - 1):
            msg = f"[ep {ep:3d}] train_loss={ep_loss:.4f}"
            if val_seqs:
                msg += f"  {_eval_msg(adapter, val_seqs, cfg)}"
            print(msg)
    return adapter


@torch.no_grad()
def _eval_msg(adapter, seqs, cfg):
    from .filter import rmse, mean_nis
    adapter.eval()
    rs = [rmse(run_filter(s, adapter=adapter, device=cfg.device,
                          warmup=cfg.warmup)) for s in seqs]
    ns = [mean_nis(run_filter(s, adapter=adapter, device=cfg.device,
                              warmup=cfg.warmup)) for s in seqs]
    return f"val_rmse={sum(rs)/len(rs):.4f} val_nis={sum(ns)/len(ns):.3f}"
