"""Differentiable EKF for the 2-D range-nav system, with a test-time DR branch.

State x = [px, py, vx, vy].  Constant-velocity process driven by a commanded
acceleration u_cmd; scalar range measurements to one anchor per step.

The adapter supplies four noise corrections (see drekf.adapter):
  * measurement side, used in the UPDATE step:  mu_v (mean), R (variance)
  * process side, used in the PREDICT step:      mu_w (accel bias), Q_acc (2x2 cov)

Process-side corrections are applied with a one-step lag (the adapter sees a
measurement, then its mu_w / Q_acc drive the *next* predict) -- this mirrors the
rolling online deployment and keeps the loop causal.

Modes:
  * baseline  : all defaults, standard Kalman update         (eval / train)
  * adaptive  : mu_v, R, mu_w, Q_acc from the adapter         (eval / train)
  * DR        : worst-case prior/innovation from the C++ DR-MMSE-TAC *factored*
                solver over Bures-Wasserstein balls (theta_w on Q_acc,
                theta_v on R)                                 (eval only)

DR is never in the training loop (test-time only), matching production.
"""

import math
import os
import sys
import numpy as np
import torch


# -----------------------------------------------------------------------------
# C++ DR-MMSE solver loading (built via solver/build.sh -> dr_ekf_cpp*.so)
# -----------------------------------------------------------------------------
_SOLVER = None


def add_solver_to_path():
    here = os.path.dirname(os.path.abspath(__file__))
    build = os.path.join(here, os.pardir, "solver", "build")
    if os.path.isdir(build) and build not in sys.path:
        sys.path.insert(0, build)


def get_solver():
    global _SOLVER
    if _SOLVER is None:
        add_solver_to_path()
        try:
            import dr_ekf_cpp  # noqa: E402
        except ImportError as e:
            raise ImportError(
                "Could not import dr_ekf_cpp. Build it first:\n"
                "    cd dr_adaptive_testbed/solver && ./build.sh\n"
                f"(original error: {e})")
        _SOLVER = dr_ekf_cpp
    return _SOLVER


# -----------------------------------------------------------------------------
# Process matrices
# -----------------------------------------------------------------------------
def process_matrices(dt, sigma_a, device, dtype=torch.float32):
    """Return F (4x4), B (4x2 accel->state), Q_acc_nominal (2x2)."""
    F = torch.tensor([[1, 0, dt, 0], [0, 1, 0, dt],
                      [0, 0, 1, 0], [0, 0, 0, 1]], device=device, dtype=dtype)
    B = torch.tensor([[0.5 * dt ** 2, 0], [0, 0.5 * dt ** 2],
                      [dt, 0], [0, dt]], device=device, dtype=dtype)
    Q_acc_nom = sigma_a ** 2 * torch.eye(2, device=device, dtype=dtype)
    return F, B, Q_acc_nom


def make_features(pre_innov, S_nom, R_nom, h, dt, anchor_idx, n_anchors, device):
    """Causal per-step feature vector consumed by the adapter (dim 6 + M).

    Keep in sync with adapter.build_feature_dim.
    """
    onehot = torch.zeros(n_anchors, device=device)
    onehot[anchor_idx] = 1.0
    base = torch.stack([
        pre_innov / torch.sqrt(S_nom + 1e-9),     # normalised nominal innovation
        pre_innov,                                # raw innovation (m)
        torch.log(S_nom + 1e-9),
        torch.tensor(math.log(R_nom + 1e-9), device=device),
        h / 10.0,                                 # scaled predicted range
        torch.tensor(float(dt), device=device),
    ])
    return torch.cat([base, onehot]).unsqueeze(0)  # (1, 6+M)


# -----------------------------------------------------------------------------
# Filter run
# -----------------------------------------------------------------------------
def run_filter(seq, adapter=None, dr=None, device="cpu", warmup=20):
    """Run the EKF over one sequence.

    seq      : dict from drekf.synthetic
    adapter  : None (baseline) or a GRUAdapter (adaptive)
    dr       : None or (theta_w, theta_v) -> use the C++ DR-MMSE solver (eval only)
    warmup   : steps excluded from the position loss / RMSE (filter settling)

    Returns a dict of torch tensors. DR mode is run detached (no autograd
    through the C++ solver).
    """
    dtype = torch.float32
    dt = float(seq["dt"])
    N = len(seq["z"])
    n_anchors = seq["anchors"].shape[0]
    sigma_a = float(seq["sigma_a"])
    R_nom = float(seq["sigma_r_nom"]) ** 2

    F, B, Q_acc_nom = process_matrices(dt, sigma_a, device, dtype)
    u_cmd = torch.as_tensor(seq["u_cmd"], device=device, dtype=dtype)
    z = torch.as_tensor(seq["z"], device=device, dtype=dtype)
    anchors = torch.as_tensor(seq["anchors"], device=device, dtype=dtype)
    aidx = seq["anchor_idx"]
    gt_pos = torch.as_tensor(seq["gt_pos"], device=device, dtype=dtype)
    gt_vel = torch.as_tensor(seq["gt_vel"], device=device, dtype=dtype)

    # Initial estimate: true initial state, moderate covariance.
    x = torch.cat([gt_pos[0], gt_vel[0]]).clone()
    P = torch.eye(4, device=device, dtype=dtype) * 0.5
    I4 = torch.eye(4, device=device, dtype=dtype)

    # Process-side params, applied (one-step lagged) in the predict step.
    mu_w = torch.zeros(2, device=device, dtype=dtype)
    Q_acc = Q_acc_nom.clone()

    hidden = adapter.init_hidden(1, device, dtype) if adapter is not None else None
    if dr is not None:
        solver = get_solver()
        B_np = B.detach().cpu().numpy().astype(np.float64)

    est_pos, nis_l, mu_v_l, logR_l, mu_w_l, Q_l = [], [], [], [], [], []

    for k in range(N):
        # --- predict (uses current, possibly lagged, mu_w and Q_acc) ---
        x_pred = F @ x + B @ (u_cmd[k] + mu_w)
        APA = F @ P @ F.T
        APA = 0.5 * (APA + APA.T)
        Q_state = B @ Q_acc @ B.T
        P_prior = APA + Q_state

        # --- measurement geometry (linearise range about x_pred) ---
        a = anchors[aidx[k]]
        d = x_pred[:2] - a
        h = torch.linalg.norm(d) + 1e-9
        H = torch.stack([d[0] / h, d[1] / h,
                         torch.zeros((), device=device),
                         torch.zeros((), device=device)])           # (4,)

        S_nom = H @ P_prior @ H + R_nom
        pre_innov = z[k] - h

        # --- adapter: mu_v/R for THIS update; mu_w/Q_acc for the NEXT predict ---
        if adapter is not None:
            feat = make_features(pre_innov, S_nom, R_nom, h, dt,
                                 int(aidx[k]), n_anchors, device)
            mu_v, log_R, mu_w_next, Q_acc_next, hidden = adapter(feat, hidden)
            mu_v, log_R = mu_v.squeeze(0), log_R.squeeze(0)
            mu_w_next, Q_acc_next = mu_w_next.squeeze(0), Q_acc_next.squeeze(0)
            R = torch.exp(log_R)
        else:
            mu_v = torch.zeros((), device=device)
            log_R = torch.tensor(math.log(R_nom), device=device)
            R = torch.tensor(R_nom, device=device)
            mu_w_next, Q_acc_next = mu_w, Q_acc

        innov = z[k] - h - mu_v

        # --- update ---
        if dr is None:
            S = H @ P_prior @ H + R
            K = (P_prior @ H) / S                                   # (4,)
            x = x_pred + K * innov
            IKH = I4 - torch.outer(K, H)
            P = IKH @ P_prior @ IKH.T + R * torch.outer(K, K)
        else:
            theta_w, theta_v = dr
            res = solver.solve_dr_mmse_tac_factored(
                APA.detach().cpu().numpy().astype(np.float64),
                H.detach().cpu().numpy().astype(np.float64).reshape(1, 4),
                [B_np],
                Q_acc.detach().cpu().numpy().astype(np.float64),
                np.array([[float(R.detach())]], dtype=np.float64),
                float(theta_w), float(theta_v))
            wcXprior = torch.tensor(np.array(res.wc_Xprior), device=device,
                                    dtype=dtype)
            wcSv = float(res.wc_Sigma_v[0, 0])
            S = H @ wcXprior @ H + wcSv
            K = (wcXprior @ H) / S
            x = x_pred + K * innov
            P = torch.tensor(np.array(res.wc_Xpost), device=device, dtype=dtype)

        est_pos.append(x[:2])
        nis_l.append((innov ** 2) / (S + 1e-9))
        mu_v_l.append(mu_v)
        logR_l.append(log_R)
        mu_w_l.append(mu_w_next)        # the adapter's process-mean prediction
        Q_l.append(Q_acc_next)          # the adapter's process-cov prediction

        # advance process-side params for the next predict
        mu_w, Q_acc = mu_w_next, Q_acc_next

    mask = torch.zeros(N, device=device, dtype=dtype)
    mask[warmup:] = 1.0
    return {
        "est_pos": torch.stack(est_pos),       # (N, 2)
        "gt_pos": gt_pos,                       # (N, 2)
        "nis": torch.stack(nis_l),             # (N,)
        "mu_v": torch.stack(mu_v_l),           # (N,)
        "log_R": torch.stack(logR_l),          # (N,)
        "mu_w": torch.stack(mu_w_l),           # (N, 2)
        "Q_acc": torch.stack(Q_l),             # (N, 2, 2)
        "Q_acc_nom": Q_acc_nom,                # (2, 2)
        "mask": mask,                          # (N,) 1 after warmup
    }


def rmse(out):
    """Position RMSE over the post-warmup mask (scalar float)."""
    m = out["mask"].bool()
    err = (out["est_pos"][m].detach() - out["gt_pos"][m]) ** 2
    return float(torch.sqrt(err.sum(dim=1).mean()))


def mean_nis(out):
    m = out["mask"].bool()
    return float(out["nis"][m].detach().mean())
