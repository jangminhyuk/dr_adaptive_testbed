"""Synthetic dataset for the DR-MMSE / adaptive-filter decision study.

A 2-D planar navigation system observed by *range* measurements to a small set
of fixed anchors (a minimal, self-contained analogue of the UWB TDoA setup).

The point of this generator is to inject *controllable* mismatch between what
the filter assumes and what the data actually has, on BOTH the measurement and
the process side (one knob per adapter head):

  measurement side (act in the UPDATE step):
  - meas_bias       : systematic range bias the filter doesn't know
                                                    (-> the mu_v head should fix)
  - meas_cov_scale  : range noise heavier/lighter than nominal R
                                                    (-> the R_hat head should fix;
                                                       DR theta_v should hedge)

  process side (act in the PREDICT step):
  - proc_bias       : constant accel bias on the true dynamics
                                                    (-> the mu_w head should fix)
  - proc_cov_scale  : true accel-noise std heavier/lighter than nominal Q
                                                    (-> the Q_hat head should fix;
                                                       DR theta_w should hedge)

Each knob defaults to "no mismatch", so a config with everything default is the
matched case. Everything is plain numpy and returns a dict; replace
`make_dataset` with your own loader (returning the same keys) to use real data.
"""

from dataclasses import dataclass, field
import numpy as np


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
@dataclass
class SystemConfig:
    """Ground-truth system + the filter's *nominal* noise assumptions."""
    dt: float = 0.1                       # s per step
    n_steps: int = 600                    # steps per sequence
    radius: float = 5.0                   # nominal circular trajectory radius (m)
    omega: float = 0.30                   # angular speed (rad/s)
    sigma_a: float = 0.10                 # TRUE process accel-noise std (m/s^2);
                                          #   also the filter's nominal Q -> matched.
    sigma_r_nom: float = 0.30             # filter's ASSUMED range-noise std (m)
    anchors: np.ndarray = field(default_factory=lambda: np.array(
        [[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]]))


@dataclass
class MismatchConfig:
    """How the TRUE system departs from the filter's nominal assumptions."""
    # measurement side -> mu_v, R_hat
    meas_bias: float = 0.0                # additive range bias b (m)
    meas_cov_scale: float = 1.0           # true_std = scale * sigma_r_nom
    # process side -> mu_w, Q_hat
    proc_bias: float = 0.0                # constant accel bias on x-axis (m/s^2)
    proc_cov_scale: float = 1.0           # true accel std = scale * sigma_a


# Canonical regimes used by the decision-grid experiment.
REGIMES = {
    "matched":   MismatchConfig(),
    # measurement-side mismatch
    "meas_mean": MismatchConfig(meas_bias=0.5),
    "meas_cov":  MismatchConfig(meas_cov_scale=3.0),
    "meas_both": MismatchConfig(meas_bias=0.5, meas_cov_scale=3.0),
    # process-side mismatch
    "proc_mean": MismatchConfig(proc_bias=0.3),
    "proc_cov":  MismatchConfig(proc_cov_scale=3.0),
    # everything at once
    "all":       MismatchConfig(meas_bias=0.5, meas_cov_scale=3.0,
                                proc_bias=0.3, proc_cov_scale=3.0),
}


# -----------------------------------------------------------------------------
# Generation
# -----------------------------------------------------------------------------
def generate_sequence(seed, system: SystemConfig, mismatch: MismatchConfig):
    """Generate one sequence as a dict of numpy arrays.

    Per step k we record the commanded acceleration u_cmd[k] (fed to the filter)
    and a single scalar range measurement z[k] to anchor anchor_idx[k] (anchors
    are visited round-robin, mirroring one UWB attempt per filter cycle).
    """
    rng = np.random.default_rng(seed)
    dt, N = system.dt, system.n_steps
    anchors = system.anchors
    M = len(anchors)

    # Nominal circular trajectory -> commanded (centripetal) acceleration.
    t = np.arange(N) * dt
    w = system.omega
    pos_nom = system.radius * np.stack([np.cos(w * t), np.sin(w * t)], axis=1)
    u_cmd = -(w ** 2) * pos_nom                       # (N, 2) commanded accel

    # Process model matrices.
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                  [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    B = np.array([[0.5 * dt ** 2, 0], [0, 0.5 * dt ** 2],
                  [dt, 0], [0, dt]], dtype=float)

    # Roll out the TRUE trajectory with process-side mismatch:
    #   x_{k+1} = F x_k + B (u_cmd + proc_bias + w_k),  w_k ~ N(0, true_proc_std^2)
    # The filter still assumes zero bias and nominal sigma_a -> mismatch.
    true_proc_std = mismatch.proc_cov_scale * system.sigma_a
    proc_bias_vec = np.array([mismatch.proc_bias, 0.0])
    x = np.array([system.radius, 0.0,
                  0.0, system.radius * w])            # start on the circle
    gt = np.zeros((N, 4))
    for k in range(N):
        gt[k] = x
        w_acc = rng.normal(0.0, true_proc_std, size=2)
        x = F @ x + B @ (u_cmd[k] + proc_bias_vec + w_acc)

    gt_pos, gt_vel = gt[:, :2], gt[:, 2:]

    # Range measurements, one anchor per step (round-robin), with mismatch.
    anchor_idx = np.arange(N) % M
    true_std = mismatch.meas_cov_scale * system.sigma_r_nom
    diff = gt_pos - anchors[anchor_idx]               # (N, 2)
    true_range = np.linalg.norm(diff, axis=1)         # (N,)
    z = (true_range
         + mismatch.meas_bias
         + rng.normal(0.0, true_std, size=N))

    return {
        "dt": dt,
        "t": t,
        "u_cmd": u_cmd.astype(np.float32),            # (N, 2) filter input
        "z": z.astype(np.float32),                    # (N,) scalar range
        "anchor_idx": anchor_idx.astype(np.int64),    # (N,)
        "anchors": anchors.astype(np.float32),        # (M, 2)
        "gt_pos": gt_pos.astype(np.float32),          # (N, 2) target
        "gt_vel": gt_vel.astype(np.float32),          # (N, 2)
        # Nominal assumptions the filter is allowed to know:
        "sigma_a": system.sigma_a,
        "sigma_r_nom": system.sigma_r_nom,
        # Ground-truth mismatch (for analysis / oracles only -- not given to filter):
        "meas_bias": mismatch.meas_bias,
        "meas_cov_scale": mismatch.meas_cov_scale,
        "proc_bias": mismatch.proc_bias,
        "proc_cov_scale": mismatch.proc_cov_scale,
    }


def make_dataset(n_seq, system: SystemConfig, mismatch: MismatchConfig,
                 seed0=0):
    """A list of `n_seq` sequences (the unit the trainer/eval consume)."""
    return [generate_sequence(seed0 + i, system, mismatch) for i in range(n_seq)]
