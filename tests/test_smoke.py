"""Fast end-to-end smoke test. Run: python tests/test_smoke.py

Covers: synthetic generation (measurement + process mismatch), baseline filter,
the 4-head adapter forward, a few training steps, and (if the C++ solver is
built) a DR filter run.
"""

import os
import sys

import torch
torch.set_num_threads(1)   # tiny matrices: 1 thread is far faster than many

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from drekf import (SystemConfig, REGIMES, make_dataset, GRUAdapter,
                   AdapterConfig, build_feature_dim, default_log_R,
                   run_filter, rmse, mean_nis, TrainConfig, train_adapter)


def small_system():
    s = SystemConfig()
    s.n_steps = 120
    return s


def make_adapter(s):
    cfg = AdapterConfig(feat_dim=build_feature_dim(len(s.anchors)),
                        log_R_default=default_log_R(s.sigma_r_nom),
                        sigma_a=s.sigma_a)
    return GRUAdapter(cfg)


def test_generation():
    s = small_system()
    seq = make_dataset(2, s, REGIMES["all"])[0]
    assert seq["z"].shape == (s.n_steps,)
    assert seq["u_cmd"].shape == (s.n_steps, 2)
    assert seq["gt_pos"].shape == (s.n_steps, 2)
    print("[ok] generation")


def test_baseline_and_adapter():
    s = small_system()
    seq = make_dataset(1, s, REGIMES["meas_cov"])[0]
    out = run_filter(seq)                          # baseline
    assert out["est_pos"].shape == (s.n_steps, 2)
    r0, n0 = rmse(out), mean_nis(out)
    assert r0 > 0
    # meas_cov regime -> baseline NIS should be well above 1 (under-modelled R).
    assert n0 > 1.5, f"expected high NIS in meas_cov regime, got {n0}"

    adapter = make_adapter(s)
    out_a = run_filter(seq, adapter=adapter)
    # all four heads present with the right shapes
    assert out_a["mu_v"].shape == (s.n_steps,)
    assert out_a["mu_w"].shape == (s.n_steps, 2)
    assert out_a["Q_acc"].shape == (s.n_steps, 2, 2)
    # Zero-init heads -> at init the adapter == baseline (defaults everywhere).
    assert abs(rmse(out_a) - r0) < 1e-4, "adapter should start at baseline"
    assert out_a["mu_w"].abs().max() < 1e-5, "mu_w should start at 0"
    q_dev = (out_a["Q_acc"] - out_a["Q_acc_nom"]).abs().max()
    assert q_dev < 1e-5, "Q_acc should start at nominal"
    print(f"[ok] baseline RMSE={r0:.3f} NIS={n0:.2f}; 4-head adapter init == baseline")


def test_training_meas():
    """Measurement mismatch -> mu_v / R_hat should reduce RMSE."""
    s = small_system()
    seqs = make_dataset(4, s, REGIMES["meas_both"])
    adapter = make_adapter(s)
    r_before = sum(rmse(run_filter(x, adapter=adapter)) for x in seqs) / len(seqs)
    train_adapter(adapter, seqs, None, TrainConfig(epochs=15, verbose=False))
    r_after = sum(rmse(run_filter(x, adapter=adapter)) for x in seqs) / len(seqs)
    assert r_after < r_before, f"meas training did not help: {r_before}->{r_after}"
    print(f"[ok] meas training: RMSE {r_before:.3f} -> {r_after:.3f}")


def test_training_proc():
    """Process mismatch -> mu_w / Q_hat should reduce NIS toward 1."""
    s = small_system()
    seqs = make_dataset(4, s, REGIMES["proc_cov"])
    adapter = make_adapter(s)
    n_before = sum(mean_nis(run_filter(x, adapter=adapter)) for x in seqs) / len(seqs)
    train_adapter(adapter, seqs, None, TrainConfig(epochs=20, verbose=False))
    n_after = sum(mean_nis(run_filter(x, adapter=adapter)) for x in seqs) / len(seqs)
    # under-modelled process noise -> NIS starts high; Q_hat should pull it down.
    assert n_after < n_before, f"proc training did not calibrate: {n_before}->{n_after}"
    print(f"[ok] proc training: NIS {n_before:.2f} -> {n_after:.2f} (toward 1)")


def test_dr_optional():
    s = small_system()
    seq = make_dataset(1, s, REGIMES["meas_cov"])[0]
    try:
        out = run_filter(seq, dr=(0.1, 0.3))       # theta_w on Q, theta_v on R
    except ImportError as e:
        print(f"[skip] DR (solver not built): {e}")
        return
    assert out["est_pos"].shape == (s.n_steps, 2)
    print(f"[ok] DR run: RMSE={rmse(out):.3f} NIS={mean_nis(out):.2f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_generation()
    test_baseline_and_adapter()
    test_training_meas()
    test_training_proc()
    test_dr_optional()
    print("\nall smoke tests passed.")
