"""Fast end-to-end smoke test. Run: python tests/test_smoke.py

Covers: synthetic generation, baseline filter, adapter forward, a few training
steps, and (if the C++ solver is built) a DR filter run.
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


def test_generation():
    s = small_system()
    seq = make_dataset(2, s, REGIMES["both"])[0]
    assert seq["z"].shape == (s.n_steps,)
    assert seq["u_cmd"].shape == (s.n_steps, 2)
    assert seq["gt_pos"].shape == (s.n_steps, 2)
    print("[ok] generation")


def test_baseline_and_adapter():
    s = small_system()
    seq = make_dataset(1, s, REGIMES["cov"])[0]
    out = run_filter(seq)                          # baseline
    assert out["est_pos"].shape == (s.n_steps, 2)
    r0, n0 = rmse(out), mean_nis(out)
    assert r0 > 0
    # cov regime -> baseline NIS should be well above 1 (under-modelled R).
    assert n0 > 1.5, f"expected high NIS in cov regime, got {n0}"

    cfg = AdapterConfig(feat_dim=build_feature_dim(len(s.anchors)),
                        log_R_default=default_log_R(s.sigma_r_nom))
    adapter = GRUAdapter(cfg)
    out_a = run_filter(seq, adapter=adapter)
    assert out_a["mu_v"].shape == (s.n_steps,)
    # Zero-init heads -> at init the adapter == baseline.
    assert abs(rmse(out_a) - r0) < 1e-4, "adapter should start at baseline"
    print(f"[ok] baseline RMSE={r0:.3f} NIS={n0:.2f}; adapter init == baseline")


def test_training_reduces_loss():
    s = small_system()
    seqs = make_dataset(4, s, REGIMES["both"])
    cfg = AdapterConfig(feat_dim=build_feature_dim(len(s.anchors)),
                        log_R_default=default_log_R(s.sigma_r_nom))
    adapter = GRUAdapter(cfg)
    r_before = sum(rmse(run_filter(x, adapter=adapter)) for x in seqs) / len(seqs)
    train_adapter(adapter, seqs, None,
                  TrainConfig(epochs=15, verbose=False))
    r_after = sum(rmse(run_filter(x, adapter=adapter)) for x in seqs) / len(seqs)
    assert r_after < r_before, f"training did not help: {r_before}->{r_after}"
    print(f"[ok] training: RMSE {r_before:.3f} -> {r_after:.3f}")


def test_dr_optional():
    s = small_system()
    seq = make_dataset(1, s, REGIMES["cov"])[0]
    try:
        out = run_filter(seq, dr=(0.0, 0.3))
    except ImportError as e:
        print(f"[skip] DR (solver not built): {e}")
        return
    assert out["est_pos"].shape == (s.n_steps, 2)
    print(f"[ok] DR run: RMSE={rmse(out):.3f} NIS={mean_nis(out):.2f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_generation()
    test_baseline_and_adapter()
    test_training_reduces_loss()
    test_dr_optional()
    print("\nall smoke tests passed.")
