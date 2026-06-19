"""Headline study: which lever helps under which mismatch?

For each mismatch regime (measurement and/or process; see drekf.synthetic.REGIMES)
it compares four deployments on held-out synthetic data:

    baseline      vanilla EKF (defaults everywhere)
    adaptive      EKF + learned (mu_v, R_hat, mu_w, Q_hat) from the adapter
    DR            EKF + DR-MMSE worst-case prior (theta_w on Q, theta_v on R;
                  theta selected on a val set)
    adaptive+DR   adapter AND DR on top

It also reports the baseline NIS per regime -- the practical signal for *when*
to reach for DR (NIS ~ 1: well-specified, DR not needed; NIS >> 1: covariance
under-modelled, DR helps). Outputs a table, a CSV, and two plots.

Run:
    python experiments/decision_grid.py --out_dir runs/grid
"""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
torch.set_num_threads(1)   # tiny matrices: 1 thread is far faster than many

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, os.path.dirname(__file__))
from drekf import (SystemConfig, REGIMES, make_dataset, GRUAdapter,
                   run_filter, rmse, mean_nis, TrainConfig, train_adapter)
from train import build_adapter

THETA_W = [0.0, 0.1, 0.3]             # process DR radius (acts on Q_acc)
THETA_V = [0.0, 0.1, 0.2, 0.4, 0.8]   # measurement DR radius (acts on R)


@torch.no_grad()
def eval_set(seqs, adapter=None, dr=None):
    rs, ns = [], []
    for s in seqs:
        out = run_filter(s, adapter=adapter, dr=dr)
        rs.append(rmse(out))
        ns.append(mean_nis(out))
    return sum(rs) / len(rs), sum(ns) / len(ns)


@torch.no_grad()
def sweep_theta(val_seqs, adapter=None):
    """Return (best_theta, best_rmse, curve_over_theta_v_at_tw0)."""
    best, best_r = (0.0, 0.0), float("inf")
    curve = {}
    for tw in THETA_W:
        for tv in THETA_V:
            r, _ = eval_set(val_seqs, adapter=adapter, dr=(tw, tv))
            if tw == 0.0:
                curve[tv] = r
            if r < best_r:
                best, best_r = (tw, tv), r
    return best, best_r, curve


def get_adapter(regime, system, args):
    if args.ckpt_dir:
        path = os.path.join(args.ckpt_dir, f"adapter_{regime}.pt")
        ckpt = torch.load(path, weights_only=False)
        adapter = GRUAdapter(ckpt["adapter_cfg"])
        adapter.load_state_dict(ckpt["model_state"])
        adapter.eval()
        return adapter
    # Train inline on this regime's data.
    train_seqs = make_dataset(args.n_train, system, REGIMES[regime], seed0=0)
    val_seqs = make_dataset(args.n_val, system, REGIMES[regime], seed0=1000)
    adapter = build_adapter(system)
    train_adapter(adapter, train_seqs, val_seqs,
                  TrainConfig(epochs=args.epochs, verbose=args.verbose))
    adapter.eval()
    return adapter


def run(args):
    system = SystemConfig()
    os.makedirs(args.out_dir, exist_ok=True)
    rows, curves = [], {}

    regimes = args.regimes.split(",") if args.regimes else list(REGIMES)
    for regime in regimes:
        print(f"\n=== regime: {regime} ===")
        adapter = get_adapter(regime, system, args)

        # Distinct seeds for theta-selection (val) and reporting (eval).
        val_seqs = make_dataset(args.n_val, system, REGIMES[regime], seed0=2000)
        eval_seqs = make_dataset(args.n_eval, system, REGIMES[regime], seed0=3000)

        base_r, base_nis = eval_set(eval_seqs)
        ada_r, ada_nis = eval_set(eval_seqs, adapter=adapter)

        (dr_t, _, curve) = sweep_theta(val_seqs)
        dr_r, _ = eval_set(eval_seqs, dr=dr_t)

        (adr_t, _, _) = sweep_theta(val_seqs, adapter=adapter)
        adr_r, _ = eval_set(eval_seqs, adapter=adapter, dr=adr_t)

        curves[regime] = curve
        rows.append({
            "regime": regime, "base_nis": base_nis,
            "baseline": base_r, "adaptive": ada_r,
            "dr": dr_r, "dr_theta": dr_t,
            "adaptive_dr": adr_r, "adaptive_dr_theta": adr_t,
        })
        print(f"  baseline_NIS={base_nis:6.2f} | RMSE  base={base_r:.3f} "
              f"adaptive={ada_r:.3f}  DR={dr_r:.3f}{dr_t}  "
              f"ada+DR={adr_r:.3f}{adr_t}")

    _print_table(rows)
    _write_csv(rows, os.path.join(args.out_dir, "decision_grid.csv"))
    _plot_bars(rows, os.path.join(args.out_dir, "rmse_by_method.png"))
    _plot_theta(curves, os.path.join(args.out_dir, "theta_sweep.png"))
    print(f"\nwrote results to {args.out_dir}/")


def _print_table(rows):
    print("\n" + "=" * 78)
    print(f"{'regime':8} {'NIS':>7} {'baseline':>9} {'adaptive':>9} "
          f"{'DR':>9} {'ada+DR':>9}")
    print("-" * 78)
    for r in rows:
        print(f"{r['regime']:8} {r['base_nis']:7.2f} {r['baseline']:9.3f} "
              f"{r['adaptive']:9.3f} {r['dr']:9.3f} {r['adaptive_dr']:9.3f}")
    print("=" * 78)


def _write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _plot_bars(rows, path):
    methods = ["baseline", "adaptive", "dr", "adaptive_dr"]
    labels = ["baseline", "adaptive", "DR", "adaptive+DR"]
    regimes = [r["regime"] for r in rows]
    x = range(len(regimes))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (m, lab) in enumerate(zip(methods, labels)):
        ax.bar([xi + i * width for xi in x], [r[m] for r in rows],
               width, label=lab)
    ax.set_xticks([xi + 1.5 * width for xi in x])
    ax.set_xticklabels(regimes)
    ax.set_ylabel("position RMSE (m)")
    ax.set_title("Mismatch regime x estimator lever")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_theta(curves, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for regime, curve in curves.items():
        tvs = sorted(curve)
        ax.plot(tvs, [curve[t] for t in tvs], marker="o", label=regime)
    ax.set_xlabel(r"$\theta_v$ (measurement DR radius, $\theta_w=0$)")
    ax.set_ylabel("position RMSE (m)")
    ax.set_title("DR theta_v sweep (no adapter)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=None,
                    help="dir with adapter_<regime>.pt; else train inline")
    ap.add_argument("--n_train", type=int, default=16)
    ap.add_argument("--n_val", type=int, default=4)
    ap.add_argument("--n_eval", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out_dir", default="runs/grid")
    ap.add_argument("--regimes", default=None,
                    help="comma-separated subset of REGIMES (default: all)")
    ap.add_argument("--verbose", action="store_true")
    run(ap.parse_args())
