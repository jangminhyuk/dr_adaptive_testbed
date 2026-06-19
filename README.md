# DR-MMSE adaptive-filter testbed (synthetic mismatch study)

A small, self-contained sandbox for studying **when an adaptive noise module
helps, when distributionally-robust (DR) filtering helps, and how to pick the DR
radii θ** — under *controlled* mismatch between what a filter assumes and what
the data actually has, on **both the measurement and the process side**.

It is a minimal analogue of the production DR-ESKF + θ-MUSE pipeline (UWB / GNSS),
reduced to a 2-D range-to-anchors navigation system so the mismatch knobs are
explicit and the whole experiment runs on a laptop CPU in minutes.

```
dr_adaptive_testbed/
├── solver/           # C++ DR-MMSE (Frank-Wolfe TAC) solver, pybind11 -> dr_ekf_cpp
│   ├── build.sh      #   ./build.sh  (MOSEK OFF; needs cmake, g++, pybind11, Eigen)
│   ├── CMakeLists.txt, include/, src/
├── drekf/            # the Python package
│   ├── synthetic.py  # system + mismatch generator (SWAP THIS for your data)
│   ├── filter.py     # differentiable EKF; test-time DR branch -> C++ solver
│   ├── adapter.py    # adaptive template (GRU; mu_v, R_hat, mu_w, Q_hat heads)
│   └── trainer.py    # train adapter through the differentiable filter
├── experiments/
│   ├── train.py          # train one adapter on a chosen regime
│   └── decision_grid.py  # headline: regime x {baseline, adaptive, DR, ada+DR}
├── tests/test_smoke.py
└── requirements.txt
```

## 1. Install & build

```bash
pip install -r requirements.txt           # numpy, torch, matplotlib, pybind11
cd solver && ./build.sh && cd ..          # builds dr_ekf_cpp*.so into solver/build/
python tests/test_smoke.py                # end-to-end sanity (incl. DR if built)
```

The DR solver is *optional*: baseline + adaptive run without it; only the DR
branch needs `dr_ekf_cpp`. `build.sh` disables MOSEK and uses the bundled
Frank-Wolfe TAC solver (no external license needed).

## 2. Run the study

```bash
python experiments/decision_grid.py --out_dir runs/grid --verbose
# subset of regimes:
python experiments/decision_grid.py --regimes matched,meas_both,proc_mean,all
```

This trains one adapter per regime, then on held-out data compares four
deployments and writes `runs/grid/decision_grid.csv` plus two plots
(`rmse_by_method.png`, `theta_sweep.png`). To train/save a single adapter:

```bash
python experiments/train.py --regime all --epochs 40 --out runs/adapter_all.pt
```

## 3. The experimental design

**System.** State `x = [px, py, vx, vy]`, constant-velocity dynamics driven by a
commanded acceleration; scalar **range** measurements to one of four fixed
anchors per step (a genuine EKF nonlinearity, mirroring UWB ranging).

**The mismatch knobs** (`drekf/synthetic.py`, `MismatchConfig`) — one per adapter
head, each defaulting to "no mismatch":

| side | knob | meaning | lever that addresses it |
|------|------|---------|--------------------------|
| measurement | `meas_bias` | systematic range bias | adapter **μ_v** head |
| measurement | `meas_cov_scale` | true range-std = scale × nominal | adapter **R̂** head, DR **θ_v** |
| process | `proc_bias` | constant accel bias on the dynamics | adapter **μ_w** head |
| process | `proc_cov_scale` | true accel-std = scale × nominal | adapter **Q̂** head, DR **θ_w** |

Built-in `REGIMES`: `matched`, `meas_mean`, `meas_cov`, `meas_both`,
`proc_mean`, `proc_cov`, `all`.

**The levers.**

- **Adaptive** (`drekf/adapter.py`): an online GRU that, per measurement, emits
  **all four** noise corrections — `μ_v, log_R` (used in the *update* step) and
  `μ_w, Q̂` (used in the *predict* step, with a one-step lag mirroring online
  deployment). All heads are **zero-initialised**, so the adapter **starts
  identical to the baseline** (μ_v=0, R=nominal, μ_w=0, Q̂=nominal) and learns
  corrections. `Q̂` is built from a PSD parametrisation (per-axis log-std +
  bounded correlation) so it is always a valid covariance. Trained through the
  differentiable filter on position-MSE + NIS-calibration + per-head
  regularisers anchored at the defaults.
- **DR** (`solver/`, `θ_w`, `θ_v`): at test time the C++ DR-MMSE-TAC *factored*
  solver returns the worst-case prior/innovation covariance over
  Bures-Wasserstein balls of radius `θ_w` (process, acting on the reduced 2×2
  `Q_acc`) and `θ_v` (measurement, acting on `R`). Concretely
  `worst_std = nominal_std + θ`, and `θ = 0` recovers the exact Kalman update. DR
  is **inference-only — never in the training loop.**
- **Adaptive + DR**: the adapter's four corrections *and* DR on top.

**What the study is meant to show (decision guidelines).** Run it and read off
`decision_grid.csv`; the expected structure is:

- *mean* mismatch (`meas_bias` / `proc_bias`) → only the **mean heads (μ_v / μ_w)**
  remove the bias; DR inflates covariance, it does not recentre, so DR alone
  cannot fix a bias.
- *cov* mismatch (`meas_cov_scale` / `proc_cov_scale`) → the **cov heads (R̂ / Q̂)**
  recalibrate and **DR (θ_v / θ_w)** hedges; both help, DR is the no-training
  option. The **baseline NIS** (reported per regime) is the practical trigger:
  NIS ≈ 1 ⇒ well-specified, skip DR; NIS ≫ 1 ⇒ under-modelled, DR helps.
- *all* → **adaptive (+DR)** combines them.

This reproduces, in miniature, the three-regime DR-effectiveness framework from
the full pipeline (`docs/dr_effectiveness.md` upstream).

> **Observability note.** With frequent, accurate range measurements the
> *process* mismatch is only weakly visible in a single-step innovation (the
> measurement noise dominates), so `proc_cov` shows a much smaller NIS than
> `meas_cov`. If you want a stronger process signal, raise `proc_cov_scale` /
> `proc_bias`, lower the measurement rate, or increase `sigma_r_nom` in
> `SystemConfig`. Distinguishing Q from R from innovations alone is a genuinely
> hard (partially unidentifiable) problem — that is part of what the study
> surfaces.

## 4. Adapting it to your own experiment

- **Your data:** replace `drekf.synthetic.make_dataset` with a loader returning the
  same dict keys (`u_cmd`, `z`, `anchor_idx`, `anchors`, `gt_pos`, `gt_vel`,
  `sigma_a`, `sigma_r_nom`, …). The filter/adapter/trainer are agnostic to how
  data is made.
- **Your measurement / process model:** edit the geometry block in
  `drekf.filter.run_filter` (the `h`, `H` lines for measurement; the `predict`
  block for dynamics) and `make_features`.
- **Your adapter:** swap `GRUAdapter` for any module with the same
  `forward(feat, hidden) -> (mu_v, log_R, mu_w, Q_acc, hidden)` signature
  (Transformer, Mamba, TCN…). Keep zero-init heads for a stable warm-start.
- **Your DR knobs:** the C++ solver also exposes the non-factored
  `solve_dr_mmse_tac` and the CDC variant; see `solver/src/bindings.cpp`.

## 5. Mapping to the production pipeline

| this testbed | production (UWB / GNSS) |
|---|---|
| 2-D range-to-anchor EKF | 9-D UWB error-state ESKF / 15-D GNSS ESKF |
| `GRUAdapter` (μ_v, R̂, μ_w, Q̂) | θ-MUSE (μ_v, R̂_v, Q̂, μ_w), Mamba/GRU/Transformer backbone |
| `run_filter(dr=…)` | numpy ESKF + `dr_ekf_cpp.solve_dr_mmse_tac_factored` |
| differentiable EKF (train) | `differentiable_eskf.py` / `differentiable_eskf_gnss.py` |
| synthetic mean/cov knobs | real sensor bias / heavy-tailed noise / IMU bias drift |

Same C++ solver, same head set, same "DR is test-time only / adapter must help on
its own" philosophy — just stripped to the parts your study needs.
