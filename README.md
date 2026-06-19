# DR-MMSE adaptive-filter testbed (synthetic mismatch study)

A small, self-contained sandbox for studying **when an adaptive noise module
helps, when distributionally-robust (DR) filtering helps, and how to pick the DR
radius θ** — under *controlled* mean / covariance / both mismatch between what a
filter assumes about its measurement noise and what the data actually has.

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
│   ├── adapter.py    # adaptive module template (GRU; mu_v + log_R heads)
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
```

This trains one adapter per regime, then on held-out data compares four
deployments and writes `runs/grid/decision_grid.csv` plus two plots
(`rmse_by_method.png`, `theta_sweep.png`). To train/save a single adapter:

```bash
python experiments/train.py --regime both --epochs 40 --out runs/adapter_both.pt
```

## 3. The experimental design

**System.** State `x = [px, py, vx, vy]`, constant-velocity dynamics driven by a
commanded acceleration; scalar **range** measurements to one of four fixed
anchors per step (a genuine EKF nonlinearity, mirroring UWB ranging).

**The mismatch knobs** (`drekf/synthetic.py`, `MismatchConfig`):

| knob | meaning | the lever that addresses it |
|------|---------|------------------------------|
| `meas_bias` | systematic range bias the filter doesn't know | adapter **μ_v** head |
| `meas_cov_scale` | true noise std = scale × nominal | adapter **R̂** head, and DR **θ_v** |

The four canonical regimes (`REGIMES`): `matched`, `mean`, `cov`, `both`.

**The three levers.**

- **Adaptive** (`drekf/adapter.py`): an online GRU that, per measurement, emits a
  measurement-noise *mean* correction `μ_v` and *log-variance* `log_R`. Heads are
  zero-initialised so it **starts identical to the baseline** and learns
  corrections. Trained through the differentiable filter on
  position-MSE + NIS-calibration + small regularisation.
- **DR** (`solver/`, `θ_w`, `θ_v`): at test time the C++ DR-MMSE-TAC solver
  returns the worst-case prior/innovation covariance over Bures-Wasserstein balls
  of radius `θ_w` (process) and `θ_v` (measurement). Concretely
  `worst_std = nominal_std + θ`, and `θ = 0` recovers the exact Kalman update. DR
  is **inference-only — never in the training loop.**
- **Adaptive + DR**: the adapter's `μ_v, R̂` *and* DR on top.

**What the study is meant to show (decision guidelines).** Run it and read off
`decision_grid.csv`; the expected structure is:

- *mean* mismatch → only **μ_v** removes the bias; DR (which inflates covariance,
  it does not recentre) cannot fix a bias. Adaptive wins.
- *cov* mismatch → **R̂** recalibrates and **DR θ_v** hedges; both help, DR is the
  no-training option. The **baseline NIS** (reported per regime) is the practical
  trigger: NIS ≈ 1 ⇒ well-specified, skip DR; NIS ≫ 1 ⇒ under-modelled, DR helps.
- *both* → **adaptive + DR** is best (μ_v removes bias, R̂/θ_v handle the spread).

This reproduces, in miniature, the three-regime DR-effectiveness framework from
the full pipeline (`docs/dr_effectiveness.md` upstream).

## 4. Adapting it to your own experiment

- **Your data:** replace `drekf.synthetic.make_dataset` with a loader returning the
  same dict keys (`u_cmd`, `z`, `anchor_idx`, `anchors`, `gt_pos`, `sigma_a`,
  `sigma_r_nom`, …). The filter/adapter/trainer are agnostic to how data is made.
- **Your measurement model:** edit the geometry block in `drekf.filter.run_filter`
  (the `h`, `H` lines) and `make_features`. Keep the per-step
  `(features) -> (μ_v, log_R)` contract.
- **Your adapter:** swap `GRUAdapter` for any module with the same
  `forward(feat, hidden) -> (mu_v, log_R, hidden)` signature (Transformer, Mamba,
  TCN…). Keep zero-init heads for a stable warm-start.
- **Your DR knobs:** the C++ solver also exposes `solve_dr_mmse_tac_factored`
  (rank-deficient process noise) and the CDC variant; see `solver/src/bindings.cpp`.

## 5. Mapping to the production pipeline

| this testbed | production (UWB / GNSS) |
|---|---|
| 2-D range-to-anchor EKF | 9-D UWB error-state ESKF / 15-D GNSS ESKF |
| `GRUAdapter` (μ_v, log_R) | θ-MUSE (μ_v, R̂_v, Q̂, μ_w), Mamba/GRU/Transformer backbone |
| `run_filter(dr=…)` | numpy ESKF + `dr_ekf_cpp.solve_dr_mmse_tac_factored` |
| differentiable EKF (train) | `differentiable_eskf.py` / `differentiable_eskf_gnss.py` |
| synthetic mean/cov knobs | real sensor bias / heavy-tailed range noise |

Same C++ solver, same "DR is test-time only / adapter must help on its own"
philosophy — just stripped to the parts your study needs.
