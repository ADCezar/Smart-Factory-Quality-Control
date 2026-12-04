# Smart Factory Quality Control — Interpretable Spline-GAM

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Spline--GAM-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Live Simulator](https://img.shields.io/badge/Live%20Demo-Interactive%20Simulator-059669)](https://adcezar.github.io/Smart-Factory-Quality-Control/)
[![License: MIT](https://img.shields.io/badge/License-MIT-71717A.svg)](LICENSE)

An interpretable, leak-free machine learning pipeline for **automated industrial defect detection** (`96.15%` 5-Fold Stratified CV accuracy, `0.9935` OOF ROC-AUC, `0.0288` Brier calibration) paired with a zero-backend **Interactive Telemetry Simulator** running exact 36-parameter cubic B-spline inference directly in the browser.

**Live Interactive Simulator:** https://adcezar.github.io/Smart-Factory-Quality-Control/

<p align="center">
  <a href="https://adcezar.github.io/Smart-Factory-Quality-Control/">
    <img src="docs/figures/web_simulator_preview.png" alt="Smart Factory Quality Control Interactive Spline-GAM Web Simulator" width="900" />
  </a>
</p>

## Why a 36-Parameter Spline-GAM Outperforms Trees & Neural Networks

Standard black-box models either miss smooth non-monotonic physics or overfit irrelevant telemetry channels:
- **Linear Logistic Regression (`74.43%` CV)** fails completely on zero-linear-correlation signals such as balanced U-shaped **Relative Humidity** (`linear r = -0.0006`, `z² r = +0.2910`) and **Process Temperature × Chamber Pressure** (`T linear r = +0.0010`, `P linear r = -0.0248`, `z(T) × z(P) r = +0.4327`).
- **Random Forest (`86.57%` CV, `+13.43%` train-val gap)** and **HistGradientBoosting (`92.11%` CV, `+6.75%` gap)** struggle to approximate smooth diagonal boundaries (`T × P`) and absorb variance from the 5 uninformative telemetry channels.
- **This Spline-GAM Architecture (`96.15%` CV, `+0.12%` gap)**:
  1. Applies **RBF-SVC Permutation Importance** on a stratified holdout split to isolate the **Top 7 signal channels** and prune 5 near-zero-signal noise channels.
  2. Encodes each continuous non-monotonic manifold cleanly inside a leak-free `ColumnTransformer`:
     - `log(vibratii_mm_s)` (`skew 2.6079 -> 0.0094`) -> 9-knot cubic B-spline (`10` basis terms)
     - `temperatura_c × presiune_kpa` -> degree-2 polynomial interaction (`[z_T, z_P, z_T², z_T·z_P, z_P²]`, `5` terms)
     - `umiditate_pct`, `viteza_rpm`, `durata_ciclu_s` -> 5-knot cubic B-splines (`18` basis terms)
     - `material` (`M1`, `M2`, `M3`) -> One-Hot Encoding (`3` terms)
  3. Fits `LogisticRegression(C=20.0)` over those exact **36 additive basis weights**, achieving superior generalization (`96.15%` 5-Fold, `96.17%` 10-Fold), calibrated probabilities (`Brier = 0.0288`), and closed-form per-sensor log-odds explanations (`max_abs_diff = 2.28e-15` in Python and `3.89e-16` in the browser vs. `scikit-learn`).

## Model Benchmark (5-Fold Stratified CV, N = 10,000)

| Architecture | Feature Set | Train Acc | 5-Fold CV Acc ± Std | Train–CV Gap | OOF F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Spline-GAM + Interaction + LogReg** | **Top 7** | **96.27%** | **96.15% ± 0.13%** | **+0.12%** | **0.9607** | **0.9935** |
| SVC (`RBF, C=20, gamma=0.05`) | Top 7 | 96.51% | 95.51% ± 0.30% | +1.00% | 0.9541 | 0.9921 |
| MLP (`(64, 32) tanh, alpha=0.5`) | Top 7 | 95.99% | 95.47% ± 0.10% | +0.52% | 0.9537 | 0.9920 |
| Polynomial (`deg=2`) + LogReg | 12 all | 93.35% | 92.35% ± 0.32% | +1.00% | 0.9219 | 0.9777 |
| HistGradientBoosting | 12 all | 98.86% | 92.11% ± 0.44% | +6.75% | 0.9199 | 0.9795 |
| RandomForest (`200 trees`) | 12 all | 100.00% | 86.57% ± 0.48% | +13.43% | 0.8639 | 0.9473 |
| DecisionTree (`max_depth=8`) | 12 all | 85.81% | 78.65% ± 1.33% | +7.16% | 0.7780 | 0.8453 |
| GaussianNB | 12 all | 78.57% | 78.54% ± 0.57% | +0.03% | 0.7809 | 0.8610 |
| LogisticRegression (Baseline) | 12 all | 74.56% | 74.43% ± 0.63% | +0.13% | 0.7396 | 0.8145 |

### Out-of-Fold Evaluation Summary (`N = 10,000`)
- **5-Fold Stratified CV:** `96.15% ± 0.13%` (`[96.00%, 96.25%, 96.30%, 96.00%, 96.20%]`)
- **10-Fold Stratified CV:** `96.17% ± 0.28%`
- **Confusion Matrix (5-Fold OOF):** `TN = 4,905` (`96.4%` specificity) · `FP = 184` · `FN = 201` · `TP = 4,710` (`95.9%` recall)
- **Test Inference Distribution (`4,000` unlabeled parts):** `2,047` Pass (`51.17%`) · `1,953` Defect (`48.83%`), matching training balance (`49.11%` defects).

## Diagnostic Analysis

| Nonlinear Process Physics | Permutation Feature Importance |
| :---: | :---: |
| ![Nonlinear sensor patterns](docs/figures/eda_nonlinear_patterns.png) | ![Permutation Feature Importance](docs/figures/feature_permutation_importance.png) |

| Cross-Validation Model Comparison | Out-of-Fold Confusion Matrix, ROC & Calibration |
| :---: | :---: |
| ![9-model CV benchmark](docs/figures/model_benchmark_cv.png) | ![Evaluation diagnostics](docs/figures/evaluation_diagnostics.png) |

## Dataset Schema & Telemetry Mapping

Dataset covers `10,000` labeled training parts (`50.89%` Pass, `49.11%` Defect) and `4,000` unlabeled test parts across 12 physical channels (`< 1%` missingness in 5 channels; `id` verified non-overlapping with `r = -0.0028` and excluded from training). Raw dataset CSV headers preserve the original snake_case identifiers while pipeline reports and UI display standardized English engineering labels:

| Raw Column | Engineering Label | Unit | Type | Role |
| :--- | :--- | :---: | :--- | :--- |
| `temperatura_c` | Process Temperature | °C | Numeric | **Signal (Top 7 — T × P interaction)** |
| `presiune_kpa` | Chamber Pressure | kPa | Numeric | **Signal (Top 7 — T × P interaction)** |
| `vibratii_mm_s` | Spindle Vibration | mm/s | Numeric (`log`) | **Signal (Top 7 — 9-knot B-spline)** |
| `viteza_rpm` | Spindle Speed | RPM | Numeric | **Signal (Top 7 — 5-knot B-spline)** |
| `umiditate_pct` | Relative Humidity | % | Numeric | **Signal (Top 7 — 5-knot B-spline)** |
| `durata_ciclu_s` | Cycle Duration | s | Numeric | **Signal (Top 7 — 5-knot B-spline)** |
| `material` | Material Grade (`M1`–`M3`) | code | Categorical | **Signal (Top 7 — One-Hot)** |
| `curent_motor_a` | Motor Current | A | Numeric | Pruned noise (`+0.11 pp` permutation) |
| `linie_productie` | Production Line (`L1`–`L4`) | code | Categorical | Pruned noise (`+0.10 pp` permutation) |
| `consum_auxiliar_wh` | Auxiliary Energy | Wh | Numeric | Pruned noise (`-0.03 pp` permutation) |
| `temperatura_ambientala_c` | Ambient Temperature | °C | Numeric | Pruned noise (`-0.15 pp` permutation) |
| `uzura_scula_um` | Tool Wear | um | Numeric | Pruned noise (`-0.36 pp` permutation) |

## Repository Architecture

```text
Smart-Factory-Quality-Control/
├── data/
│   ├── train.csv                         # 10,000 labeled industrial sensor records
│   ├── test.csv                          # 4,000 evaluation sensor records
│   └── sample_submission.csv             # ID alignment template
├── src/smart_factory/
│   ├── config.py                         # Constants, schema metadata & path resolution
│   ├── features.py                       # Leak-free Pipeline, Spline-GAM & exact Cox-de Boor exporter
│   ├── analysis.py                       # EDA diagnostics & RBF-SVC permutation importance
│   ├── benchmark.py                      # 9-model CV benchmark, hyperparameter grid & OOF metrics
│   ├── visualize.py                      # Matplotlib figure suite stripped of PNG metadata
│   ├── train.py                          # Full training, parity check & artifact export CLI
│   └── predict.py                        # Batch CSV & single-part log-odds inspection CLI
├── artifacts/
│   ├── spline_gam_model.joblib           # Serialized full-train scikit-learn pipeline
│   ├── metrics_summary.json              # Verified EDA, CV, tuning & OOF metrics
│   ├── model_export.json                 # Exact 36-parameter JSON model specification
│   └── test_predictions.csv              # Validated predictions on data/test.csv
├── docs/                                 # Zero-backend GitHub Pages Interactive Simulator
│   ├── index.html
│   ├── styles.css
│   ├── app.js                            # Client-side Cox-de Boor evaluator & 2D T×P canvas
│   ├── model_export.json
│   └── figures/                          # Diagnostic plots + hero simulator capture
├── notebooks/
│   └── quality_control_analysis.ipynb    # Reproducible walkthrough notebook
├── tests/
│   └── test_pipeline.py                  # Schema, zero-leakage, <1e-12 parity & CLI tests
├── requirements.txt
└── LICENSE
```

## Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/ADCezar/Smart-Factory-Quality-Control.git
cd Smart-Factory-Quality-Control
pip install -r requirements.txt
```

### 2. Reproduce Full Training, Benchmarking & Diagnostic Plots
```bash
python -m src.smart_factory.train
```

### 3. Single-Part & Batch CLI Inference
```bash
# Single-part inspection with zero-centered log-odds attribution breakdown
python -m src.smart_factory.predict \
  --temp 191.8 --pressure 4600 --vibration 0.95 \
  --rpm 1530 --humidity 50.0 --cycle 76.0 --material M1

# Structured JSON output (supports omitted/missing sensor flags via pipeline imputation)
python -m src.smart_factory.predict --temp 180.0 --pressure 4000 --rpm 1500 --humidity 50.0 --json

# Batch CSV scoring (writes `id, defect`; add `--include-proba` for probabilities)
python -m src.smart_factory.predict --input data/test.csv --output artifacts/batch_predictions.csv
```

### 4. Run Automated Tests
```bash
python -B -m unittest discover -s tests -v
```

### 5. Launch Interactive Simulator Locally
```bash
python -m http.server 8000 --directory docs
# Open http://localhost:8000/
```

## License

Released under the [MIT License](LICENSE).
