"""Exploratory data analysis and leak-free Permutation Importance feature selection."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .config import (
    ALL_CAT_COLS,
    ALL_FEATURES,
    ALL_NUMERIC_COLS,
    FEATURE_META,
    RANDOM_STATE,
    SELECTED_FEATURES,
    TARGET_COL,
)
from .features import build_standard_preprocessor


def compute_eda_summary(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Compute missingness, skew, linear vs quadratic correlations, and ID leakage statistics."""
    y = train[TARGET_COL]
    vc = y.value_counts().sort_index()
    vcp = y.value_counts(normalize=True).sort_index()

    missing_rows = []
    for col in ALL_FEATURES:
        tr_miss = int(train[col].isna().sum())
        te_miss = int(test[col].isna().sum())
        if tr_miss > 0 or te_miss > 0:
            missing_rows.append(
                {
                    "feature": col,
                    "label": FEATURE_META[col]["label"],
                    "train_missing": tr_miss,
                    "train_pct": round(float(train[col].isna().mean() * 100.0), 2),
                    "test_missing": te_miss,
                    "test_pct": round(float(test[col].isna().mean() * 100.0), 2),
                }
            )

    z_df = (train[ALL_NUMERIC_COLS] - train[ALL_NUMERIC_COLS].mean()) / train[ALL_NUMERIC_COLS].std()
    numeric_stats = []
    for col in ALL_NUMERIC_COLS:
        s = train[col]
        numeric_stats.append(
            {
                "feature": col,
                "label": FEATURE_META[col]["label"],
                "unit": FEATURE_META[col]["unit"],
                "min": round(float(s.min()), 4),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "max": round(float(s.max()), 4),
                "std": round(float(s.std()), 4),
                "skew": round(float(s.skew()), 4),
                "linear_corr": round(float(s.corr(y)), 4),
                "quadratic_z2_corr": round(float((z_df[col] ** 2).corr(y)), 4),
            }
        )

    vib_valid = train["vibratii_mm_s"].dropna()
    log_vib = np.log(vib_valid)
    tp_valid = train[["temperatura_c", "presiune_kpa", TARGET_COL]].dropna()
    z_temp = (tp_valid["temperatura_c"] - tp_valid["temperatura_c"].mean()) / tp_valid["temperatura_c"].std()
    z_pres = (tp_valid["presiune_kpa"] - tp_valid["presiune_kpa"].mean()) / tp_valid["presiune_kpa"].std()

    cat_rates = {}
    for col in ALL_CAT_COLS:
        grp = train.groupby(train[col].fillna("MISSING"))[TARGET_COL].agg(["count", "mean"])
        cat_rates[col] = {
            str(idx): {"count": int(row["count"]), "defect_rate": round(float(row["mean"]), 4)}
            for idx, row in grp.iterrows()
        }

    id_overlap = len(set(train["id"]).intersection(set(test["id"])))

    return {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "class_balance": {
            "pass_count": int(vc.get(0, 0)),
            "pass_pct": round(float(vcp.get(0, 0.0) * 100.0), 2),
            "defect_count": int(vc.get(1, 0)),
            "defect_pct": round(float(vcp.get(1, 0.0) * 100.0), 2),
        },
        "missing_features": missing_rows,
        "numeric_stats": numeric_stats,
        "nonlinear_diagnostics": {
            "log_vibration_skew_before": round(float(vib_valid.skew()), 4),
            "log_vibration_skew_after": round(float(log_vib.skew()), 4),
            "log_vibration_corr_before": round(float(vib_valid.corr(y.loc[vib_valid.index])), 4),
            "log_vibration_corr_after": round(float(log_vib.corr(y.loc[vib_valid.index])), 4),
            "tp_interaction_corr": round(float((z_temp * z_pres).corr(tp_valid[TARGET_COL])), 4),
        },
        "categorical_defect_rates": cat_rates,
        "id_check": {
            "train_min": int(train["id"].min()),
            "train_max": int(train["id"].max()),
            "test_min": int(test["id"].min()),
            "test_max": int(test["id"].max()),
            "overlap": id_overlap,
            "corr_with_target": round(float(train["id"].corr(y)), 4),
        },
    }


def compute_permutation_importance(train: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Fit a leak-free RBF-SVC probe on an 80/20 stratified split and measure permutation importance."""
    X_all = train[ALL_FEATURES]
    y = train[TARGET_COL]
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_all, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    probe_pipe = Pipeline(
        [
            ("pre", build_standard_preprocessor(ALL_NUMERIC_COLS, ALL_CAT_COLS, scale=True)),
            ("clf", SVC(kernel="rbf", C=10.0, random_state=RANDOM_STATE)),
        ]
    )
    probe_pipe.fit(X_tr, y_tr)
    probe_val_acc = float(probe_pipe.score(X_va, y_va))

    pi = permutation_importance(
        probe_pipe,
        X_va,
        y_va,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="accuracy",
        n_jobs=-1,
    )

    imp_df = (
        pd.DataFrame(
            {
                "feature": ALL_FEATURES,
                "label": [FEATURE_META[f]["label"] for f in ALL_FEATURES],
                "importance_mean": pi.importances_mean,
                "importance_std": pi.importances_std,
                "selected": [f in SELECTED_FEATURES for f in ALL_FEATURES],
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    return imp_df, probe_val_acc
