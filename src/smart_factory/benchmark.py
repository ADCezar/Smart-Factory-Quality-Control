"""Multi-model stratified CV benchmarking, hyperparameter tuning, and OOF evaluation."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import (
    ALL_CAT_COLS,
    ALL_FEATURES,
    ALL_NUMERIC_COLS,
    DEFAULT_C,
    DEFAULT_N_KNOTS_VIB,
    RANDOM_STATE,
    SELECTED_FEATURES,
    TARGET_COL,
)
from .features import build_spline_gam_pipeline, build_standard_preprocessor


def run_model_benchmark(train: pd.DataFrame, cv: StratifiedKFold) -> pd.DataFrame:
    """Evaluate 9 baseline, tree/boosting, neural, kernel, and Spline-GAM pipelines via Stratified CV."""
    X_all = train[ALL_FEATURES]
    X_sel = train[SELECTED_FEATURES]
    y = train[TARGET_COL]

    sel_num = [c for c in SELECTED_FEATURES if c != "material"]
    sel_cat = ["material"]

    candidates = [
        (
            "LogisticRegression (Baseline)",
            "12 all",
            X_all,
            Pipeline(
                [
                    ("pre", build_standard_preprocessor(ALL_NUMERIC_COLS, ALL_CAT_COLS, scale=True)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "GaussianNB",
            "12 all",
            X_all,
            Pipeline(
                [
                    ("pre", build_standard_preprocessor(ALL_NUMERIC_COLS, ALL_CAT_COLS, scale=True)),
                    ("clf", GaussianNB()),
                ]
            ),
        ),
        (
            "DecisionTree (max_depth=8)",
            "12 all",
            X_all,
            Pipeline(
                [
                    ("pre", build_standard_preprocessor(ALL_NUMERIC_COLS, ALL_CAT_COLS, scale=False)),
                    ("clf", DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "RandomForest (200 trees)",
            "12 all",
            X_all,
            Pipeline(
                [
                    ("pre", build_standard_preprocessor(ALL_NUMERIC_COLS, ALL_CAT_COLS, scale=False)),
                    ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
                ]
            ),
        ),
        (
            "HistGradientBoosting",
            "12 all",
            X_all,
            Pipeline(
                [
                    ("pre", build_standard_preprocessor(ALL_NUMERIC_COLS, ALL_CAT_COLS, scale=False)),
                    ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "Poly (deg=2) + LogReg",
            "12 all",
            X_all,
            Pipeline(
                [
                    (
                        "pre",
                        build_standard_preprocessor(ALL_NUMERIC_COLS, ALL_CAT_COLS, scale=True, poly_degree=2),
                    ),
                    ("clf", LogisticRegression(C=1.0, max_iter=3000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "SVC (RBF, C=20, gamma=0.05)",
            "Top 7",
            X_sel,
            Pipeline(
                [
                    ("pre", build_standard_preprocessor(sel_num, sel_cat, scale=True)),
                    ("clf", SVC(kernel="rbf", C=20.0, gamma=0.05, probability=True, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "MLP (64,32 tanh, alpha=0.5)",
            "Top 7",
            X_sel,
            Pipeline(
                [
                    ("pre", build_standard_preprocessor(sel_num, sel_cat, scale=True)),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            activation="tanh",
                            alpha=0.5,
                            max_iter=600,
                            early_stopping=True,
                            n_iter_no_change=25,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Spline-GAM + Interaction + LogReg",
            "Top 7",
            X_sel,
            build_spline_gam_pipeline(n_knots_vib=DEFAULT_N_KNOTS_VIB, c_val=DEFAULT_C),
        ),
    ]

    rows = []
    for name, feat_set, X_in, pipe in candidates:
        res = cross_validate(
            pipe,
            X_in,
            y,
            cv=cv,
            scoring=["accuracy", "f1", "roc_auc"],
            return_train_score=True,
            n_jobs=-1,
        )
        tr_acc = float(res["train_accuracy"].mean())
        cv_acc = float(res["test_accuracy"].mean())
        cv_std = float(res["test_accuracy"].std())
        cv_var = float(res["test_accuracy"].var())
        rows.append(
            {
                "model": name,
                "feature_set": feat_set,
                "train_acc": tr_acc,
                "cv_acc": cv_acc,
                "cv_std": cv_std,
                "cv_var": cv_var,
                "gap": tr_acc - cv_acc,
                "cv_f1": float(res["test_f1"].mean()),
                "cv_auc": float(res["test_roc_auc"].mean()),
            }
        )

    return pd.DataFrame(rows).sort_values("cv_acc", ascending=False).reset_index(drop=True)


def run_hyperparameter_grid(train: pd.DataFrame, cv: StratifiedKFold) -> pd.DataFrame:
    """Grid-search vibration spline knot count and inverse regularization strength C."""
    X_sel = train[SELECTED_FEATURES]
    y = train[TARGET_COL]

    rows = []
    for n_knots in [5, 7, 9, 12]:
        for c_val in [1.0, 5.0, 10.0, 20.0, 50.0]:
            pipe = build_spline_gam_pipeline(n_knots_vib=n_knots, c_val=c_val)
            res = cross_validate(
                pipe,
                X_sel,
                y,
                cv=cv,
                scoring="accuracy",
                return_train_score=True,
                n_jobs=-1,
            )
            tr_acc = float(res["train_score"].mean())
            cv_acc = float(res["test_score"].mean())
            rows.append(
                {
                    "n_knots_vib": n_knots,
                    "C": c_val,
                    "train_acc": tr_acc,
                    "cv_acc": cv_acc,
                    "cv_std": float(res["test_score"].std()),
                    "cv_var": float(res["test_score"].var()),
                    "gap": tr_acc - cv_acc,
                }
            )

    return pd.DataFrame(rows).sort_values(["cv_acc", "gap"], ascending=[False, True]).reset_index(drop=True)


def evaluate_final_model(
    train: pd.DataFrame,
    n_knots_vib: int = DEFAULT_N_KNOTS_VIB,
    c_val: float = DEFAULT_C,
) -> dict[str, Any]:
    """Run 5-fold and 10-fold CV plus Out-of-Fold probability, ROC, and calibration diagnostics."""
    X_sel = train[SELECTED_FEATURES]
    y = train[TARGET_COL]
    pipe = build_spline_gam_pipeline(n_knots_vib=n_knots_vib, c_val=c_val)

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    res5 = cross_validate(pipe, X_sel, y, cv=cv5, scoring="accuracy", return_train_score=True, n_jobs=-1)

    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    res10 = cross_validate(pipe, X_sel, y, cv=cv10, scoring="accuracy", return_train_score=True, n_jobs=-1)

    oof_prob = cross_val_predict(pipe, X_sel, y, cv=cv5, method="predict_proba", n_jobs=-1)[:, 1]
    oof_pred = (oof_prob >= 0.5).astype(int)
    cm = confusion_matrix(y, oof_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    fpr, tpr, _ = roc_curve(y, oof_prob)
    prob_true, prob_pred = calibration_curve(y, oof_prob, n_bins=10, strategy="uniform")

    return {
        "cv5_train_acc": float(res5["train_score"].mean()),
        "cv5_train_std": float(res5["train_score"].std()),
        "cv5_val_acc": float(res5["test_score"].mean()),
        "cv5_val_std": float(res5["test_score"].std()),
        "cv5_val_var": float(res5["test_score"].var()),
        "cv5_fold_scores": [float(s) for s in res5["test_score"]],
        "cv5_gap": float(res5["train_score"].mean() - res5["test_score"].mean()),
        "cv10_val_acc": float(res10["test_score"].mean()),
        "cv10_val_std": float(res10["test_score"].std()),
        "cv10_val_var": float(res10["test_score"].var()),
        "oof_accuracy": float(accuracy_score(y, oof_pred)),
        "oof_f1": float(f1_score(y, oof_pred)),
        "oof_roc_auc": float(roc_auc_score(y, oof_prob)),
        "oof_brier": float(brier_score_loss(y, oof_prob)),
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": fpr,
        "tpr": tpr,
        "cal_prob_true": prob_true,
        "cal_prob_pred": prob_pred,
    }
