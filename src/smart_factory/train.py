"""End-to-end training, benchmarking, artifact serialization, and submission generation CLI."""

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from .analysis import compute_eda_summary, compute_permutation_importance
from .benchmark import evaluate_final_model, run_hyperparameter_grid, run_model_benchmark
from .config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_C,
    DEFAULT_N_KNOTS_VIB,
    DOCS_DIR,
    FIGURES_DIR,
    RANDOM_STATE,
    SELECTED_FEATURES,
    TARGET_COL,
)
from .features import build_spline_gam_pipeline, export_spline_gam_spec, score_from_spec
from .visualize import save_all_figures


def _verify_spec_parity(fitted_pipe: Any, spec: dict[str, Any], train_df: pd.DataFrame) -> float:
    probs_sk = fitted_pipe.predict_proba(train_df[SELECTED_FEATURES])[:, 1]
    records = train_df[SELECTED_FEATURES].to_dict(orient="records")
    probs_spec = np.array([score_from_spec(spec, r)["probability"] for r in records], dtype=float)
    max_diff = float(np.max(np.abs(probs_sk - probs_spec)))
    if max_diff >= 1e-12:
        raise RuntimeError(f"Spec parity check failed: max_abs_diff={max_diff:.3e}")
    return max_diff


def run_training_pipeline(save_outputs: bool = True) -> dict[str, Any]:
    """Execute EDA, feature selection, CV benchmarking, tuning, figure export, and model training."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("=" * 72)
    print("1. EXPLORATORY DATA ANALYSIS")
    print("=" * 72)
    eda = compute_eda_summary(train, test)
    cb = eda["class_balance"]
    print(f"Dataset shape: train={tuple(eda['train_shape'])} | test={tuple(eda['test_shape'])}")
    print(
        f"Class balance: Pass (0) = {cb['pass_count']} ({cb['pass_pct']:.2f}%) | "
        f"Defect (1) = {cb['defect_count']} ({cb['defect_pct']:.2f}%)"
    )
    nd = eda["nonlinear_diagnostics"]
    print(
        f"log(Vibration) skew: {nd['log_vibration_skew_before']:.3f} -> {nd['log_vibration_skew_after']:.3f} | "
        f"T x P interaction corr: {nd['tp_interaction_corr']:+.4f}"
    )
    print(f"ID overlap={eda['id_check']['overlap']} | corr(id, defect)={eda['id_check']['corr_with_target']:+.4f}")

    print("\n" + "=" * 72)
    print("2. PERMUTATION IMPORTANCE (RBF-SVC PROBE)")
    print("=" * 72)
    imp_df, probe_val_acc = compute_permutation_importance(train)
    print(f"Validation Accuracy (12 features probe): {probe_val_acc:.4f}")
    print(imp_df[["feature", "label", "importance_mean", "importance_std", "selected"]].round(5).to_string(index=False))

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("\n" + "=" * 72)
    print("3. 5-FOLD STRATIFIED CV MODEL BENCHMARK (9 ARCHITECTURES)")
    print("=" * 72)
    bench_df = run_model_benchmark(train, cv5)
    print(bench_df.round(4).to_string(index=False))

    print("\n" + "=" * 72)
    print("4. HYPERPARAMETER GRID SEARCH (n_knots_vib x C)")
    print("=" * 72)
    tune_df = run_hyperparameter_grid(train, cv5)
    print(tune_df.head(8).round(6).to_string(index=False))

    print("\n" + "=" * 72)
    print("5. OUT-OF-FOLD DIAGNOSTICS (5-FOLD & 10-FOLD CV)")
    print("=" * 72)
    eval_metrics = evaluate_final_model(train, n_knots_vib=DEFAULT_N_KNOTS_VIB, c_val=DEFAULT_C)
    print(
        f"5-Fold Train: {eval_metrics['cv5_train_acc']:.4f} | "
        f"5-Fold CV: {eval_metrics['cv5_val_acc']:.4f} +/- {eval_metrics['cv5_val_std']:.4f} "
        f"(var={eval_metrics['cv5_val_var']:.6f}) | Gap={eval_metrics['cv5_gap']:+.4f}"
    )
    print(
        f"10-Fold CV:   {eval_metrics['cv10_val_acc']:.4f} +/- {eval_metrics['cv10_val_std']:.4f} | "
        f"OOF AUC={eval_metrics['oof_roc_auc']:.4f} | OOF F1={eval_metrics['oof_f1']:.4f} | "
        f"Brier={eval_metrics['oof_brier']:.4f}"
    )
    print(
        f"Confusion Matrix OOF: TN={eval_metrics['tn']} FP={eval_metrics['fp']} "
        f"FN={eval_metrics['fn']} TP={eval_metrics['tp']}"
    )

    saved_figs = save_all_figures(train, imp_df, bench_df, eval_metrics, FIGURES_DIR)
    print("\nSaved diagnostic figures:")
    for fig_path in saved_figs:
        print(f"  - {fig_path}")

    print("\n" + "=" * 72)
    print("6. FINAL MODEL FIT, PARITY VERIFICATION & EXPORT")
    print("=" * 72)
    final_pipe = build_spline_gam_pipeline(n_knots_vib=DEFAULT_N_KNOTS_VIB, c_val=DEFAULT_C)
    final_pipe.fit(train[SELECTED_FEATURES], train[TARGET_COL])
    train_full_acc = float(accuracy_score(train[TARGET_COL], final_pipe.predict(train[SELECTED_FEATURES])))

    model_spec = export_spline_gam_spec(final_pipe, train)
    max_parity_diff = _verify_spec_parity(final_pipe, model_spec, train)
    print(f"Full-train fit accuracy: {train_full_acc:.4f}")
    print(f"Spline-GAM <-> exported spec parity (10,000 rows): max_abs_diff = {max_parity_diff:.3e}")

    test_probs = final_pipe.predict_proba(test[SELECTED_FEATURES])[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    sub = pd.DataFrame({"id": test["id"].astype(int), "defect": test_preds})
    if sub.shape != (4000, 2) or not (sub["id"].values == sample_sub["id"].values).all():
        raise RuntimeError("Test submission shape or ID ordering mismatch.")

    metrics_payload = {
        "eda": eda,
        "probe_val_acc": probe_val_acc,
        "permutation_importance": imp_df.round(6).to_dict(orient="records"),
        "benchmark": bench_df.round(6).to_dict(orient="records"),
        "hyperparameter_top10": tune_df.head(10).round(6).to_dict(orient="records"),
        "evaluation": {
            "cv5_train_acc": round(eval_metrics["cv5_train_acc"], 6),
            "cv5_val_acc": round(eval_metrics["cv5_val_acc"], 6),
            "cv5_val_std": round(eval_metrics["cv5_val_std"], 6),
            "cv5_val_var": round(eval_metrics["cv5_val_var"], 8),
            "cv5_fold_scores": [round(x, 6) for x in eval_metrics["cv5_fold_scores"]],
            "cv5_gap": round(eval_metrics["cv5_gap"], 6),
            "cv10_val_acc": round(eval_metrics["cv10_val_acc"], 6),
            "cv10_val_std": round(eval_metrics["cv10_val_std"], 6),
            "cv10_val_var": round(eval_metrics["cv10_val_var"], 8),
            "full_train_acc": round(train_full_acc, 6),
            "oof_accuracy": round(eval_metrics["oof_accuracy"], 6),
            "oof_f1": round(eval_metrics["oof_f1"], 6),
            "oof_roc_auc": round(eval_metrics["oof_roc_auc"], 6),
            "oof_brier": round(eval_metrics["oof_brier"], 6),
            "confusion_matrix": eval_metrics["confusion_matrix"],
            "tn": eval_metrics["tn"],
            "fp": eval_metrics["fp"],
            "fn": eval_metrics["fn"],
            "tp": eval_metrics["tp"],
            "spec_parity_max_diff": max_parity_diff,
        },
        "test_prediction_distribution": {
            "total": int(len(sub)),
            "pass_count": int((sub["defect"] == 0).sum()),
            "defect_count": int((sub["defect"] == 1).sum()),
            "defect_rate_pct": round(float((sub["defect"] == 1).mean() * 100.0), 2),
        },
    }

    web_bundle = {
        **model_spec,
        "summary": metrics_payload["evaluation"],
        "benchmark": metrics_payload["benchmark"],
        "permutation_importance": metrics_payload["permutation_importance"],
    }

    if save_outputs:
        joblib.dump(final_pipe, ARTIFACTS_DIR / "spline_gam_model.joblib")
        (ARTIFACTS_DIR / "metrics_summary.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        (ARTIFACTS_DIR / "model_export.json").write_text(json.dumps(web_bundle, indent=2), encoding="utf-8")
        (DOCS_DIR / "model_export.json").write_text(json.dumps(web_bundle, indent=2), encoding="utf-8")
        sub.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)
        print(f"Saved model bundle, metrics summary, and predictions to {ARTIFACTS_DIR}")

    return metrics_payload


if __name__ == "__main__":
    run_training_pipeline(save_outputs=True)
