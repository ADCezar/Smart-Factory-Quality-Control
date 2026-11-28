"""Publication-grade diagnostic visualizations stripped of PNG metadata/EXIF."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .config import RANDOM_STATE, TARGET_COL

COLORS = {
    "bg": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "sage": "#059669",
    "blue": "#2563EB",
    "coral": "#DC2626",
    "slate": "#64748B",
    "noise": "#CBD5E1",
}


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(COLORS["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=COLORS["muted"], labelsize=9.5)
    ax.title.set_color(COLORS["ink"])
    ax.xaxis.label.set_color(COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["muted"])


def _save_clean_png(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.16, facecolor=COLORS["bg"])
    plt.close(fig)
    with Image.open(out_path) as im:
        rgb = im.convert("RGB")
        get_pixels = getattr(rgb, "get_flattened_data", rgb.getdata)
        clean = Image.new("RGB", rgb.size)
        clean.putdata(list(get_pixels()))
        clean.save(out_path, format="PNG", optimize=True)


def save_all_figures(
    train: pd.DataFrame,
    imp_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    eval_metrics: dict[str, Any],
    fig_dir: Path,
) -> list[Path]:
    """Generate and verify all 4 English diagnostic plots in docs/figures/."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. EDA: Nonlinear Relationships & Feature Interactions
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor=COLORS["bg"])
    tp = train[["temperatura_c", "presiune_kpa", TARGET_COL]].dropna().sample(n=2500, random_state=RANDOM_STATE)
    c0 = tp[tp[TARGET_COL] == 0]
    c1 = tp[tp[TARGET_COL] == 1]

    _style_axis(axes[0])
    axes[0].scatter(c0["temperatura_c"], c0["presiune_kpa"], s=11, alpha=0.45, label="Pass (0)", color=COLORS["blue"])
    axes[0].scatter(c1["temperatura_c"], c1["presiune_kpa"], s=11, alpha=0.45, label="Defect (1)", color=COLORS["coral"])
    axes[0].set_title("Temperature vs. Pressure Interaction", fontsize=11.5, fontweight="bold", pad=10)
    axes[0].set_xlabel("Process Temperature (°C)")
    axes[0].set_ylabel("Chamber Pressure (kPa)")
    axes[0].legend(frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=9)
    axes[0].grid(color=COLORS["grid"], alpha=0.55)

    _style_axis(axes[1])
    um = train[["umiditate_pct", TARGET_COL]].dropna().copy()
    um["bin"] = pd.qcut(um["umiditate_pct"], 15)
    um_grp = um.groupby("bin", observed=False).agg(x=("umiditate_pct", "median"), y=(TARGET_COL, "mean"))
    axes[1].plot(um_grp["x"], um_grp["y"] * 100.0, marker="o", linewidth=2.2, color=COLORS["sage"])
    axes[1].set_title("U-Shaped Relative Humidity Risk", fontsize=11.5, fontweight="bold", pad=10)
    axes[1].set_xlabel("Relative Humidity (%)")
    axes[1].set_ylabel("Defect Rate (%)")
    axes[1].grid(color=COLORS["grid"], alpha=0.65)

    _style_axis(axes[2])
    vb = train[["vibratii_mm_s", TARGET_COL]].dropna().copy()
    vb["log_vib"] = np.log(vb["vibratii_mm_s"])
    vb["bin"] = pd.qcut(vb["log_vib"], 15)
    vb_grp = vb.groupby("bin", observed=False).agg(x=("log_vib", "median"), y=(TARGET_COL, "mean"))
    axes[2].plot(vb_grp["x"], vb_grp["y"] * 100.0, marker="s", linewidth=2.2, color=COLORS["coral"])
    axes[2].set_title("Nonlinear log(Vibration) Risk Curve", fontsize=11.5, fontweight="bold", pad=10)
    axes[2].set_xlabel("log(Spindle Vibration, mm/s)")
    axes[2].set_ylabel("Defect Rate (%)")
    axes[2].grid(color=COLORS["grid"], alpha=0.65)

    plt.tight_layout(w_pad=2.2)
    p1 = fig_dir / "eda_nonlinear_patterns.png"
    _save_clean_png(fig, p1)
    saved.append(p1)

    # 2. Permutation Importance: Signal vs. Pruned Noise Channels
    plot_imp = imp_df.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10.0, 5.2), facecolor=COLORS["bg"])
    _style_axis(ax)
    bar_colors = [COLORS["sage"] if sel else COLORS["noise"] for sel in plot_imp["selected"]]
    bars = ax.barh(
        plot_imp["label"],
        plot_imp["importance_mean"] * 100.0,
        xerr=plot_imp["importance_std"] * 100.0,
        color=bar_colors,
        capsize=3,
        height=0.66,
    )
    ax.axvline(0.0, color=COLORS["muted"], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Validation Accuracy Drop When Permuted (percentage points)")
    ax.set_title("Permutation Feature Importance — Top 7 Signal Sensors vs. 5 Pruned Noise Channels", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="x", color=COLORS["grid"], alpha=0.65)
    max_x = float((plot_imp["importance_mean"] + plot_imp["importance_std"]).max() * 100.0)
    ax.set_xlim(min(-0.8, float(plot_imp["importance_mean"].min() * 100.0) - 0.8), max_x + 2.8)
    for bar, mean_v, std_v in zip(bars, plot_imp["importance_mean"] * 100.0, plot_imp["importance_std"] * 100.0):
        x_pos = max(mean_v + std_v, 0.0) + 0.28
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2.0, f"{mean_v:+.2f} pp", va="center", fontsize=8.8, color=COLORS["ink"])
    plt.tight_layout()
    p2 = fig_dir / "feature_permutation_importance.png"
    _save_clean_png(fig, p2)
    saved.append(p2)

    # 3. 9-Model Benchmark (5-Fold Stratified CV)
    plot_bench = bench_df.sort_values("cv_acc", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.4), facecolor=COLORS["bg"])
    _style_axis(ax)
    bench_colors = [COLORS["sage"] if "Spline-GAM" in m else COLORS["slate"] for m in plot_bench["model"]]
    bars = ax.barh(
        plot_bench["model"],
        plot_bench["cv_acc"] * 100.0,
        xerr=plot_bench["cv_std"] * 100.0,
        color=bench_colors,
        capsize=3,
        height=0.65,
    )
    ax.set_xlim(70.0, 99.8)
    ax.set_xlabel("Mean 5-Fold Stratified CV Accuracy (%)")
    ax.set_title("Model Benchmark (5-Fold Stratified Cross-Validation, N = 10,000)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="x", color=COLORS["grid"], alpha=0.65)
    for bar, val, err in zip(bars, plot_bench["cv_acc"] * 100.0, plot_bench["cv_std"] * 100.0):
        ax.text(val + err + 0.35, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}%", va="center", fontsize=9.0, fontweight="bold" if val > 96.0 else "normal", color=COLORS["ink"])
    plt.tight_layout()
    p3 = fig_dir / "model_benchmark_cv.png"
    _save_clean_png(fig, p3)
    saved.append(p3)

    # 4. Out-of-Fold Evaluation Diagnostics (Confusion Matrix | ROC Curve | Calibration Curve)
    cm = np.array(eval_metrics["confusion_matrix"])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor=COLORS["bg"])

    # Panel A: Confusion Matrix
    im = axes[0].imshow(cm, cmap="Greens")
    cbar = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5, colors=COLORS["muted"])
    labels = ["Pass (0)", "Defect (1)"]
    axes[0].set_xticks([0, 1], labels=labels)
    axes[0].set_yticks([0, 1], labels=labels)
    axes[0].set_xlabel("Predicted Class", color=COLORS["muted"])
    axes[0].set_ylabel("Actual Class", color=COLORS["muted"])
    axes[0].set_title(f"OOF Confusion Matrix (Acc = {eval_metrics['oof_accuracy'] * 100:.2f}%)", fontsize=11.0, fontweight="bold", pad=10, color=COLORS["ink"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum() * 100.0
            axes[0].text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else COLORS["ink"],
                fontsize=10.5,
                fontweight="bold",
            )

    # Panel B: ROC Curve
    _style_axis(axes[1])
    axes[1].plot(eval_metrics["fpr"], eval_metrics["tpr"], color=COLORS["sage"], linewidth=2.3, label=f"Spline-GAM (AUC = {eval_metrics['oof_roc_auc']:.4f})")
    axes[1].plot([0, 1], [0, 1], color=COLORS["noise"], linestyle="--", linewidth=1.2, label="Random Chance")
    axes[1].set_title("5-Fold Out-of-Fold ROC Curve", fontsize=11.0, fontweight="bold", pad=10)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=9)
    axes[1].grid(color=COLORS["grid"], alpha=0.65)

    # Panel C: Calibration Reliability Curve
    _style_axis(axes[2])
    axes[2].plot(eval_metrics["cal_prob_pred"], eval_metrics["cal_prob_true"], marker="o", linewidth=2.2, color=COLORS["blue"], label=f"Spline-GAM (Brier = {eval_metrics['oof_brier']:.4f})")
    axes[2].plot([0, 1], [0, 1], color=COLORS["muted"], linestyle="--", linewidth=1.2, label="Perfect Calibration")
    axes[2].set_title("Probability Calibration (10 Bins)", fontsize=11.0, fontweight="bold", pad=10)
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Defect Fraction")
    axes[2].legend(loc="upper left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=9)
    axes[2].grid(color=COLORS["grid"], alpha=0.65)

    plt.tight_layout(w_pad=2.4)
    p4 = fig_dir / "evaluation_diagnostics.png"
    _save_clean_png(fig, p4)
    saved.append(p4)

    return saved
