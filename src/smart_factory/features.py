"""Leak-free scikit-learn preprocessing pipelines, Spline-GAM builder, and spec exporter."""

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)

from .config import (
    DEFAULT_C,
    DEFAULT_N_KNOTS_VIB,
    FEATURE_META,
    RANDOM_STATE,
    SELECTED_FEATURES,
    SKEWED_COLS,
)


def sanitize_positive(values: np.ndarray) -> np.ndarray:
    """Replace non-positive or non-finite readings with NaN so median imputation applies."""
    arr = np.asarray(values, dtype=float)
    return np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan)


def safe_log(values: np.ndarray) -> np.ndarray:
    """Apply natural logarithm cleanly to positive sensor readings."""
    return np.log(values)


def build_standard_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale: bool = True,
    poly_degree: int | None = None,
) -> ColumnTransformer | Pipeline:
    """Build a leak-free ColumnTransformer with median/mode imputation, log transform, and encoding."""
    sk_cols = [c for c in num_cols if c in SKEWED_COLS]
    reg_cols = [c for c in num_cols if c not in SKEWED_COLS]

    transformers: list[tuple[str, Any, list[str]]] = []
    if sk_cols:
        steps: list[tuple[str, Any]] = [
            ("pos", FunctionTransformer(sanitize_positive, feature_names_out="one-to-one")),
            ("imp", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(safe_log, feature_names_out="one-to-one")),
        ]
        if scale:
            steps.append(("sc", StandardScaler()))
        transformers.append(("skewed", Pipeline(steps), sk_cols))

    if reg_cols:
        steps = [("imp", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("sc", StandardScaler()))
        transformers.append(("num", Pipeline(steps), reg_cols))

    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )

    pre = ColumnTransformer(transformers)
    if poly_degree is not None:
        return Pipeline(
            [
                ("base", pre),
                ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
                ("sc_poly", StandardScaler()),
            ]
        )
    return pre


def build_spline_gam_pipeline(
    n_knots_vib: int = DEFAULT_N_KNOTS_VIB,
    c_val: float = DEFAULT_C,
) -> Pipeline:
    """Build the 36-parameter Spline-GAM + T×P interaction logistic classifier."""
    vib_pipe = Pipeline(
        [
            ("pos", FunctionTransformer(sanitize_positive, feature_names_out="one-to-one")),
            ("imp", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(safe_log, feature_names_out="one-to-one")),
            ("sc", StandardScaler()),
            ("spline", SplineTransformer(n_knots=n_knots_vib, degree=3, include_bias=False)),
        ]
    )
    tp_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ]
    )
    other_num_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ]
    )

    pre = ColumnTransformer(
        [
            ("vib_spline", vib_pipe, ["vibratii_mm_s"]),
            ("tp_interaction", tp_pipe, ["temperatura_c", "presiune_kpa"]),
            ("num_splines", other_num_pipe, ["umiditate_pct", "viteza_rpm", "durata_ciclu_s"]),
            ("cat_material", cat_pipe, ["material"]),
        ]
    )

    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(C=c_val, max_iter=3000, random_state=RANDOM_STATE)),
        ]
    )


def bspline_basis(x: float, knots: list[float], degree: int = 3, drop_last: bool = True) -> list[float]:
    """Evaluate Cox-de Boor B-spline basis matching scikit-learn SplineTransformer(extrapolation='constant')."""
    n_t = len(knots)
    n_basis = n_t - degree - 1
    x_clamped = min(max(float(x), knots[degree]), knots[n_t - degree - 1])

    b = [0.0] * n_basis
    right_bound = knots[n_t - degree - 1]
    for i in range(n_basis):
        if (knots[i] <= x_clamped < knots[i + 1]) or (
            x_clamped == right_bound and knots[i] <= x_clamped <= knots[i + 1] and i == n_basis - 1
        ):
            b[i] = 1.0

    for d in range(1, degree + 1):
        nb = [0.0] * n_basis
        for i in range(n_basis):
            if i + d < n_t:
                d1 = knots[i + d] - knots[i]
                if d1 > 0.0:
                    nb[i] += ((x_clamped - knots[i]) / d1) * b[i]
            if i + 1 < n_basis and i + d + 1 < n_t:
                d2 = knots[i + d + 1] - knots[i + 1]
                if d2 > 0.0:
                    nb[i] += ((knots[i + d + 1] - x_clamped) / d2) * b[i + 1]
        b = nb

    return b[:-1] if drop_last else b


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def score_from_spec(spec: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    """Evaluate exported Spline-GAM JSON specification with zero-centered log-odds attributions."""
    # 1. Spindle Vibration (log -> standardize -> 9-knot cubic B-spline)
    vib_spec = spec["vibration"]
    vib_raw = _clean_float(sample.get("vibratii_mm_s"))
    vib_val = vib_raw if (vib_raw is not None and vib_raw > 0.0) else vib_spec["median"]
    z_vib = (math.log(vib_val) - vib_spec["log_mean"]) / vib_spec["log_scale"]
    vib_basis = bspline_basis(z_vib, vib_spec["knots"], degree=vib_spec["degree"], drop_last=True)
    raw_vib = sum(w * v for w, v in zip(vib_spec["weights"], vib_basis))

    # 2. Temperature x Pressure quadratic interaction ([zT, zP, zT^2, zT*zP, zP^2])
    tp_spec = spec["tp_interaction"]
    t_raw = _clean_float(sample.get("temperatura_c"))
    p_raw = _clean_float(sample.get("presiune_kpa"))
    t_val = t_raw if t_raw is not None else tp_spec["medians"][0]
    p_val = p_raw if p_raw is not None else tp_spec["medians"][1]
    z_t = (t_val - tp_spec["means"][0]) / tp_spec["scales"][0]
    z_p = (p_val - tp_spec["means"][1]) / tp_spec["scales"][1]
    tp_feats = [z_t, z_p, z_t * z_t, z_t * z_p, z_p * z_p]
    raw_tp = sum(w * v for w, v in zip(tp_spec["weights"], tp_feats))

    raw_terms: dict[str, float] = {
        "vibratii_mm_s": raw_vib,
        "tp_interaction": raw_tp,
    }

    # 3. Univariate numeric splines (Humidity, Spindle Speed, Cycle Time)
    for num_spec in spec["numeric_splines"]:
        col = num_spec["feature"]
        x_raw = _clean_float(sample.get(col))
        x_val = x_raw if x_raw is not None else num_spec["median"]
        z_val = (x_val - num_spec["mean"]) / num_spec["scale"]
        basis = bspline_basis(z_val, num_spec["knots"], degree=num_spec["degree"], drop_last=True)
        raw_terms[col] = sum(w * v for w, v in zip(num_spec["weights"], basis))

    # 4. Material categorical one-hot encoding (falls back to mode if missing, 0 contribution if unseen)
    mat_spec = spec["material"]
    mat_raw = sample.get("material")
    mat_str = str(mat_raw).strip() if (mat_raw is not None and not (isinstance(mat_raw, float) and math.isnan(mat_raw))) else ""
    if not mat_str:
        mat_str = mat_spec["mode"]
    raw_mat = 0.0
    for cat, w in zip(mat_spec["categories"], mat_spec["weights"]):
        if mat_str == cat:
            raw_mat = w
            break
    raw_terms["material"] = raw_mat

    # Algebraically decompose logit = base_logit + sum(term - term_mean)
    means = spec["term_means"]
    contributions = {k: raw_terms[k] - means[k] for k in raw_terms}
    logit = spec["base_logit"] + sum(contributions.values())

    # Numerically stable sigmoid
    if logit >= 0.0:
        prob = 1.0 / (1.0 + math.exp(-logit))
    else:
        e_l = math.exp(logit)
        prob = e_l / (1.0 + e_l)

    return {
        "probability": prob,
        "prediction": 1 if prob >= 0.5 else 0,
        "logit": logit,
        "base_logit": spec["base_logit"],
        "contributions": contributions,
    }


def export_spline_gam_spec(fitted_pipe: Pipeline, train_df: pd.DataFrame) -> dict[str, Any]:
    """Extract exact weights, scalers, spline knots, zero-centered means, ranges, and presets."""
    pre: ColumnTransformer = fitted_pipe.named_steps["pre"]
    clf: LogisticRegression = fitted_pipe.named_steps["clf"]
    coef = clf.coef_[0]
    intercept = float(clf.intercept_[0])

    # Verify polynomial interaction term order explicitly
    tp_tr = pre.named_transformers_["tp_interaction"]
    poly_order = list(tp_tr.named_steps["poly"].get_feature_names_out(["z0", "z1"]))
    if poly_order != ["z0", "z1", "z0^2", "z0 z1", "z1^2"]:
        raise RuntimeError(f"Unexpected PolynomialFeatures order: {poly_order}")

    vib_tr = pre.named_transformers_["vib_spline"]
    vib_sl = pre.output_indices_["vib_spline"]
    tp_sl = pre.output_indices_["tp_interaction"]
    num_tr = pre.named_transformers_["num_splines"]
    num_sl = pre.output_indices_["num_splines"]
    cat_tr = pre.named_transformers_["cat_material"]
    cat_sl = pre.output_indices_["cat_material"]

    vib_spec = {
        "feature": "vibratii_mm_s",
        "median": float(vib_tr.named_steps["imp"].statistics_[0]),
        "log_mean": float(vib_tr.named_steps["sc"].mean_[0]),
        "log_scale": float(vib_tr.named_steps["sc"].scale_[0]),
        "degree": int(vib_tr.named_steps["spline"].degree),
        "knots": [float(v) for v in vib_tr.named_steps["spline"].bsplines_[0].t],
        "weights": [float(v) for v in coef[vib_sl]],
    }

    tp_spec = {
        "features": ["temperatura_c", "presiune_kpa"],
        "medians": [float(v) for v in tp_tr.named_steps["imp"].statistics_],
        "means": [float(v) for v in tp_tr.named_steps["sc"].mean_],
        "scales": [float(v) for v in tp_tr.named_steps["sc"].scale_],
        "feature_order": poly_order,
        "weights": [float(v) for v in coef[tp_sl]],
    }

    num_cols = ["umiditate_pct", "viteza_rpm", "durata_ciclu_s"]
    num_spline_tr = num_tr.named_steps["spline"]
    basis_per_feat = num_spline_tr.bsplines_[0].t.size - int(num_spline_tr.degree) - 2
    num_weights_all = [float(v) for v in coef[num_sl]]
    numeric_splines = []
    for idx, col in enumerate(num_cols):
        start = idx * basis_per_feat
        end = start + basis_per_feat
        numeric_splines.append(
            {
                "feature": col,
                "median": float(num_tr.named_steps["imp"].statistics_[idx]),
                "mean": float(num_tr.named_steps["sc"].mean_[idx]),
                "scale": float(num_tr.named_steps["sc"].scale_[idx]),
                "degree": int(num_spline_tr.degree),
                "knots": [float(v) for v in num_spline_tr.bsplines_[idx].t],
                "weights": num_weights_all[start:end],
            }
        )

    cat_spec = {
        "feature": "material",
        "mode": str(cat_tr.named_steps["imp"].statistics_[0]),
        "categories": [str(c) for c in cat_tr.named_steps["ohe"].categories_[0]],
        "weights": [float(v) for v in coef[cat_sl]],
    }

    # Compute exact training mean per additive term for zero-centered attributions
    transformed = pre.transform(train_df[SELECTED_FEATURES])
    n_num = len(num_cols)
    term_means = {
        "vibratii_mm_s": float(np.mean(transformed[:, vib_sl] @ coef[vib_sl])),
        "tp_interaction": float(np.mean(transformed[:, tp_sl] @ coef[tp_sl])),
        "material": float(np.mean(transformed[:, cat_sl] @ coef[cat_sl])),
    }
    num_block = transformed[:, num_sl]
    for idx, col in enumerate(num_cols):
        s_idx = idx * basis_per_feat
        e_idx = s_idx + basis_per_feat
        w_slice = coef[num_sl][s_idx:e_idx]
        term_means[col] = float(np.mean(num_block[:, s_idx:e_idx] @ w_slice))
    if len(term_means) != 3 + n_num:
        raise RuntimeError("Mismatch in additive term_means computation.")

    base_logit = intercept + sum(term_means.values())

    slider_specs = []
    for col in [
        "vibratii_mm_s",
        "temperatura_c",
        "presiune_kpa",
        "umiditate_pct",
        "viteza_rpm",
        "durata_ciclu_s",
    ]:
        s = train_df[col].dropna()
        q = s.quantile([0.01, 0.05, 0.50, 0.95, 0.99])
        meta = FEATURE_META[col]
        is_fine = col == "vibratii_mm_s"
        decimals = 2 if is_fine else (0 if col in {"presiune_kpa", "viteza_rpm"} else 1)
        slider_specs.append(
            {
                "key": col,
                "label": meta["label"],
                "short": meta["short"],
                "unit": meta["unit"],
                "min": round(float(q.loc[0.01]), decimals),
                "max": round(float(q.loc[0.99]), decimals),
                "data_min": round(float(s.min()), 2),
                "data_max": round(float(s.max()), 2),
                "p05": round(float(q.loc[0.05]), decimals),
                "median": round(float(q.loc[0.50]), decimals),
                "p95": round(float(q.loc[0.95]), decimals),
                "step": 0.01 if is_fine else (1.0 if col in {"presiune_kpa", "viteza_rpm"} else 0.1),
                "decimals": decimals,
            }
        )

    preset_defs = [
        {
            "id": "nominal_pass",
            "label": "Nominal Pass",
            "description": "Balanced spindle vibration, median temperature/pressure, and optimal 50% humidity.",
            "values": {
                "vibratii_mm_s": 0.90,
                "temperatura_c": 179.5,
                "presiune_kpa": 4000.0,
                "umiditate_pct": 50.0,
                "viteza_rpm": 1500.0,
                "durata_ciclu_s": 75.0,
                "material": "M1",
            },
        },
        {
            "id": "dry_humidity_stress",
            "label": "Dry Humidity Border",
            "description": "Low relative humidity (37.5%) approaching the U-shaped dry-air fault boundary.",
            "values": {
                "vibratii_mm_s": 0.75,
                "temperatura_c": 179.5,
                "presiune_kpa": 4000.0,
                "umiditate_pct": 37.5,
                "viteza_rpm": 1500.0,
                "durata_ciclu_s": 75.0,
                "material": "M2",
            },
        },
        {
            "id": "thermal_pressure_drift",
            "label": "Thermal-Pressure Drift",
            "description": "Elevated process temperature combined with high chamber pressure interaction.",
            "values": {
                "vibratii_mm_s": 0.95,
                "temperatura_c": 191.8,
                "presiune_kpa": 4600.0,
                "umiditate_pct": 50.0,
                "viteza_rpm": 1530.0,
                "durata_ciclu_s": 76.0,
                "material": "M1",
            },
        },
        {
            "id": "high_vibration_fault",
            "label": "High Vibration Fault",
            "description": "High spindle vibration (1.38 mm/s) with upper humidity drift on Material M3.",
            "values": {
                "vibratii_mm_s": 1.38,
                "temperatura_c": 181.0,
                "presiune_kpa": 4050.0,
                "umiditate_pct": 54.0,
                "viteza_rpm": 1520.0,
                "durata_ciclu_s": 76.0,
                "material": "M3",
            },
        },
    ]

    presets = []
    for p in preset_defs:
        df_row = pd.DataFrame([p["values"]])[SELECTED_FEATURES]
        prob = float(fitted_pipe.predict_proba(df_row)[0, 1])
        presets.append(
            {
                **p,
                "expected_prob": prob,
                "expected_prediction": 1 if prob >= 0.5 else 0,
            }
        )

    term_labels = {
        "vibratii_mm_s": "Spindle Vibration (log-spline)",
        "tp_interaction": "Temperature x Pressure (poly-2)",
        "umiditate_pct": "Relative Humidity (spline)",
        "viteza_rpm": "Spindle Speed (spline)",
        "durata_ciclu_s": "Cycle Duration (spline)",
        "material": "Material Grade (one-hot)",
    }

    return {
        "model_name": "Spline-GAM + T×P Interaction + LogisticRegression",
        "n_parameters": int(len(coef)),
        "intercept": intercept,
        "base_logit": float(base_logit),
        "term_means": term_means,
        "term_labels": term_labels,
        "vibration": vib_spec,
        "tp_interaction": tp_spec,
        "numeric_splines": numeric_splines,
        "material": cat_spec,
        "sliders": slider_specs,
        "presets": presets,
    }
