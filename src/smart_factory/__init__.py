"""Smart Factory Quality Control ML package."""

from .config import (
    ALL_CAT_COLS,
    ALL_FEATURES,
    ALL_NUMERIC_COLS,
    DEFAULT_C,
    DEFAULT_N_KNOTS_VIB,
    FEATURE_META,
    PRUNED_NOISE_FEATURES,
    RANDOM_STATE,
    SELECTED_FEATURES,
    SKEWED_COLS,
    TARGET_COL,
)
from .features import (
    build_spline_gam_pipeline,
    build_standard_preprocessor,
    export_spline_gam_spec,
    score_from_spec,
)

__version__ = "1.0.0"

__all__ = [
    "ALL_CAT_COLS",
    "ALL_FEATURES",
    "ALL_NUMERIC_COLS",
    "DEFAULT_C",
    "DEFAULT_N_KNOTS_VIB",
    "FEATURE_META",
    "PRUNED_NOISE_FEATURES",
    "RANDOM_STATE",
    "SELECTED_FEATURES",
    "SKEWED_COLS",
    "TARGET_COL",
    "__version__",
    "build_spline_gam_pipeline",
    "build_standard_preprocessor",
    "export_spline_gam_spec",
    "score_from_spec",
]
