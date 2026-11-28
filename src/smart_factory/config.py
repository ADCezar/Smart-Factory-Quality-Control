"""Shared configuration constants, schema definitions, and repository paths."""

from pathlib import Path

RANDOM_STATE = 42
DEFAULT_N_KNOTS_VIB = 9
DEFAULT_C = 20.0

ID_COL = "id"
TARGET_COL = "defect"

ALL_NUMERIC_COLS = [
    "temperatura_c",
    "presiune_kpa",
    "vibratii_mm_s",
    "viteza_rpm",
    "umiditate_pct",
    "durata_ciclu_s",
    "curent_motor_a",
    "uzura_scula_um",
    "temperatura_ambientala_c",
    "consum_auxiliar_wh",
]

SKEWED_COLS = [
    "vibratii_mm_s",
    "uzura_scula_um",
    "consum_auxiliar_wh",
]

ALL_CAT_COLS = [
    "material",
    "linie_productie",
]

ALL_FEATURES = ALL_NUMERIC_COLS + ALL_CAT_COLS

# Top 7 signal features retained via Permutation Importance & domain physics
SELECTED_FEATURES = [
    "temperatura_c",
    "presiune_kpa",
    "vibratii_mm_s",
    "viteza_rpm",
    "umiditate_pct",
    "durata_ciclu_s",
    "material",
]

PRUNED_NOISE_FEATURES = [
    f for f in ALL_FEATURES if f not in SELECTED_FEATURES
]

FEATURE_META = {
    "temperatura_c": {
        "label": "Process Temperature",
        "short": "Temperature",
        "unit": "°C",
        "kind": "numeric",
        "role": "signal",
    },
    "presiune_kpa": {
        "label": "Chamber Pressure",
        "short": "Pressure",
        "unit": "kPa",
        "kind": "numeric",
        "role": "signal",
    },
    "vibratii_mm_s": {
        "label": "Spindle Vibration",
        "short": "Vibration",
        "unit": "mm/s",
        "kind": "numeric",
        "role": "signal",
    },
    "viteza_rpm": {
        "label": "Spindle Speed",
        "short": "Spindle Speed",
        "unit": "RPM",
        "kind": "numeric",
        "role": "signal",
    },
    "umiditate_pct": {
        "label": "Relative Humidity",
        "short": "Humidity",
        "unit": "%",
        "kind": "numeric",
        "role": "signal",
    },
    "durata_ciclu_s": {
        "label": "Cycle Duration",
        "short": "Cycle Time",
        "unit": "s",
        "kind": "numeric",
        "role": "signal",
    },
    "material": {
        "label": "Material Grade",
        "short": "Material",
        "unit": "code",
        "kind": "categorical",
        "role": "signal",
    },
    "curent_motor_a": {
        "label": "Motor Current",
        "short": "Motor Current",
        "unit": "A",
        "kind": "numeric",
        "role": "noise",
    },
    "uzura_scula_um": {
        "label": "Tool Wear",
        "short": "Tool Wear",
        "unit": "um",
        "kind": "numeric",
        "role": "noise",
    },
    "linie_productie": {
        "label": "Production Line",
        "short": "Prod. Line",
        "unit": "code",
        "kind": "categorical",
        "role": "noise",
    },
    "temperatura_ambientala_c": {
        "label": "Ambient Temperature",
        "short": "Ambient Temp",
        "unit": "°C",
        "kind": "numeric",
        "role": "noise",
    },
    "consum_auxiliar_wh": {
        "label": "Auxiliary Energy",
        "short": "Aux Energy",
        "unit": "Wh",
        "kind": "numeric",
        "role": "noise",
    },
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DOCS_DIR = REPO_ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
