"""Inference CLI for batch CSV scoring and single-part interactive quality inspection."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from .config import ARTIFACTS_DIR, DOCS_DIR, SELECTED_FEATURES
from .features import score_from_spec


def _load_model():
    model_path = ARTIFACTS_DIR / "spline_gam_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model artifact not found. Run `python -m src.smart_factory.train` first."
        )
    return joblib.load(model_path)


def _load_spec() -> dict:
    for spec_path in (ARTIFACTS_DIR / "model_export.json", DOCS_DIR / "model_export.json"):
        if spec_path.exists():
            return json.loads(spec_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "Model specification not found. Run `python -m src.smart_factory.train` first."
    )


def _format_id_series(df: pd.DataFrame) -> pd.Series | range:
    if "id" not in df.columns:
        return range(len(df))
    ids = df["id"]
    if ids.isna().any():
        raise ValueError("Input CSV contains missing values in `id` column.")
    if pd.api.types.is_integer_dtype(ids):
        return ids.astype(int)
    if pd.api.types.is_float_dtype(ids) and (ids % 1 == 0).all():
        return ids.astype(int)
    return ids


def run_batch(input_csv: Path, output_csv: Path, include_proba: bool = False) -> None:
    """Score a CSV dataset and write `id, defect` (plus optional `defect_probability`) predictions."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    df = pd.read_csv(input_csv)
    if df.empty:
        raise ValueError(f"Input CSV is empty: {input_csv}")
    missing_cols = [col for col in SELECTED_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing_cols)}")

    pipe = _load_model()
    probs = pipe.predict_proba(df[SELECTED_FEATURES])[:, 1]
    preds = (probs >= 0.5).astype(int)

    payload: dict = {
        "id": _format_id_series(df),
        "defect": preds,
    }
    if include_proba:
        payload["defect_probability"] = probs.round(6)

    out = pd.DataFrame(payload)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Scored {len(out)} rows -> {output_csv} (predicted defect rate: {out['defect'].mean() * 100:.2f}%)")


def run_single(args: argparse.Namespace) -> None:
    """Evaluate a single part telemetry vector with zero-centered log-odds breakdown."""
    spec = _load_spec()
    sample = {
        "temperatura_c": args.temp,
        "presiune_kpa": args.pressure,
        "vibratii_mm_s": args.vibration,
        "viteza_rpm": args.rpm,
        "umiditate_pct": args.humidity,
        "durata_ciclu_s": args.cycle,
        "material": args.material,
    }
    if all(v is None for v in sample.values()):
        print(
            "Note: no sensor flags provided; evaluating baseline using training medians/mode.",
            file=sys.stderr,
        )
    res = score_from_spec(spec, sample)
    labels = spec.get("term_labels", {})

    if args.json:
        payload = {
            "verdict": "DEFECT" if res["prediction"] == 1 else "PASS",
            "prediction": res["prediction"],
            "probability": round(res["probability"], 6),
            "logit": round(res["logit"], 6),
            "base_logit": round(res["base_logit"], 6),
            "contributions": {
                labels.get(k, k): round(v, 6) for k, v in res["contributions"].items()
            },
        }
        print(json.dumps(payload, indent=2))
        return

    verdict = "DEFECT (1)" if res["prediction"] == 1 else "PASS (0)"
    print(f"Verdict:            {verdict}")
    print(f"Defect Probability: {res['probability'] * 100:.2f}% (logit = {res['logit']:+.4f}, base = {res['base_logit']:+.4f})")
    print("\nLog-Odds Sensor Attributions (zero-centered vs. training mean):")
    ordered = sorted(res["contributions"].items(), key=lambda kv: abs(kv[1]), reverse=True)
    for key, val in ordered:
        lbl = labels.get(key, key)
        direction = "+risk" if val >= 0 else "-risk"
        print(f"  {lbl:34s} {val:+.4f} ({direction})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smart Factory Quality Control Inference CLI")
    parser.add_argument("--input", type=Path, help="Input CSV path for batch scoring")
    parser.add_argument("--output", type=Path, help="Output CSV path for batch predictions")
    parser.add_argument("--temp", type=float, default=None, help="Process temperature (°C)")
    parser.add_argument("--pressure", type=float, default=None, help="Chamber pressure (kPa)")
    parser.add_argument("--vibration", type=float, default=None, help="Spindle vibration (mm/s)")
    parser.add_argument("--rpm", type=float, default=None, help="Spindle speed (RPM)")
    parser.add_argument("--humidity", type=float, default=None, help="Relative humidity (%%)")
    parser.add_argument("--cycle", type=float, default=None, help="Cycle duration (s)")
    parser.add_argument("--material", type=str, default=None, help="Material grade (M1, M2, M3)")
    parser.add_argument("--json", action="store_true", help="Output structured JSON for single-part mode")
    parser.add_argument(
        "--include-proba",
        action="store_true",
        help="Include calibrated defect_probability column in batch CSV output",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.input:
        out_path = args.output or (ARTIFACTS_DIR / "predictions.csv")
        run_batch(args.input, out_path, include_proba=args.include_proba)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
