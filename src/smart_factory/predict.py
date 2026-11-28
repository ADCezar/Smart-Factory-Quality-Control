"""Inference CLI for batch CSV scoring and single-part interactive quality inspection."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import ARTIFACTS_DIR, SELECTED_FEATURES
from .features import score_from_spec


def _load_artifacts():
    model_path = ARTIFACTS_DIR / "spline_gam_model.joblib"
    spec_path = ARTIFACTS_DIR / "model_export.json"
    if not model_path.exists() or not spec_path.exists():
        raise FileNotFoundError(
            "Trained artifacts not found. Run `python -m src.smart_factory.train` first."
        )
    pipe = joblib.load(model_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    return pipe, spec


def run_batch(input_csv: Path, output_csv: Path) -> None:
    """Score a CSV dataset and write `id, defect, defect_probability` predictions."""
    pipe, _ = _load_artifacts()
    df = pd.read_csv(input_csv)
    probs = pipe.predict_proba(df[SELECTED_FEATURES])[:, 1]
    preds = (probs >= 0.5).astype(int)

    out = pd.DataFrame(
        {
            "id": df["id"].astype(int) if "id" in df.columns else range(len(df)),
            "defect": preds,
            "defect_probability": probs.round(6),
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Scored {len(out)} rows -> {output_csv} (predicted defect rate: {out['defect'].mean() * 100:.2f}%)")


def run_single(args: argparse.Namespace) -> None:
    """Evaluate a single part telemetry vector with zero-centered log-odds breakdown."""
    _, spec = _load_artifacts()
    sample = {
        "temperatura_c": args.temp,
        "presiune_kpa": args.pressure,
        "vibratii_mm_s": args.vibration,
        "viteza_rpm": args.rpm,
        "umiditate_pct": args.humidity,
        "durata_ciclu_s": args.cycle,
        "material": args.material,
    }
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
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.input:
        out_path = args.output or (ARTIFACTS_DIR / "predictions.csv")
        run_batch(args.input, out_path)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
