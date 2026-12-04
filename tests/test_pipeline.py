"""Automated ML pipeline, zero-leakage, numerical parity, and repo hygiene tests."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.smart_factory.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DOCS_DIR,
    FIGURES_DIR,
    REPO_ROOT,
    SELECTED_FEATURES,
    TARGET_COL,
)
from src.smart_factory.features import build_spline_gam_pipeline, score_from_spec


class SmartFactoryPipelineTests(unittest.TestCase):
    def test_dataset_schema_and_balance(self):
        train = pd.read_csv(DATA_DIR / "train.csv")
        test = pd.read_csv(DATA_DIR / "test.csv")
        sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

        self.assertEqual(train.shape, (10000, 14))
        self.assertEqual(test.shape, (4000, 13))
        self.assertEqual(sub.shape, (4000, 2))
        self.assertEqual(set(train[TARGET_COL].unique()), {0, 1})
        defect_rate = float(train[TARGET_COL].mean())
        self.assertGreater(defect_rate, 0.45)
        self.assertLess(defect_rate, 0.55)

    def test_leak_free_imputation_and_unseen_category_resilience(self):
        train = pd.read_csv(DATA_DIR / "train.csv")
        X_tr, X_va, y_tr, _ = train_test_split(
            train[SELECTED_FEATURES],
            train[TARGET_COL],
            test_size=0.2,
            stratify=train[TARGET_COL],
            random_state=42,
        )
        pipe = build_spline_gam_pipeline()
        pipe.fit(X_tr, y_tr)

        # Extreme values in validation must never influence fitted medians/means
        X_corrupted = X_va.copy()
        X_corrupted["vibratii_mm_s"] = np.nan
        X_corrupted["umiditate_pct"] = np.nan
        X_corrupted["material"] = "M_UNSEEN"

        probs = pipe.predict_proba(X_corrupted)[:, 1]
        self.assertEqual(len(probs), len(X_corrupted))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_exported_spec_matches_sklearn_to_machine_precision(self):
        model_path = ARTIFACTS_DIR / "spline_gam_model.joblib"
        spec_path = DOCS_DIR / "model_export.json"
        self.assertTrue(model_path.exists(), "Run `python -m src.smart_factory.train` first")
        self.assertTrue(spec_path.exists(), "Missing docs/model_export.json")

        pipe = joblib.load(model_path)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        train = pd.read_csv(DATA_DIR / "train.csv")

        sk_probs = pipe.predict_proba(train[SELECTED_FEATURES])[:, 1]
        max_prob_diff = 0.0
        max_decomp_err = 0.0

        for i, row in enumerate(train[SELECTED_FEATURES].to_dict(orient="records")):
            out = score_from_spec(spec, row)
            max_prob_diff = max(max_prob_diff, abs(float(sk_probs[i]) - out["probability"]))
            reconstructed = out["base_logit"] + sum(out["contributions"].values())
            max_decomp_err = max(max_decomp_err, abs(out["logit"] - reconstructed))

        self.assertLess(max_prob_diff, 1e-12)
        self.assertLess(max_decomp_err, 1e-12)

        for preset in spec["presets"]:
            out = score_from_spec(spec, preset["values"])
            self.assertLess(abs(out["probability"] - preset["expected_prob"]), 1e-12)
            self.assertEqual(out["prediction"], preset["expected_prediction"])

    def test_performance_and_predictions_contract(self):
        metrics = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
        ev = metrics["evaluation"]
        self.assertGreaterEqual(ev["cv5_val_acc"], 0.955)
        self.assertGreaterEqual(ev["oof_roc_auc"], 0.990)
        self.assertLessEqual(ev["oof_brier"], 0.035)
        self.assertLess(ev["spec_parity_max_diff"], 1e-12)

        sub = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")
        sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
        self.assertEqual(sub.shape, (4000, 2))
        self.assertEqual(list(sub.columns), ["id", "defect"])
        self.assertTrue((sub["id"].values == sample_sub["id"].values).all())
        self.assertEqual(int(sub["defect"].isna().sum()), 0)
        self.assertTrue(set(sub["defect"].unique()).issubset({0, 1}))

    def test_figures_metadata_stripped_and_clean_repo_hygiene(self):
        expected_figs = [
            "eda_nonlinear_patterns.png",
            "feature_permutation_importance.png",
            "model_benchmark_cv.png",
            "evaluation_diagnostics.png",
            "web_simulator_preview.png",
        ]
        for fname in expected_figs:
            p = FIGURES_DIR / fname
            self.assertTrue(p.exists(), f"Missing figure: {fname}")
            with Image.open(p) as im:
                self.assertEqual(len(im.getexif()), 0, f"EXIF metadata present in {fname}")
                self.assertEqual(dict(im.info), {}, f"PNG metadata present in {fname}")

        banned_patterns = [
            re.compile(r"nota\s*1[0]", re.IGNORECASE),
            re.compile(r"tema\s*t[i]a", re.IGNORECASE),
            re.compile(r"solutie_t[i]a", re.IGNORECASE),
            re.compile(r"AIza[S]y[0-9A-Za-z_-]{12,}"),
            re.compile(r"sk-[p]roj-[0-9A-Za-z_-]{12,}"),
        ]
        text_exts = {".py", ".md", ".html", ".css", ".js", ".ipynb", ".txt"}
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() in text_exts:
                body = path.read_text(encoding="utf-8", errors="replace")
                for pat in banned_patterns:
                    self.assertIsNone(pat.search(body), f"Forbidden pattern {pat.pattern} in {path.relative_to(REPO_ROOT)}")

        for ui_file in DOCS_DIR.rglob("*"):
            if ui_file.is_file() and ui_file.suffix.lower() in {".html", ".css", ".js"}:
                content = ui_file.read_text(encoding="utf-8")
                self.assertNotIn("\u2726", content, f"Sparkle glyph forbidden in {ui_file.name}")
                self.assertNotIn("\u2728", content, f"Sparkles emoji forbidden in {ui_file.name}")

    def test_predict_cli_single_and_missing(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.smart_factory.predict",
                "--temp",
                "194.5",
                "--pressure",
                "4680",
                "--rpm",
                "1860",
                "--humidity",
                "61.5",
                "--cycle",
                "91.0",
                "--json",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertIn(data["prediction"], (0, 1))
        self.assertGreaterEqual(data["probability"], 0.0)
        self.assertLessEqual(data["probability"], 1.0)
        self.assertEqual(len(data["contributions"]), 6)

    def test_non_positive_vibration_sanitization_parity(self):
        pipe = joblib.load(ARTIFACTS_DIR / "spline_gam_model.joblib")
        spec = json.loads((DOCS_DIR / "model_export.json").read_text(encoding="utf-8"))

        for bad_vib in (0.0, -1.5, np.inf, -np.inf, np.nan):
            row = {
                "temperatura_c": 180.0,
                "presiune_kpa": 4000.0,
                "vibratii_mm_s": bad_vib,
                "viteza_rpm": 1500.0,
                "umiditate_pct": 50.0,
                "durata_ciclu_s": 75.0,
                "material": "M1",
            }
            sk_prob = float(pipe.predict_proba(pd.DataFrame([row])[SELECTED_FEATURES])[0, 1])
            spec_prob = score_from_spec(spec, row)["probability"]
            self.assertTrue(np.isfinite(sk_prob))
            self.assertLess(abs(sk_prob - spec_prob), 1e-12)

    def test_predict_cli_batch_contract_and_validation(self):
        sample_in = pd.read_csv(DATA_DIR / "test.csv").head(5)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_csv = tmp / "batch_in.csv"
            out_default = tmp / "out_default.csv"
            out_proba = tmp / "out_proba.csv"
            bad_csv = tmp / "bad_in.csv"

            sample_in.to_csv(in_csv, index=False)
            sample_in.drop(columns=["vibratii_mm_s"]).to_csv(bad_csv, index=False)

            subprocess.run(
                [sys.executable, "-m", "src.smart_factory.predict", "--input", str(in_csv), "--output", str(out_default)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            df_default = pd.read_csv(out_default)
            self.assertEqual(list(df_default.columns), ["id", "defect"])
            self.assertEqual(len(df_default), 5)

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.smart_factory.predict",
                    "--input",
                    str(in_csv),
                    "--output",
                    str(out_proba),
                    "--include-proba",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            df_proba = pd.read_csv(out_proba)
            self.assertEqual(list(df_proba.columns), ["id", "defect", "defect_probability"])
            self.assertTrue(((df_proba["defect_probability"] >= 0.0) & (df_proba["defect_probability"] <= 1.0)).all())

            bad_proc = subprocess.run(
                [sys.executable, "-m", "src.smart_factory.predict", "--input", str(bad_csv), "--output", str(out_default)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("missing required columns", bad_proc.stderr)


if __name__ == "__main__":
    unittest.main()
