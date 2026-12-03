"""Unit tests for the EDA and ROC/AUC threshold analysis pipeline."""

from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd

from src.eda_and_roc_analysis import run_eda_and_roc_analysis


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "loan_applications_eda.csv"
SUMMARY_JSON = PROJECT_ROOT / "reports" / "eda_summary.json"
THRESHOLD_CSV = PROJECT_ROOT / "data" / "processed" / "roc_threshold_analysis.csv"
PREDS_CSV = PROJECT_ROOT / "data" / "processed" / "test_probabilities.csv"


class TestEdaAndRocAnalysis(unittest.TestCase):
    """Verify EDA summary outputs and ROC/threshold mathematical invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = run_eda_and_roc_analysis(
            raw_csv=RAW_CSV,
            summary_out_path=SUMMARY_JSON,
            threshold_csv_path=THRESHOLD_CSV,
            test_predictions_path=PREDS_CSV,
        )

    def test_roc_auc_above_random(self) -> None:
        self.assertGreater(self.summary["baseline_model_roc_auc"], 0.75)

    def test_threshold_monotonicity(self) -> None:
        df_t = pd.read_csv(THRESHOLD_CSV).sort_values("threshold")
        # Higher threshold must never increase Sensitivity (TPR)
        self.assertTrue((df_t["sensitivity_tpr"].diff().dropna() <= 1e-9).all())
        # Higher threshold must never decrease Specificity (TNR)
        self.assertTrue((df_t["specificity_tnr"].diff().dropna() >= -1e-9).all())

    def test_fpr_equals_one_minus_specificity(self) -> None:
        df_t = pd.read_csv(THRESHOLD_CSV)
        diff = (df_t["fpr_1_minus_specificity"] - (1.0 - df_t["specificity_tnr"])).abs()
        self.assertTrue((diff < 1e-3).all())


if __name__ == "__main__":
    unittest.main()
