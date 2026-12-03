"""Exploratory Data Analysis (EDA) and Confusion Matrix / ROC-AUC analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_COLS = [
    "age",
    "annual_income",
    "employment_years",
    "credit_score",
    "debt_to_income",
    "credit_utilization",
    "loan_amount",
]

CATEGORICAL_COLS = ["loan_purpose", "home_ownership", "loan_grade"]


def compute_confusion_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute TP, TN, FP, FN, Sensitivity (TPR), Specificity (TNR), FPR, Accuracy, and F1."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = 1.0 - tnr
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    f1 = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "sensitivity_tpr": round(float(tpr), 4),
        "specificity_tnr": round(float(tnr), 4),
        "fpr_1_minus_specificity": round(float(fpr), 4),
        "precision": round(float(precision), 4),
        "accuracy": round(float(accuracy), 4),
        "f1_score": round(float(f1), 4),
    }


def run_eda_and_roc_analysis(
    raw_csv: str | Path,
    summary_out_path: str | Path,
    threshold_csv_path: str | Path,
    test_predictions_path: str | Path,
) -> dict[str, Any]:
    """Run statistical EDA, pattern discovery, and ROC/AUC threshold evaluation."""
    df = pd.read_csv(raw_csv, parse_dates=["application_date"])
    df["application_month"] = df["application_date"].dt.to_period("M").astype(str)

    # 1. Descriptive statistics & correlations
    desc_stats = df[NUMERIC_COLS].describe().round(3).to_dict()
    target_corr = (
        df[NUMERIC_COLS + ["default_risk"]]
        .corr()["default_risk"]
        .drop("default_risk")
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(4)
        .to_dict()
    )

    grade_summary = (
        df.groupby("loan_grade", as_index=False)
        .agg(
            applications=("application_id", "count"),
            default_rate=("default_risk", "mean"),
            avg_credit_score=("credit_score", "mean"),
            avg_dti=("debt_to_income", "mean"),
        )
        .sort_values("loan_grade")
    )
    grade_summary["default_rate"] = (grade_summary["default_rate"] * 100).round(2)

    purpose_summary = (
        df.groupby("loan_purpose", as_index=False)
        .agg(
            applications=("application_id", "count"),
            default_rate=("default_risk", "mean"),
            avg_loan_amount=("loan_amount", "mean"),
        )
        .sort_values("default_rate", ascending=False)
    )
    purpose_summary["default_rate"] = (purpose_summary["default_rate"] * 100).round(2)

    # 2. Single-feature ROC-AUC discrimination power (higher distance from 0.5 = stronger signal)
    single_feature_auc = {}
    for col in NUMERIC_COLS:
        auc_raw = roc_auc_score(df["default_risk"], df[col])
        # If negatively correlated (like credit_score), invert score so AUC >= 0.5 measures discrimination
        direction = "positive" if auc_raw >= 0.5 else "negative"
        auc_disc = auc_raw if auc_raw >= 0.5 else 1.0 - auc_raw
        single_feature_auc[col] = {
            "roc_auc": round(float(auc_disc), 4),
            "direction": direction,
        }

    # 3. Baseline Logistic Regression probability scoring for Confusion Matrix, ROC & AUC analysis
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["default_risk"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )
    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]
    overall_roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)

    # 4. Threshold sweep table (illustrating TPR vs FPR tradeoffs as threshold moves from 0.2 to 0.7)
    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    threshold_rows = [compute_confusion_metrics(y_test, y_prob, t) for t in thresholds]
    threshold_df = pd.DataFrame(threshold_rows)

    threshold_out = Path(threshold_csv_path)
    threshold_out.parent.mkdir(parents=True, exist_ok=True)
    threshold_df.to_csv(threshold_out, index=False)

    pred_out = Path(test_predictions_path)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"actual_default": y_test, "predicted_prob": np.round(y_prob, 5)}).to_csv(pred_out, index=False)

    summary = {
        "dataset": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "missing_cells": int(df.isna().sum().sum()),
            "overall_default_rate_pct": round(float(df["default_risk"].mean() * 100), 2),
        },
        "descriptive_stats": desc_stats,
        "target_correlations": target_corr,
        "grade_summary": grade_summary.to_dict(orient="records"),
        "purpose_summary": purpose_summary.to_dict(orient="records"),
        "single_feature_roc_auc": single_feature_auc,
        "baseline_model_roc_auc": overall_roc_auc,
        "threshold_analysis": threshold_rows,
    }

    summary_out = Path(summary_out_path)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = run_eda_and_roc_analysis(
        raw_csv=root / "data" / "raw" / "loan_applications_eda.csv",
        summary_out_path=root / "reports" / "eda_summary.json",
        threshold_csv_path=root / "data" / "processed" / "roc_threshold_analysis.csv",
        test_predictions_path=root / "data" / "processed" / "test_probabilities.csv",
    )
    print("Dataset:", report["dataset"])
    print("Baseline ROC-AUC:", report["baseline_model_roc_auc"])
    print("Target Correlations:", report["target_correlations"])
