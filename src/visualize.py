"""Generate EDA pattern/trend charts and Confusion Matrix / ROC-AUC visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve


sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    }
)


def plot_univariate_distributions(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot key numeric distributions stratified by default_risk."""
    features = [
        ("credit_score", "Credit Score"),
        ("debt_to_income", "Debt-to-Income Ratio"),
        ("credit_utilization", "Credit Utilization"),
        ("annual_income", "Annual Income (USD)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, label) in zip(axes.flat, features):
        sns.histplot(
            data=df,
            x=col,
            hue="default_risk",
            kde=True,
            stat="density",
            common_norm=False,
            palette={0: "#2A9D8F", 1: "#E76F51"},
            alpha=0.45,
            ax=ax,
        )
        ax.set_title(f"{label} Distribution by Default Risk")
        ax.set_xlabel(label)
        ax.legend(title="Default Risk", labels=["Default (1)", "No Default (0)"])

    fig.suptitle("Exploratory Distributions: Risk-Stratified Feature Patterns", fontsize=15, fontweight="bold", y=1.01)
    out_path = out_dir / "01_univariate_distributions.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_categorical_patterns_and_trends(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot default rate by loan grade, loan purpose, and monthly trend."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    grade_df = (
        df.groupby("loan_grade", as_index=False)["default_risk"]
        .mean()
        .sort_values("loan_grade")
    )
    grade_df["default_pct"] = grade_df["default_risk"] * 100
    sns.barplot(data=grade_df, x="loan_grade", y="default_pct", hue="loan_grade", palette="flare", legend=False, ax=axes[0])
    axes[0].set_title("Default Rate by Loan Grade")
    axes[0].set_xlabel("Loan Grade")
    axes[0].set_ylabel("Default Rate (%)")
    for idx, row in grade_df.reset_index(drop=True).iterrows():
        axes[0].text(idx, row["default_pct"] + 1.0, f"{row['default_pct']:.1f}%", ha="center", fontsize=9)
    axes[0].set_ylim(0, grade_df["default_pct"].max() * 1.18)

    purpose_df = (
        df.groupby("loan_purpose", as_index=False)["default_risk"]
        .mean()
        .sort_values("default_risk", ascending=True)
    )
    purpose_df["default_pct"] = purpose_df["default_risk"] * 100
    bars = axes[1].barh(purpose_df["loan_purpose"], purpose_df["default_pct"], color="#457B9D")
    axes[1].set_title("Default Rate by Loan Purpose")
    axes[1].set_xlabel("Default Rate (%)")
    for bar, val in zip(bars, purpose_df["default_pct"]):
        axes[1].text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    axes[1].set_xlim(0, purpose_df["default_pct"].max() * 1.18)

    df_m = df.copy()
    df_m["app_month"] = pd.to_datetime(df_m["application_date"]).dt.to_period("M").astype(str)
    monthly = df_m.groupby("app_month", as_index=False)["default_risk"].mean().sort_values("app_month")
    monthly["default_pct"] = monthly["default_risk"] * 100
    monthly["rolling_3m"] = monthly["default_pct"].rolling(3, min_periods=1).mean()
    axes[2].plot(monthly["app_month"], monthly["default_pct"], marker="o", alpha=0.55, label="Monthly Rate", color="#1D3557")
    axes[2].plot(monthly["app_month"], monthly["rolling_3m"], linewidth=2.2, label="3M Rolling Avg", color="#E76F51")
    axes[2].set_title("Monthly Default Rate Trend (2024–2025)")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Default Rate (%)")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].set_xticks(monthly["app_month"][::3])
    axes[2].legend()

    fig.suptitle("Patterns & Trends Across Segments and Time", fontsize=15, fontweight="bold", y=1.03)
    out_path = out_dir / "02_categorical_patterns_and_trends.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot correlation matrix of numeric features and default_risk."""
    cols = [
        "age",
        "annual_income",
        "employment_years",
        "credit_score",
        "debt_to_income",
        "credit_utilization",
        "loan_amount",
        "default_risk",
    ]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Matrix with Default Risk")

    out_path = out_dir / "03_correlation_heatmap.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_confusion_matrices_by_threshold(summary: dict, out_dir: Path) -> Path:
    """Plot confusion matrices at thresholds 0.30, 0.50, and 0.70."""
    target_thresholds = [0.30, 0.50, 0.70]
    rows = {r["threshold"]: r for r in summary["threshold_analysis"]}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, t in zip(axes, target_thresholds):
        r = rows[t]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"Threshold = {t:.2f}\nTPR={r['sensitivity_tpr']:.2f}, TNR={r['specificity_tnr']:.2f}, FPR={r['fpr_1_minus_specificity']:.2f}"
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrix Sensitivity Across Classification Thresholds", fontsize=15, fontweight="bold", y=1.04)
    out_path = out_dir / "04_confusion_matrices_by_threshold.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_roc_curve_with_thresholds(pred_df: pd.DataFrame, summary: dict, out_dir: Path) -> Path:
    """Plot ROC curve (TPR vs FPR) with AUC and annotated threshold points."""
    y_true = pred_df["actual_default"].values
    y_prob = pred_df["predicted_prob"].values
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = summary["baseline_model_roc_auc"]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(fpr, tpr, linewidth=2.5, color="#1D3557", label=f"Risk Classifier (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.3, label="Random Guessing (AUC = 0.50)")

    # Plot specific threshold operating points
    thresh_map = {r["threshold"]: r for r in summary["threshold_analysis"]}
    for t, color in [(0.30, "#E76F51"), (0.50, "#2A9D8F"), (0.70, "#E9C46A")]:
        pt = thresh_map[t]
        ax.scatter(pt["fpr_1_minus_specificity"], pt["sensitivity_tpr"], s=90, color=color, zorder=5, edgecolor="black")
        ax.annotate(
            f"t={t:.2f}",
            xy=(pt["fpr_1_minus_specificity"], pt["sensitivity_tpr"]),
            xytext=(8, -10),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("ROC Curve: Sensitivity (TPR) vs. 1 - Specificity (FPR)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.legend(loc="lower right")

    out_path = out_dir / "05_roc_curve_and_auc.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_sensitivity_specificity_tradeoff(threshold_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot Sensitivity, Specificity, and F1-score across probability thresholds."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(threshold_df["threshold"], threshold_df["sensitivity_tpr"], marker="o", linewidth=2.2, label="Sensitivity (TPR)", color="#E76F51")
    ax.plot(threshold_df["threshold"], threshold_df["specificity_tnr"], marker="s", linewidth=2.2, label="Specificity (TNR)", color="#2A9D8F")
    ax.plot(threshold_df["threshold"], threshold_df["f1_score"], marker="^", linestyle="--", linewidth=2.0, label="F1 Score", color="#1D3557")

    ax.set_title("Sensitivity vs. Specificity Tradeoff Across Thresholds")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1.05)
    ax.legend()

    out_path = out_dir / "06_sensitivity_specificity_tradeoff.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    raw_csv: str | Path,
    summary_json: str | Path,
    threshold_csv: str | Path,
    predictions_csv: str | Path,
    figures_dir: str | Path,
) -> list[Path]:
    """Generate and save all EDA and ROC/AUC visualizations."""
    df = pd.read_csv(raw_csv)
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    threshold_df = pd.read_csv(threshold_csv)
    pred_df = pd.read_csv(predictions_csv)

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    return [
        plot_univariate_distributions(df, out_dir),
        plot_categorical_patterns_and_trends(df, out_dir),
        plot_correlation_heatmap(df, out_dir),
        plot_confusion_matrices_by_threshold(summary, out_dir),
        plot_roc_curve_with_thresholds(pred_df, summary, out_dir),
        plot_sensitivity_specificity_tradeoff(threshold_df, out_dir),
    ]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    paths = generate_all_visualizations(
        raw_csv=root / "data" / "raw" / "loan_applications_eda.csv",
        summary_json=root / "reports" / "eda_summary.json",
        threshold_csv=root / "data" / "processed" / "roc_threshold_analysis.csv",
        predictions_csv=root / "data" / "processed" / "test_probabilities.csv",
        figures_dir=root / "reports" / "figures",
    )
    for p in paths:
        print(f"Saved: {p}")
