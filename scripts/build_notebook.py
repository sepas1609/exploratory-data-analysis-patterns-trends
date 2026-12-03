"""Build the Jupyter notebook for Exploratory Data Analysis and ROC/AUC evaluation."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Exploratory Data Analysis (EDA) & ROC/AUC Evaluation\n\n"
            "This notebook analyzes loan application records to uncover patterns and trends, "
            "and evaluates binary risk discrimination using **Confusion Matrices**, **Sensitivity (TPR)**, "
            "**Specificity (TNR)**, **False Positive Rate (1 - Specificity)**, **ROC Curves**, and **AUC**."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from src.eda_and_roc_analysis import run_eda_and_roc_analysis\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "RAW_CSV = PROJECT_ROOT / 'data' / 'raw' / 'loan_applications_eda.csv'\n"
            "df = pd.read_csv(RAW_CSV)\n"
            "print(f'Shape: {df.shape}, Default Rate: {df[\"default_risk\"].mean():.2%}')\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Summary Statistics & Correlations\n"
            "Inspect numeric distributions and correlations with `default_risk`."
        ),
        nbf.v4.new_code_cell(
            "df.describe().round(2)"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Confusion Matrix, Sensitivity, Specificity & ROC-AUC Across Thresholds\n"
            "Run `run_eda_and_roc_analysis` to inspect single-feature AUC and the threshold sweep table."
        ),
        nbf.v4.new_code_cell(
            "summary = run_eda_and_roc_analysis(\n"
            "    raw_csv=RAW_CSV,\n"
            "    summary_out_path=PROJECT_ROOT / 'reports' / 'eda_summary.json',\n"
            "    threshold_csv_path=PROJECT_ROOT / 'data' / 'processed' / 'roc_threshold_analysis.csv',\n"
            "    test_predictions_path=PROJECT_ROOT / 'data' / 'processed' / 'test_probabilities.csv',\n"
            ")\n"
            "print('Baseline ROC-AUC:', summary['baseline_model_roc_auc'])\n"
            "pd.DataFrame(summary['threshold_analysis'])"
        ),
    ]
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    return nb


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out_path = root / "notebooks" / "01_eda_and_roc_analysis.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(), out_path)
    print(f"Created notebook: {out_path}")
