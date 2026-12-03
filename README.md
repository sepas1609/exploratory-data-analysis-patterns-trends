# Exploratory Data Analysis (EDA) & ROC/AUC Evaluation

An end-to-end Exploratory Data Analysis (EDA) project analyzing **1,600** loan applications to uncover risk patterns, temporal trends, and feature correlations—paired with a thorough **Confusion Matrix, Sensitivity/Specificity, ROC Curve, and AUC** evaluation across classification thresholds.

---

## Project Objectives

1. **Statistical EDA & Pattern Discovery**: Inspect feature distributions, correlations with `default_risk`, segment-level default rates across `loan_grade` and `loan_purpose`, and monthly trends.
2. **Confusion Matrix & Threshold Analysis**: Quantify `TP`, `TN`, `FP`, `FN`, **Sensitivity (TPR)**, **Specificity (TNR)**, and **False Positive Rate (`1 - Specificity`)** across probability thresholds (`0.20` to `0.70`).
3. **ROC Curve & AUC**: Plot the Receiver Operating Characteristic curve (`TPR` vs. `FPR`) with the random-guessing diagonal (`AUC = 0.50`) and threshold operating points (`0.30`, `0.50`, `0.70`).

---

## Repository Structure

```text
exploratory-data-analysis-patterns-trends/
├── data/
│   ├── raw/
│   │   └── loan_applications_eda.csv          # 1,600 loan applications (27.75% default rate)
│   └── processed/
│       ├── roc_threshold_analysis.csv         # TP/TN/FP/FN, TPR, TNR, FPR across thresholds
│       └── test_probabilities.csv             # Held-out test probabilities (400 rows)
├── notebooks/
│   └── 01_eda_and_roc_analysis.ipynb          # Interactive EDA & ROC/AUC walkthrough
├── reports/
│   ├── eda_summary.json                       # Descriptive stats, correlations & threshold metrics
│   └── figures/                               # Generated charts (PNG)
│       ├── 01_univariate_distributions.png
│       ├── 02_categorical_patterns_and_trends.png
│       ├── 03_correlation_heatmap.png
│       ├── 04_confusion_matrices_by_threshold.png
│       ├── 05_roc_curve_and_auc.png
│       └── 06_sensitivity_specificity_tradeoff.png
├── scripts/
│   ├── generate_loan_data.py                  # Reproducible dataset generator
│   └── build_notebook.py                      # Programmatic notebook generator
├── src/
│   ├── __init__.py
│   ├── eda_and_roc_analysis.py                # Statistical EDA, ROC-AUC & threshold sweep
│   └── visualize.py                           # Matplotlib & Seaborn visualization suite
├── tests/
│   └── test_eda_roc.py                        # Unit tests for EDA & ROC mathematical invariants
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Key EDA Findings

- **Strongest Risk Drivers**: `credit_score` (`r = -0.5153`) shows the strongest inverse correlation with default risk, followed by `employment_years` (`r = -0.1234`), `credit_utilization` (`r = +0.1084`), and `debt_to_income` (`r = +0.1000`).
- **Baseline Discrimination**: A baseline Logistic Regression risk classifier achieves **ROC-AUC = 0.8647** on the held-out test set.

### Threshold Sensitivity Table (Test Set, n = 400)

| Threshold | TP | TN | FP | FN | Sensitivity (TPR) | Specificity (TNR) | FPR (`1 - TNR`) | Precision | Accuracy | F1 Score |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.20** | 95 | 196 | 93 | 16 | 0.8559 | 0.6782 | 0.3218 | 0.5053 | 0.7275 | 0.6355 |
| **0.30** | 83 | 232 | 57 | 28 | 0.7477 | 0.8028 | 0.1972 | 0.5929 | 0.7875 | 0.6614 |
| **0.40** | 76 | 250 | 39 | 35 | 0.6847 | 0.8651 | 0.1349 | 0.6609 | 0.8150 | 0.6726 |
| **0.50** | 64 | 266 | 23 | 47 | 0.5766 | 0.9204 | 0.0796 | 0.7356 | 0.8250 | 0.6465 |
| **0.60** | 58 | 274 | 15 | 53 | 0.5225 | 0.9481 | 0.0519 | 0.7945 | 0.8300 | 0.6304 |
| **0.70** | 43 | 282 | 7 | 68 | 0.3874 | 0.9758 | 0.0242 | 0.8600 | 0.8125 | 0.5342 |

---

## Visualizations

| Univariate Risk Distributions | Segment Patterns & Monthly Trends |
| :---: | :---: |
| ![Univariate Distributions](reports/figures/01_univariate_distributions.png) | ![Patterns and Trends](reports/figures/02_categorical_patterns_and_trends.png) |

| Correlation Matrix | Confusion Matrices Across Thresholds |
| :---: | :---: |
| ![Correlation Heatmap](reports/figures/03_correlation_heatmap.png) | ![Confusion Matrices](reports/figures/04_confusion_matrices_by_threshold.png) |

| ROC Curve & AUC (0.8647) | Sensitivity vs. Specificity Tradeoff |
| :---: | :---: |
| ![ROC Curve](reports/figures/05_roc_curve_and_auc.png) | ![Tradeoff](reports/figures/06_sensitivity_specificity_tradeoff.png) |

---

## Quickstart

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run EDA and ROC/threshold analysis
python src/eda_and_roc_analysis.py

# 4. Generate all visualizations
python src/visualize.py

# 5. Run unit tests
python -m unittest discover -s tests -v
```
