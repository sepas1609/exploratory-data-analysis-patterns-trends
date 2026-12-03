"""Generate a realistic loan application dataset for EDA, pattern discovery, and ROC/AUC analysis."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42


def generate_loan_dataset(n_samples: int = 1600, seed: int = SEED) -> pd.DataFrame:
    """Generate synthetic loan applications with clear patterns, trends, and binary default risk."""
    rng = np.random.default_rng(seed)

    application_id = [f"APP-{20001 + i}" for i in range(n_samples)]
    start = pd.Timestamp("2024-01-01")
    day_offsets = rng.integers(0, 730, size=n_samples)
    application_date = [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in day_offsets]

    age = np.clip(rng.normal(38, 11, size=n_samples), 21, 72).round().astype(int)
    employment_years = np.clip(rng.exponential(6.0, size=n_samples), 0.0, 35.0).round(1)
    annual_income = np.round(np.exp(rng.normal(np.log(62000), 0.45, size=n_samples)), -2)
    annual_income = np.clip(annual_income, 22000, 260000)

    credit_score = np.clip(rng.normal(685, 68, size=n_samples), 480, 840).round().astype(int)
    debt_to_income = np.round(np.clip(rng.beta(2.2, 4.8, size=n_samples) * 0.65, 0.03, 0.60), 3)
    credit_utilization = np.round(np.clip(rng.beta(2.4, 3.2, size=n_samples), 0.02, 0.98), 3)
    loan_amount = np.round(np.clip(annual_income * rng.uniform(0.12, 0.55, size=n_samples), 2500, 65000), -2)

    loan_purpose = rng.choice(
        ["Debt Consolidation", "Home Improvement", "Small Business", "Education", "Medical"],
        size=n_samples,
        p=[0.42, 0.22, 0.16, 0.12, 0.08],
    )
    home_ownership = rng.choice(
        ["Mortgage", "Rent", "Own"],
        size=n_samples,
        p=[0.46, 0.40, 0.14],
    )

    # Loan grade correlates with credit score
    loan_grade = np.where(
        credit_score >= 750, "A",
        np.where(credit_score >= 700, "B",
        np.where(credit_score >= 650, "C",
        np.where(credit_score >= 600, "D", "E")))
    )

    # True underlying log-odds of default risk
    logit = (
        -0.85
        - 0.024 * (credit_score - 675.0)
        + 4.20 * (debt_to_income - 0.25)
        + 1.85 * (credit_utilization - 0.40)
        - 0.065 * employment_years
        + 0.45 * (loan_purpose == "Small Business")
        + 0.30 * (loan_purpose == "Medical")
        - 0.25 * (home_ownership == "Own")
        + 0.25 * (home_ownership == "Rent")
        + 0.000018 * (loan_amount - 18000.0)
        + rng.normal(0, 0.40, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    default_risk = (rng.random(n_samples) < prob).astype(int)

    return pd.DataFrame(
        {
            "application_id": application_id,
            "application_date": application_date,
            "age": age,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "credit_score": credit_score,
            "debt_to_income": debt_to_income,
            "credit_utilization": credit_utilization,
            "loan_amount": loan_amount,
            "loan_purpose": loan_purpose,
            "home_ownership": home_ownership,
            "loan_grade": loan_grade,
            "default_risk": default_risk,
        }
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "data" / "raw" / "loan_applications_eda.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_loan_dataset()
    df.to_csv(out_path, index=False)
    print(f"Generated EDA dataset: {out_path} ({len(df)} rows, default rate: {df['default_risk'].mean():.2%})")


if __name__ == "__main__":
    main()
