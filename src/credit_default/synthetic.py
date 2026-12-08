"""Generate a synthetic loan dataset with the same structure as the original data.

The original data is confidential and not part of this repository. This module
creates a fully artificial dataset with a comparable *shape*: loan attributes,
dates, applicant attributes stored as combined codes, company financials,
account behaviour aggregated over several time windows, missing values,
constant and duplicated columns. All values and the relation between the
features and the target are invented, so results on this data say nothing about
the original data.

Usage:
    python -m credit_default.synthetic --rows 8000 --output data/train.csv
    python -m credit_default.synthetic --rows 2000 --seed 7 --no-target --output data/scoring.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "default_flag"
ID_COLUMN = "loan_id"


def _with_missing(values: np.ndarray, rng: np.random.Generator, ratio: float) -> np.ndarray:
    values = values.astype(float)
    values[rng.random(len(values)) < ratio] = np.nan
    return values


def _combined_code(rng: np.random.Generator, choices: list[str], n_applicants: np.ndarray, probs=None) -> np.ndarray:
    """Codes of up to two applicants stored as one string, e.g. 'M-S' or 'M'."""
    first = rng.choice(choices, size=len(n_applicants), p=probs)
    second = rng.choice(choices, size=len(n_applicants), p=probs)
    return np.where(n_applicants == 2, np.char.add(np.char.add(first, "-"), second), first)


def _standardise(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(float), nan=np.nanmedian(values))
    return (values - values.mean()) / (values.std() + 1e-9)


def make_synthetic_loans(
    n_rows: int = 8000,
    seed: int = 42,
    default_rate: float = 0.05,
    include_target: bool = True,
) -> pd.DataFrame:
    """Return a synthetic loan dataset with ``n_rows`` rows."""
    rng = np.random.default_rng(seed)
    n = n_rows

    # Loan characteristics
    application = pd.Timestamp("2010-01-01") + pd.to_timedelta(rng.integers(0, 14 * 365, n), unit="D")
    term_years = rng.choice([5, 10, 15, 20, 25], size=n, p=[0.25, 0.2, 0.2, 0.2, 0.15])
    maturity = application + pd.to_timedelta(term_years * 365 + rng.integers(-30, 30, n), unit="D")
    maturity = pd.Series(maturity).where(rng.random(n) > 0.08)

    applied_amount = np.round(rng.lognormal(mean=11.3, sigma=0.8, size=n) / 5000) * 5000 + 5000
    has_collateral = rng.random(n) < 0.3
    collateral = np.where(has_collateral, applied_amount * rng.uniform(0.8, 1.6, n), 0.0).round(-2)
    product_type = rng.choice(["TYPE_A", "TYPE_B"], size=n, p=[0.85, 0.15])
    n_applicants = rng.choice([1, 2], size=n, p=[0.45, 0.55])

    # Relationship with the customer
    experience_code = rng.choice(np.arange(7), size=n, p=[0.3, 0.45, 0.08, 0.06, 0.05, 0.04, 0.02])
    private_months = np.where(
        rng.random(n) < 0.15, np.nan, rng.choice(np.arange(1, 13), size=n, p=[0.04] * 11 + [0.56])
    )
    business_months = np.where(
        rng.random(n) < 0.4, np.nan, rng.choice(np.arange(1, 13), size=n, p=[0.03] * 11 + [0.67])
    )

    # Company financials
    cash_flow = rng.normal(40_000, 35_000, n).round()
    repayment_capacity = (cash_flow * rng.uniform(0.2, 0.5, n)).round()
    profit_before_tax = rng.normal(25_000, 30_000, n).clip(0).round()
    loss_for_year = np.where(rng.random(n) < 0.15, rng.exponential(15_000, n), 0).round()
    write_offs = rng.exponential(8_000, n).round()
    other_banks_credit = np.where(rng.random(n) < 0.6, 0, rng.exponential(20_000, n)).round()
    open_credits_total = (applied_amount * rng.uniform(0, 1.2, n)).round(-2)

    # Applicants
    income = rng.lognormal(10.6, 0.45, n).round(-2)
    behaviour_score = rng.normal(600, 90, n).clip(100, 1000).round()
    overdrawn_12m = rng.poisson(rng.gamma(0.4, 6, n)).astype(float)

    df = pd.DataFrame(
        {
            ID_COLUMN: [f"L{i:06d}" for i in range(1, n + 1)],
            "application_date": application.strftime("%Y-%m-%d"),
            "maturity_date": pd.to_datetime(maturity).dt.strftime("%Y-%m-%d"),
            "applied_amount": applied_amount,
            "collateral_amount": collateral,
            "real_estate_value": collateral,  # exact duplicate, removed by the pruner
            "product_type": product_type,
            "product_family": np.where(product_type == "TYPE_A", "FAM_1", "FAM_2"),  # relabelled duplicate
            "applicant_count": n_applicants,
            "submitted_by_employee_flag": np.zeros(n, dtype=int),  # constant, removed by the pruner
            "customer_experience_code": experience_code,
            "private_account_active_months": private_months,
            "business_account_active_months": business_months,
            "months_in_business": _with_missing(rng.integers(1, 400, n), rng, 0.92),
            "cash_flow": cash_flow,
            "repayment_capacity": repayment_capacity,
            "profit_before_tax": profit_before_tax,
            "loss_for_year": loss_for_year,
            "write_offs": write_offs,
            "other_banks_credit": other_banks_credit,
            "open_credits_total": open_credits_total,
            "other_credits_count": rng.poisson(0.6, n),
            "annual_income_avg": income,
            "dependents_max": rng.choice(np.arange(5), size=n, p=[0.4, 0.2, 0.25, 0.1, 0.05]),
            "months_at_address_min": _with_missing(rng.integers(0, 480, n), rng, 0.05),
            "employment_months_min": _with_missing(rng.integers(0, 500, n), rng, 0.1),
            "behaviour_score_avg": _with_missing(behaviour_score, rng, 0.1),
            "behaviour_score_min": _with_missing(behaviour_score - rng.exponential(30, n).round(), rng, 0.1),
            "education_level": _combined_code(rng, ["1", "2", "3", "4", "5"], n_applicants),
            "marital_status": _combined_code(rng, ["M", "S", "D", "W", "C"], n_applicants),
            "employment_status": _combined_code(
                rng, ["EMP", "SELF", "RET", "UNE", "OTH"], n_applicants, probs=[0.35, 0.45, 0.1, 0.05, 0.05]
            ),
            "profession_category": _combined_code(rng, [f"P{i}" for i in range(1, 9)], n_applicants),
            "residence_status": _combined_code(rng, ["OWN", "RENT", "FAM", "OTH"], n_applicants),
            "income_source": _combined_code(rng, ["SAL", "PEN", "BEN", "RENTAL", "OTH"], n_applicants),
            "applicant1_gender": rng.choice(["F", "M"], size=n),
            "applicant2_gender": np.where(n_applicants == 2, rng.choice(["F", "M"], size=n), None),
            "applicant1_nationality": rng.choice([f"C{i:02d}" for i in range(1, 16)], size=n),
            "applicant2_nationality": np.where(
                n_applicants == 2, rng.choice([f"C{i:02d}" for i in range(1, 16)], size=n), None
            ),
            "applicant1_sector_code": rng.choice([f"S{i:02d}" for i in range(1, 21)], size=n),
            "credit_cards_private_max": _with_missing(rng.poisson(0.8, n), rng, 0.2),
            "debit_cards_private_max": _with_missing(rng.poisson(1.5, n), rng, 0.2),
            "days_credit_over_500_private_avg": _with_missing(rng.integers(0, 200, n), rng, 0.15),
            "days_debit_over_500_private_avg": _with_missing(rng.integers(0, 200, n), rng, 0.15),
        }
    )

    for window, scale in [(3, 0.3), (12, 1.0), (24, 1.8)]:
        noise = rng.poisson(0.5 * scale, n)
        df[f"overdrawn_days_private_{window}m"] = _with_missing(np.round(overdrawn_12m * scale) + noise, rng, 0.15)
        df[f"avg_negative_balance_private_{window}m"] = _with_missing(
            (overdrawn_12m * rng.uniform(50, 150, n) * scale).round(), rng, 0.15
        )
    for window in (3, 12):
        df[f"avg_positive_balance_private_{window}m"] = _with_missing(rng.lognormal(8, 1.2, n).round(), rng, 0.15)
        df[f"avg_positive_balance_savings_{window}m"] = _with_missing(rng.lognormal(8.5, 1.5, n).round(), rng, 0.3)

    if include_target:
        loan_to_income = _standardise(applied_amount / income)
        latent = 1.5 * (
            0.45 * experience_code
            + 0.6 * _standardise(np.log1p(overdrawn_12m))
            - 0.55 * _standardise(behaviour_score)
            + 0.4 * loan_to_income
            + 0.6 * ((collateral == 0) & (loan_to_income > 1))
            + 0.8 * (product_type == "TYPE_B")
            - 0.35 * _standardise(np.nan_to_num(private_months, nan=0))
            - 0.3 * _standardise(cash_flow)
            + 0.3 * (loss_for_year > 0)
            + 0.25 * _standardise(other_banks_credit)
            + rng.normal(0, 0.4, n)
        )
        # Choose the intercept so that the expected default rate matches ``default_rate``
        low, high = -20.0, 20.0
        for _ in range(60):
            intercept = (low + high) / 2
            rate = (1 / (1 + np.exp(-(intercept + latent)))).mean()
            low, high = (intercept, high) if rate < default_rate else (low, intercept)
        probability = 1 / (1 + np.exp(-(intercept + latent)))
        df[TARGET] = (rng.random(n) < probability).astype(int)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--default-rate", type=float, default=0.05)
    parser.add_argument("--no-target", action="store_true", help="omit the target (scoring set)")
    parser.add_argument("--output", type=Path, default=Path("data/train.csv"))
    args = parser.parse_args()

    df = make_synthetic_loans(args.rows, args.seed, args.default_rate, include_target=not args.no_target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} rows x {df.shape[1]} columns to {args.output}")


if __name__ == "__main__":
    main()
