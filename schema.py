
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Dict
import pandas as pd


REQUIRED_COLUMNS = [
    "date",  # pandas datetime
    "country",

    # Debt / fiscal
    "debt_to_gdp",                # %
    "interest_payments_to_gdp",   # %
    "fiscal_balance_to_gdp",      # % (deficit negative)

    # Macro
    "real_gdp_growth",            # % yoy
    "inflation",                  # % yoy (CPI)
    "policy_rate",                # % (short rate)

    # External
    "fx_reserves_months_import",  # months
    "current_account_to_gdp",     # %
    "st_external_debt_to_fx",     # ratio, e.g., 0.8
]


@dataclass(frozen=True)
class Config:
    # Rolling windows for z-scores / trend logic
    z_window: int = 60          # months; use 40-60 typically
    trend_window: int = 12      # months

    # Weights for the Debt Cycle Index
    w_debt_to_gdp: float = 0.25
    w_d_debt_to_gdp: float = 0.20
    w_interest_to_gdp: float = 0.20
    w_growth_minus_rate: float = 0.20
    w_fx_cover: float = 0.15

    # Regime thresholds (Debt Cycle Index bands)
    thr_early: float = -1.5
    thr_mid: float = -0.5
    thr_late: float = 0.5
    thr_stress: float = 1.5

    # Beautiful deleveraging criteria (tunable)
    beautiful_infl_low: float = 2.0
    beautiful_infl_high: float = 5.0


def validate_input(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise TypeError("Column 'date' must be datetime64 dtype. Use pd.to_datetime().")

    # Minimal sanity checks
    if df["country"].isna().any():
        raise ValueError("Column 'country' contains missing values.")

    # Sort requirement
    # (We won't force here, but downstream expects per-country sorted by date.)

