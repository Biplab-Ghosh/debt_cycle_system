


"""
run_regime_from_multisource_fetcher.py  (UPDATED)

Reads pre-exported, country-specific macro CSVs from:
  E:\PyCharm Projects\debt_cycle_system\debt_cycle\

Files expected (examples):
  USA_macroeconomic_data_1974_2024.csv
  CHN_macroeconomic_data_1974_2024.csv
  ...

Then:
  1) Maps columns into the debt_cycle system schema
  2) (Optional) conservative gap fill
  3) Runs your existing IndicatorEngine -> RegimeClassifier -> SignalTranslator
  4) Saves final output CSV to:
     E:\PyCharm Projects\debt_cycle_system\debt_cycle\analysis_results\

Assumes your existing package code:
  debt_cycle.schema (Config, validate_input)
  debt_cycle.indicators (IndicatorEngine)
  debt_cycle.regime (RegimeClassifier)
  debt_cycle.signals (SignalTranslator)
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import numpy as np
import pandas as pd

from debt_cycle.schema import Config, validate_input
from debt_cycle.indicators import IndicatorEngine
from debt_cycle.regime import RegimeClassifier
from debt_cycle.signals import SignalTranslator


DATA_DIR = r"E:\PyCharm Projects\debt_cycle_system\debt_cycle"
OUTPUT_DIR = r"E:\PyCharm Projects\debt_cycle_system\debt_cycle\analysis_results"


COUNTRY_FILES = [
    "USA_macroeconomic_data_1974_2024.csv",
    "CHN_macroeconomic_data_1974_2024.csv",
    "JPN_macroeconomic_data_1974_2024.csv",
    "FRA_macroeconomic_data_1974_2024.csv",
    "IND_macroeconomic_data_1974_2024.csv",
    "DEU_macroeconomic_data_1974_2024.csv",
    "GBR_macroeconomic_data_1974_2024.csv",
]


def ensure_output_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def infer_country_from_filename(filename: str) -> str:
    m = re.match(r"^([A-Z]{3})_macroeconomic_data_", os.path.basename(filename))
    if not m:
        raise ValueError(f"Cannot infer country code from filename: {filename}")
    return m.group(1)


def _safe_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def convert_country_df_to_system_schema(df: pd.DataFrame, country: str) -> pd.DataFrame:
    """
    Convert a single country's macroeconomic CSV (from multisource_data_fetcher2 exports)
    to the schema expected by your debt_cycle pipeline.

    The fetcher exports often include (names may vary):
      year, debt_gdp, gdp_growth, inflation, interest_rate_real, fx_reserves_months_imports,
      current_account_pct_gdp, gdp_current, govt_revenue, fx_reserves, short_term_debt,
      est_interest_payment, etc.

    This function is defensive: it creates required columns even if missing (NaN).
    """
    out = df.copy()

    # Ensure country and date
    out["country"] = country

    if "year" not in out.columns:
        raise ValueError(f"{country}: missing 'year' column in input CSV.")
    out["year"] = _safe_float(out["year"]).astype("Int64")
    out = out.dropna(subset=["year"])
    out["date"] = pd.to_datetime(out["year"].astype(int).astype(str) + "-12-31")

    # Map/rename common fetcher columns into system fields
    # (Add more mappings here if your export uses different names.)
    mapping = {
        "debt_gdp": "debt_to_gdp",
        "gdp_growth": "real_gdp_growth",
        "fx_reserves_months_imports": "fx_reserves_months_import",
        "current_account_pct_gdp": "current_account_to_gdp",
        "govt_revenue": "gov_revenue_to_gdp",
        "gdp_current": "nominal_gdp_usd",
        "fx_reserves": "reserves_usd",
    }

    for src, dst in mapping.items():
        if src in out.columns and dst not in out.columns:
            out[dst] = out[src]

    # Inflation
    if "inflation" not in out.columns:
        out["inflation"] = np.nan

    # Policy rate proxy:
    # if interest_rate_real exists => policy_rate ≈ real_rate + inflation
    if "policy_rate" not in out.columns:
        if "interest_rate_real" in out.columns:
            out["policy_rate"] = _safe_float(out["interest_rate_real"]) + _safe_float(out["inflation"])
        else:
            out["policy_rate"] = np.nan

    # Interest payments % GDP:
    # if est_interest_payment exists and nominal_gdp_usd exists => interest_payments_to_gdp = payment/GDP*100
    if "interest_payments_to_gdp" not in out.columns:
        if "est_interest_payment" in out.columns and "nominal_gdp_usd" in out.columns:
            out["interest_payments_to_gdp"] = (_safe_float(out["est_interest_payment"]) / _safe_float(out["nominal_gdp_usd"])) * 100.0
        elif "debt_to_gdp" in out.columns:
            # fallback assumption: 4% interest cost on debt stock (proxy)
            out["interest_payments_to_gdp"] = _safe_float(out["debt_to_gdp"]) * 0.04
        else:
            out["interest_payments_to_gdp"] = np.nan

    # Fiscal balance is typically missing in fetcher export; keep NaN
    if "fiscal_balance_to_gdp" not in out.columns:
        out["fiscal_balance_to_gdp"] = np.nan

    # Current account % GDP fallback from levels
    if "current_account_to_gdp" not in out.columns:
        if "current_account" in out.columns and "nominal_gdp_usd" in out.columns:
            out["current_account_to_gdp"] = (_safe_float(out["current_account"]) / _safe_float(out["nominal_gdp_usd"])) * 100.0
        else:
            out["current_account_to_gdp"] = np.nan

    # st_external_debt_to_fx proxy:
    # short_term_debt / reserves_usd * 100
    if "st_external_debt_to_fx" not in out.columns:
        if "short_term_debt" in out.columns and "reserves_usd" in out.columns:
            out["st_external_debt_to_fx"] = (_safe_float(out["short_term_debt"]) / _safe_float(out["reserves_usd"])) * 100.0
        else:
            out["st_external_debt_to_fx"] = np.nan

    # Ensure required columns exist
    required = [
        "date", "country",
        "debt_to_gdp",
        "interest_payments_to_gdp",
        "fiscal_balance_to_gdp",
        "real_gdp_growth",
        "inflation",
        "policy_rate",
        "fx_reserves_months_import",
        "current_account_to_gdp",
        "st_external_debt_to_fx",
    ]
    for c in required:
        if c not in out.columns:
            out[c] = np.nan

    # Optional columns used for fiscal-capacity derived metrics (if your IndicatorEngine uses them)
    for c in ["gov_revenue_to_gdp", "nominal_gdp_usd", "reserves_usd"]:
        if c not in out.columns:
            out[c] = np.nan

    keep = required + ["gov_revenue_to_gdp", "nominal_gdp_usd", "reserves_usd", "year"]
    keep = [c for c in keep if c in out.columns]
    out = out[keep].copy()

    out = out.sort_values(["country", "date"]).reset_index(drop=True)
    return out


def fill_small_gaps_annual(df: pd.DataFrame, cols: list[str], limit: int = 2) -> pd.DataFrame:
    """
    Conservative gap fill to avoid flat/constant regime results due to isolated missing years.
    - Interpolate up to `limit` consecutive NaNs
    - Forward fill after interpolation
    """
    df = df.sort_values(["country", "date"]).copy()
    for c in cols:
        if c not in df.columns:
            continue
        df[c] = (
            df.groupby("country")[c]
            .apply(lambda s: _safe_float(s).interpolate(limit=limit))
            .reset_index(level=0, drop=True)
        )
        df[c] = df.groupby("country")[c].ffill().reset_index(level=0, drop=True)
    return df


def main():
    ensure_output_dir(OUTPUT_DIR)

    all_frames = []
    missing_files = []
    for fname in COUNTRY_FILES:
        fpath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(fpath):
            missing_files.append(fpath)
            continue

        country = infer_country_from_filename(fname)
        df_raw = pd.read_csv(fpath)

        df_sys = convert_country_df_to_system_schema(df_raw, country=country)
        all_frames.append(df_sys)

    if missing_files:
        print("\n[WARN] Missing files:")
        for p in missing_files:
            print("  -", p)

    if not all_frames:
        raise RuntimeError("No input files were loaded. Check DATA_DIR and COUNTRY_FILES.")

    panel = pd.concat(all_frames, ignore_index=True)

    # Optional gap fill (helps avoid constant signals when a couple years are missing)
    panel = fill_small_gaps_annual(
        panel,
        cols=[
            "debt_to_gdp",
            "interest_payments_to_gdp",
            "real_gdp_growth",
            "inflation",
            "policy_rate",
            "fx_reserves_months_import",
            "current_account_to_gdp",
            "st_external_debt_to_fx",
            "gov_revenue_to_gdp",
            "nominal_gdp_usd",
            "reserves_usd",
        ],
        limit=2,
    )

    # Validate required schema (columns exist + types)
    validate_input(panel)

    # Annual windows: smaller than monthly
    cfg = Config(z_window=20, trend_window=3)

    # Compute regime score using the SAME formula as your existing pipeline
    ind = IndicatorEngine(cfg).compute(panel)
    reg = RegimeClassifier(cfg).run(ind)
    sig = SignalTranslator().translate(reg.regime_label, reg.beautiful_deleveraging, reg.bubble_index)

    out = ind.copy()
    out["debt_cycle_index"] = reg.debt_cycle_index
    out["regime"] = reg.regime_label
    out["beautiful"] = reg.beautiful_deleveraging
    out["bubble_index"] = reg.bubble_index
    out = pd.concat([out, sig.add_prefix("tilt_")], axis=1)

    # Save final output
    out_file = os.path.join(OUTPUT_DIR, "debt_cycle_regime_scores_from_imported_country_csvs.csv")
    out.to_csv(out_file, index=False)
    print(f"\n✓ Saved final output to: {out_file}")

    # Country snapshots
    print("\n=== Latest snapshot per country ===")
    cols = [
        "date", "country",
        "debt_cycle_index", "regime", "beautiful", "bubble_index",
        "tilt_Equities", "tilt_Bonds", "tilt_Gold", "tilt_FX",
    ]
    for c in sorted(out["country"].unique()):
        tmp = out[out["country"] == c].sort_values("date")
        if tmp.empty:
            continue
        print(tmp[cols].tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
