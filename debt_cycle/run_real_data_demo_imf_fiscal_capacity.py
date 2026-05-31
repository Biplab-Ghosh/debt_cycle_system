


"""
run_real_data_demo_imf_fiscal_capacity.py

Full updated runner that:
- Loads a base annual panel from World Bank (external + reserves + macro)
- Pulls key fiscal capacity inputs from IMF DataMapper (rev@FPP, ie@FPP, NGDPD@WEO, GGXWDG_NGDP@WEO)
- Overrides sparse WB series (debt_to_gdp, interest_payments_to_gdp) with IMF when available
- Fills small gaps (interpolate + ffill) to reduce missingness and avoid flat/zero signals
- Runs your existing IndicatorEngine -> RegimeClassifier -> SignalTranslator unchanged
- Saves output CSV

Assumes these modules exist in your project:
  debt_cycle/datasource.py              (WorldBankDataSource, WorldBankConfig)
  debt_cycle/imf_datamapper.py          (IMFRevenueGDPDataSource with methods below)
  debt_cycle/schema.py                  (Config, validate_input)
  debt_cycle/indicators.py              (IndicatorEngine)
  debt_cycle/regime.py                  (RegimeClassifier)
  debt_cycle/signals.py                 (SignalTranslator)

IMPORTANT:
1) Your IMF DataMapper client must have the robust "values key auto-detect" fix.
2) IMFRevenueGDPDataSource must implement:
   - load_revenue_percent_gdp()
   - load_nominal_gdp_usd()
   - load_interest_paid_percent_gdp()
   - load_gov_debt_percent_gdp_weo()
"""

from __future__ import annotations

import pandas as pd

from debt_cycle.datasource import WorldBankDataSource, WorldBankConfig
from debt_cycle.imf_datamapper import IMFRevenueGDPDataSource
from debt_cycle.schema import Config, validate_input
from debt_cycle.indicators import IndicatorEngine
from debt_cycle.regime import RegimeClassifier
from debt_cycle.signals import SignalTranslator


def fill_small_gaps(df: pd.DataFrame, cols: list[str], limit: int = 2) -> pd.DataFrame:
    """
    For annual data, interpolate up to `limit` missing points and then forward-fill.
    This reduces holes while remaining conservative (won't fill long gaps).
    """
    df = df.sort_values(["country", "date"]).copy()
    for c in cols:
        if c not in df.columns:
            continue

        # Interpolate per country (linear in time index order)
        df[c] = (
            df.groupby("country")[c]
            .apply(lambda s: s.interpolate(limit=limit))
            .reset_index(level=0, drop=True)
        )

        # Forward fill remaining small gaps
        df[c] = (
            df.groupby("country")[c]
            .ffill()
            .reset_index(level=0, drop=True)
        )

    return df


def override_with_imf(
    base: pd.DataFrame,
    imf_df: pd.DataFrame,
    col_name: str,
) -> pd.DataFrame:
    """
    Merge a single IMF column onto the base panel and prefer IMF values.
    imf_df must have ['country','date', col_name].
    """
    out = base.merge(imf_df[["country", "date", col_name]], on=["country", "date"], how="left", suffixes=("", "_imf"))
    imf_col = f"{col_name}_imf"
    if imf_col in out.columns:
        out[col_name] = out[imf_col].combine_first(out[col_name])
        out = out.drop(columns=[imf_col])
    return out


def main():
    # --- Choose countries (ISO3 for WB + IMF DataMapper) ---
    countries = ["USA"]

    # --- World Bank base panel (annual) ---
    # NOTE: Make sure datasource.py includes:
    #  - fx_reserves_months_import -> FI.RES.TOTL.MO
    #  - fiscal_balance_to_gdp -> GC.NLD.TOTL.GD.ZS
    #  - reserves_usd -> FI.RES.TOTL.CD
    wb = WorldBankDataSource(WorldBankConfig(start_year=1985, end_year=2024))
    df_wb = wb.load(countries)
    df_wb["date"] = pd.to_datetime(df_wb["date"])

    # --- IMF DataMapper add-ons ---
    imf = IMFRevenueGDPDataSource()

    df_rev = imf.load_revenue_percent_gdp(countries, start_year=1985, end_year=2024)         # gov_revenue_to_gdp
    df_ngdp = imf.load_nominal_gdp_usd(countries, start_year=1985, end_year=2024)            # nominal_gdp_usd
    df_ie = imf.load_interest_paid_percent_gdp(countries, start_year=1985, end_year=2024)    # interest_payments_to_gdp
    df_debt = imf.load_gov_debt_percent_gdp_weo(countries, start_year=1985, end_year=2024)   # debt_to_gdp

    # --- Merge IMF onto WB, with overrides for sparse WB series (Step 3) ---
    df = df_wb.copy()

    # Override debt_to_gdp with IMF WEO debt series where available
    df = override_with_imf(df, df_debt, "debt_to_gdp")

    # Override interest_payments_to_gdp with IMF FPP "interest paid" series where available
    df = override_with_imf(df, df_ie, "interest_payments_to_gdp")

    # Add government revenue %GDP and nominal GDP (needed for fiscal capacity ratios)
    df = df.merge(df_rev, on=["country", "date"], how="left")
    df = df.merge(df_ngdp, on=["country", "date"], how="left")

    # --- Fill small gaps (Step 4) ---
    df = fill_small_gaps(
        df,
        cols=[
            "debt_to_gdp",
            "interest_payments_to_gdp",
            "gov_revenue_to_gdp",
            "nominal_gdp_usd",
            "reserves_usd",
            "fx_reserves_months_import",
            "current_account_to_gdp",
            "policy_rate",
            "inflation",
            "real_gdp_growth",
            "fiscal_balance_to_gdp",
        ],
        limit=2,
    )

    # --- Debug checks (highly recommended) ---
    print("\n=== Non-null counts after IMF merge + fill ===")
    for c in ["debt_to_gdp", "interest_payments_to_gdp", "gov_revenue_to_gdp", "nominal_gdp_usd", "reserves_usd"]:
        if c in df.columns:
            print(f"{c:28s}: {int(df[c].notna().sum())}")
        else:
            print(f"{c:28s}: MISSING COLUMN")

    # Validate required schema columns (still the base required ones)
    validate_input(df)

    # Annual settings: smaller windows than monthly
    cfg = Config(z_window=20, trend_window=3)

    # --- Run unchanged pipeline ---
    ind = IndicatorEngine(cfg).compute(df)
    reg = RegimeClassifier(cfg).run(ind)
    sig = SignalTranslator().translate(reg.regime_label, reg.beautiful_deleveraging, reg.bubble_index)

    out = ind.copy()
    out["debt_cycle_index"] = reg.debt_cycle_index
    out["regime"] = reg.regime_label
    out["beautiful"] = reg.beautiful_deleveraging
    out["bubble_index"] = reg.bubble_index
    out = pd.concat([out, sig.add_prefix("tilt_")], axis=1)

    # Save
    out_path = "worldbank_plus_imf_fiscal_capacity_output_v3.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Quick snapshot of new fiscal capacity indicators (last row per country)
    cols_show = [
        "date", "country",
        "debt_cycle_index", "regime",
        "ind_debt_to_gov_revenue",
        "ind_debt_service_to_gov_revenue",
        "ind_real_rate",
        "ind_rate_minus_rev_growth",
        "ind_debt_to_reserves",
        "ind_debt_service_to_reserves",
        "tilt_Equities", "tilt_Bonds", "tilt_Gold", "tilt_FX",
    ]
    print("\n=== Latest snapshot (per country) ===")
    for ctry in countries:
        tmp = out[out["country"] == ctry].sort_values("date")
        if tmp.empty:
            continue
        print(tmp[cols_show].tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
