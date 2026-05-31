

from __future__ import annotations

import numpy as np
import pandas as pd
from .schema import Config


class IndicatorEngine:
    """
    Computes standardized indicators and derived features needed for regime scoring.
    Designed to be testable on synthetic or real macro data.
    """

    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def _zscore_rolling(s: pd.Series, window: int) -> pd.Series:
        mu = s.rolling(window=window, min_periods=max(5, window // 3)).mean()
        sd = s.rolling(window=window, min_periods=max(5, window // 3)).std(ddof=0)
        return (s - mu) / sd.replace(0, np.nan)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        out = df.copy()

        # Sort for rolling/trend calculations
        out = out.sort_values(["country", "date"]).reset_index(drop=True)

        # ---- Core derived features ----
        out["ind_nominal_gdp_growth"] = out["real_gdp_growth"] + out["inflation"]
        out["ind_growth_minus_rate"] = out["ind_nominal_gdp_growth"] - out["policy_rate"]

        out["ind_d_debt_to_gdp"] = (
            out.groupby("country")["debt_to_gdp"].diff(cfg.trend_window)
        )

        out["ind_real_rate"] = out["policy_rate"] - out["inflation"]

        # ---- Rolling z-scores per country ----
        def per_country_z(g: pd.DataFrame) -> pd.DataFrame:
            g = g.copy()
            g["ind_z_debt_to_gdp"] = self._zscore_rolling(g["debt_to_gdp"], cfg.z_window)
            g["ind_z_d_debt_to_gdp"] = self._zscore_rolling(g["ind_d_debt_to_gdp"], cfg.z_window)
            g["ind_z_interest_to_gdp"] = self._zscore_rolling(g["interest_payments_to_gdp"], cfg.z_window)
            g["ind_z_growth_minus_rate"] = self._zscore_rolling(g["ind_growth_minus_rate"], cfg.z_window)
            g["ind_z_fx_cover"] = self._zscore_rolling(g["fx_reserves_months_import"], cfg.z_window)
            return g

        out = out.groupby("country", group_keys=False).apply(per_country_z)

        # ============================================================
        # NEW: Fiscal capacity & "savings/reserves" burden indicators
        # ============================================================

        # Always create columns (even if NaN), so they show up in CSV
        new_cols = [
            "ind_gov_revenue_usd",
            "ind_debt_usd",
            "ind_debt_service_usd",
            "ind_debt_to_gov_revenue",
            "ind_debt_service_to_gov_revenue",
            "ind_gov_revenue_growth",
            "ind_rate_minus_rev_growth",
            "ind_debt_to_reserves",
            "ind_debt_service_to_reserves",
        ]
        for c in new_cols:
            if c not in out.columns:
                out[c] = np.nan

        have_rev = "gov_revenue_to_gdp" in out.columns
        have_ngdp = "nominal_gdp_usd" in out.columns

        if have_rev and have_ngdp:
            # Absolute nominal gov revenue in USD
            out["ind_gov_revenue_usd"] = (out["gov_revenue_to_gdp"] / 100.0) * out["nominal_gdp_usd"]

            # Approx debt stock + debt service in USD from ratios to GDP
            out["ind_debt_usd"] = (out["debt_to_gdp"] / 100.0) * out["nominal_gdp_usd"]
            out["ind_debt_service_usd"] = (out["interest_payments_to_gdp"] / 100.0) * out["nominal_gdp_usd"]

            # (1) Debt / gov revenue
            out["ind_debt_to_gov_revenue"] = out["ind_debt_usd"] / out["ind_gov_revenue_usd"]

            # (2) Debt service / gov revenue
            out["ind_debt_service_to_gov_revenue"] = out["ind_debt_service_usd"] / out["ind_gov_revenue_usd"]

            # (4) policy rate - nominal gov revenue growth
            out["ind_gov_revenue_growth"] = (
                out.groupby("country")["ind_gov_revenue_usd"].pct_change(1) * 100.0
            )
            out["ind_rate_minus_rev_growth"] = out["policy_rate"] - out["ind_gov_revenue_growth"]

        # (5) Debt + debt service relative to reserves (savings proxy)
        # We prefer a reserves level in USD called "reserves_usd" (World Bank FI.RES.TOTL.CD).
        have_reserves = "reserves_usd" in out.columns and have_ngdp
        if have_reserves:
            # ensure debt USD exists even if revenue was missing
            if out["ind_debt_usd"].isna().all():
                out["ind_debt_usd"] = (out["debt_to_gdp"] / 100.0) * out["nominal_gdp_usd"]
            if out["ind_debt_service_usd"].isna().all():
                out["ind_debt_service_usd"] = (out["interest_payments_to_gdp"] / 100.0) * out["nominal_gdp_usd"]

            out["ind_debt_to_reserves"] = out["ind_debt_usd"] / out["reserves_usd"]
            out["ind_debt_service_to_reserves"] = out["ind_debt_service_usd"] / out["reserves_usd"]

        return out



