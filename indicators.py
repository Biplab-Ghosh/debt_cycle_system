


from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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
        # Rolling z-score: (x - rolling_mean) / rolling_std
        mu = s.rolling(window=window, min_periods=max(12, window // 3)).mean()
        sd = s.rolling(window=window, min_periods=max(12, window // 3)).std(ddof=0)
        return (s - mu) / sd.replace(0, np.nan)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Input df must contain required columns.
        Returns df with new columns prefixed with 'ind_'.
        """
        cfg = self.config
        out = df.copy()

        # Sort for rolling/trend calculations
        out = out.sort_values(["country", "date"]).reset_index(drop=True)

        # Derived core spread: nominal growth proxy - nominal interest proxy
        # Here we approximate nominal GDP growth = real_gdp_growth + inflation
        out["ind_nominal_gdp_growth"] = out["real_gdp_growth"] + out["inflation"]
        out["ind_growth_minus_rate"] = out["ind_nominal_gdp_growth"] - out["policy_rate"]

        # Debt trend proxy: change in debt_to_gdp over trend window
        out["ind_d_debt_to_gdp"] = (
            out.groupby("country")["debt_to_gdp"]
               .diff(cfg.trend_window)
        )

        # Real rate
        out["ind_real_rate"] = out["policy_rate"] - out["inflation"]

        # Rolling z-scores per country
        def per_country_z(group: pd.DataFrame) -> pd.DataFrame:
            g = group.copy()
            g["ind_z_debt_to_gdp"] = self._zscore_rolling(g["debt_to_gdp"], cfg.z_window)
            g["ind_z_d_debt_to_gdp"] = self._zscore_rolling(g["ind_d_debt_to_gdp"], cfg.z_window)
            g["ind_z_interest_to_gdp"] = self._zscore_rolling(g["interest_payments_to_gdp"], cfg.z_window)
            g["ind_z_growth_minus_rate"] = self._zscore_rolling(g["ind_growth_minus_rate"], cfg.z_window)
            # For FX cover: higher reserves cover is "better", so later we subtract its z or negate weight
            g["ind_z_fx_cover"] = self._zscore_rolling(g["fx_reserves_months_import"], cfg.z_window)
            return g

        out = out.groupby("country", group_keys=False).apply(per_country_z)

        return out
