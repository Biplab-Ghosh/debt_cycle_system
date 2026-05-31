

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

from .schema import Config


@dataclass(frozen=True)
class RegimeResult:
    debt_cycle_index: pd.Series
    regime_label: pd.Series
    beautiful_deleveraging: pd.Series
    bubble_index: pd.Series


class RegimeClassifier:
    """
    Converts indicators into:
    - Debt Cycle Index
    - Regime labels (bands)
    - Beautiful Deleveraging flag
    - Bubble Index (simple first version)
    """

    def __init__(self, config: Config):
        self.config = config

    def compute_debt_cycle_index(self, df_ind: pd.DataFrame) -> pd.Series:
        cfg = self.config

        # Note: FX cover is protective; we subtract its z-score contribution.
        dci = (
            cfg.w_debt_to_gdp * df_ind["ind_z_debt_to_gdp"]
            + cfg.w_d_debt_to_gdp * df_ind["ind_z_d_debt_to_gdp"]
            + cfg.w_interest_to_gdp * df_ind["ind_z_interest_to_gdp"]
            - cfg.w_growth_minus_rate * df_ind["ind_z_growth_minus_rate"]
            - cfg.w_fx_cover * df_ind["ind_z_fx_cover"]
        )
        return dci

    def label_regime(self, dci: pd.Series) -> pd.Series:
        cfg = self.config

        labels = pd.Series(index=dci.index, dtype="object")
        labels[dci < cfg.thr_early] = "R1 Early Expansion"
        labels[(dci >= cfg.thr_early) & (dci < cfg.thr_mid)] = "R2 Mid Cycle"
        labels[(dci >= cfg.thr_mid) & (dci < cfg.thr_late)] = "R3 Late Cycle"
        labels[(dci >= cfg.thr_late) & (dci < cfg.thr_stress)] = "R4 Debt Stress"
        labels[dci >= cfg.thr_stress] = "R5 Deleveraging / Crisis"

        # If NaN (insufficient history), keep as "Insufficient data"
        labels = labels.fillna("Insufficient data")
        return labels

    def flag_beautiful_deleveraging(self, df: pd.DataFrame) -> pd.Series:
        """
        Objective proxy (first version, tunable):
        - Debt/GDP falling (trend change < 0)
        - Real GDP growth > 0
        - Inflation in [2,5]
        - Real rates <= 0
        """
        cfg = self.config

        return (
            (df["ind_d_debt_to_gdp"] < 0)
            & (df["real_gdp_growth"] > 0)
            & (df["inflation"].between(cfg.beautiful_infl_low, cfg.beautiful_infl_high))
            & (df["ind_real_rate"] <= 0)
        )

    def compute_bubble_index_v1(self, df: pd.DataFrame) -> pd.Series:
        """
        Very first bubble proxy using only macro availability (no CAPE/valuation yet):
        - credit-like overheating proxy: debt acceleration + very negative real rates + strong growth
        This is NOT the final bubble model; it’s a placeholder until we add valuation inputs.
        """
        z1 = df["ind_z_d_debt_to_gdp"]
        z2 = -df["ind_real_rate"]  # lower real rate => more bubble-ish; invert
        z3 = df["real_gdp_growth"]  # raw; optionally z-score later

        # Normalize z3 roughly via rolling z is better, but keep it simple for v1
        # Combine
        return (z1 + z2 + (z3 / 5.0)) / 3.0

    def run(self, df_ind: pd.DataFrame) -> RegimeResult:
        dci = self.compute_debt_cycle_index(df_ind)
        labels = self.label_regime(dci)
        beautiful = self.flag_beautiful_deleveraging(df_ind)
        bubble = self.compute_bubble_index_v1(df_ind)

        return RegimeResult(
            debt_cycle_index=dci,
            regime_label=labels,
            beautiful_deleveraging=beautiful,
            bubble_index=bubble,
        )
