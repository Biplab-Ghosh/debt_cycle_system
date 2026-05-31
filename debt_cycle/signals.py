


from __future__ import annotations

import pandas as pd


class SignalTranslator:
    """
    Converts regime outputs into suggested asset tilts.
    This is rules-based and interpretable (MRM-friendly).
    """

    def __init__(self):
        # Simple first-pass mapping; you can expand.
        self.map = {
            "R1 Early Expansion": {"Equities": +2, "Bonds": -1, "Gold": -1, "FX": +1},
            "R2 Mid Cycle":       {"Equities": +1, "Bonds": -1, "Gold":  0, "FX":  0},
            "R3 Late Cycle":      {"Equities":  0, "Bonds": -2, "Gold": +1, "FX":  0},
            "R4 Debt Stress":     {"Equities": -1, "Bonds":  0, "Gold": +2, "FX": -1},
            "R5 Deleveraging / Crisis": {"Equities": -2, "Bonds": +1, "Gold": +2, "FX": -2},
            "Insufficient data":  {"Equities":  0, "Bonds":  0, "Gold":  0, "FX":  0},
        }

    def translate(self, regime_label: pd.Series, beautiful_flag: pd.Series, bubble_index: pd.Series) -> pd.DataFrame:
        """
        Returns a DataFrame of tilts. Adds overlays for beautiful deleveraging and bubbles.
        """
        tilts = []
        for i in regime_label.index:
            base = self.map.get(regime_label.loc[i], {"Equities": 0, "Bonds": 0, "Gold": 0, "FX": 0}).copy()

            # Overlay: Beautiful deleveraging → bump Gold, reduce Equities slightly
            if bool(beautiful_flag.loc[i]):
                base["Gold"] += 1
                base["Equities"] -= 1

            # Overlay: Bubble risk → if bubble index high, reduce equities, add gold
            if pd.notna(bubble_index.loc[i]) and bubble_index.loc[i] > 1.5:
                base["Equities"] -= 1
                base["Gold"] += 1

            tilts.append(base)

        return pd.DataFrame(tilts, index=regime_label.index)
