


from __future__ import annotations
import pandas as pd


def left_merge_prefer_right(
    base: pd.DataFrame,
    addon: pd.DataFrame,
    on=("country", "date"),
    value_cols=("policy_rate",),
) -> pd.DataFrame:
    """
    Merge addon onto base and, for selected columns, prefer addon values when present.
    """
    out = base.merge(addon, on=list(on), how="left", suffixes=("", "_imf"))
    for c in value_cols:
        c_imf = f"{c}_imf"
        if c_imf in out.columns:
            out[c] = out[c_imf].combine_first(out[c])
            out = out.drop(columns=[c_imf])
    return out
