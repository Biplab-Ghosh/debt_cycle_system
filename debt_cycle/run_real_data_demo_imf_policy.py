

import pandas as pd

from debt_cycle.datasource import WorldBankDataSource, WorldBankConfig
from debt_cycle.imf_ifs import IMFIFSDataSource, IMFIFSClient, IMFIFSConfig
from debt_cycle.merge_sources import left_merge_prefer_right

from debt_cycle.schema import Config, validate_input
from debt_cycle.indicators import IndicatorEngine
from debt_cycle.regime import RegimeClassifier
from debt_cycle.signals import SignalTranslator


def main():
    # World Bank (ISO3)
    countries_wb = ["USA", "JPN", "GBR", "DEU"]
    wb = WorldBankDataSource(WorldBankConfig(start_year=1985, end_year=2024))
    df_wb = wb.load(countries_wb)
    df_wb["date"] = pd.to_datetime(df_wb["date"])

    # IMF IFS config with more robust networking
    imf_client = IMFIFSClient(IMFIFSConfig(
        start_year=1985,
        end_year=2024,
        timeout=60,
        retries_total=5,
        backoff_factor=0.8,
        fail_soft=True,     # important: don't crash on IMF timeouts
    ))
    imf = IMFIFSDataSource(imf_client)

    # IMF (often not ISO3) - placeholders
    countries_imf = ["US", "JP", "GB", "DE"]
    imf_indicator_code = "PUT_THE_CODE_YOU_PICKED_HERE"

    df_imf_rate = imf.load_policy_rate(
        countries=countries_imf,
        indicator_code=imf_indicator_code,
        freq="A",  # align with WB annual output for now
        column_name="policy_rate",
        verbose=True,
    )

    if df_imf_rate.empty:
        print("\n[IMF] Policy rate fetch produced no rows. Continuing with World Bank proxy policy_rate.\n")
        df = df_wb.copy()
    else:
        # Map IMF codes -> WB ISO3
        map_imf_to_iso3 = {"US": "USA", "JP": "JPN", "GB": "GBR", "DE": "DEU"}
        df_imf_rate["country"] = df_imf_rate["country"].map(map_imf_to_iso3)
        df_imf_rate = df_imf_rate.dropna(subset=["country"])

        # Merge, prefer IMF where available
        df = left_merge_prefer_right(df_wb, df_imf_rate, value_cols=("policy_rate",))

    validate_input(df)

    # Annual windows
    cfg = Config(z_window=20, trend_window=3)

    ind = IndicatorEngine(cfg).compute(df)
    reg = RegimeClassifier(cfg).run(ind)
    sig = SignalTranslator().translate(reg.regime_label, reg.beautiful_deleveraging, reg.bubble_index)

    out = ind.copy()
    out["debt_cycle_index"] = reg.debt_cycle_index
    out["regime"] = reg.regime_label
    out["beautiful"] = reg.beautiful_deleveraging
    out["bubble_index"] = reg.bubble_index
    out = pd.concat([out, sig.add_prefix("tilt_")], axis=1)

    out.to_csv("worldbank_plus_imf_policy_output.csv", index=False)
    print("Saved: worldbank_plus_imf_policy_output.csv")


if __name__ == "__main__":
    main()
