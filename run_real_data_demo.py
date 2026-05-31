


import pandas as pd

from debt_cycle.datasource import WorldBankDataSource, WorldBankConfig
from debt_cycle.schema import Config, validate_input
from debt_cycle.indicators import IndicatorEngine
from debt_cycle.regime import RegimeClassifier
from debt_cycle.signals import SignalTranslator


def main():
    # Example countries:
    # USA = United States, JPN = Japan, GBR = UK, DEU = Germany, IND = India, BRA = Brazil
    countries = ["USA", "JPN", "GBR", "DEU", "IND", "BRA", "CHN"]

    # World Bank data is annual; choose a long history
    ds = WorldBankDataSource(WorldBankConfig(start_year=1985, end_year=2024))
    df = ds.load(countries)

    # Convert date type (should already be datetime)
    df["date"] = pd.to_datetime(df["date"])

    # This may raise if a country has missing columns (it won't) but can still contain NaNs (normal)
    validate_input(df)

    # IMPORTANT: annual data => use smaller windows than monthly
    cfg = Config(
        z_window=20,       # 20 years rolling z-score
        trend_window=3,    # 3 years change in Debt/GDP
    )

    ind = IndicatorEngine(cfg).compute(df)
    reg = RegimeClassifier(cfg).run(ind)
    sig = SignalTranslator().translate(reg.regime_label, reg.beautiful_deleveraging, reg.bubble_index)

    out = ind.copy()
    out["debt_cycle_index"] = reg.debt_cycle_index
    out["regime"] = reg.regime_label
    out["beautiful"] = reg.beautiful_deleveraging
    out["bubble_index"] = reg.bubble_index
    out = pd.concat([out, sig.add_prefix("tilt_")], axis=1)

    out.to_csv("worldbank_debt_cycle_output.csv", index=False)
    print("Saved: worldbank_debt_cycle_output.csv")

    # Quick sanity snapshot
    print("\n=== Latest snapshot by country ===")
    for c in countries:
        dfc = out[out["country"] == c].sort_values("date")
        if dfc.empty:
            print(f"{c}: no data")
            continue
        last = dfc.tail(1)
        cols = ["date", "country", "debt_cycle_index", "regime", "beautiful", "bubble_index",
                "tilt_Equities", "tilt_Bonds", "tilt_Gold", "tilt_FX"]
        print(last[cols].to_string(index=False))


if __name__ == "__main__":
    main()
