

import numpy as np
import pandas as pd

from debt_cycle.schema import Config, validate_input
from debt_cycle.indicators import IndicatorEngine
from debt_cycle.regime import RegimeClassifier
from debt_cycle.signals import SignalTranslator


def make_synthetic_country(country: str, start="2010-01-01", periods=180, freq="MS", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=periods, freq=freq)

    # Create a stylized macro history with phases:
    # - rising debt and low rates later
    t = np.arange(periods)

    debt_to_gdp = 60 + 0.08*t + 5*np.sin(t/18) + rng.normal(0, 0.8, periods)
    interest_payments_to_gdp = 1.5 + 0.01*t/12 + rng.normal(0, 0.08, periods)

    real_gdp_growth = 2.2 - 0.004*t + 0.6*np.sin(t/24) + rng.normal(0, 0.2, periods)
    inflation = 2.0 + 0.3*np.sin(t/20) + rng.normal(0, 0.15, periods)
    policy_rate = 2.5 - 0.01*t/12 + 0.4*np.sin(t/30) + rng.normal(0, 0.1, periods)

    fiscal_balance_to_gdp = -3.0 - 0.005*t + rng.normal(0, 0.3, periods)

    fx_reserves_months_import = 6.0 - 0.002*t + 0.2*np.sin(t/15) + rng.normal(0, 0.1, periods)
    current_account_to_gdp = -1.0 + 0.5*np.sin(t/40) + rng.normal(0, 0.3, periods)
    st_external_debt_to_fx = 0.6 + 0.001*t + rng.normal(0, 0.03, periods)

    df = pd.DataFrame({
        "date": dates,
        "country": country,
        "debt_to_gdp": debt_to_gdp,
        "interest_payments_to_gdp": interest_payments_to_gdp,
        "fiscal_balance_to_gdp": fiscal_balance_to_gdp,
        "real_gdp_growth": real_gdp_growth,
        "inflation": inflation,
        "policy_rate": policy_rate,
        "fx_reserves_months_import": fx_reserves_months_import,
        "current_account_to_gdp": current_account_to_gdp,
        "st_external_debt_to_fx": st_external_debt_to_fx,
    })
    return df


def main():
    df = pd.concat([
        make_synthetic_country("USA_SYN", seed=1),
        make_synthetic_country("EM_SYN", seed=2),
    ], ignore_index=True)

    # Validate inputs
    validate_input(df)

    cfg = Config(z_window=60, trend_window=12)

    ind = IndicatorEngine(cfg).compute(df)
    reg = RegimeClassifier(cfg).run(ind)
    sig = SignalTranslator().translate(reg.regime_label, reg.beautiful_deleveraging, reg.bubble_index)

    out = ind.copy()
    out["debt_cycle_index"] = reg.debt_cycle_index
    out["regime"] = reg.regime_label
    out["beautiful"] = reg.beautiful_deleveraging
    out["bubble_index"] = reg.bubble_index

    # Merge tilts
    out = pd.concat([out, sig.add_prefix("tilt_")], axis=1)

    # Print last observations by country (sanity check)
    print("\n=== Latest snapshot by country ===")
    for c in out["country"].unique():
        last = out[out["country"] == c].sort_values("date").tail(1)
        cols = ["date", "country", "debt_cycle_index", "regime", "beautiful", "bubble_index",
                "tilt_Equities", "tilt_Bonds", "tilt_Gold", "tilt_FX"]
        print(last[cols].to_string(index=False))

    # Save for dashboard use
    out.to_csv("synthetic_debt_cycle_output.csv", index=False)
    print("\nSaved: synthetic_debt_cycle_output.csv")


if __name__ == "__main__":
    main()
