

'''

In this program we will implement the following:

A DataSource abstraction

A World Bank DataSource that fetches these fields:

Required columns your system expects:

debt_to_gdp → World Bank: GC.DOD.TOTL.GD.ZS

interest_payments_to_gdp → GC.XPN.INTP.GD.ZS

fiscal_balance_to_gdp → GC.BAL.CASH.GD.ZS (cash surplus/deficit % GDP; sign conventions vary by country)

real_gdp_growth → NY.GDP.MKTP.KD.ZG

inflation → FP.CPI.TOTL.ZG

policy_rate (proxy) → FR.INR.LEND (lending interest rate; not perfect but broadly available)

fx_reserves_months_import → FI.RES.XGLD.MO

current_account_to_gdp → BN.CAB.XOKA.GD.ZS

st_external_debt_to_fx → DT.DOD.DSTC.IR.ZS (short-term external debt % of total reserves)

⚠️ Note: World Bank series are usually annual. That’s OK — you’ll just want to adjust Config(z_window=20, trend_window=3) (years) instead of monthly windows.
'''


from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Iterable
import time
import requests
import pandas as pd


@dataclass(frozen=True)
class WorldBankConfig:
    start_year: int = 1990
    end_year: int = 2024
    pause_seconds: float = 0.2  # be polite to API


class DataSource:
    """Abstract interface: implementations return a dataframe in the debt_cycle schema."""
    def load(self, countries: List[str]) -> pd.DataFrame:
        raise NotImplementedError


class WorldBankDataSource(DataSource):
    """
    Pulls macro indicators from the World Bank API and returns a dataframe matching
    the schema REQUIRED_COLUMNS in debt_cycle/schema.py.

    Uses the public World Bank API:
    https://api.worldbank.org/v2/
    """

    # World Bank indicator codes for your required inputs
    INDICATORS: Dict[str, str] = {
        "debt_to_gdp": "GC.DOD.TOTL.GD.ZS",
        "interest_payments_to_gdp": "GC.XPN.INTP.GD.ZS",
        "fiscal_balance_to_gdp": "GC.BAL.CASH.GD.ZS",

        "real_gdp_growth": "NY.GDP.MKTP.KD.ZG",
        "inflation": "FP.CPI.TOTL.ZG",

        # proxy for policy rate (available widely; not the central bank policy rate)
        "policy_rate": "FR.INR.LEND",

        "fx_reserves_months_import": "FI.RES.XGLD.MO",
        "current_account_to_gdp": "BN.CAB.XOKA.GD.ZS",

        # short-term external debt (% of total reserves)
        "st_external_debt_to_fx": "DT.DOD.DSTC.IR.ZS",
    }

    def __init__(self, config: WorldBankConfig = WorldBankConfig(), session: Optional[requests.Session] = None):
        self.config = config
        self.session = session or requests.Session()

    def _fetch_indicator(self, country: str, indicator: str) -> pd.Series:
        """
        Returns a Series indexed by year (int) of indicator values for the given country.
        """
        start, end = self.config.start_year, self.config.end_year
        # format=json, per_page large; pages if needed
        url = (
            f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
            f"?format=json&per_page=20000&date={start}:{end}"
        )

        r = self.session.get(url, timeout=30)
        r.raise_for_status()
        payload = r.json()

        # payload[0] = metadata; payload[1] = list of observations
        if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
            return pd.Series(dtype="float64")

        obs = payload[1]
        rows = []
        for o in obs:
            # o["date"] is year as string, o["value"] can be None
            year_str = o.get("date")
            val = o.get("value")
            if year_str is None:
                continue
            try:
                year = int(year_str)
            except ValueError:
                continue
            rows.append((year, val))

        s = pd.Series({y: v for y, v in rows}, dtype="float64").sort_index()
        return s

    @staticmethod
    def _to_annual_dates(years: Iterable[int]) -> pd.DatetimeIndex:
        # Use year-end dates to represent annual observations
        return pd.to_datetime([f"{int(y)}-12-31" for y in years])

    def load(self, countries: List[str]) -> pd.DataFrame:
        """
        Returns dataframe with required columns:
        date (datetime), country, and macro series.
        """
        frames = []
        for c in countries:
            series_map: Dict[str, pd.Series] = {}
            for col, wb_code in self.INDICATORS.items():
                s = self._fetch_indicator(c, wb_code)
                series_map[col] = s
                time.sleep(self.config.pause_seconds)

            # union of years across all indicators for this country
            all_years = sorted(set().union(*[set(s.index.tolist()) for s in series_map.values() if len(s) > 0]))
            if not all_years:
                # no data at all
                continue

            dfc = pd.DataFrame(index=all_years)
            for col, s in series_map.items():
                dfc[col] = s.reindex(all_years)

            dfc = dfc.reset_index().rename(columns={"index": "year"})
            dfc["date"] = self._to_annual_dates(dfc["year"])
            dfc["country"] = c
            dfc = dfc.drop(columns=["year"])

            frames.append(dfc)

        if not frames:
            return pd.DataFrame(columns=["date", "country"] + list(self.INDICATORS.keys()))

        out = pd.concat(frames, ignore_index=True)
        # Ensure column order
        out = out[["date", "country"] + list(self.INDICATORS.keys())]
        return out


# ---- Optional placeholders for future extensions ----

class FREDDataSource(DataSource):
    """
    Placeholder: FRED is great for US series (monthly/quarterly), but not cross-country.
    You can implement later using pandas_datareader or fredapi.
    """
    def load(self, countries: List[str]) -> pd.DataFrame:
        raise NotImplementedError("Implement if you want US-only higher-frequency series.")


class IMFDataSource(DataSource):
    """
    Placeholder: IMF APIs vary by dataset (IFS, WEO, etc.).
    Implement later when you choose the exact IMF endpoint and series list.
    """
    def load(self, countries: List[str]) -> pd.DataFrame:
        raise NotImplementedError("Implement IMF series when you decide on dataset/endpoint.")


class BISDataSource(DataSource):
    """
    Placeholder: BIS provides credit-to-GDP gaps, etc., often very useful for bubble detection.
    Implement later with BIS SDMX API.
    """
    def load(self, countries: List[str]) -> pd.DataFrame:
        raise NotImplementedError("Implement BIS series when you decide on BIS indicators.")
