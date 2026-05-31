
'''
Now I want to enhance the trading system with additional indicators. Can you add the following variables:
1. debt to government tax revenue
2. debt service relative to government tax revenue
3. Nominal interest rate relative to inflation rate
4. Nominal interest rate relative to nominal tax revenue growth rate.
5. Debt and debt service relative to saving (e.g. reserves).
You can get the government revenue data from IMF website which publishes
the Government Revenue as a percentage of GDP. You can calculate
 absolute government revenue in absolute value = government revenue as a percentage of GDP * Nominal GDP value.

we  will add those five new “capacity / burden” indicators in a way that:

keeps your existing pipeline intact,

pulls government revenue % of GDP + nominal GDP from IMF (DataMapper API),

computes the derived ratios in IndicatorEngine,

optionally adds “reserves” (savings)–based ratios (using World Bank reserves in USD or %GDP if available).

Below is a drop-in step (data + indicators). You can test it immediately before we refine weights/regime logic.

Key IMF sources:

IMF DataMapper provides a v1 API with indicator/country endpoints and time series retrieval.
IMF

Government revenue % of GDP exists in IMF’s Fiscal indicators (DataMapper “rev@FPP”).
IMF
+1

Nominal GDP (current prices) is available in IMF DataMapper via WEO (“NGDPD@WEO”).

Step A — Add an IMF DataMapper client + datasource (for revenue%GDP + nominal GDP)

'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import time
import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from urllib.parse import quote


@dataclass(frozen=True)
class IMFDataMapperConfig:
    base_url: str = "https://www.imf.org/external/datamapper/api/v1"

    # timeouts (connect, read)
    connect_timeout: int = 10
    read_timeout: int = 240  # longer; IMF responses can be slow

    # urllib3 retries (still useful)
    retries_total: int = 3
    backoff_factor: float = 0.8
    status_forcelist: tuple = (429, 500, 502, 503, 504)

    # manual retries (very important)
    manual_retries: int = 6
    manual_backoff_factor: float = 1.2

    # batching (key!)
    country_batch_size: int = 1     # safest
    year_chunk_size: int = 10       # request 10 years at a time
    pause_seconds: float = 0.25

    fail_soft: bool = True


class IMFDataMapperClient:
    """
    IMF DataMapper API v1 client with:
      - URL encoding for indicator ids (rev@FPP -> rev%40FPP)
      - country + year chunking to keep responses small
      - manual retry loop with exponential backoff for read timeouts
    """

    def __init__(self, config: IMFDataMapperConfig = IMFDataMapperConfig(), session: Optional[requests.Session] = None):
        self.config = config
        self.session = session or self._build_session()

    def _build_session(self) -> requests.Session:
        s = requests.Session()

        retry = Retry(
            total=self.config.retries_total,
            connect=self.config.retries_total,
            read=self.config.retries_total,
            status=self.config.retries_total,
            backoff_factor=self.config.backoff_factor,
            status_forcelist=self.config.status_forcelist,
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.trust_env = True
        return s

    @staticmethod
    def _chunk(lst: List[str], n: int) -> List[List[str]]:
        return [lst[i:i + n] for i in range(0, len(lst), n)]

    @staticmethod
    def _chunk_years(years: List[int], chunk_size: int) -> List[List[int]]:
        if not years:
            return []
        years = sorted(years)
        return [years[i:i + chunk_size] for i in range(0, len(years), chunk_size)]

    def _request_json(self, url: str, params: Optional[Dict[str, str]] = None) -> dict:
        """
        Manual retry wrapper around requests.get to survive slow / flaky IMF responses.
        """
        cfg = self.config
        timeout = (cfg.connect_timeout, cfg.read_timeout)
        last_err: Optional[Exception] = None

        for attempt in range(cfg.manual_retries):
            try:
                r = self.session.get(url, params=params, timeout=timeout)
                if r.status_code >= 400:
                    # Some 5xx may still come back after retries; allow fail_soft
                    if cfg.fail_soft:
                        return {}
                    r.raise_for_status()
                return r.json()
            except (requests.exceptions.ReadTimeout,
                    requests.exceptions.ConnectTimeout,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.ChunkedEncodingError) as e:
                last_err = e
                # exponential backoff
                sleep_s = cfg.manual_backoff_factor ** attempt
                time.sleep(sleep_s)
                continue
            except Exception as e:
                last_err = e
                if cfg.fail_soft:
                    return {}
                raise

        # exhausted manual retries
        if cfg.fail_soft:
            return {}
        raise RuntimeError(f"IMF DataMapper request failed after retries: {last_err}") from last_err

    def fetch_indicator_panel(
        self,
        indicator_id: str,
        countries: List[str],
        years: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """
        Fetch indicator for many countries by batching countries and years.
        Returns: date, country, value
        """
        if not countries:
            return pd.DataFrame(columns=["date", "country", "value"])

        cfg = self.config

        # Encode indicator + countries because '@' must be URL encoded
        ind_enc = quote(indicator_id, safe="")

        # if years provided, split into year chunks; else do one call without periods
        year_chunks = self._chunk_years(years, cfg.year_chunk_size) if years else [None]

        frames = []
        for cb in self._chunk(countries, cfg.country_batch_size):
            cb_enc = [quote(c, safe="") for c in cb]
            base_path = f"{ind_enc}/" + "/".join(cb_enc)
            url = f"{cfg.base_url}/{base_path}"

            for yc in year_chunks:
                params = {}
                if yc:
                    params["periods"] = ",".join(str(y) for y in yc)

                j = self._request_json(url, params=params)

                values_root = j.get("values", {})

                # 1) direct match (sometimes works)
                values = values_root.get(indicator_id)

                # 2) base indicator match (very common: NGDPD@WEO returns key NGDPD)
                if values is None and "@" in indicator_id:
                    base_id = indicator_id.split("@", 1)[0]
                    values = values_root.get(base_id)

                # 3) if still not found, but values_root has exactly one entry, use it
                # (DataMapper often returns only the series you asked for)
                if values is None and isinstance(values_root, dict) and len(values_root) == 1:
                    only_key = next(iter(values_root.keys()))
                    values = values_root.get(only_key)

                # 4) final fallback
                if not isinstance(values, dict):
                    values = {}

                if values:
                    rows = []
                    for c, year_map in values.items():
                        if not isinstance(year_map, dict):
                            continue
                        for y_str, v in year_map.items():
                            if v is None:
                                continue
                            try:
                                y = int(y_str)
                                dt = pd.to_datetime(f"{y}-12-31")
                                val = float(v)
                            except Exception:
                                continue
                            rows.append((dt, c, val))

                    if rows:
                        frames.append(pd.DataFrame(rows, columns=["date", "country", "value"]))

                time.sleep(cfg.pause_seconds)

        if not frames:
            return pd.DataFrame(columns=["date", "country", "value"])

        out = pd.concat(frames, ignore_index=True)
        return out.sort_values(["country", "date"]).reset_index(drop=True)



class IMFRevenueGDPDataSource:
    def __init__(self, client: Optional[IMFDataMapperClient] = None):
        self.client = client or IMFDataMapperClient()

    def load_revenue_percent_gdp(self, countries_iso3: List[str], start_year=1985, end_year=2024) -> pd.DataFrame:
        years = list(range(start_year, end_year + 1))
        df = self.client.fetch_indicator_panel("rev@FPP", countries_iso3, years=years)
        return df.rename(columns={"value": "gov_revenue_to_gdp"})

    def load_nominal_gdp_usd(self, countries_iso3: List[str], start_year=1985, end_year=2024) -> pd.DataFrame:
        years = list(range(start_year, end_year + 1))
        df = self.client.fetch_indicator_panel("NGDPD@WEO", countries_iso3, years=years)
        return df.rename(columns={"value": "nominal_gdp_usd"})

    def load_interest_paid_percent_gdp(self, countries_iso3, start_year=1985, end_year=2024) -> pd.DataFrame:
        years = list(range(start_year, end_year + 1))
        df = self.client.fetch_indicator_panel("ie@FPP", countries_iso3,
                                               years=years)
        return df.rename(columns={"value": "interest_payments_to_gdp"})

    def load_reserves_usd(self, countries_iso3: List[str], start_year=1985, end_year=2024) -> pd.DataFrame:
        # Using World Bank WDI indicator for reserves (total reserves including gold, current USD)
        # Note: This is a placeholder. IMF DataMapper might not have this directly.
        # If it does, the indicator ID would need to be found.
        # For now, assuming a hypothetical IMF DataMapper ID for reserves.
        return pd.DataFrame(columns=["date", "country", "value"]).rename(columns={"value": "reserves_usd"})

    def load_interest_paid_percent_gdp(self, countries_iso3, start_year=1985, end_year=2024) -> pd.DataFrame:
        years = list(range(start_year, end_year + 1))
        df = self.client.fetch_indicator_panel("ie@FPP", countries_iso3, years=years)
        return df.rename(columns={"value": "interest_payments_to_gdp"})

    def load_gov_debt_percent_gdp_weo(self, countries_iso3, start_year=1985, end_year=2024) -> pd.DataFrame:
        years = list(range(start_year, end_year + 1))
        df = self.client.fetch_indicator_panel("GGXWDG_NGDP@WEO", countries_iso3, years=years)
        return df.rename(columns={"value": "debt_to_gdp"})
