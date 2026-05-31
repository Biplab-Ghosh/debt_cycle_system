

'''
We’ll start with Extension 1: IMF IFS policy rate (better “policy_rate”) + debt servicing series and we’ll keep your downstream pipeline unchanged.

'''

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import time
import requests
import pandas as pd

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


@dataclass(frozen=True)
class IMFIFSConfig:
    start_year: int = 1990
    end_year: int = 2024
    base_url: str = "https://dataservices.imf.org/REST/SDMX_JSON.svc"

    # --- network robustness ---
    timeout: int = 60                 # was 30; IMF can be slow
    retries_total: int = 5
    backoff_factor: float = 0.8       # exponential backoff: 0.8, 1.6, 3.2, ...
    status_forcelist: tuple = (429, 500, 502, 503, 504)

    # If True: swallow request errors and return empty frames instead of crashing
    fail_soft: bool = True


class IMFIFSClient:
    """
    Robust IMF IFS SDMX-JSON client:
      - retries + backoff
      - fail-soft option to avoid pipeline crashes when IMF is unreachable
    """

    def __init__(self, config: IMFIFSConfig = IMFIFSConfig(), session: Optional[requests.Session] = None):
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
            raise_on_status=False,  # we handle status codes ourselves
        )

        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("https://", adapter)
        s.mount("http://", adapter)

        # Respect OS/env proxy settings automatically (HTTP_PROXY/HTTPS_PROXY)
        s.trust_env = True
        return s

    # ---------- Code list helpers ----------

    def get_indicator_codelist(self) -> pd.DataFrame:
        url = f"{self.config.base_url}/CodeList/CL_INDICATOR_IFS"
        try:
            r = self.session.get(url, timeout=self.config.timeout)
            r.raise_for_status()
            j = r.json()
        except Exception as e:
            if self.config.fail_soft:
                # Return empty list if IMF is unreachable
                return pd.DataFrame(columns=["code", "description"])
            raise RuntimeError(f"Failed to fetch IMF indicator codelist: {e}") from e

        codes = j["Structure"]["CodeLists"]["CodeList"][0]["Code"]
        out = []
        for c in codes:
            code = c.get("@value")
            desc = None
            d = c.get("Description")
            if isinstance(d, dict):
                desc = d.get("#text")
            elif isinstance(d, list) and len(d) > 0:
                desc = d[0].get("#text")
            out.append((code, desc))
        return pd.DataFrame(out, columns=["code", "description"]).dropna(subset=["code"])

    def search_indicators(self, keywords: List[str], max_results: int = 50) -> pd.DataFrame:
        df = self.get_indicator_codelist()
        if df.empty:
            return df

        text = df["description"].fillna("").str.lower()
        score = pd.Series(0, index=df.index, dtype="int64")
        for kw in keywords:
            kw = kw.strip().lower()
            if kw:
                score += text.str.contains(kw, regex=False).astype("int64")

        out = df.assign(score=score).sort_values(["score", "code"], ascending=[False, True])
        out = out[out["score"] > 0].head(max_results).reset_index(drop=True)
        return out

    # ---------- Data download ----------

    def fetch_series(self, *, freq: str, ref_area: str, indicator: str) -> pd.DataFrame:
        cfg = self.config
        start, end = cfg.start_year, cfg.end_year

        url = (
            f"{cfg.base_url}/CompactData/IFS/"
            f"{freq}.{ref_area}.{indicator}"
            f"?startPeriod={start}&endPeriod={end}"
        )

        try:
            r = self.session.get(url, timeout=cfg.timeout)
            # If retries ended with an HTTP error code, handle it
            if r.status_code >= 400:
                if cfg.fail_soft:
                    return pd.DataFrame(columns=["date", "value", "ref_area", "indicator", "freq"])
                r.raise_for_status()

            j = r.json()
        except Exception as e:
            if cfg.fail_soft:
                return pd.DataFrame(columns=["date", "value", "ref_area", "indicator", "freq"])
            raise RuntimeError(f"IMF fetch_series failed for {freq}.{ref_area}.{indicator}: {e}") from e

        data = j.get("CompactData", {}).get("DataSet", {})
        series = data.get("Series")
        if series is None:
            return pd.DataFrame(columns=["date", "value", "ref_area", "indicator", "freq"])

        if isinstance(series, dict):
            series_list = [series]
        else:
            series_list = series

        rows: List[Tuple[pd.Timestamp, float]] = []
        for s in series_list:
            obs = s.get("Obs", [])
            if isinstance(obs, dict):
                obs = [obs]
            for o in obs:
                t = o.get("@TIME_PERIOD")
                v = o.get("@OBS_VALUE")
                if t is None or v is None:
                    continue
                try:
                    dt = pd.to_datetime(t)
                    val = float(v)
                except Exception:
                    continue
                rows.append((dt, val))

        out = pd.DataFrame(rows, columns=["date", "value"]).sort_values("date")
        out["ref_area"] = ref_area
        out["indicator"] = indicator
        out["freq"] = freq
        return out.reset_index(drop=True)


class IMFIFSDataSource:
    def __init__(self, client: Optional[IMFIFSClient] = None):
        self.client = client or IMFIFSClient()

    def load_policy_rate(
        self,
        countries: List[str],
        indicator_code: str,
        freq: str = "A",
        column_name: str = "policy_rate",
        verbose: bool = True,
    ) -> pd.DataFrame:
        frames = []
        for c in countries:
            df = self.client.fetch_series(freq=freq, ref_area=c, indicator=indicator_code)
            if df.empty:
                if verbose:
                    print(f"[IMF] No data (or request failed) for {c} {freq}.{indicator_code}")
                continue
            df = df.rename(columns={"value": column_name})
            df["country"] = c
            frames.append(df[["date", "country", column_name]])

        if not frames:
            return pd.DataFrame(columns=["date", "country", column_name])

        out = pd.concat(frames, ignore_index=True)
        out["date"] = pd.to_datetime(out["date"])
        return out.sort_values(["country", "date"]).reset_index(drop=True)
