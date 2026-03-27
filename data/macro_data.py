"""
data/macro_data.py
------------------
Downloads macroeconomic time-series from the Federal Reserve Economic Data
(FRED) REST API using the built-in `requests` library — no fredapi package
required.

Series fetched
--------------
    VIXCLS  —  CBOE Volatility Index        (market fear / uncertainty gauge)
    DTB3    —  3-Month Treasury Bill Rate   (short-term risk-free rate proxy)
    DGS10   —  10-Year Treasury Yield       (long-term interest rate signal)

Setup
-----
1. Register for a free API key at https://fred.stlouisfed.org/docs/api/api_key.html
2. Paste it into FRED_API_KEY in config.py
"""

import logging
import requests
import pandas as pd
from config import MACRO_SERIES, START_DATE, END_DATE

logger = logging.getLogger(__name__)

_FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"


def _fetch_series(series_id: str, start: str, end: str, api_key: str) -> pd.Series:
    """Fetches a single FRED series via REST API. Raises on any HTTP or parse error."""
    params = {
        "series_id":         series_id,
        "observation_start": start,
        "observation_end":   end,
        "api_key":           api_key,
        "file_type":         "json",
    }
    resp = requests.get(_FRED_BASE, params=params, timeout=15)
    resp.raise_for_status()

    data = resp.json()
    if "observations" not in data:
        raise ValueError(f"Unexpected FRED response for '{series_id}': {list(data.keys())}")

    rows = [(o["date"], o["value"]) for o in data["observations"] if o["value"] != "."]
    if not rows:
        raise ValueError(f"No observations returned for '{series_id}'.")

    dates, values = zip(*rows)
    return pd.Series(
        data=[float(v) for v in values],
        index=pd.to_datetime(list(dates)),
        name=series_id,
    )


def fetch_macro_data(start: str = START_DATE, end: str = END_DATE, api_key: str = None) -> pd.DataFrame:
    """
    Downloads VIX, 3-Month T-Bill, and 10Y Treasury from FRED REST API.
    Reads FRED_API_KEY fresh from config.py on every call.
    """
    # Read key fresh every call — avoids Python's import-time default arg caching
    if api_key is None:
        import config as _cfg
        api_key = _cfg.FRED_API_KEY

    # if api_key == "2ef68d2ec22dc2b87a8a0fae890cd5a7":
    if api_key == "YOUR_FRED_API_KEY_HERE":
        logger.warning(
            "FRED_API_KEY not configured in config.py. "
            "Returning zero-filled macro DataFrame as a placeholder. "
            "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
        )
        return pd.DataFrame(0.0, index=pd.date_range(start, end, freq="D"), columns=list(MACRO_SERIES.keys()))

    series_list = []
    for col_name, fred_id in MACRO_SERIES.items():
        logger.info(f"Downloading FRED series '{fred_id}' → column '{col_name}' ...")
        try:
            s = _fetch_series(fred_id, start, end, api_key)
            s.name = col_name
            series_list.append(s)
            logger.info(f"  ✓ '{fred_id}': {len(s)} observations")
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            logger.error(f"  HTTP {status} for '{fred_id}' — check FRED_API_KEY. Filling with zeros.")
            series_list.append(pd.Series(0.0, index=pd.date_range(start, end, freq="D"), name=col_name))
        except Exception as exc:
            logger.error(f"  Error fetching '{fred_id}': {exc}. Filling with zeros.")
            series_list.append(pd.Series(0.0, index=pd.date_range(start, end, freq="D"), name=col_name))

    macro_df = pd.concat(series_list, axis=1)
    macro_df.index = pd.to_datetime(macro_df.index)
    macro_df = macro_df.ffill().bfill()

    logger.info(f"Macro data ready: {macro_df.shape[0]} rows × {macro_df.shape[1]} columns")
    return macro_df