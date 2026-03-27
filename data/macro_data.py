"""
data/macro_data.py
------------------
Downloads macroeconomic time-series from the Federal Reserve Economic Data (FRED) API.

Series fetched
--------------
    VIXCLS  —  CBOE Volatility Index        (market fear / uncertainty gauge)
    DTB3    —  3-Month Treasury Bill Rate   (short-term risk-free rate proxy)
    DGS10   —  10-Year Treasury Yield       (long-term interest rate signal)

Setup
-----
1. Register for a free API key at https://fred.stlouisfed.org/docs/api/api_key.html
2. Paste it into FRED_API_KEY in config.py

If the API key is not set, the module returns a zero-filled DataFrame so the
rest of the pipeline continues to work during development without a key.
"""

import logging

import pandas as pd

from config import FRED_API_KEY, MACRO_SERIES, START_DATE, END_DATE

logger = logging.getLogger(__name__)


def fetch_macro_data(
    start:   str = START_DATE,
    end:     str = END_DATE,
    api_key: str = FRED_API_KEY,
) -> pd.DataFrame:
    """
    Downloads macroeconomic indicator series from FRED and aligns them to a
    continuous DatetimeIndex covering [start, end].

    FRED publishes data on its own calendar (which includes some weekends for
    certain series and omits market holidays).  We forward-fill then back-fill
    to make the index gap-free; the final alignment to the equity trading
    calendar happens later in pipeline.py when we join on the ticker's index.

    Parameters
    ----------
    start, end : str
        Date strings in "YYYY-MM-DD" format.
    api_key : str
        FRED API key from config.py.

    Returns
    -------
    pd.DataFrame
        Columns : vix, t_bill_3m, treasury_10y
        Index   : DatetimeIndex (daily, calendar days, gap-free)
    """
    # Safety valve: no key set 
    if api_key == "2ef68d2ec22dc2b87a8a0fae890cd5a7":
        logger.warning(
            "FRED_API_KEY not configured in config.py."
            "Returning zero-filled macro DataFrame as a placeholder."
            "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
        )
        date_range = pd.date_range(start=start, end=end, freq="D")
        return pd.DataFrame(
            data=0.0,
            index=date_range,
            columns=list(MACRO_SERIES.keys()),
        )

    # ── Live FRED download ────────────────────────────────────────────────────
    try:
        from fredapi import Fred  # Imported here so the module loads without fredapi installed
    except ImportError:
        logger.error(
            "fredapi is not installed.  Run:  pip install fredapi  "
            "Returning zero-filled macro DataFrame."
        )
        date_range = pd.date_range(start=start, end=end, freq="D")
        return pd.DataFrame(0.0, index=date_range, columns=list(MACRO_SERIES.keys()))

    fred = Fred(api_key=api_key)
    series_list: list[pd.Series] = []

    for col_name, fred_id in MACRO_SERIES.items():
        logger.info(f"Downloading FRED series '{fred_id}' → column '{col_name}' ...")
        try:
            s = fred.get_series(
                fred_id,
                observation_start=start,
                observation_end=end,
            )
            s.name = col_name
            series_list.append(s)
        except Exception as exc:
            logger.warning(
                f"Could not fetch FRED series '{fred_id}': {exc}.  "
                f"Filling '{col_name}' with zeros."
            )
            date_range = pd.date_range(start=start, end=end, freq="D")
            series_list.append(pd.Series(0.0, index=date_range, name=col_name))

    # Merge, fill gaps
    macro_df = pd.concat(series_list, axis=1)
    macro_df.index = pd.to_datetime(macro_df.index)

    # Forward-fill handles weekends / holidays where FRED has no entry;
    # back-fill handles any leading NaNs at the very start of the series.
    macro_df = macro_df.ffill().bfill()

    logger.info(
        f"Macro data ready: {macro_df.shape[0]} rows × {macro_df.shape[1]} columns."
    )
    return macro_df