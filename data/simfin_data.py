"""
data/simfin_data.py
-------------------
Fetches historical quarterly fundamental data from SimFin (v1.0.x API).

Column mappings (SimFin 1.0.x)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Income statement:
        'Revenue'               → revenue growth (QoQ pct_change)
        'Net Income (Common)'   → EPS proxy (divided by Shares Diluted)
        'Shares (Diluted)'      → share count for EPS and BVPS

    Balance sheet:
        'Total Assets'                          → for equity calculation
        'Total Current Liabilities'             → for D/E and equity
        'Total Noncurrent Liabilities'          → for D/E and equity
        'Shares (Diluted)'                      → for BVPS

    Derived:
        Total Liabilities = Total Current Liabilities + Total Noncurrent Liabilities
        Common Equity     = Total Assets - Total Liabilities
        EPS (quarterly)   = Net Income (Common) / Shares (Diluted)
        TTM EPS           = rolling(4).sum() of quarterly EPS
        BVPS              = Common Equity / Shares (Diluted)
        D/E               = Total Liabilities / Common Equity

All quarterly series are forward-filled onto the daily trading calendar.
SimFin bulk datasets are cached locally after first download (~30 seconds).
Subsequent pipeline runs load from disk — no API calls needed.
"""

import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── SimFin 1.0.x column names ─────────────────────────────────────────────────
_COL_TICKER      = "Ticker"
_COL_REPORT_DATE = "Report Date"
_COL_REVENUE     = "Revenue"
_COL_NET_INCOME  = "Net Income (Common)"
_COL_SHARES_DIL  = "Shares (Diluted)"
_COL_TOTAL_ASSETS= "Total Assets"
_COL_CUR_LIAB    = "Total Current Liabilities"
_COL_NONCUR_LIAB = "Total Noncurrent Liabilities"


def _get_simfin_config() -> tuple[str, str]:
    """Reads SimFin API key and data dir fresh from config on every call."""
    import config as _cfg
    return _cfg.SIMFIN_API_KEY, _cfg.SIMFIN_DATA_DIR


def _safe_ffill(
    series:       pd.Series,
    target_index: pd.DatetimeIndex,
    col_name:     str,
    ticker:       str,
) -> pd.Series:
    """
    Reindexes a quarterly Series onto a daily DatetimeIndex using forward-fill.
    No back-fill — dates before the first report stay NaN.
    SimFin has data from ~2014 so for 2023+ there should be no leading NaNs.
    """
    if series.empty:
        logger.warning(f"[{ticker}] '{col_name}' SimFin series is empty.")
        return pd.Series(np.nan, index=target_index, name=col_name)
    series = series.sort_index()
    return series.reindex(target_index, method="ffill")


def _extract_ticker(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Filters a flat SimFin DataFrame to a single ticker and sets Report Date
    as the index.  Returns an empty DataFrame if ticker not found.
    """
    t_df = df[df[_COL_TICKER] == ticker].copy()
    if t_df.empty:
        return t_df
    t_df[_COL_REPORT_DATE] = pd.to_datetime(t_df[_COL_REPORT_DATE])
    t_df = t_df.set_index(_COL_REPORT_DATE).sort_index()
    return t_df


def load_simfin_fundamentals(
    tickers: list[str],
    start:   str,
    end:     str,
) -> dict[str, dict[str, pd.Series]]:
    """
    Downloads (or loads from cache) SimFin quarterly fundamental data and
    returns per-ticker Series ready to be forward-filled onto a daily index.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols (e.g. ["AAPL", "MSFT"]).
    start, end : str
        Date range in "YYYY-MM-DD" format for filtering.

    Returns
    -------
    dict[str, dict[str, pd.Series]]
        { "AAPL": { "eps_ttm": Series, "bvps": Series,
                    "revenue_growth": Series, "debt_to_equity": Series } }
        Inner dict is empty for any ticker where data is unavailable.
    """
    api_key, data_dir = _get_simfin_config()

    # ── Safety valve ─────────────────────────────────────────────────────────
    if api_key == "YOUR_SIMFIN_API_KEY_HERE":
        logger.warning(
            "SIMFIN_API_KEY not configured in config.py.  "
            "Fundamentals will be NaN — get a free key at https://simfin.com"
        )
        return {t: {} for t in tickers}

    # ── Import and configure SimFin ───────────────────────────────────────────
    try:
        import simfin as sf
    except ImportError:
        logger.error("simfin not installed. Run: pip install simfin. Fundamentals → NaN.")
        return {t: {} for t in tickers}

    sf.set_api_key(api_key)
    sf.set_data_dir(os.path.expanduser(data_dir))

    # ── Load bulk datasets (cached locally after first run) ───────────────────
    logger.info("Loading SimFin income statements (quarterly, US) ...")
    try:
        income_df = sf.load(dataset="income", variant="quarterly", market="us")
    except Exception as exc:
        logger.error(f"SimFin income load failed: {exc}. Fundamentals → NaN.")
        return {t: {} for t in tickers}

    logger.info("Loading SimFin balance sheets (quarterly, US) ...")
    try:
        balance_df = sf.load(dataset="balance", variant="quarterly", market="us")
    except Exception as exc:
        logger.error(f"SimFin balance load failed: {exc}. Fundamentals → NaN.")
        return {t: {} for t in tickers}

    start_dt = pd.Timestamp(start)
    end_dt   = pd.Timestamp(end)
    results: dict[str, dict[str, pd.Series]] = {}

    for ticker in tickers:
        logger.info(f"[{ticker}] Extracting SimFin fundamentals ...")
        fund: dict[str, pd.Series] = {}

        # ── Income statement ──────────────────────────────────────────────────
        inc = _extract_ticker(income_df, ticker)

        if inc.empty:
            logger.warning(f"[{ticker}] Not found in SimFin income data.")
        else:
            # Filter to a window slightly wider than requested so rolling(4)
            # has enough prior quarters to fill the start of our date range
            inc_wide = inc.loc[:end_dt]

            # ── EPS (TTM) : Net Income (Common) / Shares Diluted, rolling 4Q ─
            if _COL_NET_INCOME in inc_wide.columns and _COL_SHARES_DIL in inc_wide.columns:
                net_inc = inc_wide[_COL_NET_INCOME].dropna()
                shares  = inc_wide[_COL_SHARES_DIL].dropna()
                common  = net_inc.index.intersection(shares.index)
                eps_q   = (net_inc.loc[common] / (shares.loc[common] + 1e-9))
                # rolling(4, min_periods=1) gives a valid TTM from the very
                # first quarter — min_periods=1 means partial sums are used
                # when fewer than 4 quarters are available (e.g. early history)
                ttm_eps = eps_q.rolling(4, min_periods=1).sum()
                fund["eps_ttm"] = ttm_eps.loc[start_dt:end_dt]
                logger.debug(f"  [{ticker}] TTM EPS: {len(ttm_eps)} quarters")
            else:
                logger.warning(f"  [{ticker}] Net Income or Shares missing in income stmt.")

            # ── Revenue growth : QoQ % change ─────────────────────────────────
            if _COL_REVENUE in inc_wide.columns:
                rev        = inc_wide[_COL_REVENUE].dropna()
                rev_growth = rev.pct_change()
                fund["revenue_growth"] = rev_growth.loc[start_dt:end_dt]
                logger.debug(f"  [{ticker}] Revenue growth: {len(rev_growth)} quarters")
            else:
                logger.warning(f"  [{ticker}] Revenue column missing in income stmt.")

        # ── Balance sheet ─────────────────────────────────────────────────────
        bal = _extract_ticker(balance_df, ticker)

        if bal.empty:
            logger.warning(f"[{ticker}] Not found in SimFin balance data.")
        else:
            bal_wide = bal.loc[:end_dt]

            has_assets    = _COL_TOTAL_ASSETS in bal_wide.columns
            has_cur_liab  = _COL_CUR_LIAB     in bal_wide.columns
            has_ncur_liab = _COL_NONCUR_LIAB  in bal_wide.columns
            has_shares    = _COL_SHARES_DIL   in bal_wide.columns

            if has_assets and has_cur_liab and has_ncur_liab:
                assets     = bal_wide[_COL_TOTAL_ASSETS].dropna()
                cur_liab   = bal_wide[_COL_CUR_LIAB].dropna()
                ncur_liab  = bal_wide[_COL_NONCUR_LIAB].dropna()

                # Align all three on common dates
                common = assets.index.intersection(cur_liab.index).intersection(ncur_liab.index)
                total_liab = cur_liab.loc[common] + ncur_liab.loc[common]
                equity     = assets.loc[common] - total_liab

                # ── D/E ratio ─────────────────────────────────────────────────
                dte = total_liab / (equity.abs() + 1e-9)
                fund["debt_to_equity"] = dte.loc[start_dt:end_dt]
                logger.debug(f"  [{ticker}] D/E: {len(dte)} quarters")

                # ── Book value per share ───────────────────────────────────────
                if has_shares:
                    shares_bal = bal_wide[_COL_SHARES_DIL].dropna()
                    common2    = equity.index.intersection(shares_bal.index)
                    bvps       = equity.loc[common2] / (shares_bal.loc[common2] + 1e-9)
                    fund["bvps"] = bvps.loc[start_dt:end_dt]
                    logger.debug(f"  [{ticker}] BVPS: {len(bvps)} quarters")
            else:
                missing = [c for c, h in [
                    (_COL_TOTAL_ASSETS, has_assets),
                    (_COL_CUR_LIAB,     has_cur_liab),
                    (_COL_NONCUR_LIAB,  has_ncur_liab),
                ] if not h]
                logger.warning(f"  [{ticker}] Missing balance columns: {missing}")

        results[ticker] = fund
        logger.info(
            f"[{ticker}] SimFin done — "
            f"features available: {list(fund.keys()) or 'none'}"
        )

    return results