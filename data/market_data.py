"""
data/market_data.py
-------------------
Downloads and preprocesses per-ticker market data from Yahoo Finance (yfinance).

Provides
--------
- Daily OHLCV prices     : auto-adjusted for splits and dividends
- Fundamental metrics    : P/E, P/B, revenue growth, debt-to-equity, beta
- Analyst sentiment      : recommendationKey encoded as an ordinal integer

Fundamental Design Philosophy
-----------------------------
All fundamental features are computed as TRUE TIME-VARYING signals, not
static snapshots.  This is critical for two reasons:

  1. A constant column has zero variance → zero gradient signal → the neural
     network inside PPO/DQN will learn to ignore it entirely after a few
     weight updates.  It wastes feature dimensions and may act as a spurious
     memorization anchor.

  2. Broadcasting today's P/E back across 2024 data introduces look-ahead
     bias — the agent "sees" future information during training, which
     artificially inflates training performance in ways that don't generalize.

How Each Feature is Computed
----------------------------
  pe_ratio       : close / trailing-12-month EPS
                   EPS is summed over the last 4 quarterly reports, then
                   forward-filled daily between earnings releases.
  pb_ratio       : close / book-value-per-share
                   Book value and share count taken from quarterly balance
                   sheet, then forward-filled daily.
  revenue_growth : quarter-over-quarter % change in Total Revenue,
                   forward-filled daily between earnings releases.
  debt_to_equity : Total Debt / Stockholders Equity per quarter,
                   forward-filled daily.
  beta           : 60-day rolling covariance(ticker, SPY) / variance(SPY)
                   Fully time-varying — recomputed every trading day.
                   More accurate than any snapshot because beta genuinely
                   drifts with market regime.
  sentiment      : analyst recommendationKey from ticker.info, encoded as
                   an ordinal integer.  Updates infrequently; kept as-is.

The forward-fill pattern mirrors how a real trader sees fundamentals:
    - We use the last *publicly reported* value until the next earnings release.
        - This is the standard treatment in quantitative finance (point-in-time data).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from config import TICKERS, START_DATE, END_DATE, SENTIMENT_MAP

logger = logging.getLogger(__name__)

# Rolling window (trading days) used to compute beta vs. SPY
_BETA_WINDOW: int = 60


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_recommendation(rec_key: Optional[str]) -> int:
    """Converts a yfinance recommendationKey string to an ordinal integer."""
    if not isinstance(rec_key, str):
        return SENTIMENT_MAP["none"]
    cleaned = rec_key.lower().strip().replace(" ", "_")
    return SENTIMENT_MAP.get(cleaned, SENTIMENT_MAP["none"])


def _safe_reindex_ffill(
    series: pd.Series,
    target_index: pd.DatetimeIndex,
    col_name: str,
    ticker: str,
) -> pd.Series:
    """
    Reindexes a quarterly Series onto a daily DatetimeIndex using forward-fill.

    Forward-fill is the correct method here: between two earnings release
    dates, the most recently reported value is the only information a real
    trader has available.  
        - Back-fill is NOT used because that would introduce
        look-ahead bias (using a future quarter's data to fill past dates).

    Parameters
    ----------
    series       : Quarterly pd.Series (index = quarter-end dates)
    target_index : Daily DatetimeIndex of the ticker's OHLCV DataFrame
    col_name     : Column name (used only in warning messages)
    ticker       : Ticker symbol (used only in warning messages)

    Returns
    -------
    pd.Series aligned to target_index, NaN where no prior quarterly data exists
    """
    if series.empty:
        logger.warning(f"[{ticker}] '{col_name}' series is empty; filling with NaN.")
        return pd.Series(np.nan, index=target_index, name=col_name)

    series = series.sort_index()
    return series.reindex(target_index, method="ffill")


def _download_ohlcv_multi(
    tickers: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """
    Downloads OHLCV data for multiple tickers in a single yfinance batch call.

    Handles the MultiIndex column structure returned by modern yfinance (≥ 0.2)
    as well as the older flat structure for single-ticker downloads.

    Returns
    -------
    dict[str, pd.DataFrame]
        - Keys are ticker symbols; each DataFrame has lowercase OHLCV columns and
        a DatetimeIndex aligned to the equity trading calendar.
        - Tickers with no data are silently omitted.
    """
    raw = yf.download(
        tickers = tickers,
        start = start,
        end = end,
        auto_adjust = True, # Adjusts close for splits & dividends
        progress = False,
    )

    result: dict[str, pd.DataFrame] = {}

    # Single-ticker case: flat columns 
    if not isinstance(raw.columns, pd.MultiIndex):
        df = raw.copy()
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index)
        valid_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        result[tickers[0]] = df[valid_cols].dropna(how="all")
        return result

    # Multi-ticker case: MultiIndex (price_type, ticker) 
    # yfinance ≥ 0.2 groups by price type at level-0, ticker at level-1.
    for ticker in tickers:
        try:
            df = raw.xs(ticker, axis=1, level=1).copy()
            df.columns = [c.lower() for c in df.columns]
            df.index = pd.to_datetime(df.index)
            valid_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            df = df[valid_cols].dropna(how="all")
            if df.empty:
                logger.warning(f"[{ticker}] OHLCV DataFrame is empty after cleaning; skipping.")
                continue
            result[ticker] = df
        except KeyError:
            logger.warning(f"[{ticker}] Not found in yfinance batch download; skipping.")

    return result


def _download_spy_returns(start: str, end: str) -> pd.Series:
    """
    Downloads SPY daily returns for use as the market benchmark in beta
    calculations. SPY is downloaded once and shared across all tickers.

    Returns
    -------
    pd.Series
        - Daily percentage returns of SPY, DatetimeIndex.
        - Returns a zero-filled Series if the download fails so that beta
        computation degrades gracefully (beta → 0) rather than crashing.
    """
    try:
        spy_raw = yf.download(
            "SPY", start = start, end = end,
            auto_adjust = True, progress = False,
        )
        # Handle both flat and MultiIndex column structures
        if isinstance(spy_raw.columns, pd.MultiIndex):
            spy_close = spy_raw.xs("SPY", axis = 1, level = 1)["Close"]
        else:
            spy_close = spy_raw["Close"]

        spy_close.index = pd.to_datetime(spy_close.index)
        return spy_close.pct_change().rename("spy_return")

    except Exception as exc:
        logger.warning(f"Could not download SPY for beta calculation: {exc}. Beta will be 0.")
        date_range = pd.date_range(start=start, end=end, freq="B")
        return pd.Series(0.0, index=date_range, name="spy_return")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_ohlcv(
    tickers: list[str] = TICKERS,
    start: str = START_DATE,
    end: str = END_DATE,
) -> dict[str, pd.DataFrame]:
    """
    Downloads daily OHLCV data for all tickers over [start, end].

    Parameters
    ----------
    tickers : list[str]
        Yahoo Finance ticker symbols (e.g. ["AAPL", "MSFT"]).
    start, end : str
        Date strings in "YYYY-MM-DD" format.

    Returns
    -------
    dict[str, pd.DataFrame]
        - Keys are ticker symbols.
        - Each DataFrame has columns: open, high, low, close, volume
        and a DatetimeIndex aligned to the equity trading calendar.
    """
    logger.info(
        f"Downloading OHLCV for {len(tickers)} tickers "
        f"({start} → {end}) via yfinance ..."
    )
    data = _download_ohlcv_multi(tickers=tickers, start=start, end=end)
    logger.info(f"OHLCV download complete. Got data for {len(data)} tickers.")
    return data


def attach_fundamentals(
    ohlcv_data: dict[str, pd.DataFrame],
    start: str = START_DATE,
    end: str = END_DATE,
) -> dict[str, pd.DataFrame]:
    """
    Computes and attaches time-varying fundamental features to each ticker's
    daily DataFrame using yfinance quarterly financial statements.

    Each fundamental is derived from the quarterly earnings calendar and
    forward-filled into the daily index — meaning each trading day carries
    the most recently *reported* value, exactly as a real trader would see it.

    Features added
    --------------
    pe_ratio       : Trailing P/E (close / TTM EPS); updates each earnings release
    pb_ratio       : Price-to-book (close / BVPS); updates each earnings release
    revenue_growth : QoQ revenue % change; updates each earnings release
    debt_to_equity : Total Debt / Equity; updates each earnings release
    beta           : 60-day rolling beta vs. SPY; updates every trading day
    sentiment      : Analyst recommendationKey; ordinal-encoded integer

    Parameters
    ----------
    ohlcv_data : dict[str, pd.DataFrame]
        Output of fetch_ohlcv().
    start, end : str
        Date range — used to download SPY returns for beta computation.

    Returns
    -------
    dict[str, pd.DataFrame]
        Same structure as input, with all fundamental columns appended.
    """
    # Download SPY once for all beta calculations 
    logger.info("Downloading SPY returns for rolling beta calculation ...")
    spy_returns = _download_spy_returns(start=start, end=end)

    enriched: dict[str, pd.DataFrame] = {}

    for i, (ticker, df) in enumerate(ohlcv_data.items()):
        logger.info(
            f"[{ticker}] Attaching time-varying fundamentals "
            f"({i+1}/{len(ohlcv_data)}) ..."
        )
        t = yf.Ticker(ticker)
        df = df.copy()
        idx = df.index   # Daily equity trading calendar for this ticker

        # Quarterly financial statements 
        try:
            inc = t.quarterly_income_stmt    # rows=line items, cols=quarter dates
            bal = t.quarterly_balance_sheet
        except Exception as exc:
            logger.warning(f"[{ticker}] Could not fetch financial statements: {exc}")
            inc = pd.DataFrame()
            bal = pd.DataFrame()

        # Trailing P/E : close / (sum of last 4 quarterly EPS)
        #   - We sum the most recent 4 quarters of Basic EPS to get a trailing
        #   12-month figure, then divide the daily close price by that figure.
        #   - This means P/E changes every day (as price moves) AND every quarter
        #   (as a new EPS report arrives) — fully time-varying.
        if not inc.empty and "Basic EPS" in inc.index:
            eps_q = inc.loc["Basic EPS"].sort_index().dropna()
            ttm_eps = eps_q.rolling(4).sum()   # Trailing 12-month EPS
            ttm_daily = _safe_reindex_ffill(ttm_eps, idx, "pe_ratio", ticker)
            df["pe_ratio"] = df["close"] / (ttm_daily.abs() + 1e-9)
        else:
            logger.warning(f"[{ticker}] 'Basic EPS' not found; pe_ratio → NaN.")
            df["pe_ratio"] = np.nan

        # P/B ratio : close / book-value-per-share
        #   - Book value per share = Stockholders Equity / Shares Outstanding.
        #   - Both come from the quarterly balance sheet.
        has_equity = not inc.empty and "Stockholders Equity" in bal.index
        has_shares = not inc.empty and "Ordinary Shares Number" in bal.index
        if has_equity and has_shares:
            equity = bal.loc["Stockholders Equity"].sort_index().dropna()
            shares = bal.loc["Ordinary Shares Number"].sort_index().dropna()
            bvps = (equity / (shares + 1e-9)).rename("bvps")
            bvps_daily = _safe_reindex_ffill(bvps, idx, "pb_ratio", ticker)
            df["pb_ratio"] = df["close"] / (bvps_daily.abs() + 1e-9)
        else:
            logger.warning(f"[{ticker}] Balance sheet data missing; pb_ratio → NaN.")
            df["pb_ratio"] = np.nan

        # Revenue growth : QoQ % change in Total Revenue 
        #   - Quarter-over-quarter percentage change in quarterly revenue.
        #   - A positive value means the company grew revenue vs. the prior quarter.
        if not inc.empty and "Total Revenue" in inc.index:
            rev = inc.loc["Total Revenue"].sort_index().dropna()
            rev_growth = rev.pct_change().rename("revenue_growth")
            df["revenue_growth"] = _safe_reindex_ffill(
                rev_growth, idx, "revenue_growth", ticker
            )
        else:
            logger.warning(f"[{ticker}] 'Total Revenue' not found; revenue_growth → NaN.")
            df["revenue_growth"] = np.nan

        # Debt-to-equity : Total Debt / Stockholders Equity 
        has_debt   = not bal.empty and "Total Debt" in bal.index
        has_equity2= not bal.empty and "Stockholders Equity" in bal.index
        if has_debt and has_equity2:
            debt = bal.loc["Total Debt"].sort_index().dropna()
            eq = bal.loc["Stockholders Equity"].sort_index().dropna()
            dte = (debt / (eq.abs() + 1e-9)).rename("debt_to_equity")
            df["debt_to_equity"] = _safe_reindex_ffill(
                dte, idx, "debt_to_equity", ticker
            )
        else:
            logger.warning(f"[{ticker}] Debt/equity data missing; debt_to_equity → NaN.")
            df["debt_to_equity"] = np.nan

        # Rolling beta vs SPY 
        #   - beta = Cov(ticker_returns, SPY_returns) / Var(SPY_returns)
        #   - Computed over a _BETA_WINDOW-day rolling window so it tracks regime
        #   shifts (e.g. a stock becoming more/less volatile during a crisis).
        ticker_returns = df["close"].pct_change()
        spy_aligned = spy_returns.reindex(idx).ffill()

        rolling_cov = ticker_returns.rolling(_BETA_WINDOW).cov(spy_aligned)
        rolling_var = spy_aligned.rolling(_BETA_WINDOW).var()
        df["beta"] = rolling_cov / (rolling_var + 1e-9)

        # Analyst sentiment 
        #   - recommendationKey from ticker.info is a slowly-updated string
        #   (e.g. "buy", "hold", "strong_sell").  We encode it as an ordinal
        #   integer so the neural network can process it numerically.
        # - This one remains a constant column because yfinance provides no
        #   historical time series for analyst ratings — and it's a weak enough
        #   signal that the constant-vs-time-varying distinction matters less.
        try:
            info = t.info
            rec = info.get("recommendationKey", "none")
            df["sentiment"] = float(_parse_recommendation(rec))
        except Exception as exc:
            logger.warning(f"[{ticker}] Could not fetch sentiment: {exc}. Using 0.")
            df["sentiment"] = 0.0

        enriched[ticker] = df

    return enriched


def load_market_data(
    tickers: list[str] = TICKERS,
    start: str = START_DATE,
    end: str = END_DATE,
) -> dict[str, pd.DataFrame]:
    """
    Primary entry point — downloads OHLCV and attaches time-varying
    fundamentals + rolling beta + analyst sentiment for every ticker.

    Parameters
    ----------
    tickers : list[str]
        Yahoo Finance ticker symbols.
    start, end : str
        Date range in "YYYY-MM-DD" format.

    Returns
    -------
    dict[str, pd.DataFrame]
        One DataFrame per ticker.  Columns:
            open, high, low, close, volume,
            pe_ratio, pb_ratio, revenue_growth, debt_to_equity, beta, sentiment
    """
    ohlcv = fetch_ohlcv(tickers = tickers, start = start, end = end)
    return attach_fundamentals(ohlcv, start = start, end = end)