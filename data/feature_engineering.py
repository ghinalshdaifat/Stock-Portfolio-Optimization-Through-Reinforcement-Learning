"""
data/feature_engineering.py
----------------------------
Computes technical indicators for each ticker using the `ta` library.

Indicators computed
-------------------
    Momentum   : RSI (14-period)
    Trend      : MACD line, MACD Signal, MACD Histogram
                 SMA-20, SMA-50, EMA-20
    Volatility : Bollinger Bands (upper, middle, lower, bandwidth)

All indicator columns are appended to the per-ticker DataFrames produced
by data/market_data.py.  Rows at the start of each series that fall within
the longest indicator warm-up period (MACD slow window = 26 days by default)
are dropped to ensure every returned row has complete, non-NaN features.

Why these indicators?
---------------------
- RSI captures overbought / oversold momentum — a classic entry / exit signal.
- MACD measures trend direction and momentum change via two EMA crossovers.
- SMAs provide long- and short-term trend context.
- Bollinger Bands encode volatility regime and price extremes relative to a
  moving average, which are useful signals for mean-reversion or breakout strategies.
"""

import logging

import pandas as pd
from ta.momentum  import RSIIndicator
from ta.trend     import MACD, SMAIndicator, EMAIndicator
from ta.volatility import BollingerBands

from config import (
    RSI_PERIOD,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BOLLINGER_PERIOD, BOLLINGER_STD,
    SMA_PERIODS, EMA_PERIOD,
)

logger = logging.getLogger(__name__)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes and appends technical indicators to a single-ticker DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'close' column.  Other OHLCV and fundamental columns
        are left untouched.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with additional indicator columns.  Any rows where
        indicators are NaN (due to warm-up periods at the start of the series)
        are dropped before returning.

    New columns added
    -----------------
        rsi
        macd, macd_signal, macd_diff
        sma_20, sma_50
        ema_20
        bb_upper, bb_middle, bb_lower, bb_width
    """
    close = df["close"]
    df = df.copy()

    # Momentum: RSI 
    # RSI oscillates between 0 and 100.
    # Traditionally: RSI > 70 → overbought, RSI < 30 → oversold.
    rsi_ind    = RSIIndicator(close=close, window=RSI_PERIOD)
    df["rsi"]  = rsi_ind.rsi()

    # Trend: MACD 
    # MACD line  = EMA(fast) − EMA(slow)
    # Signal     = EMA(MACD, signal_period)
    # Histogram  = MACD − Signal  (positive → bullish momentum)
    macd_ind         = MACD(
        close=close,
        window_fast=MACD_FAST,
        window_slow=MACD_SLOW,
        window_sign=MACD_SIGNAL,
    )
    df["macd"]        = macd_ind.macd()
    df["macd_signal"] = macd_ind.macd_signal()
    df["macd_diff"]   = macd_ind.macd_diff()   # Histogram

    # Trend: Simple Moving Averages 
    for period in SMA_PERIODS:
        sma_ind          = SMAIndicator(close=close, window=period)
        df[f"sma_{period}"] = sma_ind.sma_indicator()

    # Trend: Exponential Moving Average 
    ema_ind            = EMAIndicator(close=close, window=EMA_PERIOD)
    df[f"ema_{EMA_PERIOD}"] = ema_ind.ema_indicator()

    # Volatility: Bollinger Bands
    # Bands = SMA ± (std_dev × BOLLINGER_STD).
    # bb_width = (upper − lower) / middle  (normalized band width)
    bb_ind         = BollingerBands(
        close=close,
        window=BOLLINGER_PERIOD,
        window_dev=BOLLINGER_STD,
    )
    df["bb_upper"]  = bb_ind.bollinger_hband()
    df["bb_middle"] = bb_ind.bollinger_mavg()
    df["bb_lower"]  = bb_ind.bollinger_lband()
    df["bb_width"]  = bb_ind.bollinger_wband()   # Percentage bandwidth

    ta_cols = [
        "rsi", "macd", "macd_signal", "macd_diff",
        "bb_upper", "bb_middle", "bb_lower", "bb_width",
        f"ema_{EMA_PERIOD}"
    ] + [f"sma_{p}" for p in SMA_PERIODS]

    # Drop warm-up rows 
    n_before = len(df)
    df = df.dropna(subset=ta_cols)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logger.debug(
            f"Dropped {n_dropped} warm-up rows (indicator look-back period)."
        )

    return df


def engineer_features(
    market_data: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """
    Applies add_technical_indicators() to every ticker in the market data dict.

    Parameters
    ----------
    market_data : dict[str, pd.DataFrame]
        Output of data.market_data.load_market_data().

    Returns
    -------
    dict[str, pd.DataFrame]
        Same structure as input, with all technical indicator columns added.
    """
    engineered: dict[str, pd.DataFrame] = {}

    for ticker, df in market_data.items():
        logger.info(f"[{ticker}] Computing technical indicators ...")
        engineered[ticker] = add_technical_indicators(df)

    logger.info("Feature engineering complete.")
    return engineered