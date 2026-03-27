"""
data/pipeline.py
----------------
Orchestrates the full data pipeline from raw downloads to RL-ready datasets.

Pipeline stages
---------------
    1.  Download OHLCV + fundamentals + sentiment  (data.market_data)
    2.  Compute technical indicators                (data.feature_engineering)
    3.  Download macro indicators from FRED         (data.macro_data)
    4.  Merge and align all sources on the equity trading calendar
    5.  Normalize features with MinMaxScaler        (fit on train split only!)
    6.  Split into train / test sets (temporal, no shuffling)

Typical usage
-------------
    from data.pipeline import build_dataset

    datasets = build_dataset()
    ticker_data = datasets["AAPL"]

    # Pass directly to the Gym environment:
    from env.trading_env import PortfolioTradingEnv
    env = PortfolioTradingEnv(
        df           = ticker_data["train_df"],
        feature_cols = ticker_data["feature_cols"],
        reward_fn    = "sharpe",
    )
"""

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from data.market_data       import load_market_data
from data.macro_data        import fetch_macro_data
from data.feature_engineering import engineer_features
from config                 import TICKERS, START_DATE, END_DATE, TRAIN_SPLIT

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _align_macro(
    ticker_df: pd.DataFrame,
    macro_df:  pd.DataFrame,
) -> pd.DataFrame:
    """
    Joins macro columns onto the ticker's trading-calendar index.

    FRED series are published on a different (sometimes daily, sometimes weekly)
    schedule.  We reindex to the equity calendar and forward-fill any gaps so
    every trading day has a macro value.

    Parameters
    ----------
    ticker_df : pd.DataFrame
        Ticker-level DataFrame whose index defines the equity trading calendar.
    macro_df : pd.DataFrame
        Output of fetch_macro_data() with a full calendar-day DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        ticker_df with macro columns concatenated on the right.
    """
    macro_aligned = macro_df.reindex(ticker_df.index, method="ffill")
    return pd.concat([ticker_df, macro_aligned], axis=1)


def _normalize(
    df:           pd.DataFrame,
    feature_cols: list[str],
    train_split:  float = TRAIN_SPLIT,
) -> tuple[pd.DataFrame, MinMaxScaler]:
    """
    Applies min-max normalization to feature columns.

    IMPORTANT: The scaler is fit exclusively on the training portion of the
    data to prevent look-ahead bias.  The same fitted scaler is then used to
    transform the test split.  This mirrors how normalization should work in a
    real deployment scenario.

    Parameters
    ----------
    df : pd.DataFrame
        Complete DataFrame (train + test combined).
    feature_cols : list[str]
        Columns to normalize.  Excluded: 'close' (used for P&L in the env).
    train_split : float
        Fraction of rows considered training data.

    Returns
    -------
    (pd.DataFrame, MinMaxScaler)
        Normalized DataFrame and the fitted scaler (save this for inference).
    """
    scaler  = MinMaxScaler(feature_range=(0.0, 1.0))
    n_train = int(len(df) * train_split)

    # Fit on training data only ← critical for avoiding look-ahead bias
    scaler.fit(df[feature_cols].iloc[:n_train])

    df = df.copy()
    df[feature_cols] = scaler.transform(df[feature_cols])
    return df, scaler


def _fill_fundamental_nans(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills NaN values in fundamental columns with their column medians.

    Some tickers (especially newer listings) may not have analyst coverage or
    may have missing P/E data.  Rather than dropping entire rows, we impute
    with the column median, which is more robust to outliers than the mean.
    """
    fundamental_cols = [
        "pe_ratio", "pb_ratio", "revenue_growth", "debt_to_equity", "beta"
    ]
    df = df.copy()
    for col in fundamental_cols:
        if col in df.columns and df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.debug(f"  Imputed '{col}' NaNs with median={median_val:.4f}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(
    tickers:   list[str] = TICKERS,
    start:     str       = START_DATE,
    end:       str       = END_DATE,
    normalize: bool      = True,
) -> dict[str, dict]:
    """
    Full end-to-end data pipeline.

    Parameters
    ----------
    tickers : list[str]
        Yahoo Finance ticker symbols to process.
    start, end : str
        Date range in "YYYY-MM-DD" format.
    normalize : bool
        If True, applies min-max normalization to all feature columns
        (fit on train split only).

    Returns
    -------
    dict[str, dict]
        Keys are ticker symbols.  Each value is a dict containing:

        "df"           : pd.DataFrame    — full normalized DataFrame (train + test)
        "feature_cols" : list[str]       — feature column names (excludes 'close')
        "scaler"       : MinMaxScaler    — fitted scaler (None if normalize=False)
        "train_df"     : pd.DataFrame    — training split (temporal, 80 %)
        "test_df"      : pd.DataFrame    — out-of-sample test split (20 %)
        "n_features"   : int             — number of features (obs_dim / window_size)
        "obs_dim"      : int             — total observation dimension for the Gym env

    Example
    -------
    >>> from data.pipeline import build_dataset
    >>> datasets = build_dataset(tickers=["AAPL"], normalize=True)
    >>> print(datasets["AAPL"]["obs_dim"])   # e.g., 460 = 20 days × 23 features
    """
    
    logger.info("=" * 60)
    logger.info("RL Portfolio Optimizer — Data Pipeline Starting")
    logger.info("=" * 60)

    # Stage 1: Market data 
    logger.info("[1/3] Downloading market data (OHLCV + time-varying fundamentals) ...")
    market_data = load_market_data(tickers=tickers, start=start, end=end)

    # Stage 2: Technical indicators 
    logger.info("[2/3] Engineering technical indicators ...")
    enriched = engineer_features(market_data)

    # Stage 3: Macro data 
    logger.info("[3/3] Downloading macro data from FRED ...")
    macro_df = fetch_macro_data(start=start, end=end)

    # Merge, normalize, split
    datasets: dict[str, dict] = {}
    from config import WINDOW_SIZE

    for ticker, df in enriched.items():
        logger.info(f"[{ticker}] Merging all sources ...")

        # Attach macro columns aligned to this ticker's trading calendar
        df = _align_macro(df, macro_df)

        # Impute NaN fundamentals (constant columns, so dropna would lose all rows)
        df = _fill_fundamental_nans(df)

        # Drop any remaining NaN rows (shouldn't be many at this point)
        df = df.dropna()

        if len(df) == 0:
            logger.warning(f"[{ticker}] No data remaining after cleaning; skipping.")
            continue

        # Feature columns = everything except 'close'.
        #   - 'close' is kept raw so the environment can compute P&L accurately.
        feature_cols = [c for c in df.columns if c != "close"]

        if normalize:
            df, scaler = _normalize(df, feature_cols)
        else:
            scaler = None

        # Temporal train / test split
        #   * Note: NEVER shuffle time-series data for RL — the agent must learn from
        #   past data and be evaluated on future unseen data only.
        n_train  = int(len(df) * TRAIN_SPLIT)
        train_df = df.iloc[:n_train].copy()
        test_df  = df.iloc[n_train:].copy()

        n_features = len(feature_cols)
        obs_dim    = WINDOW_SIZE * n_features

        datasets[ticker] = {
            "df":           df,
            "feature_cols": feature_cols,
            "scaler":       scaler,
            "train_df":     train_df,
            "test_df":      test_df,
            "n_features":   n_features,
            "obs_dim":      obs_dim,
        }

        logger.info(
            f"[{ticker}] Ready — {len(df)} days | "
            f"{len(train_df)} train / {len(test_df)} test | "
            f"{n_features} features | obs_dim={obs_dim}"
        )

    logger.info("=" * 60)
    logger.info(f"Pipeline complete. {len(datasets)} tickers processed.")
    logger.info("=" * 60)

    return datasets


def get_feature_names(datasets: dict[str, dict]) -> list[str]:
    """
    Convenience function: returns the feature column list for the first ticker.
    All tickers share the same feature schema so this is always consistent.
    """
    first_key = next(iter(datasets))
    return datasets[first_key]["feature_cols"]