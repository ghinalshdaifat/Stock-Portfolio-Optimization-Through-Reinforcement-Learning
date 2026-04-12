"""
train/data_utils.py
--------------------
Shared data-loading utilities for all training scripts.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_feature_cols(data_dir: Path) -> list[str]:
    """
    Reads the shared feature column list saved by the data pipeline.

    Parameters
    ----------
    data_dir : Path
        Directory containing feature_cols.txt (e.g. data/saved/full/).

    Returns
    -------
    list[str]
    """
    path = Path(data_dir) / "feature_cols.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"feature_cols.txt not found at {path}. "
            "Run the data pipeline first."
        )
    with open(path) as f:
        cols = [line.strip() for line in f if line.strip()]
    logger.info(f"Loaded {len(cols)} feature columns from {path}")
    return cols


def load_all_tickers(
    tickers: list[str],
    split: str,
    data_dir: Path,
) -> dict[str, pd.DataFrame]:
    """
    Loads CSVs for all tickers and returns a dict keyed by ticker symbol.

    Parameters
    ----------
    tickers  : list of ticker symbols
    split    : "train" or "test"
    data_dir : directory containing the CSV files

    Returns
    -------
    dict[str, pd.DataFrame] — each DataFrame has DatetimeIndex
    """
    data_dir = Path(data_dir)
    dfs: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = data_dir / f"{ticker}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")
        dfs[ticker] = pd.read_csv(path, index_col=0, parse_dates=True)
        logger.info(f"  Loaded {ticker}_{split}.csv — {len(dfs[ticker])} rows")
    return dfs
