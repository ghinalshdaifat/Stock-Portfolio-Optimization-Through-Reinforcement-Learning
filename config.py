"""
config.py
---------
Central configuration for the RL Portfolio Optimization project.
All hyperparameters, API keys, and global constants live here.
Modify this file rather than hardcoding values elsewhere.
"""

# ── Tickers ───────────────────────────────────────────────────────────────────
# A widely diversified set of ~30 large-cap S&P 500 stocks across multiple sectors
# to provide broad, mixed-reality market cycles for robust RL training.
TICKERS: list[str] = [
    # Technology / Communication
    "AAPL", "MSFT", "GOOG", "NVDA", "META", "CSCO",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "SBUX",
    # Healthcare
    "JNJ", "UNH", "LLY", "PFE", "MRK",
    # Financials (SimFin compatible)
    "V", "MA", "JPM", "BAC", "MS",
    # Consumer Staples
    "PG", "KO", "WMT", "PEP",
    # Energy / Industrials
    "XOM", "CVX", "BA", "CAT"
]

# ── Date Range ────────────────────────────────────────────────────────────────
# Expanded to ~10 years of history to train across varied macro environments
START_DATE: str = "2015-01-01"
END_DATE: str   = "2025-12-31"

# ── Train / Test Split ────────────────────────────────────────────────────────
# Date-based split — train on 2015 through 2024, test on 2025.
# This is more rigorous than a percentage split for time-series data because
# the boundary is fixed regardless of how many rows survive the dropna() trim.
# The agent learns on an entire decade of market conditions and is evaluated on
# a completely unseen year — a clean out-of-sample setup.
TEST_START_DATE: str  = "2025-01-01"   # first date of the test period
TRAIN_SPLIT: float    = 0.8            # kept for reference / legacy use

# ── Environment Hyperparameters ───────────────────────────────────────────────
WINDOW_SIZE: int        = 20          # Rolling observation window (trading days)
                                      # Agent sees past 20 trading days of features per asset.
                                      # For 29 assets × 20 features: 29 × 20 × 20 = 11,600-dim observation
TRANSACTION_COST: float = 0.002       # 0.2% of trade value (commission ~0.1% + bid-ask ~0.1%)
                                      # Realistic for S&P 500 large-caps; lower if using rebate programs
INITIAL_CAPITAL: float  = 100_000.0   # Starting portfolio cash in USD

# ── Reward Functions ──────────────────────────────────────────────────────────
# Your teammates can toggle this when instantiating PortfolioTradingEnv.
# Options: "pnl" | "sharpe" | "drawdown" | "all" (combines all three equally weighted)
REWARD_FUNCTION: str    = "all"
SHARPE_WINDOW: int      = 20    # Rolling window for Sharpe ratio calculation
DRAWDOWN_PENALTY: float = 0.1   # Weight applied to drawdown penalty term

# ── SimFin API ────────────────────────────────────────────────────────────────
# Free key at: https://simfin.com/api/v2/documentation
# SimFin provides historical quarterly financial statements going back ~10 years
# for all S&P 500 stocks — unlike yfinance which only returns the last 4-5
# quarters.  This is used instead of yfinance for P/E, P/B, revenue growth,
# and debt-to-equity, enabling the full 2023-2025 date range.
SIMFIN_API_KEY: str = "22dcae1f-3b5f-42be-8817-1d4144cebdd0"

# Local directory where SimFin caches bulk-downloaded data.
# SimFin downloads full datasets in one shot and caches them locally —
# subsequent pipeline runs load from disk (very fast, no API calls).
SIMFIN_DATA_DIR: str = "~/simfin_data"

# ── FRED API ──────────────────────────────────────────────────────────────────
# Free key at: https://fred.stlouisfed.org/docs/api/api_key.html
# Leave as-is during development — the pipeline falls back to zero-filled
# macro data if the key is not set, so everything still runs.
FRED_API_KEY: str = "2ef68d2ec22dc2b87a8a0fae890cd5a7"

MACRO_SERIES: dict[str, str] = {
    "vix":          "VIXCLS",   # CBOE Volatility Index
    "t_bill_3m":    "DTB3",     # 3-Month Treasury Bill Rate
    "treasury_10y": "DGS10",    # 10-Year Treasury Yield
}

# ── Technical Indicator Parameters ───────────────────────────────────────────
RSI_PERIOD:      int       = 14
MACD_FAST:       int       = 12
MACD_SLOW:       int       = 26
MACD_SIGNAL:     int       = 9
BOLLINGER_PERIOD:int       = 20
BOLLINGER_STD:   int       = 2
SMA_PERIODS:     list[int] = [20, 50]
EMA_PERIOD:      int       = 20

# ── Analyst Sentiment Encoding ────────────────────────────────────────────────
# yfinance returns recommendationKey as a string; we map it to an ordinal integer.
SENTIMENT_MAP: dict[str, int] = {
    "strong_buy":  2,
    "buy":         1,
    "hold":        0,
    "sell":       -1,
    "strong_sell": -2,
    "none":        0,   # fallback for tickers with no analyst coverage
}