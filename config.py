"""
config.py
---------
Central configuration for the RL Portfolio Optimization project
    All hyperparameters, API keys, and global constants live here
    * Note: modify this file rather than hardcoding values elsewhere    
"""

# Tickers 
#   A diversified set of large-cap S&P 500 stocks across multiple sectors
#   * Note: add or remove any yfinance-supported symbol; the pipeline handles any list
TICKERS: list[str] = [
    "AAPL", # Technology
    "MSFT", # Technology
    "GOOGL", # Communication Services
    "AMZN", # Consumer Discretionary
    "NVDA", # Technology (Semiconductors)
    "JPM", # Financials
    "JNJ", # Healthcare
    "XOM", # Energy
    "V", # Financials (Payments)
    "UNH", # Healthcare (Insurance)
]

# Date Range 
START_DATE: str = "2024-01-01"
END_DATE: str   = "2025-12-31"

# Train / Test Split 
# Temporal split — no shuffling allowed (avoids look-ahead bias)
TRAIN_SPLIT: float = 0.8 # 80% train, 20% out-of-sample test

# Environment Hyperparameters 
WINDOW_SIZE: int = 20 # Rolling observation window (trading days)
TRANSACTION_COST: float = 0.001 # 0.1% of trade value per transaction
INITIAL_CAPITAL: float  = 100_000.0 # Starting portfolio cash in USD

# Reward Functions
#   * Note: modify this when instantiating PortfolioTradingEnv
#       Options: "pnl" | "sharpe" | "drawdown"
REWARD_FUNCTION: str    = "sharpe"
SHARPE_WINDOW: int      = 20    # Rolling window for Sharpe ratio calculation
DRAWDOWN_PENALTY: float = 0.1   # Weight applied to drawdown penalty term

# FRED API
#   Free key at: https://fred.stlouisfed.org/docs/api/api_key.html
#   Macro data if the key is not set, so everything still runs
FRED_API_KEY: str = "2ef68d2ec22dc2b87a8a0fae890cd5a7"

MACRO_SERIES: dict[str, str] = {
    "vix": "VIXCLS", # CBOE Volatility Index
    "t_bill_3m": "DTB3", # 3-Month Treasury Bill Rate
    "treasury_10y": "DGS10", # 10-Year Treasury Yield
}

# Technical Indicator Parameters 
RSI_PERIOD: int = 14
MACD_FAST: int = 12
MACD_SLOW: int = 26
MACD_SIGNAL: int = 9
BOLLINGER_PERIOD: int = 20
BOLLINGER_STD: int = 2
SMA_PERIODS: list[int] = [20, 50]
EMA_PERIOD: int = 20

# Analyst Sentiment Encoding 
#   yfinance returns recommendationKey as a string; we map it to an ordinal integer
SENTIMENT_MAP: dict[str, int] = {
    "strong_buy": 2,
    "buy": 1,
    "hold": 0,
    "sell": -1,
    "strong_sell": -2,
    "none": 0, # Fallback for tickers with no analyst coverage
}