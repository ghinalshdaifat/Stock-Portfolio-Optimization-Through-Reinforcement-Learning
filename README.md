# Stock Portfolio Optimization with Reinforcement Learning

This project trains a Reinforcement Learning (RL) agent to dynamically allocate portfolio weights across a diversified basket of S&P 500 stocks. 

## 🚀 Current Progress (What is Done)

We have built a robust, end-to-end data pipeline and established working RL baselines.

1. **Comprehensive Data Pipeline** (`data/`)
   - **Market Data**: Downloads daily OHLCV and parses analyst sentiment via `yfinance`.
   - **Macro Data**: Pulls VIX, 3-Month T-Bill, and 10Y Treasury yields from FRED.
   - **Fundamentals**: Fetches 10 years of quarterly financial statements (P/E, P/B, Revenue Growth, D/E) via the SimFin API.
   - **Feature Engineering**: Computes technical indicators (RSI, MACD, Bollinger Bands, SMAs/EMAs).
   - **Clean Train/Test Split**: Explicit date-based split. Trains on a massive 10-year bull/bear cycle (2015–2024), tests on out-of-sample 2025 data. 

2. **Custom Gym Environment** (`env/trading_env.py`)
   - Full `gymnasium` compatibility for stable-baselines3.
   - Computes realistic transaction costs.
   - Configurable reward functions (e.g., Sharpe Ratio, PnL, Drawdown penalties).

3. **HPC SLURM Setup** (`run_main.sh`)
   - Fully configured SBATCH script for cluster execution.
   - Includes custom `TMPDIR` and `PIP_CACHE_DIR` routing to bypass strict `/tmp` and home directory storage quotas when pip installing heavy packages (like PyTorch and `stable-baselines3`).

4. **Baselines & Automated Visualization** (`main.py`)
   - Automatically runs PPO, SAC, and Random baselines in a smoke-test for a designated focus ticker.
   - Calculates a pure Buy-and-Hold baseline for all tickers globally.
   - Generates and exports extensive plots (portfolio value trajectories, action distribution KDEs, observation heatmaps, and results comparisons) directly to `data/saved/plots/`.

---

## 🛠️ How to Teammates Should Expand This Pipeline

Currently, the model runs a "smoke test" on a single focus ticker (AAPL) using out-of-the-box `stable-baselines3` Multi-Layer Perceptron (MLP) policies. To make this a state-of-the-art trading agent, teammates should focus on the following:

### 1. Evolve to a True Multi-Asset Environment
Right now, the environment trains an agent on a single asset at a time. 
- **Action**: Modify the `PortfolioTradingEnv` state-space and action-space to handle simultaneously trading *all* $N$ tickers. 
- **Hint**: The action space should output a vector of length $N+1$ (weights for $N$ stocks + cash) that sums to 1. You may need a Softmax layer or Dirichlet distribution at the output.

### 2. Custom Neural Network Architectures
Financial time-series data is highly sequential, and MLPs lack temporal memory.
- **Action**: Build a custom feature extractor in `stable-baselines3`.
- **Recommendation**: Replace the `MlpPolicy` with an LSTM, GRU, or Temporal Convolutional Network (TCN) to capture sequence relationships inside the `WINDOW_SIZE`.

### 3. Hyperparameter Tuning
The current PPO and SAC baselines use arbitrary default hyperparameters for 2,000 steps.
- **Action**: Integrate **Optuna** to sweep hyperparameters (learning rate, batch size, clip range, entropy coefficient, etc.).
- **Hint**: Financial environments are extremely noisy, so setting a higher entropy coefficient early on helps prevent the agent from collapsing into a deterministic "always buy" or "always sell" local optimum.

### 4. Advanced Reward Shaping
The reward function dictates the agent's behavior. Right now we use a basic Sharpe ratio calculation.
- **Action**: Experiment with advanced shapes in `config.py` like *Sortino Ratio* (which only penalizes downside volatility) or Differential Sharpe Ratio.
- **Hint**: Ensure you balance the trade-off of absolute return versus risk-adjusted metrics.

### 5. Walk-Forward / Cross Validation
A static 2015-2024 train / 2025 test split is vulnerable to historical over-fitting.
- **Action**: Expand `main.py` to do rolling Walk-Forward Optimization (e.g., Train 2015-2018 -> Test 2019, Train 2016-2019 -> Test 2020) to prove the agent generalizes consistently across varying macroeconomic regimes.

## 💻 Running the Code

To execute the entire pipeline, extract the data, train baselines, and generate plots on the cluster:

```bash
sbatch run_main.sh
```

Check the generated results in:
- `/data/saved/full/` (Clean technical/macro datasets)
- `/data/saved/fund/` (Rich datasets including fundamentals)
- `/data/saved/plots/` (Visualizations)

## 🆕 Multi-Asset Portfolio Support

- The environment (`env/trading_env.py`) now natively supports **multi-asset trading**. The agent observes all available tickers at each step and can buy, sell, or hold any combination of assets simultaneously.
- The action space is a vector of size $N$ (number of assets), where each entry represents the buy/sell/hold action for a specific stock. The environment handles fractional trading, cash management, and transaction costs for the entire portfolio.
- All baselines and plotting code in `main.py` have been updated to work with the new multi-asset state and action spaces.
- Example usage for multi-asset training:

```python
# Prepare a dict of DataFrames for all tickers
dfs = {ticker: d["train_df"] for ticker, d in datasets.items()}
feature_cols = datasets[FOCUS_TICKER]["feature_cols"]

# Create the multi-asset environment
train_env = PortfolioTradingEnv(
    dfs=dfs,
    feature_cols=feature_cols,
    reward_fn="sharpe",
)
```

- The observation returned by the environment is now shaped as `(window_size, n_assets, n_features)` (flattened for the agent), and the action space is `Box(-1, 1, shape=(n_assets,))`.
- All plotting and analysis code has been updated to handle the new observation and action shapes.