# Stock Portfolio Optimization with Reinforcement Learning

This project trains Reinforcement Learning agents (PPO and SAC) to dynamically allocate a portfolio across a diversified basket of 29 S&P 500 stocks. Agents are trained on a decade of market data (2015–2024) and evaluated out-of-sample on 2025.

---

## Project Structure

```
.
├── config.py                     # Global constants: tickers, dates, hyperparams
├── main.py                       # Full pipeline orchestration script
├── run_full_pipeline.sh          # SLURM job script (data + PPO + SAC)
├── requirements.txt
│
├── data/
│   ├── market_data.py            # OHLCV + SimFin fundamentals via yfinance
│   ├── macro_data.py             # VIX, T-Bill, 10Y Treasury from FRED
│   ├── feature_engineering.py   # RSI, MACD, Bollinger Bands, SMAs/EMAs, beta
│   ├── pipeline.py               # End-to-end pipeline: download → engineer → normalize → split
│   └── saved/
│       ├── full/                 # Normalized CSVs without quarterly fundamentals (~2716 days)
│       └── fund/                 # Normalized CSVs with quarterly fundamentals (~1319 days)
│
├── env/
│   └── trading_env.py            # Custom Gymnasium multi-asset trading environment
│
├── train/
│   ├── data_utils.py             # Shared CSV loaders used by all training scripts
│   ├── train_ppo.py              # Single-ticker PPO across all reward functions
│   ├── train_sac.py              # Single-ticker SAC across all reward functions
│   ├── train_ppo_multi_asset.py  # Multi-asset PPO (all 29 tickers simultaneously)
│   └── train_sac_multi_asset.py  # Multi-asset SAC (all 29 tickers simultaneously)
│
├── tests/
│   └── test_env.py
└── logs/                         # SLURM .log / .err output files
```

---

## Data Pipeline

Four pipeline variants are built in `main.py`:

| Variant | Fundamentals | Approx. trading days | Feature count |
|---|---|---|---|
| A — normalized | No | ~2716 | 20 |
| B — normalized | Yes | ~1319 | 24 |
| A — raw | No | ~2716 | 20 |
| B — raw | Yes | ~1319 | 24 |

**Pipeline stages** (`data/pipeline.py`):

1. **Market data** — OHLCV + rolling beta via `yfinance`; quarterly P/E, P/B, revenue growth, D/E via SimFin
2. **Feature engineering** — RSI, MACD, Bollinger Bands, SMA/EMA, rolling volatility, rolling beta
3. **Macro data** — VIX (`VIXCLS`), 3-month T-Bill (`DTB3`), 10Y Treasury (`DGS10`) from FRED
4. **Merge & split** — aligned to equity trading calendar; date-based split at `2025-01-01` (train = 2015–2024, test = 2025)
5. **Normalization** — `MinMaxScaler` fit on training data only to prevent look-ahead bias

Each stage emits a timed log line, e.g.:
```
INFO | [1/3] Downloading market data (OHLCV + time-varying fundamentals) ...
INFO | [1/3] Market data done. (42.3s)
INFO | [2/3] Engineering technical indicators ...
INFO | [2/3] Feature engineering done. (8.1s)
INFO | [3/3] Downloading macro data from FRED ...
INFO | [3/3] Macro data done. (3.7s)
INFO | Pipeline complete. 29 tickers processed.
INFO | Total pipeline time: 54.2s
```

---

## Environment — `PortfolioTradingEnv`

**MDP formulation:**

| Component | Description |
|---|---|
| **State** $s_t$ | Flattened rolling window: shape `(WINDOW_SIZE × n_assets × n_features,)` |
| **Action** $a_t$ | `Box(-1, 1, shape=(n_assets,))` — per-asset buy/sell fraction |
| **Reward** $r_t$ | Configurable: `"pnl"`, `"sharpe"`, or `"drawdown"` |
| **Episode** | One full pass through the aligned DataFrames |

**Trading mechanics:**
- `a[i] > 0` → BUY: spend fraction `a[i]` of available cash on asset `i`
- `a[i] < 0` → SELL: liquidate fraction `|a[i]|` of held shares of asset `i`
- `a[i] = 0` → HOLD
- Sells execute first (freeing cash), then buys
- Every trade incurs `TRANSACTION_COST × trade_value` (default: 0.1%)
- If total buy fractions exceed 1, they are normalized so total spend ≤ cash

**Key config** (`config.py`):

```python
TICKERS          = [29 S&P 500 stocks across 6 sectors]
START_DATE       = "2015-01-01"
END_DATE         = "2025-12-31"
TEST_START_DATE  = "2025-01-01"
WINDOW_SIZE      = 20          # rolling observation window (trading days)
TRANSACTION_COST = 0.001       # 0.1% per trade
INITIAL_CAPITAL  = 100_000.0   # USD
```

---

## Training Scripts

All training scripts are in `train/` and share `data_utils.py` for CSV loading.

### Multi-asset (recommended)

Train a single agent on all 29 tickers simultaneously:

```bash
# PPO
python train/train_ppo_multi_asset.py --reward all --timesteps 200000

# SAC
python train/train_sac_multi_asset.py --reward all --timesteps 200000

# Single reward only
python train/train_ppo_multi_asset.py --reward sharpe --timesteps 200000
```

### Single-ticker

Train a separate agent per ticker:

```bash
python train/train_ppo.py --reward all --timesteps 100000
python train/train_sac.py --reward all --timesteps 100000
```

### Reward functions

| Key | Description |
|---|---|
| `pnl` | Raw single-step portfolio return |
| `sharpe` | Rolling Sharpe ratio (risk-adjusted, default) |
| `drawdown` | P&L penalized by current drawdown from peak |

### Time logging

Every training script logs elapsed time for each major step:

```
INFO | [PPO_multi | multi_sharpe] Training on 29 assets for 200,000 steps ...
INFO | [PPO_multi | multi_sharpe] Done in 381.4s — 524 steps/sec
INFO | [PPO_multi | sharpe] Evaluating on test data ...
INFO | [PPO_multi | sharpe] Evaluation done. (2.1s)
INFO | Total run time: 1163.2s (19.4 min)
```

Results are saved to `results/ppo_multi/` or `results/sac_multi/`:
- `models/` — saved `.zip` model per reward function
- `logs/` — TensorBoard event files
- `metrics.csv` — evaluation metrics (return, Sharpe, drawdown, beat-B&H flag)

---

## Running on the HPC Cluster

### Full pipeline (data + PPO + SAC)

```bash
sbatch run_full_pipeline.sh
```

The job runs three sequential steps:
1. `main.py` — downloads all data and saves CSVs to `data/saved/`
2. `train/train_ppo_multi_asset.py` — trains PPO on all reward functions
3. `train/train_sac_multi_asset.py` — trains SAC on all reward functions

**SLURM settings** (in `run_full_pipeline.sh`):

| Setting | Value |
|---|---|
| CPUs | 8 |
| Memory | 32 GB |
| Time limit | 4 hours |
| Account | `torch_pr_932_general` |

### Monitor progress

```bash
# Live log output
tail -f logs/rl_portfolio_<jobid>.log

# Job status
squeue --me
```

---

## Setup

### Prerequisites

- Conda environment `rl_env` at `/scratch/hy1331/.conda/envs/rl_env/`
- SimFin API key (free at https://simfin.com) — set in `config.py`
- FRED API key (free at https://fred.stlouisfed.org) — set in environment or `config.py`

### Install dependencies

```bash
conda activate rl_env
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---|---|
| `yfinance` | OHLCV market data |
| `simfin` | 10-year quarterly fundamentals |
| `fredapi` | Macro indicators (VIX, yields) |
| `ta` | Technical indicators |
| `gymnasium` | RL environment interface |
| `stable-baselines3` | PPO and SAC implementations |
| `tensorboard` | Training curve visualization |
| `scikit-learn` | Feature normalization |

---

## Extending the Project

### Custom neural architectures
The default `MlpPolicy` has no temporal memory. Replace it with an LSTM or Temporal Convolutional Network (TCN) via a SB3 custom feature extractor to exploit the sequential structure of `WINDOW_SIZE=20` observations.

### Hyperparameter tuning
Integrate **Optuna** to sweep learning rate, batch size, entropy coefficient, etc. Financial environments are noisy — a higher `ent_coef` early in training helps prevent the agent collapsing into "always buy" or "always sell".

### Advanced reward shaping
Try **Sortino ratio** (penalizes only downside volatility) or **Differential Sharpe** (smooth, online approximation) in `env/trading_env.py`.

### Walk-forward validation
The static 2015–2024 / 2025 split can be extended to rolling walk-forward windows (e.g., train 2015–2018 → test 2019, train 2016–2019 → test 2020) to verify the agent generalizes across different macro regimes.
