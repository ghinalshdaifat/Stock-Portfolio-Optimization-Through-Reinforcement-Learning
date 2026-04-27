# Stock Portfolio Optimization with Reinforcement Learning

This project trains Reinforcement Learning agents (PPO and SAC) to dynamically allocate a portfolio across 29 diversified S&P 500 stocks. Agents are trained on a decade of market data (2015–2024) and evaluated out-of-sample on 2025.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Prerequisites](#prerequisites)
3. [Setup](#setup)
4. [Configuration — What to Change Before Running](#configuration--what-to-change-before-running)
5. [Running the Pipeline](#running-the-pipeline)
6. [Monitoring and Evaluating Results](#monitoring-and-evaluating-results)
7. [Training Details](#training-details)
8. [Environment — MDP Formulation](#environment--mdp-formulation)
9. [Data Pipeline](#data-pipeline)
10. [Extending the Project](#extending-the-project)

---

## Project Structure

```
.
├── config.py                        # Global constants: tickers, dates, API keys, hyperparams
├── main.py                          # Data pipeline orchestration (downloads + engineers features)
├── conftest.py                      # Pytest sys.path fix — required for test discovery
├── run_full_pipeline.sh             # SLURM job: data pipeline → PPO → SAC → drawdown sweep
├── setup_env.sh                     # SLURM job: create conda environment
├── requirements.txt                 # Pip dependencies
├── environment.yml                  # Conda environment spec
│
├── data/
│   ├── market_data.py               # OHLCV + analyst sentiment via yfinance
│   ├── macro_data.py                # VIX, 3-month T-Bill, 10Y Treasury from FRED
│   ├── feature_engineering.py       # RSI, MACD, Bollinger Bands, SMA/EMA, rolling beta
│   ├── simfin_data.py               # Quarterly fundamentals (P/E, P/B, D/E) via SimFin
│   ├── pipeline.py                  # End-to-end: download → engineer → merge → split → normalize
│   └── saved/
│       ├── full/                    # Normalized CSVs without quarterly fundamentals (~2716 days)
│       └── fund/                    # Normalized CSVs with quarterly fundamentals (~1319 days)
│
├── env/
│   └── trading_env.py               # Custom Gymnasium multi-asset trading environment
│
├── train/
│   ├── training_config.py           # TrainingConfig dataclass + presets (PPO/SAC hyperparams)
│   ├── config_factory.py            # Factory: create envs, models, print configs
│   ├── data_utils.py                # Shared CSV loaders (load_all_tickers, load_feature_cols)
│   ├── train_ppo_multi_asset.py     # Train PPO on all 29 tickers simultaneously
│   ├── train_sac_multi_asset.py     # Train SAC on all 29 tickers simultaneously
│   └── sweep_drawdown_penalty.py    # Sweep drawdown penalty coefficient (0.1 → 2.0)
│
├── eval/
│   ├── evaluate_logs.py             # Parse training logs → summary tables + plots
│   └── output/                      # Generated plots and CSVs (results.csv, summary_table.csv)
│
├── results/
│   ├── ppo_multi/                   # PPO training logs and metrics.csv
│   ├── sac_multi/                   # SAC training logs and metrics.csv
│   └── drawdown_penalty_sweep/      # Sweep results (sweep_results.csv + logs)
│
├── tests/
│   └── test_env.py                  # Pytest suite for PortfolioTradingEnv
│
└── logs/                            # SLURM .log / .err output files
```

---

## Prerequisites

- Access to an HPC cluster running SLURM
- A **SimFin API key** (free) — provides 10 years of quarterly financial statements for all S&P 500 stocks. Register at [simfin.com](https://simfin.com).
- A **FRED API key** (free) — provides macro indicators (VIX, T-Bill, Treasury yields). Register at [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html).

---

## Setup

### 1. Clone the repository to your cluster

```bash
git clone <repo-url> /scratch/<your-netid>/Stock-Portfolio-Optimization-RL
cd /scratch/<your-netid>/Stock-Portfolio-Optimization-RL
```

### 2. Set your API keys and file paths

Before running anything, open [config.py](config.py) and update the following values:

```python
SIMFIN_API_KEY = "your-simfin-key-here"
SIMFIN_DATA_DIR = "~/simfin_data"           # where SimFin caches bulk downloads
FRED_API_KEY = "your-fred-key-here"
```

SimFin downloads its full dataset once and caches it to `SIMFIN_DATA_DIR` — all subsequent pipeline runs read from disk and require no API calls.

### 3. Update the SLURM scripts

See [Configuration — What to Change Before Running](#configuration--what-to-change-before-running) below.

### 4. Create the conda environment

```bash
sbatch setup_env.sh
```

This creates a conda environment named `rl_env` with Python 3.10 and installs all dependencies from `requirements.txt`. Takes about 5–10 minutes.

To verify the environment was created:

```bash
conda activate rl_env
python -c "import stable_baselines3, gymnasium, yfinance; print('OK')"
```

---

## Configuration — What to Change Before Running

You need to update two files before the project will run on your cluster.

### `run_full_pipeline.sh`

This is the main SLURM job script. Open it and change every line that contains a user-specific path or cluster setting:

```bash
#SBATCH --account=cims_ga_1003-2026sp        # → your cluster account
#SBATCH --partition=c12m85-a100-1            # → your GPU partition name
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.err
# ↑ Replace /scratch/hy1331/... with your scratch path

#SBATCH --mail-user=hy1331@nyu.edu           # → your email (or delete this line)

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
# ↑ Replace with the absolute path to your cloned repo

PYTHON="/home/hy1331/.conda/envs/rl_env/bin/python -u"
# ↑ Replace with the path to the python binary inside your rl_env conda environment.
#   Find it by running: conda activate rl_env && which python
```

Current SLURM resource settings (change if your cluster has different limits):

| Setting | Current value | What it controls |
|---|---|---|
| `--partition` | `c12m85-a100-1` | Must be a GPU partition with CUDA support |
| `--gres` | `gpu:1` | Number of GPUs requested |
| `--cpus-per-task` | `8` | CPU cores (controls data loading parallelism) |
| `--mem` | `48G` | RAM — SAC's replay buffer is large; do not go below 32G |
| `--time` | `12:00:00` | Wall time; full pipeline takes ~4–8 hours depending on GPU |

### `setup_env.sh`

```bash
#SBATCH --account=cims_ga_1003-2026sp        # → your cluster account
#SBATCH --partition=n2c48m24                  # → any CPU partition (no GPU needed for setup)
```

### `config.py`

| Variable | Default | Change if... |
|---|---|---|
| `SIMFIN_API_KEY` | (existing key) | You want to use your own SimFin account |
| `FRED_API_KEY` | (existing key) | You want to use your own FRED account |
| `SIMFIN_DATA_DIR` | `~/simfin_data` | You want SimFin to cache data somewhere else |
| `TICKERS` | 29 S&P 500 stocks | You want to train on a different stock universe |
| `START_DATE` / `END_DATE` | 2015–2025 | You want a different training window |
| `TEST_START_DATE` | `2025-01-01` | You want a different out-of-sample period |
| `INITIAL_CAPITAL` | `100_000.0` | You want a different starting portfolio size |
| `TRANSACTION_COST` | `0.002` (0.2%) | You want to model different trading fees |

---

## Running the Pipeline

### Full pipeline (recommended)

```bash
sbatch run_full_pipeline.sh
```

This runs four steps sequentially inside a single SLURM job:

| Step | Script | What it does |
|---|---|---|
| 1 | `main.py` | Downloads market, macro, and fundamental data; engineers features; saves normalized CSVs to `data/saved/` |
| 2 | `train/train_ppo_multi_asset.py` | Trains PPO on all 29 tickers for 500k steps across all reward functions |
| 3 | `train/train_sac_multi_asset.py` | Trains SAC on all 29 tickers for 500k steps across all reward functions |
| 4 | `train/sweep_drawdown_penalty.py` | Sweeps drawdown penalty coefficient (PPO + SAC, 200k steps each) |

Results are written to `results/ppo_multi/`, `results/sac_multi/`, and `results/drawdown_penalty_sweep/`.

### Running individual steps

If you only need to re-run one part (e.g., the data pipeline already ran and you just want to retrain):

```bash
# Data pipeline only
conda activate rl_env && python main.py

# PPO training only
python train/train_ppo_multi_asset.py

# SAC training only
python train/train_sac_multi_asset.py

# Drawdown sweep only
python train/sweep_drawdown_penalty.py --agent both --timesteps 200000
```

### Customizing training via CLI

Both training scripts accept command-line arguments so you can experiment without editing code:

```bash
# Train for more steps with a different reward function
python train/train_ppo_multi_asset.py --reward sharpe --timesteps 1000000

# Train on a subset of tickers
python train/train_sac_multi_asset.py --tickers AAPL MSFT GOOG NVDA --timesteps 100000

# Adjust hyperparameters
python train/train_ppo_multi_asset.py \
  --learning-rate 5e-4 \
  --batch-size 128 \
  --initial-capital 500000 \
  --transaction-cost 0.001
```

**All CLI flags:**

| Flag | Default | Description |
|---|---|---|
| `--reward` | `all` | Reward function: `pnl`, `sharpe`, `drawdown`, or `all` |
| `--timesteps` | `500000` | Total training timesteps |
| `--initial-capital` | `100000` | Starting portfolio cash (USD) |
| `--transaction-cost` | `0.002` | Fee per trade (fraction of trade value) |
| `--learning-rate` | `3e-4` | Adam learning rate |
| `--batch-size` | `64` | Minibatch size |
| `--n-steps` | `2048` | (PPO only) Steps before policy update |
| `--tickers` | all 29 | Space-separated ticker list |
| `--seed` | `42` | Random seed |

---

## Monitoring and Evaluating Results

### Monitor a running job

```bash
# Check job status
squeue --me

# Stream live log output (replace <jobid> with your SLURM job ID)
tail -f logs/rl_portfolio_<jobid>.log
```

The log file prints a progress line for each major step, including elapsed time:

```
INFO | [PPO_multi | multi_sharpe] Training on 29 assets for 500,000 steps ...
INFO | [PPO_multi | multi_sharpe] Done in 381.4s — 524 steps/sec
INFO | [PPO_multi | sharpe] Evaluating on test data ...
INFO | [PPO_multi | sharpe] Evaluation done. (2.1s)
```

### Evaluate results after training

Once the pipeline finishes, run the evaluation script to parse the logs and generate summary tables and plots:

```bash
python eval/evaluate_logs.py
```

By default this reads from `logs/` and writes to `eval/output/`. You can override:

```bash
python eval/evaluate_logs.py \
  --logs-dir logs/ \
  --output-dir eval/output/ \
  --sweep-csv results/drawdown_penalty_sweep/sweep_results.csv
```

**Outputs:**

| File | Description |
|---|---|
| `results.csv` | One row per agent × reward function with all metrics |
| `summary_table.csv` | Formatted summary: total return, Sharpe, max drawdown, beat B&H |
| `total_return.png` | Grouped bar chart: PPO vs SAC by reward function |
| `sharpe_ratio.png` | Grouped bar chart: Sharpe ratio |
| `max_drawdown.png` | Grouped bar chart: max drawdown |
| `heatmap_total_return.png` | Agent × reward function heatmap |
| `heatmap_sharpe_ratio.png` | Agent × reward function heatmap |
| `sweep_performance.png` | Penalty coefficient vs return/Sharpe/drawdown |
| `sweep_action_distribution.png` | Buy/hold/sell share vs penalty coefficient |
| `sweep_penalty_term.png` | Mean penalty term vs coefficient (sanity check) |

### TensorBoard

Training logs are written to `results/ppo_multi/logs/` and `results/sac_multi/logs/`:

```bash
tensorboard --logdir results/
```

### Results structure

```
results/
├── ppo_multi/
│   ├── metrics.csv          # Evaluation metrics per reward function
│   ├── models/              # Saved .zip model per reward function
│   ├── logs/                # TensorBoard event files
│   └── train_<timestamp>.txt
├── sac_multi/
│   └── (same structure as ppo_multi/)
└── drawdown_penalty_sweep/
    ├── sweep_results.csv    # One row per agent × penalty coefficient
    └── sweep_<timestamp>.txt
```

---

## Training Details

### Reward functions

Three reward functions are available, all defined in `env/trading_env.py`:

| Key | Description |
|---|---|
| `pnl` | Raw single-step portfolio return |
| `sharpe` | Rolling Sharpe ratio over the past `SHARPE_WINDOW` steps (risk-adjusted, default) |
| `drawdown` | PnL penalized by current drawdown from the portfolio's peak value |

Pass `--reward all` (default) to train one agent per reward function in sequence.

### Default hyperparameters

**PPO** (`train/training_config.py` → `PPOConfig`):

| Parameter | Default | Notes |
|---|---|---|
| `learning_rate` | `3e-4` | Adam LR |
| `batch_size` | `64` | Minibatch size |
| `n_steps` | `2048` | Steps before policy update |
| `n_epochs` | `10` | Epochs per update |
| `ent_coef` | `0.01` | Entropy bonus weight |
| `gamma` | `0.99` | Discount factor |

**SAC** (`train/training_config.py` → `SACConfig`):

| Parameter | Default | Notes |
|---|---|---|
| `learning_rate` | `3e-4` | Adam LR |
| `batch_size` | `64` | Reduced from default 256 due to 11,600-dim observation |
| `buffer_size` | `100,000` | Replay buffer capacity |
| `learning_starts` | `5,000` | Steps before first gradient update |
| `train_freq` | `4` | Gradient updates per environment step |
| `ent_coef` | `"auto"` | Auto-tuned entropy coefficient |
| `optimize_memory_usage` | `True` | Halves replay buffer RAM |

> **Note on SAC memory:** The observation space is 11,600-dimensional (29 assets × 20-day window × 20 features). SAC's actor and critic MLPs have ~9M parameters total. The `optimize_memory_usage=True` flag and reduced `batch_size=64` are required to prevent OOM errors. Do not increase `batch_size` above 128 without checking VRAM usage first.

### Drawdown penalty sweep

`train/sweep_drawdown_penalty.py` trains one agent per penalty coefficient in `[0.1, 0.5, 1.0, 2.0]` and evaluates each on the test set. The goal is finding the lowest coefficient where the agent avoids excessive drawdown without defaulting to a "hold everything" policy.

```bash
# Default sweep (PPO + SAC, 4 penalty values, 200k steps each)
python train/sweep_drawdown_penalty.py --agent both --timesteps 200000

# Custom penalty values
python train/sweep_drawdown_penalty.py --penalties 0.05 0.1 0.3 0.5 1.0
```

---

## Environment — MDP Formulation

The custom Gymnasium environment is defined in `env/trading_env.py`.

| Component | Description |
|---|---|
| **State** $s_t$ | Flattened rolling window of shape `(WINDOW_SIZE × n_assets × n_features,)` — for 29 assets × 20-day window × 20 features = **11,600 dimensions** |
| **Action** $a_t$ | `Box(-1, 1, shape=(n_assets,))` — per-asset buy/sell fraction |
| **Reward** $r_t$ | Configurable: `pnl`, `sharpe`, or `drawdown` |
| **Episode** | One full pass through the training or test date range |

**Trading mechanics:**

- `a[i] > 0` → BUY: spend fraction `a[i]` of available cash on asset `i`
- `a[i] < 0` → SELL: liquidate fraction `|a[i]|` of held shares of asset `i`
- `a[i] ≈ 0` → HOLD (below action threshold of 0.01)
- Sells execute before buys (freeing cash first)
- If total buy fractions exceed 1, they are normalized so total spend ≤ available cash
- Every trade incurs `TRANSACTION_COST × trade_value`

**Key parameters** (set in `config.py`, overridable via CLI):

```python
WINDOW_SIZE      = 20          # rolling observation window (≈ 1 month of trading days)
TRANSACTION_COST = 0.002       # 0.2% per trade
INITIAL_CAPITAL  = 100_000.0   # USD
DRAWDOWN_PENALTY = 0.1         # weight on drawdown penalty term
```

---

## Data Pipeline

`main.py` runs the full data pipeline, which calls `data/pipeline.py`. Four dataset variants are built:

| Variant | Quarterly fundamentals | Approx. trading days | Feature count |
|---|---|---|---|
| A — normalized | No | ~2716 | 20 |
| B — normalized | Yes | ~1319 | 24 |
| A — raw | No | ~2716 | 20 |
| B — raw | Yes | ~1319 | 24 |

The shorter date range in variant B is because SimFin fundamentals only go back to ~2018 for all tickers.

**Pipeline stages:**

1. **Market data** (`data/market_data.py`) — OHLCV + analyst sentiment via `yfinance`
2. **Fundamentals** (`data/simfin_data.py`) — quarterly P/E, P/B, revenue growth, D/E via SimFin
3. **Feature engineering** (`data/feature_engineering.py`) — RSI-14, MACD (12/26/9), Bollinger Bands, SMA-20/50, EMA-20, rolling volatility, rolling beta
4. **Macro data** (`data/macro_data.py`) — VIX (`VIXCLS`), 3-month T-Bill (`DTB3`), 10Y Treasury (`DGS10`) from FRED
5. **Merge & split** — aligned to equity trading calendar; fixed date split at `TEST_START_DATE` (train = 2015–2024, test = 2025)
6. **Normalization** — `MinMaxScaler` fit on training data only; applied to both splits to prevent look-ahead bias

Saved outputs go to `data/saved/full/` (no fundamentals) and `data/saved/fund/` (with fundamentals). The training scripts use `data/saved/full/` by default.

---

## Extending the Project

**Custom neural architectures:** The default `MlpPolicy` has no temporal memory. Replace it with an LSTM or Temporal Convolutional Network via a SB3 custom feature extractor to exploit the sequential structure of the 20-day observation window.

**Hyperparameter tuning:** Integrate Optuna to sweep learning rate, batch size, and entropy coefficient. Financial environments are noisy — a higher `ent_coef` early in training prevents the agent collapsing into "always buy" or "always sell".

**Advanced reward shaping:** Try Sortino ratio (penalizes only downside volatility) or Differential Sharpe (smooth online approximation) in `env/trading_env.py`.

**Walk-forward validation:** The static 2015–2024 / 2025 split can be extended to rolling windows (e.g., train 2015–2018 → test 2019, retrain 2016–2019 → test 2020) to verify generalization across different macro regimes.
