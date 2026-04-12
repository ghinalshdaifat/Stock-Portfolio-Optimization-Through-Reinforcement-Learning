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
WINDOW_SIZE      = 20          # rolling observation window (trading days; 11,600-dim for 29 assets)
TRANSACTION_COST = 0.002       # 0.2% per trade (bid-ask + commission)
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

### SAC training — debugging hanging issues

**Issue:** SAC training (`train/train_sac_multi_asset.py`) would hang indefinitely at `model.learn()` with large observation spaces (11,600 dimensions for 29 assets × 20-step window × 20 features). Root causes were:

1. **Massive MLP networks** — 11,600 input dimensions → ~9M parameters in actor/critic networks
2. **Batch size too large** — batch_size=256 with buffer_size=2,048 led to memory contention during gradient computation
3. **Slow buffer filling** — learning_starts=1,000 meant 1,000 environment steps before first gradient update
4. **Missing timeout handling** — episodes could run indefinitely if agent exploited environment

**Solution** (`train/train_sac_multi_asset.py`, lines 85–107):

| Hyperparameter | Original | Fixed | Rationale |
|---|---|---|---|
| `batch_size` | 256 | 64 | Smaller batches fit in VRAM; 4× gradient updates per step compensate |
| `learning_starts` | 1,000 | 500 | Faster initial learning with reduced buffer |
| `train_freq` | 1 (implicit) | 4 | Do 4 gradient updates per environment step |
| `replay_buffer_kwargs["handle_timeout_termination"]` | `False` | `True` | Properly close episodes and reset hidden states |
| `verbose` | 0 | 1 | Show SB3 warnings and diagnostics |

**Diagnostic script** (`debug_sac.py`):

To verify your setup, run:
```bash
sbatch debug_sac.sh
```

Output will show:
- Data loading time
- Environment stepping speed
- SAC model parameter count
- Training speed (1000 steps)

Example output:
```
Data loaded in 0.60s
Environment created in 0.04s
Average step time: 0.6ms
Estimated 100k steps: 1.0 min
SAC model created in 8.14s
  Actor network size: 3,050,554 params
  Critic network size: 6,086,658 params
Training completed in 16.9s (59 steps/sec)
```

If the diagnostic completes, full training should work:
```bash
sbatch run_sac.sh                 # 100k steps × 3 reward functions ≈ 1.5 hours
sbatch run_full_pipeline.sh       # Full pipeline ≈ 3 hours
```

---

## Training Configuration & Shell Scripts

### Configuration Parameters

All training scripts now use a unified `TrainingConfig` object. Key parameters:

**Environment Parameters:**

| Parameter | Default | Description |
|---|---|---|
| `initial_capital` | 100,000 | Starting portfolio cash (USD) |
| `transaction_cost` | 0.002 | Fee per trade as % of trade value (0.2% ≈ bid-ask + commission) |
| `window_size` | 20 | Past N trading days visible per asset (20 ≈ 1 month) |
| `reward_fn` | "sharpe" | Reward: "pnl", "sharpe", or "drawdown" |

**PPO Parameters:**

| Parameter | Default | Description |
|---|---|---|
| `learning_rate` | 3e-4 | Adam learning rate |
| `batch_size` | 64 | Minibatch size for gradient updates |
| `n_steps` | 2048 | Steps before policy update |
| `n_epochs` | 10 | Epochs per update |
| `ent_coef` | 0.01 | Entropy weight (higher = more exploration) |

**SAC Parameters:**

| Parameter | Default | Description |
|---|---|---|
| `learning_rate` | 3e-4 | Adam learning rate |
| `batch_size` | 64 | Minibatch size (reduced for 11.6k-dim obs) |
| `buffer_size` | 2,048 | Replay buffer capacity |
| `learning_starts` | 500 | Steps before first gradient update |
| `train_freq` | 4 | Gradient updates per environment step |
| `ent_coef` | "auto" | Entropy weight (self-tuning) |

---

### Available Shell Scripts

| Script | Purpose | Time |
|---|---|---|
| `run_sac.sh` | Train SAC (all 3 reward functions, 200k steps) | ~1-2 min/reward on GPU |
| `run_ppo.sh` | Train PPO (all 3 reward functions, 200k steps) | ~1-2 min/reward on GPU |
| `run_sac_quick.sh` | Quick SAC test (10k steps, single reward) | ~1-2 min on GPU |
| `run_ppo_quick.sh` | Quick PPO test (10k steps, single reward) | ~1-2 min on GPU |
| `run_sac_custom.sh` | SAC template with custom hyperparams | ~2 min per reward |
| `run_ppo_custom.sh` | PPO template with custom hyperparams | ~2 min per reward |
| `run_full_pipeline.sh` | Full pipeline: data + PPO + SAC training | ~4 hours total |

**All scripts use GPU** (`--gpus=1`, `--partition=gpu_short`).

---

### Submitting Jobs

**Default training:**
```bash
sbatch run_sac.sh          # SAC training
sbatch run_ppo.sh          # PPO training
sbatch run_full_pipeline.sh # Data + both algorithms
```

**Quick test (verify environment works):**
```bash
sbatch run_sac_quick.sh
sbatch run_ppo_quick.sh
```

**Monitor progress:**
```bash
squeue --me                                    # Check job status
tail -f logs/sac_multi_<jobid>.log            # Live output
```

---

### Command-Line Customization

Both training scripts support CLI arguments to override defaults without editing code.

**SAC examples:**

```bash
# Default: 100k capital, 0.2% fees, all 29 tickers, all rewards
python train/train_sac_multi_asset.py

# Custom capital and learning rate
python train/train_sac_multi_asset.py \
  --initial-capital 500000 \
  --learning-rate 5e-4 \
  --batch-size 128

# Single reward only
python train/train_sac_multi_asset.py \
  --reward sharpe \
  --timesteps 100000

# Specific tickers
python train/train_sac_multi_asset.py \
  --tickers AAPL MSFT GOOG NVDA \
  --timesteps 50000
```

**PPO examples:**

```bash
# Default: 4 parallel envs, all rewards, 200k steps
python train/train_ppo_multi_asset.py

# Custom: 1M capital, lower fees, larger batch
python train/train_ppo_multi_asset.py \
  --initial-capital 1000000 \
  --transaction-cost 0.001 \
  --batch-size 256 \
  --n-steps 4096
```

**Key flags:**

| Flag | Default | Example |
|---|---|---|
| `--initial-capital` | 100,000 | `--initial-capital 500000` |
| `--transaction-cost` | 0.002 | `--transaction-cost 0.001` |
| `--learning-rate` | 3e-4 | `--learning-rate 5e-4` |
| `--batch-size` | 64 | `--batch-size 128` |
| `--timesteps` | 200,000 | `--timesteps 500000` |
| `--reward` | all | `--reward sharpe` |
| `--tickers` | all 29 | `--tickers AAPL MSFT GOOG` |
| `--seed` | 42 | `--seed 123` |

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
