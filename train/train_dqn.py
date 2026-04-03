"""
training/train_dqn.py
---------------------
Trains a DQN agent on the saved CSV datasets across all three reward functions
(pnl, sharpe, drawdown) and evaluates each on 2025 out-of-sample test data.

DQN is an off-policy, value-based algorithm that uses experience replay and a
target network — a natural contrast to PPO (on-policy, policy gradient).

Usage
-----
    # From repo root:
    python training/train_dqn.py

    # Train a single reward function only:
    python training/train_dqn.py --reward sharpe

    # Quick smoke test (fewer timesteps):
    python training/train_dqn.py --timesteps 5000

    # Multiple tickers:
    python training/train_dqn.py --tickers AAPL MSFT NVDA

Outputs
-------
    results/dqn/models/     — saved SB3 model per (ticker, reward_fn)
    results/dqn/logs/       — tensorboard logs
    results/dqn/metrics.csv — evaluation metrics, one row per (ticker, reward_fn)
"""

import argparse
import csv
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import WINDOW_SIZE, INITIAL_CAPITAL, TRANSACTION_COST
from env.trading_env import PortfolioTradingEnv

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parent.parent
DATA_DIR    = REPO_ROOT / "data" / "saved" / "full"
RESULTS_DIR = REPO_ROOT / "results" / "dqn"

REWARD_FUNCTIONS = ["pnl", "sharpe", "drawdown"]

# ── Hyperparameters ───────────────────────────────────────────────────────────
# DQN is off-policy — it learns from a replay buffer rather than fresh rollouts.
# Key differences from PPO:
#   - buffer_size      : stores past transitions for experience replay
#   - learning_starts  : waits for buffer to fill before updating
#   - target_update_interval : how often the target network is synced
#   - exploration_fraction   : fraction of training spent decaying epsilon
DQN_HYPERPARAMS = {
    "learning_rate":           1e-4,
    "buffer_size":             50_000,   # replay buffer capacity
    "learning_starts":         1_000,    # steps before first gradient update
    "batch_size":              64,
    "gamma":                   0.99,
    "tau":                     1.0,      # hard target update (tau=1 copies weights directly)
    "target_update_interval":  500,      # steps between target network updates
    "exploration_fraction":    0.2,      # epsilon decays over first 20% of training
    "exploration_final_eps":   0.05,     # minimum epsilon after decay
    "optimize_memory_usage":   False,
    "verbose":                 0,
    "device":                  "auto",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_feature_cols() -> list[str]:
    """
    Reads the shared feature column list saved by the pipeline.
    All tickers share the same feature schema so one file suffices.
    """
    path = DATA_DIR / "feature_cols.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"feature_cols.txt not found at {path}. "
            "Run the data pipeline first (main.py) or check DATA_DIR."
        )
    with open(path) as f:
        cols = [line.strip() for line in f if line.strip()]
    logger.info(f"Loaded {len(cols)} feature columns from {path}")
    return cols


def load_ticker_df(ticker: str, split: str) -> pd.DataFrame:
    """
    Loads a pre-saved CSV for one ticker and split.

    Parameters
    ----------
    ticker : str   e.g. "AAPL"
    split  : str   "train" or "test"

    Returns
    -------
    pd.DataFrame with DatetimeIndex and all feature + close columns.
    """
    path = DATA_DIR / f"{ticker}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path, index_col=0, parse_dates=True)


# ─────────────────────────────────────────────────────────────────────────────
# Environment factory
# ─────────────────────────────────────────────────────────────────────────────

def make_env(ticker: str, split: str, reward_fn: str, seed: int = 0):
    """
    Returns a callable that creates one PortfolioTradingEnv instance.
    Required by SB3's DummyVecEnv.
    """
    def _init():
        env = PortfolioTradingEnv(
            df               = load_ticker_df(ticker, split),
            feature_cols     = load_feature_cols(),
            window_size      = WINDOW_SIZE,
            initial_capital  = INITIAL_CAPITAL,
            transaction_cost = TRANSACTION_COST,
            reward_fn        = reward_fn,
        )
        env.reset(seed=seed)
        return env
    return _init


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _run_episode(model: DQN, env: PortfolioTradingEnv) -> dict:
    """
    Runs one full deterministic episode and collects metrics.

    Returns
    -------
    dict with keys: total_return, sharpe_ratio, max_drawdown, n_trades,
                    total_trade_cost, final_portfolio_value, bah_return,
                    beat_bah, portfolio_values (np.ndarray for plotting)
    """
    obs, _  = env.reset(seed=0)
    done    = False
    n_steps = len(env.df) - env.window_size

    portfolio_values = np.empty(n_steps, dtype=np.float64)
    step_idx         = 0
    last_info: dict  = {}

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if step_idx < n_steps:
            portfolio_values[step_idx] = info["portfolio_value"]
            step_idx += 1

        last_info = info

    portfolio_values = portfolio_values[:step_idx]

    bah_value  = PortfolioTradingEnv.compute_buy_and_hold(
        close_prices     = env.close_prices,
        initial_capital  = env.initial_capital,
        transaction_cost = env.transaction_cost,
    )
    bah_return = (bah_value - env.initial_capital) / env.initial_capital

    return {
        "total_return":          last_info.get("total_return", 0.0),
        "sharpe_ratio":          last_info.get("sharpe_ratio", 0.0),
        "max_drawdown":          last_info.get("max_drawdown", 0.0),
        "n_trades":              last_info.get("n_trades", 0),
        "total_trade_cost":      last_info.get("total_trade_cost", 0.0),
        "final_portfolio_value": last_info.get("portfolio_value", env.initial_capital),
        "bah_return":            bah_return,
        "beat_bah":              last_info.get("total_return", 0.0) > bah_return,
        "portfolio_values":      portfolio_values,
    }


def evaluate(model: DQN, ticker: str, reward_fn: str) -> tuple[dict, np.ndarray]:
    """
    Evaluates a trained model on the 2025 test split of a single ticker.

    Returns
    -------
    metrics          : dict        — flat, CSV-serializable metrics
    portfolio_values : np.ndarray  — daily portfolio value curve for plotting
    """
    env = PortfolioTradingEnv(
        df               = load_ticker_df(ticker, "test"),
        feature_cols     = load_feature_cols(),
        window_size      = WINDOW_SIZE,
        initial_capital  = INITIAL_CAPITAL,
        transaction_cost = TRANSACTION_COST,
        reward_fn        = reward_fn,
    )

    result  = _run_episode(model, env)
    metrics = {k: v for k, v in result.items() if k != "portfolio_values"}
    metrics.update({"ticker": ticker, "reward_fn": reward_fn, "agent": "DQN"})
    return metrics, result["portfolio_values"]


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_one(
    ticker:    str,
    reward_fn: str,
    timesteps: int,
    seed:      int = 42,
) -> DQN:
    """
    Trains one DQN agent on the training split of a single ticker.

    Parameters
    ----------
    ticker    : ticker symbol, e.g. "AAPL"
    reward_fn : "pnl" | "sharpe" | "drawdown"
    timesteps : total environment steps to train for
    seed      : random seed for reproducibility

    Returns
    -------
    Trained DQN model.
    """
    logger.info(f"[DQN | {ticker} | {reward_fn}] Training for {timesteps:,} steps ...")

    log_dir   = RESULTS_DIR / "logs"   / f"{ticker}_{reward_fn}"
    model_dir = RESULTS_DIR / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # DQN works with a single (non-vectorized) env — DummyVecEnv with n=1 is fine
    vec_env = DummyVecEnv([make_env(ticker, "train", reward_fn, seed=seed)])

    model = DQN(
        policy          = "MlpPolicy",
        env             = vec_env,
        seed            = seed,
        tensorboard_log = str(log_dir),
        **DQN_HYPERPARAMS,
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, progress_bar=True)
    elapsed = time.perf_counter() - t0

    logger.info(
        f"[DQN | {ticker} | {reward_fn}] "
        f"Done in {elapsed:.1f}s — {timesteps / elapsed:,.0f} steps/sec"
    )

    save_path = model_dir / f"dqn_{ticker}_{reward_fn}"
    model.save(str(save_path))
    logger.info(f"  Model saved → {save_path}.zip")

    vec_env.close()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Results logging
# ─────────────────────────────────────────────────────────────────────────────

def save_metrics(all_metrics: list[dict]) -> None:
    """Writes all evaluation metrics to results/dqn/metrics.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "metrics.csv"

    fieldnames = [
        "agent", "ticker", "reward_fn",
        "total_return", "bah_return", "beat_bah",
        "sharpe_ratio", "max_drawdown",
        "n_trades", "total_trade_cost", "final_portfolio_value",
    ]

    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(all_metrics)

    logger.info(f"Metrics saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN on saved stock CSVs.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["AAPL"],
        help="Tickers to train on (e.g. --tickers AAPL MSFT NVDA)",
    )
    parser.add_argument(
        "--reward",
        choices=REWARD_FUNCTIONS + ["all"],
        default="all",
        help="Reward function to use, or 'all' to run all three.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
        help="Total training timesteps per (ticker, reward_fn) combination.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


def main():
    args       = parse_args()
    reward_fns = REWARD_FUNCTIONS if args.reward == "all" else [args.reward]

    logger.info("=" * 60)
    logger.info("DQN Training Run")
    logger.info(f"  Tickers   : {args.tickers}")
    logger.info(f"  Rewards   : {reward_fns}")
    logger.info(f"  Timesteps : {args.timesteps:,}")
    logger.info(f"  Seed      : {args.seed}")
    logger.info("=" * 60)

    logger.info("Running env check ...")
    check_env(make_env(args.tickers[0], "train", reward_fns[0])(), warn=True)
    logger.info("Env check passed.\n")

    all_metrics = []

    for ticker in args.tickers:
        for reward_fn in reward_fns:

            model = train_one(
                ticker    = ticker,
                reward_fn = reward_fn,
                timesteps = args.timesteps,
                seed      = args.seed,
            )

            logger.info(f"[DQN | {ticker} | {reward_fn}] Evaluating on test data ...")
            metrics, portfolio_values = evaluate(model, ticker, reward_fn)
            all_metrics.append(metrics)

            logger.info(
                f"  total_return : {metrics['total_return']:+.2%}\n"
                f"  bah_return   : {metrics['bah_return']:+.2%}\n"
                f"  beat_bah     : {metrics['beat_bah']}\n"
                f"  sharpe_ratio : {metrics['sharpe_ratio']:.4f}\n"
                f"  max_drawdown : {metrics['max_drawdown']:.4f}\n"
                f"  n_trades     : {metrics['n_trades']}\n"
            )

    save_metrics(all_metrics)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    df_results = pd.DataFrame(all_metrics)[[
        "ticker", "reward_fn", "total_return", "bah_return",
        "beat_bah", "sharpe_ratio", "max_drawdown",
    ]]
    df_results["total_return"] = df_results["total_return"].map("{:+.2%}".format)
    df_results["bah_return"]   = df_results["bah_return"].map("{:+.2%}".format)
    print(df_results.to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
