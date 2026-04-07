"""
training/train_sac_multi_asset.py
----------------------------------
Trains a SAC agent on ALL tickers simultaneously using the multi-asset
PortfolioTradingEnv. SAC is off-policy and natively supports continuous
action spaces, making it a natural fit for fractional portfolio allocation.

SAC vs PPO in this setting:
  - SAC  (off-policy)  : learns from a replay buffer, more sample-efficient,
                         entropy regularization encourages exploration
  - PPO  (on-policy)   : learns from fresh rollouts, more stable but less
                         sample-efficient

Usage
-----
    # From repo root — trains all 3 reward functions:
    python training/train_sac_multi_asset.py

    # Single reward only:
    python training/train_sac_multi_asset.py --reward sharpe

    # Smoke test:
    python training/train_sac_multi_asset.py --timesteps 5000

Outputs
-------
    results/sac_multi/models/     — one saved model per reward function
    results/sac_multi/logs/       — tensorboard logs
    results/sac_multi/metrics.csv — evaluation metrics, one row per reward function
"""

import argparse
import csv
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv
from data_utils import load_feature_cols, load_all_tickers

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import TICKERS, WINDOW_SIZE, INITIAL_CAPITAL, TRANSACTION_COST
from env.trading_env import PortfolioTradingEnv

REPO_ROOT   = Path(__file__).resolve().parent.parent
DATA_DIR    = REPO_ROOT / "data" / "saved" / "full"
RESULTS_DIR = REPO_ROOT / "results" / "sac_multi"

# ── Logging ───────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"train_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    fmt = "%(asctime)s | %(levelname)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    log = logging.getLogger(__name__)
    log.info(f"Logging to {log_path}")
    return log

logger = setup_logging()

REWARD_FUNCTIONS = ["pnl", "sharpe", "drawdown"]

# ── SAC Hyperparameters ───────────────────────────────────────────────────────
# SAC is off-policy — it stores transitions in a replay buffer and samples
# mini-batches for updates, making it more sample-efficient than PPO.
# ent_coef="auto" lets SAC tune its own entropy target during training,
# which naturally balances exploration vs exploitation across assets.
SAC_HYPERPARAMS = {
    "learning_rate":   3e-4,
    "buffer_size":     100_000,   # replay buffer — larger than single-asset
    "learning_starts": 1_000,     # steps before first gradient update
    "batch_size":      256,
    "tau":             0.005,     # soft target network update
    "gamma":           0.99,
    "ent_coef":        "auto",    # automatic entropy tuning
    "verbose":         0,
    "device":          "auto",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_feature_cols() -> list[str]:
    path = DATA_DIR / "feature_cols.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"feature_cols.txt not found at {path}. "
            "Run the data pipeline first."
        )
    with open(path) as f:
        cols = [line.strip() for line in f if line.strip()]
    logger.info(f"Loaded {len(cols)} feature columns")
    return cols


def load_all_tickers(tickers: list[str], split: str) -> dict[str, pd.DataFrame]:
    """
    Loads CSVs for all tickers and returns a dict keyed by ticker symbol.

    Parameters
    ----------
    tickers : list of ticker symbols
    split   : "train" or "test"

    Returns
    -------
    dict[str, pd.DataFrame] — each DataFrame has DatetimeIndex
    """
    dfs = {}
    for ticker in tickers:
        path = DATA_DIR / f"{ticker}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")
        dfs[ticker] = pd.read_csv(path, index_col=0, parse_dates=True)
        logger.info(f"  Loaded {ticker}_{split}.csv — {len(dfs[ticker])} rows")
    return dfs


# ─────────────────────────────────────────────────────────────────────────────
# Environment factory
# ─────────────────────────────────────────────────────────────────────────────

def make_env(tickers: list[str], split: str, reward_fn: str, seed: int = 0):
    """
    Returns a callable that creates one multi-asset PortfolioTradingEnv.
    Required by SB3's DummyVecEnv.
    """
    def _init():
        dfs = load_all_tickers(tickers, split, DATA_DIR)
        env = PortfolioTradingEnv(
            dfs              = dfs,
            feature_cols = load_feature_cols(DATA_DIR),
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

def _run_episode(model: SAC, env: PortfolioTradingEnv) -> dict:
    """
    Runs one full deterministic episode and returns metrics + trajectory.
    """
    obs, _  = env.reset(seed=0)
    done    = False
    n_steps = env.steps - env.window_size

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
    bah_return   = (bah_value - env.initial_capital) / env.initial_capital
    total_return = last_info.get("total_return", 0.0)

    return {
        "total_return":          total_return,
        "sharpe_ratio":          last_info.get("sharpe_ratio", 0.0),
        "max_drawdown":          last_info.get("max_drawdown", 0.0),
        "n_trades":              last_info.get("total_trades", 0),
        "total_trade_cost":      last_info.get("total_fees", 0.0),
        "final_portfolio_value": last_info.get("portfolio_value", env.initial_capital),
        "bah_return":            bah_return,
        "beat_bah":              total_return > bah_return,
        "portfolio_values":      portfolio_values,
    }


def evaluate(
    model:     SAC,
    tickers:   list[str],
    reward_fn: str,
) -> tuple[dict, np.ndarray]:
    """
    Evaluates a trained model on the test split across all tickers.

    Returns
    -------
    metrics          : dict       — flat, CSV-serializable
    portfolio_values : np.ndarray — daily portfolio value for plotting
    """
    dfs = load_all_tickers(tickers, "test", DATA_DIR)
    env = PortfolioTradingEnv(
        dfs              = dfs,
        feature_cols = load_feature_cols(DATA_DIR),
        window_size      = WINDOW_SIZE,
        initial_capital  = INITIAL_CAPITAL,
        transaction_cost = TRANSACTION_COST,
        reward_fn        = reward_fn,
    )

    result  = _run_episode(model, env)
    metrics = {k: v for k, v in result.items() if k != "portfolio_values"}
    metrics.update({
        "tickers":   "+".join(tickers),
        "reward_fn": reward_fn,
        "agent":     "SAC_multi",
    })
    return metrics, result["portfolio_values"]


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_one(
    tickers:   list[str],
    reward_fn: str,
    timesteps: int,
    seed:      int = 42,
) -> SAC:
    """
    Trains one multi-asset SAC agent on the training split of all tickers.

    Parameters
    ----------
    tickers   : list of ticker symbols to trade simultaneously
    reward_fn : "pnl" | "sharpe" | "drawdown"
    timesteps : total environment steps to train for
    seed      : random seed for reproducibility

    Returns
    -------
    Trained SAC model.
    """
    label = f"multi_{reward_fn}"
    logger.info(
        f"[SAC_multi | {label}] Training on {len(tickers)} assets "
        f"for {timesteps:,} steps ..."
    )

    log_dir   = RESULTS_DIR / "logs"   / label
    model_dir = RESULTS_DIR / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # SAC does not support DummyVecEnv with n>1 for off-policy learning,
    # but n=1 DummyVecEnv is fine and keeps the interface consistent with PPO.
    vec_env = DummyVecEnv([make_env(tickers, "train", reward_fn, seed=seed)])

    model = SAC(
        policy          = "MlpPolicy",
        env             = vec_env,
        seed            = seed,
        tensorboard_log = str(log_dir),
        **SAC_HYPERPARAMS,
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, progress_bar=True)
    elapsed = time.perf_counter() - t0

    logger.info(
        f"[SAC_multi | {label}] "
        f"Done in {elapsed:.1f}s — {timesteps / elapsed:,.0f} steps/sec"
    )

    save_path = model_dir / f"sac_multi_{reward_fn}"
    model.save(str(save_path))
    logger.info(f"  Model saved → {save_path}.zip")

    vec_env.close()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Results logging
# ─────────────────────────────────────────────────────────────────────────────

def save_metrics(all_metrics: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "metrics.csv"

    fieldnames = [
        "agent", "tickers", "reward_fn",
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
    parser = argparse.ArgumentParser(
        description="Train multi-asset SAC on all tickers simultaneously."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=TICKERS,
        help="Tickers to include in the portfolio (default: all from config.py)",
    )
    parser.add_argument(
        "--reward",
        choices=REWARD_FUNCTIONS + ["all"],
        default="all",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200_000,
        help="Total training timesteps per reward function.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args       = parse_args()
    reward_fns = REWARD_FUNCTIONS if args.reward == "all" else [args.reward]

    logger.info("=" * 60)
    logger.info("SAC Multi-Asset Training Run")
    logger.info(f"  Tickers   : {args.tickers}")
    logger.info(f"  Rewards   : {reward_fns}")
    logger.info(f"  Timesteps : {args.timesteps:,}")
    logger.info(f"  Seed      : {args.seed}")
    logger.info("=" * 60)

    logger.info("Running env check ...")
    check_env(make_env(args.tickers, "train", reward_fns[0])(), warn=True)
    logger.info("Env check passed.\n")

    all_metrics = []

    for reward_fn in reward_fns:
        model = train_one(
            tickers   = args.tickers,
            reward_fn = reward_fn,
            timesteps = args.timesteps,
            seed      = args.seed,
        )

        logger.info(f"[SAC_multi | {reward_fn}] Evaluating on test data ...")
        metrics, _ = evaluate(model, args.tickers, reward_fn)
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
        "reward_fn", "total_return", "bah_return",
        "beat_bah", "sharpe_ratio", "max_drawdown",
    ]]
    df_results["total_return"] = df_results["total_return"].map("{:+.2%}".format)
    df_results["bah_return"]   = df_results["bah_return"].map("{:+.2%}".format)
    print(df_results.to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
