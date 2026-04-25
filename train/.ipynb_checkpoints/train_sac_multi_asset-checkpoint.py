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

from config import TICKERS
from env.trading_env import PortfolioTradingEnv
from training_config import TrainingConfig
from config_factory import create_vectorized_env, create_sac_model, print_config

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


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

_ACTION_THRESHOLD = 0.01   # |action| <= threshold is classified as Hold


def _run_episode(model: SAC, env: PortfolioTradingEnv) -> dict:
    """
    Runs one full deterministic episode and returns metrics + trajectory.
    Also collects action distribution and, for the drawdown reward, the
    mean step_return vs. mean penalty term for analysis.
    """
    obs, _  = env.reset(seed=0)
    done    = False
    n_steps = env.steps - env.window_size

    portfolio_values = np.empty(n_steps, dtype=np.float64)
    step_idx         = 0
    last_info: dict  = {}
    n_buy = n_hold = n_sell = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Classify each asset's action for this step
        n_buy  += int(np.sum(action >  _ACTION_THRESHOLD))
        n_sell += int(np.sum(action < -_ACTION_THRESHOLD))
        n_hold += int(np.sum(np.abs(action) <= _ACTION_THRESHOLD))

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

    total_actions = n_buy + n_hold + n_sell or 1
    action_dist = {
        "n_buy": n_buy, "n_hold": n_hold, "n_sell": n_sell,
        "pct_buy":  n_buy  / total_actions * 100,
        "pct_hold": n_hold / total_actions * 100,
        "pct_sell": n_sell / total_actions * 100,
    }

    drawdown_analysis = {}
    if env.reward_fn in {"drawdown", "all"} and env._episode_returns:
        mean_ret     = float(np.mean(env._episode_returns))
        mean_penalty = float(np.mean(env._drawdown_terms)) if env._drawdown_terms else 0.0
        drawdown_analysis = {
            "mean_step_return": mean_ret,
            "mean_penalty_term": mean_penalty,
            "return_penalty_ratio": abs(mean_ret) / (mean_penalty + 1e-12),
        }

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
        "action_dist":           action_dist,
        "drawdown_analysis":     drawdown_analysis,
    }


def evaluate(
    model:     SAC,
    config:    TrainingConfig,
    reward_fn: str,
) -> tuple[dict, np.ndarray]:
    """
    Evaluates a trained model on the test split across all tickers.

    Returns
    -------
    metrics          : dict       — flat, CSV-serializable
    portfolio_values : np.ndarray — daily portfolio value for plotting
    """
    config.env.reward_fn = reward_fn
    env = create_vectorized_env(config, split="test", n_envs=1)
    env = env.envs[0]  # Unwrap to get single environment
    
    result  = _run_episode(model, env)
    metrics = {k: v for k, v in result.items()
               if k not in {"portfolio_values", "action_dist", "drawdown_analysis"}}
    metrics.update({
        "tickers":   "+".join(config.data.tickers),
        "reward_fn": reward_fn,
        "agent":     "SAC_multi",
    })

    ad = result["action_dist"]
    logger.info(
        f"  Action distribution [eval | {reward_fn}]: "
        f"Buy {ad['n_buy']} ({ad['pct_buy']:.1f}%) | "
        f"Hold {ad['n_hold']} ({ad['pct_hold']:.1f}%) | "
        f"Sell {ad['n_sell']} ({ad['pct_sell']:.1f}%)"
    )

    da = result["drawdown_analysis"]
    if da:
        logger.info(
            f"  Drawdown reward analysis [eval | {reward_fn}]: "
            f"mean_step_return={da['mean_step_return']:+.6f} | "
            f"mean_penalty_term={da['mean_penalty_term']:.6f} | "
            f"ratio={da['return_penalty_ratio']:.2f}x"
        )

    return metrics, result["portfolio_values"]


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_one(
    config:    TrainingConfig,
    reward_fn: str,
) -> SAC:
    """
    Trains one multi-asset SAC agent on the training split of all tickers.

    Parameters
    ----------
    config    : TrainingConfig object with all hyperparameters
    reward_fn : "pnl" | "sharpe" | "drawdown"

    Returns
    -------
    Trained SAC model.
    """
    config.env.reward_fn = reward_fn
    label = f"multi_{reward_fn}"
    logger.info(
        f"[SAC_multi | {label}] Training on {len(config.data.tickers)} assets "
        f"for {config.timesteps:,} steps ..."
    )

    log_dir   = RESULTS_DIR / "logs"   / label
    model_dir = RESULTS_DIR / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[SAC_multi | {label}] Creating environment...")
    vec_env = create_vectorized_env(config, split="train", n_envs=1, seed=config.seed)
    
    logger.info(f"[SAC_multi | {label}] Allocating SAC model...")
    config.sac.tensorboard_log = str(log_dir)
    model = create_sac_model(config, vec_env, seed=config.seed)

    t0 = time.perf_counter()
    try:
        model.learn(total_timesteps=config.timesteps, progress_bar=True, log_interval=1000)
    except KeyboardInterrupt:
        logger.warning(f"[SAC_multi | {label}] Training interrupted by user")
        elapsed = time.perf_counter() - t0
        logger.info(
            f"[SAC_multi | {label}] "
            f"Interrupted after {elapsed:.1f}s — {config.timesteps / elapsed if elapsed > 0 else 0:,.0f} steps/sec"
        )
    except Exception as e:
        logger.error(f"[SAC_multi | {label}] Training failed with error: {e}", exc_info=True)
        raise
    else:
        elapsed = time.perf_counter() - t0

    logger.info(
        f"[SAC_multi | {label}] "
        f"Done in {elapsed:.1f}s — {config.timesteps / elapsed:,.0f} steps/sec"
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
        default=None,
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
        default=500_000,
        help="Total training timesteps per reward function.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=100_000.0,
        help="Starting portfolio cash in USD",
    )
    parser.add_argument(
        "--transaction-cost",
        type=float,
        default=0.002,
        help="Fee as % of trade value (0.002 = 0.2%)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="SAC learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="SAC batch size",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--results-suffix",
        type=str,
        default="",
        help="Suffix appended to results dir, e.g. '_100000'",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    global RESULTS_DIR
    if args.results_suffix:
        RESULTS_DIR = REPO_ROOT / "results" / f"sac_multi{args.results_suffix}"
    
    # Create config from arguments
    config = TrainingConfig()
    config.agent = "sac"  # Explicitly set agent type
    config.data.tickers = args.tickers if args.tickers else TICKERS
    config.timesteps = args.timesteps
    config.env.initial_capital = args.initial_capital
    config.env.transaction_cost = args.transaction_cost
    config.sac.learning_rate = args.learning_rate
    config.sac.batch_size = args.batch_size
    config.seed = args.seed
    
    reward_fns = REWARD_FUNCTIONS if args.reward == "all" else [args.reward]

    logger.info("=" * 60)
    logger.info("SAC Multi-Asset Training Run")
    print_config(config)
    logger.info(f"  Rewards   : {reward_fns}")
    logger.info("=" * 60)

    run_start = time.perf_counter()

    t0 = time.perf_counter()
    logger.info("Running env check ...")
    config_test = TrainingConfig()
    config_test.agent = "sac"
    config_test.data.tickers = config.data.tickers
    config_test.env.reward_fn = reward_fns[0]
    test_env = create_vectorized_env(config_test, split="train", n_envs=1, seed=args.seed)
    check_env(test_env.envs[0], warn=True)
    test_env.close()
    logger.info(f"Env check passed. ({time.perf_counter() - t0:.1f}s)\n")

    all_metrics = []

    for reward_fn in reward_fns:
        model = train_one(config, reward_fn)

        t0 = time.perf_counter()
        logger.info(f"[SAC_multi | {reward_fn}] Evaluating on test data ...")
        metrics, _ = evaluate(model, config, reward_fn)
        all_metrics.append(metrics)
        logger.info(f"[SAC_multi | {reward_fn}] Evaluation done. ({time.perf_counter() - t0:.1f}s)")

        logger.info(
            f"  total_return : {metrics['total_return']:+.2%}\n"
            f"  bah_return   : {metrics['bah_return']:+.2%}\n"
            f"  beat_bah     : {metrics['beat_bah']}\n"
            f"  sharpe_ratio : {metrics['sharpe_ratio']:.4f}\n"
            f"  max_drawdown : {metrics['max_drawdown']:.4f}\n"
            f"  n_trades     : {metrics['n_trades']}\n"
        )

    save_metrics(all_metrics)

    total_elapsed = time.perf_counter() - run_start
    logger.info(f"Total run time: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")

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
