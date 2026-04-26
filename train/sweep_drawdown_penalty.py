"""
train/sweep_drawdown_penalty.py
--------------------------------
Sweeps over DRAWDOWN_PENALTY coefficient values to find the lowest setting
where the agent still avoids excessive drawdown without defaulting to Hold.

For each penalty in [0.1, 0.5, 1.0, 2.0] the script:
  1. Trains a fresh agent (PPO or SAC) with the drawdown reward function.
  2. Evaluates on the test split.
  3. Logs action distribution (Buy / Hold / Sell) and total return.

Output follows the same TRAINING CONFIGURATION + RESULTS SUMMARY format as
the main training scripts so evaluate_logs.py can parse the sweep logs.

Usage
-----
    # From repo root:
    python train/sweep_drawdown_penalty.py
    python train/sweep_drawdown_penalty.py --agent sac --timesteps 300000
    python train/sweep_drawdown_penalty.py --penalties 0.05 0.1 0.5 1.0
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO, SAC
from config import TICKERS
from env.trading_env import PortfolioTradingEnv
from train.training_config import TrainingConfig
from train.config_factory import create_vectorized_env, create_ppo_model, create_sac_model, print_config

REPO_ROOT   = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "drawdown_penalty_sweep"

_ACTION_THRESHOLD = 0.01

DEFAULT_PENALTIES = [0.1, 0.5, 1.0, 2.0]


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"sweep_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    fmt     = "%(asctime)s | %(levelname)s | %(message)s"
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


# ── Episode runner ────────────────────────────────────────────────────────────

def _run_episode(model, env: PortfolioTradingEnv) -> dict:
    obs, _ = env.reset(seed=0)
    done   = False
    n_steps = env.steps - env.window_size

    portfolio_values = np.empty(n_steps, dtype=np.float64)
    step_idx = 0
    last_info: dict = {}
    n_buy = n_hold = n_sell = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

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

    mean_ret     = float(np.mean(env._episode_returns)) if env._episode_returns else 0.0
    mean_penalty = float(np.mean(env._drawdown_terms))  if env._drawdown_terms  else 0.0

    return {
        "total_return":          total_return,
        "sharpe_ratio":          last_info.get("sharpe_ratio", 0.0),
        "max_drawdown":          last_info.get("max_drawdown", 0.0),
        "bah_return":            bah_return,
        "beat_bah":              total_return > bah_return,
        "n_trades":              last_info.get("total_trades", 0),
        "total_trade_cost":      last_info.get("total_fees", 0.0),
        "final_portfolio_value": last_info.get("portfolio_value", env.initial_capital),
        "action_dist":           action_dist,
        "mean_step_return":      mean_ret,
        "mean_penalty_term":     mean_penalty,
    }


# ── Train + eval for one penalty value ───────────────────────────────────────

def run_one(config: TrainingConfig, agent: str, penalty: float) -> dict:
    config.env.drawdown_penalty = penalty
    config.env.reward_fn        = "drawdown"
    label = f"drawdown_penalty_{penalty}"

    logger.info(f"\n[Sweep | {agent.upper()} | penalty={penalty}] Starting ...")

    # Print TRAINING CONFIGURATION in the standard format (parseable by evaluate_logs.py)
    print_config(config)

    log_dir   = RESULTS_DIR / "logs"   / label
    model_dir = RESULTS_DIR / "models" / label
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    vec_env = create_vectorized_env(config, split="train",
                                    n_envs=4 if agent == "ppo" else 1,
                                    seed=config.seed)

    if agent == "ppo":
        config.ppo.tensorboard_log = str(log_dir)
        model = create_ppo_model(config, vec_env, seed=config.seed)
    else:
        config.sac.tensorboard_log = str(log_dir)
        model = create_sac_model(config, vec_env, seed=config.seed)

    t0 = time.perf_counter()
    model.learn(total_timesteps=config.timesteps, progress_bar=True, log_interval=1000)
    elapsed = time.perf_counter() - t0
    logger.info(f"  Training done in {elapsed:.1f}s")

    save_path = model_dir / f"{agent}_drawdown_{penalty}"
    model.save(str(save_path))
    vec_env.close()

    # Evaluate
    eval_env = create_vectorized_env(config, split="test", n_envs=1)
    eval_env = eval_env.envs[0]
    result = _run_episode(model, eval_env)

    ad = result["action_dist"]
    logger.info(
        f"  Action distribution [eval | drawdown | penalty={penalty}]: "
        f"Buy {ad['n_buy']} ({ad['pct_buy']:.1f}%) | "
        f"Hold {ad['n_hold']} ({ad['pct_hold']:.1f}%) | "
        f"Sell {ad['n_sell']} ({ad['pct_sell']:.1f}%)"
    )
    logger.info(
        f"  Drawdown reward analysis [eval | drawdown | penalty={penalty}]: "
        f"mean_step_return={result['mean_step_return']:+.6f} | "
        f"mean_penalty_term={result['mean_penalty_term']:.6f} | "
        f"ratio={abs(result['mean_step_return']) / (result['mean_penalty_term'] + 1e-12):.2f}x"
    )

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent",      choices=["ppo", "sac", "both"], default="both")
    parser.add_argument("--penalties",  nargs="+", type=float, default=DEFAULT_PENALTIES,
                        help="Drawdown penalty coefficients to sweep (default: 0.1 0.5 1.0 2.0)")
    parser.add_argument("--timesteps",  type=int, default=200_000,
                        help="Training timesteps per penalty value (default: 200,000)")
    parser.add_argument("--tickers",    nargs="+", default=None)
    parser.add_argument("--seed",       type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    agents_to_run = ["ppo", "sac"] if args.agent == "both" else [args.agent]

    config = TrainingConfig()
    config.timesteps     = args.timesteps
    config.seed          = args.seed
    config.data.tickers  = args.tickers if args.tickers else TICKERS

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info(f"DRAWDOWN PENALTY SWEEP — agents={[a.upper() for a in agents_to_run]}")
    logger.info(f"  Penalties : {args.penalties}")
    logger.info(f"  Timesteps : {args.timesteps:,} per penalty value")
    logger.info(f"  Tickers   : {len(config.data.tickers)} assets")
    logger.info("=" * 70)

    all_results = []

    for agent in agents_to_run:
        config.agent = agent
        for penalty in args.penalties:
            result = run_one(config, agent, penalty)
            all_results.append({
                "agent":        agent.upper(),
                "penalty":      penalty,
                "reward_fn":    "drawdown",
                "total_return": result["total_return"],
                "bah_return":   result["bah_return"],
                "beat_bah":     result["beat_bah"],
                "sharpe_ratio": result["sharpe_ratio"],
                "max_drawdown": result["max_drawdown"],
                "pct_buy":      result["action_dist"]["pct_buy"],
                "pct_hold":     result["action_dist"]["pct_hold"],
                "pct_sell":     result["action_dist"]["pct_sell"],
                "mean_step_return":  result["mean_step_return"],
                "mean_penalty_term": result["mean_penalty_term"],
            })

            # Print RESULTS SUMMARY in the standard parseable format
            tr  = result["total_return"]
            bah = result["bah_return"]
            print("\n" + "=" * 60)
            print("RESULTS SUMMARY")
            print("=" * 60)
            print(f"{'reward_fn':<12} {'total_return':>12} {'bah_return':>10} {'beat_bah':>9} "
                  f"{'sharpe_ratio':>12} {'max_drawdown':>12}")
            beat = result["beat_bah"]
            print(f"{'drawdown':<12} {tr:>+11.2%} {bah:>+9.2%} {str(beat):>9} "
                  f"{result['sharpe_ratio']:>12.6f} {result['max_drawdown']:>12.6f}")
            print("=" * 60)

    # Final comparison table
    df = pd.DataFrame(all_results)
    df["total_return"] = df["total_return"].map("{:+.2%}".format)
    df["bah_return"]   = df["bah_return"].map("{:+.2%}".format)
    df["pct_buy"]      = df["pct_buy"].map("{:.1f}%".format)
    df["pct_hold"]     = df["pct_hold"].map("{:.1f}%".format)
    df["pct_sell"]     = df["pct_sell"].map("{:.1f}%".format)

    print("\n" + "=" * 90)
    print("DRAWDOWN PENALTY SWEEP — SUMMARY")
    print("=" * 90)
    print(df.to_string(index=False))
    print("=" * 90)

    csv_path = RESULTS_DIR / "sweep_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Sweep results saved → {csv_path}")


if __name__ == "__main__":
    main()
