"""
train/config_factory.py
-----------------------
Factory functions to create environments and models from TrainingConfig.
Simplifies instantiation with flexible hyperparameters.
"""

import logging
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from env.trading_env import PortfolioTradingEnv
from train.data_utils import load_feature_cols, load_all_tickers
from train.training_config import TrainingConfig

logger = logging.getLogger(__name__)


def create_trading_env(
    config: TrainingConfig,
    split: str = "train",
) -> PortfolioTradingEnv:
    """
    Create a single trading environment from config.
    
    Parameters
    ----------
    config : TrainingConfig
        Configuration object with data, tickers, and env parameters
    split : str
        "train" or "test"
    
    Returns
    -------
    PortfolioTradingEnv
    """
    logger.info(f"Loading {split} data for {len(config.data.tickers)} tickers...")
    dfs = load_all_tickers(config.data.tickers, split, config.data.data_dir)
    feature_cols = load_feature_cols(config.data.data_dir)
    
    env = PortfolioTradingEnv(
        dfs=dfs,
        feature_cols=feature_cols,
        window_size=config.env.window_size,
        initial_capital=config.env.initial_capital,
        transaction_cost=config.env.transaction_cost,
        reward_fn=config.env.reward_fn,
        drawdown_penalty=config.env.drawdown_penalty,
        render_mode=config.env.render_mode,
    )
    return env


def create_vectorized_env(
    config: TrainingConfig,
    split: str = "train",
    n_envs: int = 1,
    seed: int = 42,
) -> DummyVecEnv:
    """
    Create a DummyVecEnv (required by SB3).
    
    Parameters
    ----------
    config : TrainingConfig
    split : str
    n_envs : int
        Number of parallel environments (typically 1 for off-policy)
    seed : int
    
    Returns
    -------
    DummyVecEnv
    """
    env_fns = []
    for i in range(n_envs):
        def make_env(seed_offset=i):
            env = create_trading_env(config, split=split)
            env.reset(seed=seed + seed_offset)
            return env
        env_fns.append(make_env)
    
    return DummyVecEnv(env_fns)


def create_ppo_model(
    config: TrainingConfig,
    env,
    seed: int = 42,
):
    """
    Create and return a PPO model.
    
    Parameters
    ----------
    config : TrainingConfig
    env
        Already-created Gymnasium environment or DummyVecEnv
    seed : int
    
    Returns
    -------
    PPO model
    """
    logger.info("Creating PPO model...")
    model = PPO(
        policy="MlpPolicy",
        env=env,
        seed=seed,
        **config.ppo.to_dict(),
    )
    return model


def create_sac_model(
    config: TrainingConfig,
    env,
    seed: int = 42,
):
    """
    Create and return a SAC model.
    
    Parameters
    ----------
    config : TrainingConfig
    env
        Already-created Gymnasium environment or DummyVecEnv
    seed : int
    
    Returns
    -------
    SAC model
    """
    logger.info("Creating SAC model...")
    model = SAC(
        policy="MlpPolicy",
        env=env,
        seed=seed,
        **config.sac.to_dict(),
    )
    actor_params = sum(p.numel() for p in model.actor.parameters())
    critic_params = sum(p.numel() for p in model.critic.parameters())
    logger.info(f"  Actor: {actor_params:,} params | Critic: {critic_params:,} params")
    return model


def print_config(config: TrainingConfig) -> None:
    """Pretty-print the configuration."""
    print("\n" + "=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)
    
    print(f"\nAgent: {config.agent.upper()}")
    print(f"Timesteps: {config.timesteps:,}")
    print(f"Seed: {config.seed}")
    
    print(f"\nEnvironment:")
    print(f"  Initial Capital: ${config.env.initial_capital:,.0f}")
    print(f"  Transaction Cost: {config.env.transaction_cost*100:.3f}%")
    print(f"  Window Size: {config.env.window_size} days")
    print(f"  Reward Function: {config.env.reward_fn}")
    if config.env.reward_fn in {"drawdown", "all"}:
        print(f"  Drawdown Penalty: {config.env.drawdown_penalty}")
    
    print(f"\nData:")
    print(f"  Tickers: {len(config.data.tickers)} assets")
    print(f"  Directory: {config.data.data_dir}")
    
    alg_cfg = config.ppo if config.agent == "ppo" else config.sac
    print(f"\n{config.agent.upper()} Hyperparameters:")
    for key, value in alg_cfg.to_dict().items():
        if key != "verbose":
            print(f"  {key}: {value}")
    
    print("\n" + "=" * 70 + "\n")
