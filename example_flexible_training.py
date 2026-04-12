"""
example_flexible_training.py
-----------------------------
Example: How to use TrainingConfig to run experiments with different parameters.

Usage:
    python example_flexible_training.py
"""

import logging
from pathlib import Path

from train.training_config import (
    TrainingConfig,
    small_experiment,
    rich_trading_env,
    tight_stop_loss,
    minimal_observation,
)
from train.config_factory import (
    create_vectorized_env,
    create_ppo_model,
    create_sac_model,
    print_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Example 1: Custom configuration from scratch ──────────────────────────────
def example_1_custom_config():
    """Create a custom config by modifying individual parameters."""
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 1: Custom Configuration")
    logger.info("="*70)
    
    config = TrainingConfig()
    
    # Customize environment
    config.env.initial_capital = 500_000.0
    config.env.transaction_cost = 0.0005
    config.env.window_size = 10
    
    # Customize algorithm (PPO)
    config.agent = "ppo"
    config.ppo.learning_rate = 5e-4
    config.ppo.batch_size = 128
    config.ppo.n_steps = 4096
    
    # Customize data
    config.data.tickers = ["AAPL", "MSFT", "GOOG", "NVDA"]  # Only tech stocks
    
    # Training
    config.timesteps = 100_000
    config.seed = 42
    
    print_config(config)
    
    # Now you can use it:
    # env = create_trading_env(config, split="train")
    # model = create_ppo_model(config, env, seed=42)
    # model.learn(total_timesteps=config.timesteps)


# ── Example 2: Use preset configurations ──────────────────────────────────────
def example_2_presets():
    """Use pre-built configurations for common scenarios."""
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 2: Using Presets")
    logger.info("="*70)
    
    # Quick smoke test
    config1 = small_experiment()
    config1.agent = "ppo"
    logger.info("\nSmall Experiment (3 tickers, 50k steps):")
    print_config(config1)
    
    # High-capital trading
    config2 = rich_trading_env()
    config2.agent = "sac"
    logger.info("\nRich Trading Environment ($1M starting capital):")
    print_config(config2)
    
    # Risk-averse strategy
    config3 = tight_stop_loss()
    config3.agent = "ppo"
    logger.info("\nTight Stop-Loss (Heavy drawdown penalty):")
    print_config(config3)


# ── Example 3: Hyperparameter sweep ──────────────────────────────────────────
def example_3_sweep():
    """Sweep over different learning rates."""
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 3: Hyperparameter Sweep (Learning Rates)")
    logger.info("="*70)
    
    learning_rates = [1e-4, 3e-4, 1e-3]
    
    for lr in learning_rates:
        config = TrainingConfig()
        config.agent = "ppo"
        config.ppo.learning_rate = lr
        config.data.tickers = ["AAPL", "MSFT", "GOOG"]
        config.timesteps = 50_000
        
        logger.info(f"\n--- Learning Rate: {lr} ---")
        print_config(config)
        
        # You would run training here:
        # env = create_vectorized_env(config, split="train", seed=42)
        # model = create_ppo_model(config, env, seed=42)
        # model.learn(total_timesteps=config.timesteps)
        # model.save(f"models/ppo_lr_{lr}.zip")


# ── Example 4: Compare PPO vs SAC ────────────────────────────────────────────
def example_4_compare_agents():
    """Run the same config with different agents."""
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 4: Comparing PPO vs SAC on Same Config")
    logger.info("="*70)
    
    base_config = TrainingConfig()
    base_config.data.tickers = ["AAPL", "MSFT", "GOOG", "NVDA"]
    base_config.timesteps = 100_000
    
    # PPO variant
    ppo_config = TrainingConfig(**base_config.to_dict())
    ppo_config.agent = "ppo"
    logger.info("\nPPO Configuration:")
    print_config(ppo_config)
    
    # SAC variant
    sac_config = TrainingConfig(**base_config.to_dict())
    sac_config.agent = "sac"
    logger.info("\nSAC Configuration:")
    print_config(sac_config)


# ── Example 5: Load from dictionary (e.g., from JSON/YAML) ──────────────────
def example_5_from_dict():
    """Load config from a dictionary (useful for CLI/config files)."""
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 5: Loading Config from Dictionary")
    logger.info("="*70)
    
    config_dict = {
        "agent": "sac",
        "timesteps": 200_000,
        "seed": 42,
        "env": {
            "initial_capital": 250_000.0,
            "transaction_cost": 0.0005,
            "window_size": 15,
            "reward_fn": "sharpe",
        },
        "ppo": {
            "learning_rate": 3e-4,
            "batch_size": 64,
        },
        "sac": {
            "learning_rate": 3e-4,
            "batch_size": 64,
            "learning_starts": 500,
        },
        "data": {
            "tickers": ["AAPL", "MSFT", "GOOG", "NVDA", "META"],
        },
    }
    
    config = TrainingConfig.from_dict(config_dict)
    print_config(config)
    
    # Export back to dict
    exported = config.to_dict()
    logger.info(f"\nExported config keys: {list(exported.keys())}")


if __name__ == "__main__":
    example_1_custom_config()
    example_2_presets()
    example_3_sweep()
    example_4_compare_agents()
    example_5_from_dict()
    
    logger.info("\n" + "="*70)
    logger.info("All examples completed!")
    logger.info("="*70)
