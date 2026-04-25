"""
train/training_config.py
------------------------
Flexible configuration wrapper for training runs.
Allows sweeping over hyperparameters without modifying hardcoded values.
"""

from dataclasses import dataclass, field
from typing import Optional, Literal
from pathlib import Path


@dataclass
class EnvironmentConfig:
    """Environment hyperparameters that affect agent learning."""
    
    # Portfolio setup
    initial_capital: float = 100_000.0      # Starting cash in USD
    transaction_cost: float = 0.002         # Percent per trade (0.2% = commission + bid-ask spread)
    window_size: int = 20                   # Rolling observation window (days; 29 assets × 20 days × 20 features = 11,600 dims)
    
    # Reward function parameters
    reward_fn: Literal["pnl", "sharpe", "drawdown", "all"] = "all"
    sharpe_window: int = 20                 # Window for rolling Sharpe calculation
    drawdown_penalty: float = 0.1           # Weight on drawdown penalty
    
    # Advanced environment options
    render_mode: Optional[str] = None        # "human" for debug output
    
    def __post_init__(self):
        """Validate parameters."""
        if self.initial_capital <= 0:
            raise ValueError(f"initial_capital must be > 0, got {self.initial_capital}")
        if not (0 <= self.transaction_cost < 0.1):
            raise ValueError(f"transaction_cost should be [0, 0.1), got {self.transaction_cost}")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.reward_fn not in {"pnl", "sharpe", "drawdown", "all"}:
            raise ValueError(f"reward_fn must be 'pnl'|'sharpe'|'drawdown'|'all', got {self.reward_fn}")


@dataclass
class PPOConfig:
    """PPO algorithm hyperparameters."""
    
    learning_rate: float = 3e-4
    batch_size: int = 64
    n_steps: int = 2048                 # Steps before policy update
    n_epochs: int = 10                  # Epochs per update
    gamma: float = 0.99                 # Discount factor
    gae_lambda: float = 0.95            # GAE parameter
    clip_range: float = 0.2             # Clipping range
    ent_coef: float = 0.01              # Entropy weight
    verbose: int = 1
    device: str = "cuda"

    def to_dict(self) -> dict:
        """Convert to dict for SB3."""
        return {
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "n_steps": self.n_steps,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "ent_coef": self.ent_coef,
            "verbose": self.verbose,
            "device": self.device,
        }


@dataclass
class SACConfig:
    """SAC algorithm hyperparameters (for large obs spaces)."""
    
    learning_rate: float = 3e-4
    batch_size: int = 64                     # Reduced for 11.6k-dim obs
    buffer_size: int = 100_000               # Replay buffer size
    optimize_memory_usage: bool = True       # halves replay buffer RAM
    learning_starts: int = 5_000             # Steps before first update
    train_freq: int = 4                      # Gradient updates per env step
    tau: float = 0.005                       # Soft update coefficient
    gamma: float = 0.99                      # Discount factor
    ent_coef: str = "auto"                   # Auto-tune entropy coefficient
    target_entropy: str = "auto"             # Auto-tune entropy target
    handle_timeout_termination: bool = False # must be False when optimize_memory_usage=True
    verbose: int = 1
    device: str = "cuda"
    
    def to_dict(self) -> dict:
        """Convert to dict for SB3."""
        return {
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "optimize_memory_usage": self.optimize_memory_usage,  # halves replay buffer RAM
            "replay_buffer_kwargs": {
                "handle_timeout_termination": self.handle_timeout_termination,
            },
            "learning_starts": self.learning_starts,
            "train_freq": self.train_freq,
            "tau": self.tau,
            "gamma": self.gamma,
            "ent_coef": self.ent_coef,
            "target_entropy": self.target_entropy,
            "verbose": self.verbose,
            "device": self.device,
        }


@dataclass
class DataConfig:
    """Data loading and preprocessing parameters."""
    
    data_dir: Path = Path("data/saved/full")
    tickers: list[str] = field(default_factory=lambda: [
        "AAPL", "MSFT", "GOOG", "NVDA", "META", "CSCO",
        "AMZN", "TSLA", "HD", "MCD", "SBUX",
        "JNJ", "UNH", "LLY", "PFE", "MRK",
        "V", "MA", "JPM", "BAC", "MS",
        "PG", "KO", "WMT", "PEP",
        "XOM", "CVX", "BA", "CAT"
    ])
    split: Literal["train", "test"] = "train"
    
    @property
    def n_assets(self) -> int:
        return len(self.tickers)


@dataclass
class TrainingConfig:
    """Master configuration for a training run."""
    
    # Major components
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    # Training parameters
    agent: Literal["ppo", "sac"] = "ppo"
    reward_fn: str = "all"              # Can override the env config
    timesteps: int = 500_000
    num_seeds: int = 1
    seed: int = 42
    
    # Output
    results_dir: Path = Path("results")
    log_tensorboard: bool = True
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "TrainingConfig":
        """Create config from nested dict (e.g., from JSON/YAML)."""
        env_cfg = EnvironmentConfig(**config_dict.get("env", {}))
        ppo_cfg = PPOConfig(**config_dict.get("ppo", {}))
        sac_cfg = SACConfig(**config_dict.get("sac", {}))
        data_cfg = DataConfig(**config_dict.get("data", {}))
        
        return cls(
            env=env_cfg,
            ppo=ppo_cfg,
            sac=sac_cfg,
            data=data_cfg,
            **{k: v for k, v in config_dict.items() 
               if k not in {"env", "ppo", "sac", "data"}}
        )
    
    def to_dict(self) -> dict:
        """Convert to nested dict."""
        return {
            "env": {
                "initial_capital": self.env.initial_capital,
                "transaction_cost": self.env.transaction_cost,
                "window_size": self.env.window_size,
                "reward_fn": self.env.reward_fn,
                "sharpe_window": self.env.sharpe_window,
                "drawdown_penalty": self.env.drawdown_penalty,
            },
            "ppo": self.ppo.to_dict(),
            "sac": self.sac.to_dict(),
            "data": {
                "data_dir": str(self.data.data_dir),
                "tickers": self.data.tickers,
                "n_assets": self.data.n_assets,
            },
            "agent": self.agent,
            "reward_fn": self.reward_fn,
            "timesteps": self.timesteps,
            "seed": self.seed,
        }


# ── Preset configurations for common use cases ──────────────────────────────

def small_experiment() -> TrainingConfig:
    """Quick test with fewer assets and shorter training."""
    cfg = TrainingConfig()
    cfg.data.tickers = ["AAPL", "MSFT", "GOOG"]
    cfg.timesteps = 50_000
    cfg.ppo.n_steps = 1024
    cfg.sac.buffer_size = 1_024
    return cfg


def rich_trading_env() -> TrainingConfig:
    """High-capital starting position for rapid learning."""
    cfg = TrainingConfig()
    cfg.env.initial_capital = 1_000_000.0
    cfg.env.transaction_cost = 0.0005  # Lower fees for larger trades
    return cfg


def tight_stop_loss() -> TrainingConfig:
    """Penalize drawdown heavily."""
    cfg = TrainingConfig()
    cfg.env.reward_fn = "drawdown"
    cfg.env.drawdown_penalty = 0.5  # Heavy penalty
    return cfg


def minimal_observation() -> TrainingConfig:
    """Shorter observation window for faster learning."""
    cfg = TrainingConfig()
    cfg.env.window_size = 5  # Just 1 week
    cfg.ppo.batch_size = 32  # Smaller batches
    cfg.sac.batch_size = 32
    return cfg


def exploration_mode() -> TrainingConfig:
    """High entropy for exploration."""
    cfg = TrainingConfig()
    cfg.ppo.ent_coef = 0.1
    cfg.sac.ent_coef = "auto"  # Will self-tune
    return cfg
