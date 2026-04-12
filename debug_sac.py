"""
debug_sac.py
------------
Diagnostic script to identify SAC training bottlenecks.
"""

import logging
import time
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TICKERS, WINDOW_SIZE, INITIAL_CAPITAL, TRANSACTION_COST
from env.trading_env import PortfolioTradingEnv
from train.data_utils import load_feature_cols, load_all_tickers

# ── Setup logging ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data" / "saved" / "full"

# ── Steps ──────────────────────────────────────────────────────────────────────

logger.info("=" * 70)
logger.info("Step 1: Load data")
logger.info("=" * 70)

t0 = time.perf_counter()
feature_cols = load_feature_cols(DATA_DIR)
dfs = load_all_tickers(TICKERS, "train", DATA_DIR)
logger.info(f"Data loaded in {time.perf_counter() - t0:.2f}s")

# ── Step 2: Create environment ──────────────────────────────────────────────────
logger.info("\n" + "=" * 70)
logger.info("Step 2: Create environment & test stepping")
logger.info("=" * 70)

t0 = time.perf_counter()
env = PortfolioTradingEnv(
    dfs=dfs,
    feature_cols=feature_cols,
    window_size=WINDOW_SIZE,
    initial_capital=INITIAL_CAPITAL,
    transaction_cost=TRANSACTION_COST,
    reward_fn="pnl",
)
logger.info(f"Environment created in {time.perf_counter() - t0:.2f}s")
logger.info(f"  Observation shape: {env.observation_space.shape}")
logger.info(f"  Action shape: {env.action_space.shape}")

# Test a few steps
logger.info("\nTesting environment stepping speed...")
obs, _ = env.reset(seed=0)
step_times = []
for i in range(5):
    t0 = time.perf_counter()
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    step_time = time.perf_counter() - t0
    step_times.append(step_time)
    logger.info(f"  Step {i+1}: {step_time*1000:.1f}ms")

avg_step_time = np.mean(step_times)
logger.info(f"Average step time: {avg_step_time*1000:.1f}ms")
logger.info(f"Estimated 100k steps: {avg_step_time * 100_000 / 60:.1f} min")

# ── Step 3: Test DummyVecEnv ────────────────────────────────────────────────────
logger.info("\n" + "=" * 70)
logger.info("Step 3: Create DummyVecEnv")
logger.info("=" * 70)

def make_env():
    dfs = load_all_tickers(TICKERS, "train", DATA_DIR)
    env = PortfolioTradingEnv(
        dfs=dfs,
        feature_cols=load_feature_cols(DATA_DIR),
        window_size=WINDOW_SIZE,
        initial_capital=INITIAL_CAPITAL,
        transaction_cost=TRANSACTION_COST,
        reward_fn="pnl",
    )
    return env

t0 = time.perf_counter()
vec_env = DummyVecEnv([make_env])
logger.info(f"DummyVecEnv created in {time.perf_counter() - t0:.2f}s")

# ── Step 4: Test SAC model creation ────────────────────────────────────────────
logger.info("\n" + "=" * 70)
logger.info("Step 4: Create SAC model (this can take a while...)")
logger.info("=" * 70)

t0 = time.perf_counter()
try:
    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=2_048,
        batch_size=64,
        learning_starts=500,
        verbose=1,
        device="auto",
    )
    logger.info(f"SAC model created in {time.perf_counter() - t0:.2f}s")
    logger.info(f"  Actor network size: {sum(p.numel() for p in model.actor.parameters()):,} params")
    logger.info(f"  Critic network size: {sum(p.numel() for p in model.critic.parameters()):,} params")
except Exception as e:
    logger.error(f"Failed to create SAC model: {e}", exc_info=True)
    sys.exit(1)

# ── Step 5: Test learn() call (limited steps) ──────────────────────────────────
logger.info("\n" + "=" * 70)
logger.info("Step 5: Test training with 1000 steps (timeout at 5 min)")
logger.info("=" * 70)

t0 = time.perf_counter()
try:
    # Use a timeout with alarm if available
    model.learn(total_timesteps=1000, progress_bar=True, log_interval=100)
    elapsed = time.perf_counter() - t0
    logger.info(f"Training completed in {elapsed:.1f}s ({1000/elapsed:.0f} steps/sec)")
except Exception as e:
    logger.error(f"Training failed: {e}", exc_info=True)
    sys.exit(1)
finally:
    vec_env.close()

logger.info("\n" + "=" * 70)
logger.info("All diagnostics complete!")
logger.info("=" * 70)
