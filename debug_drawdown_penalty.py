"""
Quick sanity check: confirms that drawdown_penalty is now wired through correctly.
Runs 20 steps with random actions on two envs (coef=0.1 vs coef=2.0) and prints
a side-by-side reward comparison.  Rewards must differ for the fix to be working.

Usage (from repo root):
    python debug_drawdown_penalty.py
"""

import numpy as np
from pathlib import Path

from env.trading_env import PortfolioTradingEnv
from train.data_utils import load_all_tickers, load_feature_cols

# ── Config ────────────────────────────────────────────────────────────────────
TICKERS   = ["AAPL", "MSFT", "GOOG"]   # small set — loads fast
DATA_DIR  = Path("data/saved/full")
N_STEPS   = 20
COEFS     = [0.1, 2.0]
SEED      = 42
# ─────────────────────────────────────────────────────────────────────────────


def make_env(coef: float, debug: bool = False) -> PortfolioTradingEnv:
    dfs          = load_all_tickers(TICKERS, "test", DATA_DIR)
    feature_cols = load_feature_cols(DATA_DIR)
    return PortfolioTradingEnv(
        dfs=dfs,
        feature_cols=feature_cols,
        reward_fn="drawdown",
        drawdown_penalty=coef,
        debug_reward=debug,
    )


def run_episode(env: PortfolioTradingEnv, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    rewards = []
    for _ in range(N_STEPS):
        action = rng.uniform(-1.0, 1.0, size=env.action_space.shape)
        _, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break
    return rewards


if __name__ == "__main__":
    print(f"Running {N_STEPS} steps with identical random actions, seed={SEED}\n")

    results: dict[float, list[float]] = {}
    for coef in COEFS:
        print(f"{'─'*60}")
        print(f"coef = {coef}  (debug output below)")
        env = make_env(coef, debug=True)
        results[coef] = run_episode(env)
        print()

    # ── Side-by-side comparison ───────────────────────────────────────────────
    print(f"{'─'*60}")
    print(f"{'step':>4}  {'reward(0.1)':>14}  {'reward(2.0)':>14}  {'diff':>14}")
    print(f"{'─'*60}")
    for i, (r1, r2) in enumerate(zip(results[0.1], results[2.0])):
        diff = r2 - r1
        marker = "  <-- differs" if abs(diff) > 1e-9 else "  SAME (bug!)"
        print(f"{i:>4}  {r1:>14.8f}  {r2:>14.8f}  {diff:>14.8f}{marker}")

    any_same = all(abs(a - b) < 1e-9 for a, b in zip(results[0.1], results[2.0]))
    print()
    if any_same:
        print("FAIL: all rewards are identical — penalty coefficient is still not wired through.")
    else:
        print("PASS: rewards differ across coefficients — fix is working correctly.")
