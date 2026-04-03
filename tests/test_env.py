"""
tests/test_env.py
-----------------
Basic smoke tests for PortfolioTradingEnv.

Run with:   pytest tests/test_env.py -v
"""

import numpy as np
import pandas as pd
import pytest

from env.trading_env import PortfolioTradingEnv, BUY, HOLD, SELL


# ─────────────────────────────────────────────────────────────────────────────
# Fixture: synthetic price DataFrame (no yfinance needed for unit tests)
# ─────────────────────────────────────────────────────────────────────────────

def _make_synthetic_df(n_rows: int = 100, n_extra_features: int = 5) -> tuple:
    """
    Creates a minimal synthetic DataFrame that mimics the pipeline output.
    Close prices follow a simple upward trend with noise.
    """
    np.random.seed(42)
    dates  = pd.date_range("2024-01-01", periods=n_rows, freq="B")  # business days
    close  = 100.0 + np.cumsum(np.random.randn(n_rows) * 0.5)       # random walk
    close  = np.maximum(close, 1.0)                                  # no negative prices

    data = {"close": close}
    feature_cols = []

    # Add fake normalized features (uniform in [0, 1])
    for i in range(n_extra_features):
        col_name         = f"feature_{i}"
        data[col_name]   = np.random.rand(n_rows)
        feature_cols.append(col_name)

    df = pd.DataFrame(data, index=dates)
    return df, feature_cols


@pytest.fixture
def env():
    """Default environment with synthetic data."""
    df1, feature_cols = _make_synthetic_df(n_rows=100)
    df2, _ = _make_synthetic_df(n_rows=100)
    return PortfolioTradingEnv(
        dfs={"A": df1, "B": df2},
        feature_cols=feature_cols,
        window_size=10,
        reward_fn="sharpe",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestObservationSpace:
    def test_obs_shape_after_reset(self, env):
        obs, _ = env.reset()
        assert obs.shape == (env.obs_dim,), \
            f"Expected obs shape ({env.obs_dim},), got {obs.shape}"

    def test_obs_dtype(self, env):
        obs, _ = env.reset()
        assert obs.dtype == np.float32

    def test_obs_dim_equals_window_times_features(self, env):
        assert env.obs_dim == env.window_size * env.n_features


class TestStep:
    def test_step_returns_correct_types(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step(np.zeros(2))
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_truncated_always_false(self, env):
        env.reset()
        for _ in range(5):
            _, _, terminated, truncated, _ = env.step(np.zeros(2))
            assert not truncated
            if terminated:
                break

    def test_episode_terminates(self, env):
        """Episode must terminate before the DataFrame is exhausted."""
        env.reset()
        done = False
        steps = 0
        max_steps = env.steps + 10  # should never reach this
        while not done and steps < max_steps:
            _, _, terminated, truncated, _ = env.step(np.zeros(2))
            done = terminated or truncated
            steps += 1
        assert done, "Episode never terminated."


class TestPortfolioMechanics:
    def test_buy_reduces_cash(self, env):
        env.reset()
        cash_before = env._cash
        env.step(np.ones(2) * 0.5)
        assert env._cash < cash_before or np.any(env._shares_held > 0)

    def test_sell_after_buy_restores_cash(self, env):
        env.reset()
        env.step(np.ones(2) * 0.5)
        shares_after_buy = env._shares_held.copy()
        env.step(np.ones(2) * -1.0) # Sell all
        assert np.all(env._shares_held == 0.0)
        assert env._cash > 0.0

    def test_hold_does_not_change_position(self, env):
        env.reset()
        env.step(np.ones(2) * 0.5)
        shares_before = env._shares_held.copy()
        env.step(np.zeros(2))
        np.testing.assert_array_equal(env._shares_held, shares_before)

    def test_portfolio_value_tracked(self, env):
        env.reset()
        _, _, _, _, info = env.step(np.ones(2) * 0.5)
        assert "portfolio_value" in info
        assert info["portfolio_value"] > 0


class TestRewardFunctions:
    @pytest.mark.parametrize("reward_fn", ["pnl", "sharpe", "drawdown"])
    def test_reward_is_finite(self, reward_fn):
        df, feature_cols = _make_synthetic_df(n_rows=100)
        env = PortfolioTradingEnv(
            dfs={"A": df}, feature_cols=feature_cols, window_size=10, reward_fn=reward_fn
        )
        env.reset()
        actions = [np.array([val]) for val in [0.5, 0.0, 0.0, -0.5, 0.0]]
        for action in actions:
            _, reward, terminated, _, _ = env.step(action)
            assert np.isfinite(reward), f"Reward is not finite: {reward}"
            if terminated:
                break

    def test_invalid_reward_fn_raises(self):
        df, feature_cols = _make_synthetic_df()
        with pytest.raises(ValueError, match="reward_fn"):
            PortfolioTradingEnv(
                dfs={"A": df}, feature_cols=feature_cols, reward_fn="invalid_fn"
            )


class TestBuyAndHoldBaseline:
    def test_buy_and_hold_returns_positive_for_rising_prices(self):
        rising_prices = np.linspace(100, 200, 50)
        final_value   = PortfolioTradingEnv.compute_buy_and_hold(
            close_prices=rising_prices,
            initial_capital=10_000,
            transaction_cost=0.001,
        )
        assert final_value > 10_000

    def test_buy_and_hold_returns_less_for_falling_prices(self):
        falling_prices = np.linspace(200, 100, 50)
        final_value    = PortfolioTradingEnv.compute_buy_and_hold(
            close_prices=falling_prices,
            initial_capital=10_000,
            transaction_cost=0.001,
        )
        assert final_value < 10_000