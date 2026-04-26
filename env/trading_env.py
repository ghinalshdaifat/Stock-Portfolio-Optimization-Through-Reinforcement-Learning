"""
env/trading_env.py
------------------
Custom OpenAI Gymnasium trading environment for multi-asset portfolio trading.

This environment implements the full Gymnasium API (step / reset / render / close)
and is designed to plug directly into Stable-Baselines3 agents — your teammates
can import it and pass it to PPO or SAC with zero modification.

MDP Formulation
---------------
    State  s_t : Flattened rolling window of normalized features across all assets.
                 shape = (WINDOW_SIZE × n_assets × n_features,)  dtype = float32

    Action a_t : Box(-1.0, 1.0, shape=(n_assets,))
                   a[i] > 0 = BUY  — invest fraction a[i] of cash into asset i
                   a[i] = 0 = HOLD — no trade for asset i
                   a[i] < 0 = SELL — liquidate fraction |a[i]| of held shares of asset i
                   If sum of buy fractions > 1, they are normalized so total spend <= cash.

    Reward r_t : Configurable.  Three reward functions are supported:
                   "pnl"      — raw single-step portfolio return
                   "sharpe"   — rolling Sharpe ratio (risk-adjusted)
                   "drawdown" — P&L penalized by current drawdown from peak

    Episode    : One full pass through the aligned DataFrames (train or test).
                 Terminates when the last row is reached.

Trading Mechanics
-----------------
- The agent trades all assets simultaneously each step.
- Sells are executed first (freeing up cash), then buys.
- BUY (a[i] > 0): spends fraction a[i] of available cash on asset i.
- SELL (a[i] < 0): liquidates fraction |a[i]| of held shares of asset i.
- HOLD (a[i] = 0): no trade; value changes only through price movement.
- Every trade incurs a transaction cost equal to TRANSACTION_COST × trade_value.

Usage Example
-------------
    from data.pipeline import build_dataset
    from env.trading_env import PortfolioTradingEnv

    datasets = build_dataset(tickers=["AAPL", "MSFT", "NVDA"])
    feature_cols = datasets["AAPL"]["feature_cols"]

    train_dfs = {ticker: d["train_df"] for ticker, d in datasets.items()}
    test_dfs  = {ticker: d["test_df"]  for ticker, d in datasets.items()}

    # Training environment
    train_env = PortfolioTradingEnv(
        dfs          = train_dfs,
        feature_cols = feature_cols,
        reward_fn    = "sharpe",
    )

    # Out-of-sample test environment
    test_env = PortfolioTradingEnv(
        dfs          = test_dfs,
        feature_cols = feature_cols,
        reward_fn    = "sharpe",
    )

    # Standard Gym loop
    obs, info = train_env.reset(seed=42)
    done = False
    while not done:
        action = train_env.action_space.sample()   # shape (n_assets,); replace with agent.predict()
        obs, reward, terminated, truncated, info = train_env.step(action)
        done = terminated or truncated
"""

import logging
from collections import deque
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from config import (
    WINDOW_SIZE,
    TRANSACTION_COST,
    INITIAL_CAPITAL,
    SHARPE_WINDOW,
    DRAWDOWN_PENALTY,
)

logger = logging.getLogger(__name__)

# Action constants
#   - Using named constants here makes the code that calls step() much more readable.
SELL = 0
HOLD = 1
BUY  = 2

ACTION_NAMES = {SELL: "SELL", HOLD: "HOLD", BUY: "BUY"}


class PortfolioTradingEnv(gym.Env):
    """
    Multi-asset RL trading environment following the OpenAI Gymnasium interface.

    The agent observes a rolling window of normalized market features across all
    assets and emits a continuous action vector controlling buy/sell fractions
    for each asset simultaneously.

    Parameters
    ----------
    dfs : dict[str, pd.DataFrame]
        Mapping of ticker symbol → preprocessed DataFrame from data/pipeline.py.
        Each DataFrame must contain a 'close' column and all columns in `feature_cols`.
        DataFrames are inner-joined on their date index at construction time.
    feature_cols : list[str]
        Normalized feature columns to include in the observation vector.
        Obtain this from datasets["TICKER"]["feature_cols"].
    window_size : int
        Number of past trading days in each observation.
    initial_capital : float
        Starting portfolio cash balance in USD.
    transaction_cost : float
        Fraction of trade value charged as a fee per transaction (e.g., 0.001).
    reward_fn : str
        Which reward function to use: "pnl", "sharpe", or "drawdown".
    render_mode : str or None
        "human" prints a summary line to stdout on each call to render().
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        dfs:               dict[str, pd.DataFrame],
        feature_cols:      list[str],
        window_size:       int   = WINDOW_SIZE,
        initial_capital:   float = INITIAL_CAPITAL,
        transaction_cost:  float = TRANSACTION_COST,
        reward_fn:         str   = "all",
        drawdown_penalty:  float = DRAWDOWN_PENALTY,
        render_mode:       Optional[str] = None,
        debug_reward:      bool  = False,
    ) -> None:
        super().__init__()

        # Validate reward_fn early 
        valid_reward_fns = {"pnl", "sharpe", "drawdown", "all"}
        if reward_fn not in valid_reward_fns:
            raise ValueError(
                f"reward_fn='{reward_fn}' is not recognized.  "
                f"Choose from: {valid_reward_fns}"
            )

        self.feature_cols = feature_cols
        self.n_features   = len(feature_cols)

        # Align all dataframes by inner join on index
        common_index = None
        for df in dfs.values():
            if common_index is None:
                common_index = df.index
            else:
                common_index = common_index.intersection(df.index)
        
        self.tickers = list(dfs.keys())
        self.n_assets = len(self.tickers)
        
        aligned_dfs = [dfs[tic].loc[common_index].reset_index(drop=True) for tic in self.tickers]
        self.steps = len(common_index)
        if self.steps == 0:
            raise ValueError("No overlapping dates found in the provided DataFrames.")

        # Pre-extract arrays for fast NumPy indexing at every step
        # close_prices: (n_steps, n_assets)
        self.close_prices = np.stack([df["close"].to_numpy(dtype=np.float32) for df in aligned_dfs], axis=1)
        
        # feature_matrix: (n_steps, n_assets, n_features)
        self.feature_matrix = np.stack([df[feature_cols].to_numpy(dtype=np.float32) for df in aligned_dfs], axis=1)

        # Hyperparameters
        self.window_size       = window_size
        self.initial_capital   = initial_capital
        self.transaction_cost  = transaction_cost
        self.reward_fn         = reward_fn
        self.drawdown_penalty  = drawdown_penalty
        self.render_mode       = render_mode
        self.debug_reward      = debug_reward

        # Gymnasium Spaces
        #   - Observation: flattened (window_size × n_assets × n_features,) vector.
        obs_dim = self.window_size * self.n_assets * self.n_features
        self.obs_dim = obs_dim
        self.observation_space = spaces.Box(
            low   = -np.inf,
            high  =  np.inf,
            shape = (obs_dim,),
            dtype = np.float32,
        )

        # Action: Box(-1.0, 1.0, shape=(n_assets,)) for fractional trading across portfolio
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_assets,), dtype=np.float32)

        # Episode state
        self._current_step:      int   = self.window_size
        self._cash:              float = self.initial_capital
        self._shares_held:       np.ndarray = np.zeros(self.n_assets, dtype=np.float32)
        self._portfolio_value:   float = self.initial_capital
        self._peak_value:        float = self.initial_capital
        self._return_history:    deque = deque(maxlen=SHARPE_WINDOW)

        # Metric accumulators
        self._n_trades:          int   = 0
        self._total_trade_cost:  float = 0.0
        self._episode_returns:   list  = []
        self._drawdown_terms:    list  = []   # DRAWDOWN_PENALTY * drawdown per step (drawdown reward only)

        logger.info(
            f"PortfolioTradingEnv ready — "
            f"assets={self.n_assets} | steps={self.steps} | features={self.n_features} | "
            f"obs_dim={obs_dim} | reward_fn='{self.reward_fn}'"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """
        Returns the current observation: a flattened window of feature rows.

        Shape: (window_size × n_assets × n_features,) = (obs_dim,)

        We slice [current_step - window_size : current_step] from the
        pre-extracted feature_matrix for O(1) array slicing.
        """
        start  = self._current_step - self.window_size
        end    = self._current_step
        window = self.feature_matrix[start:end]   # (window_size, n_assets, n_features)
        return window.flatten()

    def _portfolio_value_now(self) -> float:
        """Current total portfolio value = cash + market value of held shares."""
        idx = min(self._current_step, self.steps - 1)
        prices = self.close_prices[idx]
        return float(self._cash + np.sum(self._shares_held * prices))

    def _compute_reward(self, prev_value: float, curr_value: float) -> float:
        """Computes step reward"""
        step_return = (curr_value - prev_value) / (prev_value + 1e-9)
        self._return_history.append(step_return)
        self._episode_returns.append(step_return)

        if self.reward_fn == "pnl":
            return float(step_return)

        elif self.reward_fn == "sharpe":
            if len(self._return_history) < 2:
                return 0.0
            returns = np.array(self._return_history, dtype=np.float64)
            return float(returns.mean() / (returns.std() + 1e-9))

        elif self.reward_fn == "drawdown":
            self._peak_value = max(self._peak_value, curr_value)
            drawdown = (self._peak_value - curr_value) / (self._peak_value + 1e-9)
            penalty_term = self.drawdown_penalty * drawdown
            self._drawdown_terms.append(penalty_term)
            raw_reward = float(step_return - penalty_term)
            if self.debug_reward:
                print(f"[debug] step={self._current_step} coef={self.drawdown_penalty} "
                      f"dd={drawdown:.6f} penalty={penalty_term:.6f} "
                      f"step_return={step_return:.6f} raw_reward={raw_reward:.6f}")
            return raw_reward
        
        elif self.reward_fn == "all":
            # Combined reward: average of pnl, sharpe, and drawdown
            # Compute pnl component
            pnl_reward = step_return
            
            # Compute sharpe component
            if len(self._return_history) < 2:
                sharpe_reward = 0.0
            else:
                returns = np.array(self._return_history, dtype=np.float64)
                sharpe_reward = float(returns.mean() / (returns.std() + 1e-9))
            
            # Compute drawdown component
            self._peak_value = max(self._peak_value, curr_value)
            drawdown = (self._peak_value - curr_value) / (self._peak_value + 1e-9)
            penalty_term = self.drawdown_penalty * drawdown
            self._drawdown_terms.append(penalty_term)
            drawdown_reward = float(step_return - penalty_term)
            
            # Average the three components (equally weighted)
            combined = (pnl_reward + sharpe_reward + drawdown_reward) / 3.0
            return float(combined)

        # Should never reach here (validated in __init__)
        raise RuntimeError(f"Unhandled reward_fn: '{self.reward_fn}'")

    # ─────────────────────────────────────────────────────────────────────────
    # Gymnasium API
    # ─────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed:    float = None,
        options: dict = None,
    ) -> tuple[np.ndarray, dict]:
        """Resets the environment to the beginning of the episode."""
        super().reset(seed=seed)

        self._current_step     = self.window_size  # first valid obs index
        self._cash             = float(self.initial_capital)
        self._shares_held      = np.zeros(self.n_assets, dtype=np.float32)
        self._portfolio_value  = self.initial_capital
        self._peak_value       = self.initial_capital
        self._return_history.clear()
        
        self._n_trades         = 0
        self._total_trade_cost = 0.0
        self._episode_returns  = []
        self._drawdown_terms   = []

        return self._get_observation(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Takes a continuous action vector, executes trades, and advances one day.

        The action space is Box(-1, 1, shape=(n_assets,)). Mapping:
          action < 0  => SELL |action|% of current held shares for that asset
          action == 0 => HOLD
          action > 0  => BUY amount. If sum(buy_actions) > 1, normalized.
        """
        # 1. State before action
        prev_value = self._portfolio_value_now()
        prices     = self.close_prices[self._current_step]
        actions    = np.clip(action, -1.0, 1.0)

        # 2. Execute Action
        # Sells first (frees up cash)
        for i, a in enumerate(actions):
            if a < 0:
                fraction = abs(a)
                shares_to_sell = self._shares_held[i] * fraction

                if shares_to_sell > 0:
                    trade_value = shares_to_sell * prices[i]
                    fee         = trade_value * self.transaction_cost
                    self._cash             += (trade_value - fee)
                    self._shares_held[i]   -= shares_to_sell
                    self._n_trades         += 1
                    self._total_trade_cost += fee

        # Buys second
        buy_fractions = np.maximum(actions, 0.0)
        total_buy_fraction = np.sum(buy_fractions)
        if total_buy_fraction > 1.0:
            buy_fractions /= total_buy_fraction

        cash_to_spend = self._cash
        for i, a in enumerate(buy_fractions):
            if a > 0:
                spend_amount = cash_to_spend * a
                if spend_amount > 0:
                    shares_to_buy = spend_amount / (prices[i] * (1 + self.transaction_cost))
                    trade_value   = shares_to_buy * prices[i]
                    fee           = trade_value * self.transaction_cost

                    self._cash             -= (trade_value + fee)
                    self._shares_held[i]   += shares_to_buy
                    self._n_trades         += 1
                    self._total_trade_cost += fee

        # 3. Advance time
        self._current_step += 1

        # 4. Check termination
        # Episode ends when we run out of data
        terminated = bool(self._current_step >= self.steps)
        truncated  = False

        # 5. Compute new state & reward
        curr_value = self._portfolio_value_now()
        reward     = self._compute_reward(prev_value, curr_value)
        obs        = self._get_observation()

        self._portfolio_value = curr_value

        info = {
            "step":             self._current_step,
            "portfolio_value":  float(curr_value),
            "cash":             float(self._cash),
            "reward":           float(reward),
            "action":           actions.tolist(),
        }

        # If done, attach episode-level summary metrics
        if terminated:
            ep_return = (curr_value - self.initial_capital) / self.initial_capital
            returns_arr = np.array(self._episode_returns, dtype=np.float64)
            sharpe = 0.0
            if len(returns_arr) > 1 and returns_arr.std() > 0:
                sharpe = np.sqrt(252) * float(returns_arr.mean() / returns_arr.std())
                
            peak = float(self.initial_capital)
            max_dd = 0.0
            pv = self.initial_capital
            for step_ret in self._episode_returns:
                pv *= (1 + step_ret)
                peak = max(peak, pv)
                dd = (peak - pv) / peak
                max_dd = max(max_dd, dd)

            info["total_return"] = ep_return
            info["sharpe_ratio"] = sharpe
            info["max_drawdown"] = max_dd
            info["total_trades"] = self._n_trades
            info["total_fees"]   = self._total_trade_cost

        return obs, reward, terminated, truncated, info

    def render(self) -> None:
        pass

    def close(self) -> None:
        pass

    # ─────────────────────────────────────────────────────────────────────────
    # Static Utils
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_buy_and_hold(
        close_prices:     np.ndarray,
        initial_capital:  float,
        transaction_cost: float,
    ) -> float:
        """
        Utility to calculate terminal value of buy-and-hold strategy for a portfolio.
        Spends all initial capital equally across assets on step 0.
        close_prices shape: (n_steps, n_assets) or (n_steps,)
        """
        if close_prices.ndim == 1:
            close_prices = close_prices.reshape(-1, 1)

        n_assets = close_prices.shape[1]
        capital_per_asset = initial_capital / n_assets

        initial_prices = close_prices[0]
        final_prices   = close_prices[-1]

        shares = capital_per_asset / (initial_prices * (1.0 + transaction_cost))
        final_value = np.sum(shares * final_prices)
        return float(final_value)
