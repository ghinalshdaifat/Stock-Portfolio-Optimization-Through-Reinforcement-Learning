"""
env/trading_env.py
------------------
Custom OpenAI Gymnasium trading environment for single-asset portfolio trading.

This environment implements the full Gymnasium API (step / reset / render / close)
and is designed to plug directly into Stable-Baselines3 agents — your teammates
can import it and pass it to PPO or DQN with zero modification.

MDP Formulation
---------------
    State  s_t : Flattened rolling window of normalized features.
                 shape = (WINDOW_SIZE × n_features,)  dtype = float32

    Action a_t : Box(-1.0, 1.0, (1,))
                   a > 0 = BUY  — invest a fraction `a` of available cash
                   a = 0 = HOLD — do nothing this step
                   a < 0 = SELL — liquidate a fraction `|a|` of held shares

    Reward r_t : Configurable.  Three reward functions are supported:
                   "pnl"      — raw single-step portfolio return
                   "sharpe"   — rolling Sharpe ratio (risk-adjusted)
                   "drawdown" — P&L penalized by current drawdown from peak

    Episode    : One full pass through the DataFrame (train or test).
                 Terminates when the last row is reached.

Trading Mechanics
-----------------
- The agent trades a single asset (one env instance per ticker).
- BUY (a > 0): spends fraction `a` of cash to purchase fractional shares.
- SELL (a < 0): liquidates fraction `|a|` of held shares back to cash.
- HOLD (a = 0): no trade; portfolio value changes only through price movement.
- Every trade incurs a transaction cost equal to TRANSACTION_COST × trade_value,
  which discourages excessive churning (especially relevant for the raw P&L reward).

Usage Example
-------------
    from data.pipeline import build_dataset
    from env.trading_env import PortfolioTradingEnv

    datasets = build_dataset(tickers=["AAPL"])
    data = datasets["AAPL"]

    # Training environment
    train_env = PortfolioTradingEnv(
        df           = data["train_df"],
        feature_cols = data["feature_cols"],
        reward_fn    = "sharpe",
    )

    # Out-of-sample test environment
    test_env = PortfolioTradingEnv(
        df           = data["test_df"],
        feature_cols = data["feature_cols"],
        reward_fn    = "sharpe",
    )

    # Standard Gym loop
    obs, info = train_env.reset(seed=42)
    done = False
    while not done:
        action = train_env.action_space.sample()   # replace with agent.predict()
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
    Single-asset RL trading environment following the OpenAI Gymnasium interface.

    The agent observes a rolling window of normalized market features and
    emits a discrete Buy / Hold / Sell action at each daily time step.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame from data/pipeline.py.
        Must contain a 'close' column and all columns listed in `feature_cols`.
    feature_cols : list[str]
        Normalized feature columns to include in the observation vector.
        Obtain this from datasets["TICKER"]["feature_cols"].
    window_size : int
        Number of past trading days in each observation.
        * Note: Must match the value we use when configuring the agents'
        input layers.
    initial_capital : float
        Starting portfolio cash balance in USD.
    transaction_cost : float
        Fraction of trade value charged as a fee per transaction (e.g., 0.001).
    reward_fn : str
        Which reward function to use: "pnl", "sharpe", or "drawdown".
        * Note: Swap this to run the three-reward comparison.
    render_mode : str or None
        "human" prints a summary line to stdout on each call to render().
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df:               pd.DataFrame,
        feature_cols:     list[str],
        window_size:      int   = WINDOW_SIZE,
        initial_capital:  float = INITIAL_CAPITAL,
        transaction_cost: float = TRANSACTION_COST,
        reward_fn:        str   = "sharpe",
        render_mode:      Optional[str] = None,
    ) -> None:
        super().__init__()

        # Validate reward_fn early 
        valid_reward_fns = {"pnl", "sharpe", "drawdown"}
        if reward_fn not in valid_reward_fns:
            raise ValueError(
                f"reward_fn='{reward_fn}' is not recognized.  "
                f"Choose from: {valid_reward_fns}"
            )

        # Store data 
        self.df              = df.reset_index(drop=True)
        self.feature_cols    = feature_cols
        self.n_features      = len(feature_cols)

        # Pre-extract arrays for fast NumPy indexing at every step
        self.close_prices    = self.df["close"].to_numpy(dtype=np.float32)
        self.feature_matrix  = self.df[feature_cols].to_numpy(dtype=np.float32)

        # Hyperparameters
        self.window_size      = window_size
        self.initial_capital  = initial_capital
        self.transaction_cost = transaction_cost
        self.reward_fn        = reward_fn
        self.render_mode      = render_mode

        # Gymnasium Spaces
        #   - Observation: flattened (window_size × n_features,) vector.
        #   - Using Box with (-inf, +inf) bounds because features are min-max
        #   normalized to [0, 1] during preprocessing, but we leave bounds open
        #   to avoid errors if test data falls slightly outside the training range.
        obs_dim = self.window_size * self.n_features
        self.observation_space = spaces.Box(
            low   = -np.inf,
            high  =  np.inf,
            shape = (obs_dim,),
            dtype = np.float32,
        )

        # Action: Box(-1.0, 1.0, shape=(1,)) for fractional trading
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        # Episode state (initialised properly in reset())
        self._current_step:      int   = self.window_size
        self._cash:              float = self.initial_capital
        self._shares_held:       float = 0.0
        self._portfolio_value:   float = self.initial_capital
        self._peak_value:        float = self.initial_capital
        self._position:          int   = HOLD
        self._return_history:    deque = deque(maxlen=SHARPE_WINDOW)

        # Metric accumulators (reset each episode; exposed via info dict)
        self._n_trades:          int   = 0
        self._total_trade_cost:  float = 0.0
        self._episode_returns:   list  = []

        logger.info(
            f"PortfolioTradingEnv ready — "
            f"steps={len(self.df)} | features={self.n_features} | "
            f"obs_dim={obs_dim} | reward_fn='{self.reward_fn}'"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """
        Returns the current observation: a flattened window of feature rows.

        Shape: (window_size × n_features,) = (obs_dim,)

        We slice [current_step - window_size : current_step] from the
        pre-extracted feature_matrix for O(1) array slicing.
        """
        start = self._current_step - self.window_size
        end   = self._current_step
        window = self.feature_matrix[start:end]   # (window_size, n_features)
        return window.flatten()                    # (window_size * n_features,)

    def _portfolio_value_now(self) -> float:
        """Current total portfolio value = cash + market value of held shares."""
        price = float(self.close_prices[self._current_step])
        return self._cash + self._shares_held * price

    def _compute_reward(self, prev_value: float, curr_value: float) -> float:
        """
        Computes the step reward according to self.reward_fn.

        All three variants are implemented here so your teammates can toggle
        between them by simply changing reward_fn when constructing the env.

        "pnl"
            Raw single-step fractional return.
            r_t = (V_t − V_{t-1}) / V_{t-1}
            Pro: simple, interpretable.
            Con: encourages excessive risk-taking; high variance policy gradients.

        "sharpe"
            Rolling Sharpe ratio over the last SHARPE_WINDOW returns.
            r_t = mean(R) / std(R)   where R = recent return history
            Pro: penalizes volatility → more stable, risk-adjusted policies.
            Con: requires enough history to be meaningful; slow to start.

        "drawdown"
            P&L penalized by the current drawdown fraction from the episode peak.
            r_t = step_return − DRAWDOWN_PENALTY × drawdown
            Pro: explicitly discourages catastrophic losses.
            Con: may be overly conservative in trending markets.
        """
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
            return float(step_return - DRAWDOWN_PENALTY * drawdown)

        # Should never reach here (validated in __init__)
        raise RuntimeError(f"Unhandled reward_fn: '{self.reward_fn}'")

    # ─────────────────────────────────────────────────────────────────────────
    # Gymnasium API
    # ─────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed:    Optional[int]  = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        """
        Resets the environment to the beginning of the episode.

        Always call reset() before starting a new rollout, and also at the
        start of evaluation.  Passes seed to the parent class so that
        action_space.sample() is reproducible.

        Returns
        -------
        observation : np.ndarray   shape (obs_dim,)
        info        : dict         empty dict on reset
        """
        super().reset(seed=seed)

        self._current_step     = self.window_size  # first valid obs index
        self._cash             = self.initial_capital
        self._shares_held      = 0.0
        self._portfolio_value  = self.initial_capital
        self._peak_value       = self.initial_capital
        self._position         = HOLD
        self._n_trades         = 0
        self._total_trade_cost = 0.0
        self._episode_returns  = []
        self._return_history.clear()

        return self._get_observation(), {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Executes one trading step.

        Parameters
        ----------
        action : np.ndarray
            a_t in [-1, 1]. a_t > 0 buys, a_t < 0 sells.

        Returns
        -------
        observation : np.ndarray   — next observation vector, shape (obs_dim,)
        reward      : float        — step reward
        terminated  : bool         — True at the last data row (end of episode)
        truncated   : bool         — always False (no time-limit truncation)
        info        : dict         — diagnostic info for logging / evaluation
        """
        # Ensure action is valid and extract the float value
        action = np.clip(action, self.action_space.low, self.action_space.high)
        a = float(action[0])

        # Portfolio value before trade
        prev_value    = self._portfolio_value_now()
        current_price = float(self.close_prices[self._current_step])
        trade_cost    = 0.0

        # Execute trade
        if a > 0 and self._cash > 0.0:
            # Spend fraction `a` of available cash; fractional shares are allowed.
            cash_to_spend     = a * self._cash
            shares_bought     = cash_to_spend / (current_price * (1 + self.transaction_cost))
            cost              = shares_bought * current_price * self.transaction_cost
            self._shares_held += shares_bought
            self._cash        -= cash_to_spend
            trade_cost         = cost
            self._position     = BUY
            self._n_trades    += 1
            self._total_trade_cost += cost

        elif a < 0 and self._shares_held > 0.0:
            # Liquidate fraction `|a|` of held shares.
            fraction_to_sell  = abs(a)
            shares_to_sell    = fraction_to_sell * self._shares_held
            proceeds          = shares_to_sell * current_price
            cost              = proceeds * self.transaction_cost
            self._cash        += (proceeds - cost)
            self._shares_held -= shares_to_sell
            trade_cost         = cost
            self._position     = SELL
            self._n_trades    += 1
            self._total_trade_cost += cost
        else:
            # HOLD: no trade, no cost.
            self._position = HOLD

        # Advance time 
        self._current_step += 1
        terminated = self._current_step >= len(self.df) - 1

        # Compute reward 
        curr_value            = self._portfolio_value_now()
        self._portfolio_value = curr_value
        reward                = self._compute_reward(prev_value, curr_value)

        # Build observation
        if not terminated:
            obs = self._get_observation()
        else:
            # Return a zero vector on the terminal step — the agent won't use it,
            # but Gymnasium requires a valid observation regardless.
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)

        # Compute episode-level metrics for the info dict
        total_return = (curr_value - self.initial_capital) / self.initial_capital

        ep_returns   = np.array(self._episode_returns, dtype=np.float64)
        sharpe_ratio = (
            float(ep_returns.mean() / (ep_returns.std() + 1e-9))
            if len(ep_returns) > 1 else 0.0
        )
        max_drawdown = (
            float((self._peak_value - curr_value) / (self._peak_value + 1e-9))
        )

        info = {
            # Step-level
            "step":            self._current_step,
            "action":          a,
            "current_price":   current_price,
            "trade_cost":      trade_cost,
            "position":        ACTION_NAMES[self._position],
            # Portfolio state
            "cash":            self._cash,
            "shares_held":     self._shares_held,
            "portfolio_value": curr_value,
            # Episode-level accumulators
            "total_return":    total_return,
            "sharpe_ratio":    sharpe_ratio,
            "max_drawdown":    max_drawdown,
            "n_trades":        self._n_trades,
            "total_trade_cost":self._total_trade_cost,
        }

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, False, info

    def render(self) -> None:
        """Prints a one-line episode summary to stdout."""
        price = float(self.close_prices[self._current_step - 1])
        pv    = self._portfolio_value
        total_return = (pv - self.initial_capital) / self.initial_capital * 100
        print(
            f"Step {self._current_step - 1:4d} | "
            f"Price ${price:9.2f} | "
            f"Portfolio ${pv:12.2f} | "
            f"Cash ${self._cash:10.2f} | "
            f"Shares {self._shares_held:8.4f} | "
            f"Pos: {ACTION_NAMES[self._position]:4s} | "
            f"Return {total_return:+.2f}%"
        )

    def close(self) -> None:
        """No external resources to release."""
        pass

    # ─────────────────────────────────────────────────────────────────────────
    # Utility methods (for future evaluation scripts)
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def obs_dim(self) -> int:
        """Total observation vector length = window_size × n_features."""
        return self.window_size * self.n_features

    @staticmethod
    def compute_buy_and_hold(
        close_prices:    np.ndarray,
        initial_capital: float = INITIAL_CAPITAL,
        transaction_cost:float = TRANSACTION_COST,
    ) -> float:
        """
        Computes the final portfolio value for a buy-and-hold baseline.

        Buys at the first price and holds until the last price, applying a
        single round-trip transaction cost.

        Parameters
        ----------
        close_prices : np.ndarray
            Full close price array for the evaluation period.
        initial_capital : float
        transaction_cost : float

        Returns
        -------
        float
            Final portfolio value after buy-and-hold.
        """
        buy_price    = close_prices[0]
        sell_price   = close_prices[-1]
        shares       = initial_capital / buy_price
        buy_cost     = shares * buy_price * transaction_cost
        shares_net   = (initial_capital - buy_cost) / buy_price
        sell_proceeds = shares_net * sell_price
        sell_cost     = sell_proceeds * transaction_cost
        return sell_proceeds - sell_cost