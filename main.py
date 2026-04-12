"""
RL Portfolio Optimizer — Full Pipeline Script
Adapted from main.ipynb
"""

import sys, os
import time
import warnings
import logging
import importlib
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from collections import Counter
from stable_baselines3 import PPO, SAC

# Setup & Configuration
sys.path.insert(0, os.path.abspath(".."))
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams["figure.figsize"] = (14, 5)

import config
from data.pipeline import build_dataset, _align_macro, _QUARTERLY_FUNDAMENTAL_COLS
from data.macro_data import fetch_macro_data
from data.market_data import load_market_data
from data.feature_engineering import engineer_features
from env.trading_env import PortfolioTradingEnv, BUY, HOLD, SELL
import data.pipeline as _pl

# Directory where all CSVs will be saved
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "saved")
os.makedirs(SAVE_DIR, exist_ok=True)

# Ticker to use for single-ticker plots throughout the script
FOCUS_TICKER = "AAPL"

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    log("--- 1. Setup & Configuration ---")
    print("All imports OK.")
    print(f"Tickers    : {config.TICKERS}")
    print(f"Period     : {config.START_DATE} → {config.END_DATE}")
    print(f"Window     : {config.WINDOW_SIZE} days")
    print(f"Save dir   : {SAVE_DIR}\n")

    log("--- 2. Run the Full Pipeline ---")
    print("Running pipeline A — NO quarterly fundamentals (~452 days, recommended for training)...")
    t0 = time.perf_counter()
    datasets_full = build_dataset(
        tickers              = config.TICKERS,
        start                = config.START_DATE,
        end                  = config.END_DATE,
        normalize            = True,
        include_fundamentals = False,
    )
    print(f"Pipeline A done. ({time.perf_counter() - t0:.1f}s)")

    print("\nRunning pipeline B — WITH quarterly fundamentals (~190 days, richer features)...")
    t0 = time.perf_counter()
    datasets_fund = build_dataset(
        tickers              = config.TICKERS,
        start                = config.START_DATE,
        end                  = config.END_DATE,
        normalize            = True,
        include_fundamentals = True,
    )
    print(f"Pipeline B done. ({time.perf_counter() - t0:.1f}s)")

    print("\nRunning raw pipeline A (for inspection)...")
    t0 = time.perf_counter()
    datasets_full_raw = build_dataset(
        tickers              = config.TICKERS,
        start                = config.START_DATE,
        end                  = config.END_DATE,
        normalize            = False,
        include_fundamentals = False,
    )
    print(f"Raw pipeline A done. ({time.perf_counter() - t0:.1f}s)")

    print("\nRunning raw pipeline B (for inspection)...")
    t0 = time.perf_counter()
    datasets_fund_raw = build_dataset(
        tickers              = config.TICKERS,
        start                = config.START_DATE,
        end                  = config.END_DATE,
        normalize            = False,
        include_fundamentals = True,
    )
    print(f"Raw pipeline B done. ({time.perf_counter() - t0:.1f}s)")

    datasets     = datasets_full
    datasets_raw = datasets_full_raw

    print(f"\n✓ Pipeline A (no fundamentals): {len(datasets_full)} tickers | "
          f"{len(datasets_full[config.TICKERS[0]]['train_df'])} train days")
    print(f"✓ Pipeline B (with fundamentals): {len(datasets_fund)} tickers | "
          f"{len(datasets_fund[config.TICKERS[0]]['train_df'])} train days\n")

    log("--- 3. Step Through Pipeline Manually for AAPL ---")
    importlib.reload(_pl)
    t0 = time.perf_counter()
    market_data = load_market_data(tickers=["AAPL"], start="2023-01-01", end="2025-12-31")
    print(f"  Market data downloaded. ({time.perf_counter() - t0:.1f}s)")
    t0 = time.perf_counter()
    enriched    = engineer_features(market_data)
    print(f"  Features engineered. ({time.perf_counter() - t0:.1f}s)")
    t0 = time.perf_counter()
    macro_df    = fetch_macro_data(start="2023-01-01", end="2025-12-31")
    print(f"  Macro data fetched. ({time.perf_counter() - t0:.1f}s)")

    df = enriched["AAPL"]
    print(f"After feature engineering:")
    print(f"  rows       : {len(df)}")
    print(f"  NaN count  : {df.isna().sum().sum()}")

    df = _align_macro(df, macro_df)
    df.index = df.index.tz_localize(None)
    cols_to_drop = [c for c in _QUARTERLY_FUNDAMENTAL_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    
    df_clean = df.dropna()
    print(f"After dropna: {len(df_clean)} rows")

    train_df = df_clean[df_clean.index < "2025-01-01"]
    test_df  = df_clean[df_clean.index >= "2025-01-01"]
    print(f"Split result: {len(train_df)} train | {len(test_df)} test\n")

    log("--- 4. Data Summary & NaN Check ---")
    print(f"{'Ticker':<8} {'Total':>7} {'Train':>7} {'Test':>7} {'Features':>10} {'Obs dim':>9}")
    print("-" * 52)
    for ticker, data in datasets.items():
        print(f"{ticker:<8} {len(data['df']):>7} {len(data['train_df']):>7} {len(data['test_df']):>7} "
              f"{data['n_features']:>10} {data['obs_dim']:>9}")

    print("\nNaN counts per ticker (raw data):")
    all_clean = True
    for ticker, data in datasets_raw.items():
        nan_counts = data["df"].isna().sum()
        total_nans = nan_counts.sum()
        if total_nans != 0:
            all_clean = False
            print(f"  [{ticker}] ⚠ {total_nans} NaN(s) found")
    print("All clean ✓\n" if all_clean else "⚠ Some NaNs remain\n")

    log("--- 5. Gym Environment Smoke-Test ---")
    dfs = {ticker: d["train_df"] for ticker, d in datasets.items()}
    feature_cols = datasets[FOCUS_TICKER]["feature_cols"]

    train_env = PortfolioTradingEnv(
        dfs          = dfs,
        feature_cols = feature_cols,
        reward_fn    = "sharpe",
    )
    
    def run_episode(env, model=None, is_random=False):
        obs, _ = env.reset(seed=42)
        portfolio_values = [env.initial_capital]
        rewards = []
        actions_taken = []
        done = False
        while not done:
            if is_random:
                action = env.action_space.sample()
            else:
                action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            portfolio_values.append(info["portfolio_value"])
            rewards.append(reward)
            actions_taken.append(info["action"])
        return portfolio_values, rewards, actions_taken, info
        
    print("Running Random Baseline, PPO, and SAC...")
    rand_pv, rand_rew, rand_actions, rand_info = run_episode(train_env, is_random=True)
    
    ppo_model = PPO("MlpPolicy", train_env, verbose=0, n_steps=256, batch_size=64)
    ppo_model.learn(total_timesteps=2000)
    ppo_pv, ppo_rew, ppo_actions, ppo_info = run_episode(train_env, model=ppo_model)

    sac_model = SAC("MlpPolicy", train_env, verbose=0, learning_starts=100)
    sac_model.learn(total_timesteps=2000)
    sac_pv, sac_rew, sac_actions, sac_info = run_episode(train_env, model=sac_model)

    def print_summary(name, info):
        print(f"[{name}] Return: {info['total_return']:>+12.2%} | Sharpe: {info['sharpe_ratio']:>8.4f} | Max DD: {info['max_drawdown']:>8.2%}")
    print_summary("Random", rand_info)
    print_summary("PPO", ppo_info)
    print_summary("SAC", sac_info)

    log("--- 6. Buy-and-Hold Baseline ---")
    bah_results = {}
    print(f"{'Ticker':<8} {'B&H Final Value':>18} {'B&H Return':>12}")
    print("-" * 42)
    for ticker, data_ in datasets.items():
        close_prices = data_["test_df"]["close"].values
        bah_value    = PortfolioTradingEnv.compute_buy_and_hold(
            close_prices     = close_prices,
            initial_capital  = config.INITIAL_CAPITAL,
            transaction_cost = config.TRANSACTION_COST,
        )
        bah_return = (bah_value - config.INITIAL_CAPITAL) / config.INITIAL_CAPITAL
        bah_results[ticker] = {"return": bah_return}
        print(f"{ticker:<8} ${bah_value:>17,.2f}  {bah_return:>+11.2%}")

    log("--- 7. Save All Data to CSV ---")
    SAVE_DIR_FULL = os.path.join(SAVE_DIR, "full")
    SAVE_DIR_FUND = os.path.join(SAVE_DIR, "fund")
    os.makedirs(SAVE_DIR_FULL, exist_ok=True)
    os.makedirs(SAVE_DIR_FUND, exist_ok=True)

    def save_datasets(norm_data_dict, raw_data_dict, save_dir, label):
        files = []
        for ticker in norm_data_dict.keys():
            norm_data = norm_data_dict[ticker]
            raw_data  = raw_data_dict[ticker]
            for filename, d in [
                (f"{ticker}_full.csv",  norm_data["df"]),
                (f"{ticker}_train.csv", norm_data["train_df"]),
                (f"{ticker}_test.csv",  norm_data["test_df"]),
                (f"{ticker}_raw.csv",   raw_data["df"]),
            ]:
                path = os.path.join(save_dir, filename)
                d.to_csv(path)
                files.append(path)
                
        feat_path = os.path.join(save_dir, "feature_cols.txt")
        feature_cols = list(norm_data_dict.values())[0]["feature_cols"]
        with open(feat_path, "w") as f:
            f.write("\n".join(feature_cols))
        
        rows = []
        for ticker, t_data in norm_data_dict.items():
            rows.append({
                "ticker":      ticker,
                "total_rows":  len(t_data["df"]),
                "train_rows":  len(t_data["train_df"]),
                "test_rows":   len(t_data["test_df"]),
                "n_features":  t_data["n_features"],
                "obs_dim":     t_data["obs_dim"],
                "has_fundamentals": t_data["include_fundamentals"],
            })
        summary_path = os.path.join(save_dir, "dataset_summary.csv")
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        print(f"✓ {label} saved to: {save_dir}")
    
    save_datasets(datasets_full, datasets_full_raw, SAVE_DIR_FULL, "Pipeline A")
    save_datasets(datasets_fund, datasets_fund_raw, SAVE_DIR_FUND, "Pipeline B")
    
    # Save macro data properly (since the local macro_df was truncated in Step 3)
    full_macro_df = fetch_macro_data(start=config.START_DATE, end=config.END_DATE)
    macro_path = os.path.join(SAVE_DIR_FULL, "macro_data.csv")
    full_macro_df.to_csv(macro_path)
    shutil.copy(macro_path, os.path.join(SAVE_DIR_FUND, "macro_data.csv"))

    # Plot Gym Env smoke test portoflio values
    plt.figure(figsize=(10, 6))
    plt.plot(rand_pv, label="Random")
    plt.plot(ppo_pv, label="PPO")
    plt.plot(sac_pv, label="SAC")
    
    # Calculate Buy and Hold for FOCUS_TICKER on train_df
    focus_train_close = datasets[FOCUS_TICKER]["train_df"]["close"].values
    bah_values = [config.INITIAL_CAPITAL]
    shares = (config.INITIAL_CAPITAL * (1 - config.TRANSACTION_COST)) / focus_train_close[0]
    for p in focus_train_close[1:]:
        bah_values.append(shares * p)
    
    plt.plot(bah_values, label="Buy and Hold", linestyle="--", color="black")
    plt.title(f"Smoke Test Portfolio Value on Train ({FOCUS_TICKER})")
    plt.xlabel("Steps")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "smoke_test_portfolio_value.png"))
    plt.close()
    

    log("--- 8. Generating Plots from Notebook ---")
    os.makedirs(os.path.join(SAVE_DIR, "plots"), exist_ok=True)
    import seaborn as sns
    sns.set_theme(style="darkgrid", palette="muted")
    plt.rcParams["figure.figsize"] = (14, 5)
    
    # We need raw datasets for some plots
    raw_df = datasets_raw[FOCUS_TICKER]["df"]
    raw_df_fund = datasets_fund_raw[FOCUS_TICKER]["df"]
    
    fig, ax = plt.subplots(figsize=(14, 5))
    
    for ticker, data in datasets_raw.items():
        df = data["df"]
        ax.plot(df.index, df["close"], label=ticker, lw=1.3)
    
    # Shade the test period
    split_date = datasets_raw[FOCUS_TICKER]["test_df"].index[0]
    last_date  = datasets_raw[FOCUS_TICKER]["df"].index[-1]
    ax.axvline(split_date, color="black", ls="--", lw=1.2)
    ax.axvspan(split_date, last_date, alpha=0.07, color="orange")
    ax.text(split_date, ax.get_ylim()[1] * 0.97,
            f" Train/Test split\n {split_date.date()}",
            fontsize=8, color="black", va="top")
    
    ax.set_title("Closing Prices — All Tickers (2024–2025)", fontsize=13)
    ax.set_ylabel("Adjusted Close (USD)")
    ax.legend(ncol=5, fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_1.png'))
    plt.close()
    # Use Pipeline B raw data for the fundamentals plot
    # (Pipeline A drops these columns by design)
    raw_df_fund = datasets_fund_raw[FOCUS_TICKER]["df"]
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
    axes = axes.flatten()
    
    fundamental_cols = ["pe_ratio", "pb_ratio", "revenue_growth", "debt_to_equity", "beta", "sentiment"]
    colors           = ["steelblue", "tomato", "seagreen", "purple", "orange", "gray"]
    
    for ax, col, color in zip(axes, fundamental_cols, colors):
        series = raw_df_fund[col].dropna()
        ax.plot(series.index, series.values, color=color, lw=1.3)
        ax.set_title(col, fontsize=11)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        ax.tick_params(axis="x", rotation=30)
    
    plt.suptitle(f"{FOCUS_TICKER} — Time-Varying Fundamental Features (Pipeline B)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_2.png'))
    plt.close()
    print("Note: beta updates every trading day via 60-day rolling window vs. SPY.")
    print("      P/E, P/B, revenue growth, D/E update quarterly with earnings releases.")
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    
    # Panel 1: Price + Bollinger Bands
    ax = axes[0]
    ax.plot(raw_df.index, raw_df["close"],     label="Close",    color="steelblue", lw=1.5)
    ax.plot(raw_df.index, raw_df["bb_upper"],  label="BB Upper", color="tomato",    lw=0.9, ls="--")
    ax.plot(raw_df.index, raw_df["bb_middle"], label="BB Mid",   color="gray",      lw=0.9, ls="--")
    ax.plot(raw_df.index, raw_df["bb_lower"],  label="BB Lower", color="seagreen",  lw=0.9, ls="--")
    ax.fill_between(raw_df.index, raw_df["bb_lower"], raw_df["bb_upper"], alpha=0.07, color="steelblue")
    ax.set_title(f"{FOCUS_TICKER} — Price & Bollinger Bands", fontsize=12)
    ax.legend(fontsize=8, ncol=4)
    ax.set_ylabel("Price (USD)")
    
    # Panel 2: RSI
    ax = axes[1]
    ax.plot(raw_df.index, raw_df["rsi"], color="purple", lw=1.2)
    ax.axhline(70, color="tomato",   ls="--", lw=0.9, label="Overbought (70)")
    ax.axhline(30, color="seagreen", ls="--", lw=0.9, label="Oversold (30)")
    ax.fill_between(raw_df.index, 30, 70, alpha=0.05, color="purple")
    ax.set_ylim(0, 100)
    ax.set_title("RSI (14)", fontsize=12)
    ax.legend(fontsize=8)
    ax.set_ylabel("RSI")
    
    # Panel 3: MACD
    ax = axes[2]
    bar_colors = ["seagreen" if v >= 0 else "tomato" for v in raw_df["macd_diff"]]
    ax.bar(raw_df.index, raw_df["macd_diff"], color=bar_colors, width=1, alpha=0.6, label="Histogram")
    ax.plot(raw_df.index, raw_df["macd"],        color="steelblue", lw=1.1, label="MACD")
    ax.plot(raw_df.index, raw_df["macd_signal"], color="orange",    lw=1.1, label="Signal")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title("MACD", fontsize=12)
    ax.legend(fontsize=8)
    ax.set_ylabel("MACD")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_3.png'))
    plt.close()
    # Moving averages
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(raw_df.index, raw_df["close"],  label="Close",  color="steelblue", lw=1.5)
    ax.plot(raw_df.index, raw_df["sma_20"], label="SMA-20", color="orange",    lw=1.1, ls="--")
    ax.plot(raw_df.index, raw_df["sma_50"], label="SMA-50", color="tomato",    lw=1.1, ls="--")
    ax.plot(raw_df.index, raw_df["ema_20"], label="EMA-20", color="seagreen",  lw=1.1, ls=":")
    ax.set_title(f"{FOCUS_TICKER} — Moving Averages", fontsize=12)
    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_4.png'))
    plt.close()
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    
    labels = {
        "vix":          "VIX — CBOE Volatility Index",
        "t_bill_3m":    "DTB3 — 3-Month T-Bill Rate (%)",
        "treasury_10y": "DGS10 — 10-Year Treasury Yield (%)"
    }
    colors = ["crimson", "steelblue", "seagreen"]
    
    for ax, (col, label), color in zip(axes, labels.items(), colors):
        s = macro_df[col].dropna()
        ax.plot(s.index, s.values, color=color, lw=1.3)
        ax.set_title(label, fontsize=11)
        ax.set_ylabel(label.split("—")[0].strip())
    
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    plt.suptitle("Macroeconomic Indicators — FRED API", y=1.01, fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_5.png'))
    plt.close()
    feature_cols = datasets[FOCUS_TICKER]["feature_cols"]
    feat_df      = datasets[FOCUS_TICKER]["df"][feature_cols]
    corr         = feat_df.corr()
    
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=False, cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, linewidths=0.3, ax=ax
    )
    ax.set_title(f"Feature Correlation Matrix — {FOCUS_TICKER} (normalized)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_6.png'))
    plt.close()
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    
    # Panel 1: Portfolio value over the training period
    ax = axes[0]
    ax.plot(rand_pv, label="Random Policy", color="gray", lw=1.5, ls="--")
    ax.plot(ppo_pv, label="PPO", color="steelblue", lw=1.5)
    ax.plot(sac_pv, label="SAC", color="seagreen", lw=1.5)
    ax.axhline(train_env.initial_capital, color="black", ls=":", lw=1, label=f"Initial Capital (${train_env.initial_capital:,.0f})")
    ax.set_title(f"{FOCUS_TICKER} — Policy Portfolio Value Comparisons (Training Period)", fontsize=12)
    ax.set_ylabel("Portfolio Value (USD)")
    ax.legend(fontsize=9)
    
    # Panel 2: Step rewards (smoothed)
    ax = axes[1]
    window = 20
    ax.plot(pd.Series(rand_rew).rolling(window).mean(), label="Random", color="gray", lw=1)
    ax.plot(pd.Series(ppo_rew).rolling(window).mean(), label="PPO", color="steelblue", lw=1)
    ax.plot(pd.Series(sac_rew).rolling(window).mean(), label="SAC", color="seagreen", lw=1)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(f"Step Rewards (reward_fn='{train_env.reward_fn}', {window}-step rolling mean)")
    ax.set_ylabel("Reward")
    ax.legend(fontsize=9)
    
    # Panel 3: Action distributions
    ax = axes[2]
    sns.kdeplot(rand_actions, ax=ax, label="Random", color="gray", fill=True, alpha=0.2)
    sns.kdeplot(ppo_actions, ax=ax, label="PPO", color="steelblue", fill=True, alpha=0.2)
    sns.kdeplot(sac_actions, ax=ax, label="SAC", color="seagreen", fill=True, alpha=0.2)
    ax.set_title("Action Distributions (-1.0 to 1.0)")
    ax.set_xlabel("Continuous Action Selected (Fraction to Buy/Sell)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_7.png'))
    plt.close()
    # Reshape flattened obs → (window_size, n_features) for visualization
    obs, _ = train_env.reset()
    n_assets = len(dfs)
    obs_3d = obs.reshape(config.WINDOW_SIZE, n_assets, data["n_features"])
    # For visualization, select the first asset (index 0)
    obs_2d = obs_3d[:, 0, :]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(obs_2d.T, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_xlabel("Time Step within Window (oldest → most recent)")
    ax.set_ylabel("Feature")
    ax.set_title(
        f"{FOCUS_TICKER} — Single Agent Observation "
        f"({config.WINDOW_SIZE}-day window × {data['n_features']} features)",
        fontsize=12
    )
    ax.set_yticks(range(data["n_features"]))
    ax.set_yticklabels(data["feature_cols"], fontsize=7)
    plt.colorbar(im, ax=ax, label="Normalized Value [0, 1]")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_8.png'))
    plt.close()
    # Bar chart of buy-and-hold returns per ticker
    tickers = list(bah_results.keys())
    returns = [bah_results[t]["return"] * 100 for t in tickers]
    bar_colors = ["seagreen" if r >= 0 else "tomato" for r in returns]
    
    fig, ax = plt.subplots(figsize=(12, 4))
    bars = ax.bar(tickers, returns, color=bar_colors, edgecolor="white", width=0.6)
    ax.axhline(0, color="gray", lw=0.8)
    
    for bar, val in zip(bars, returns):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (1 if val >= 0 else -2.5),
            f"{val:+.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
    
    ax.set_title("Buy-and-Hold Returns — Out-of-Sample Test Period", fontsize=13)
    ax.set_ylabel("Return (%)")
    ax.set_xlabel("Ticker")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_9.png'))
    plt.close()
    print("\nData export fully completed!")

if __name__ == "__main__":
    main()
