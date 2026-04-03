print("--- 8. Generating Plots ---")
    PLOT_DIR = os.path.join(SAVE_DIR, "plots")
    os.makedirs(PLOT_DIR, exist_ok=True)

    import sys, os
    sys.path.insert(0, os.path.abspath(".."))
    
    import warnings
    warnings.filterwarnings("ignore")
    
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import seaborn as sns
    from collections import Counter
    
    sns.set_theme(style="darkgrid", palette="muted")
    plt.rcParams["figure.figsize"] = (14, 5)
    
    import config
    from data.pipeline      import build_dataset
    from data.macro_data    import fetch_macro_data
    from env.trading_env    import PortfolioTradingEnv, BUY, HOLD, SELL
    
    # Directory where all CSVs will be saved
    SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath("")), "data", "saved")
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # Ticker to use for single-ticker plots throughout the notebook
    FOCUS_TICKER = "AAPL"
    
    print("All imports OK.")
    print(f"Tickers    : {config.TICKERS}")
    print(f"Period     : {config.START_DATE} → {config.END_DATE}")
    print(f"Window     : {config.WINDOW_SIZE} days")
    print(f"Save dir   : {SAVE_DIR}")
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
    plt.close()
    # Reshape flattened obs → (window_size, n_assets, n_features) for visualization
    n_assets = len(dfs) if 'dfs' in locals() else 1
    obs_3d = obs.reshape(config.WINDOW_SIZE, n_assets, data["n_features"])
    # For visualization, you might want to select a specific asset (e.g., the first one):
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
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
    plt.savefig(os.path.join(PLOT_DIR, f"plot_1.png"))
    plt.close()
