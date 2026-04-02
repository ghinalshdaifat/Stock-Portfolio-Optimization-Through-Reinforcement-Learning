import sys, os

with open('main.py', 'r') as f:
    text = f.read()

# Fix macro_df save
text = text.replace(
"""    # Save macro data
    macro_path = os.path.join(SAVE_DIR_FULL, "macro_data.csv")
    macro_df.to_csv(macro_path)
    shutil.copy(macro_path, os.path.join(SAVE_DIR_FUND, "macro_data.csv"))""",
"""    # Save macro data properly (since the local macro_df was truncated in Step 3)
    import config, shutil, matplotlib.pyplot as plt
    from data.macro_data import fetch_macro_data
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
    plt.close()"""
)

with open('main.py', 'w') as f:
    f.write(text)
