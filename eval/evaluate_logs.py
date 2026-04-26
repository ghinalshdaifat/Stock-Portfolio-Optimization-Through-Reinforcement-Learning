#!/usr/bin/env python3
"""
evaluate_logs.py — Parse training logs and produce tables + plots.

Run from the project root:
    python eval/evaluate_logs.py [--logs-dir logs/] [--output-dir eval/output/]

Outputs (inside --output-dir):
    results.csv                  full parsed records (one row per agent × reward_fn)
    summary_table.csv            summary sorted by agent × reward_fn
    total_return.png             grouped bar: PPO vs SAC by reward function
    sharpe_ratio.png             grouped bar: Sharpe ratio
    max_drawdown.png             grouped bar: max drawdown
    heatmap_total_return.png     agent × reward_fn heatmap for total return
    heatmap_sharpe_ratio.png     agent × reward_fn heatmap for Sharpe ratio
    sweep_performance.png        penalty sweep: return / Sharpe / drawdown vs coefficient
    sweep_action_distribution.png penalty sweep: buy/hold/sell share vs coefficient
    sweep_penalty_term.png       penalty sweep: mean penalty term vs coefficient (sanity)
"""

import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── Regex / parsing helpers ───────────────────────────────────────────────────

_TRAINING_HEADER = re.compile(r"={10,}\s*\nTRAINING CONFIGURATION\s*\n={10,}")


def _pct(s: str) -> float:
    """'+15.28%' → 15.28  (plain percentage, not fraction)"""
    return float(s.strip().rstrip("%").lstrip("+"))


def _re_float(pattern: str, text: str, default=None):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


def _re_int(pattern: str, text: str, default=None):
    m = re.search(pattern, text)
    return int(m.group(1).replace(",", "")) if m else default


def _re_str(pattern: str, text: str, default=None):
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default


def _parse_config(seg: str) -> dict:
    cfg = {
        "agent":            _re_str(r"Agent:\s*(\S+)", seg),
        "timesteps":        _re_int(r"Timesteps:\s*([\d,]+)", seg),
        "seed":             _re_int(r"Seed:\s*(\d+)", seg),
        "transaction_cost": _re_float(r"Transaction Cost:\s*([\d.]+)%", seg),
        "window_size":      _re_int(r"Window Size:\s*(\d+)\s*days", seg),
        "train_reward_fn":  _re_str(r"Reward Function:\s*(\S+)", seg),
        "drawdown_penalty": _re_float(r"Drawdown Penalty:\s*([\d.]+)", seg),
        "num_tickers":      _re_int(r"Tickers:\s*(\d+)", seg),
        "learning_rate":    _re_float(r"learning_rate:\s*([\d.e+-]+)", seg),
        "batch_size":       _re_int(r"batch_size:\s*(\d+)", seg),
        "gamma":            _re_float(r"gamma:\s*([\d.]+)", seg),
        "ent_coef":         _re_str(r"ent_coef:\s*(\S+)", seg),
        # PPO-specific
        "n_steps":          _re_int(r"n_steps:\s*(\d+)", seg),
        "n_epochs":         _re_int(r"n_epochs:\s*(\d+)", seg),
        "gae_lambda":       _re_float(r"gae_lambda:\s*([\d.]+)", seg),
        "clip_range":       _re_float(r"clip_range:\s*([\d.]+)", seg),
        # SAC-specific
        "buffer_size":      _re_int(r"buffer_size:\s*(\d+)", seg),
        "learning_starts":  _re_int(r"learning_starts:\s*(\d+)", seg),
        "train_freq":       _re_int(r"train_freq:\s*(\d+)", seg),
        "tau":              _re_float(r"tau:\s*([\d.]+)", seg),
    }
    return cfg


def _parse_results(seg: str) -> list[dict]:
    rows = []
    m = re.search(
        r"RESULTS SUMMARY\s*\n={10,}\s*\n"
        r"reward_fn\s+total_return\s+bah_return\s+beat_bah\s+sharpe_ratio\s+max_drawdown\s*\n"
        r"((?:[^\n]*\n)*?)"
        r"={10,}",
        seg,
    )
    if not m:
        return rows
    for line in m.group(1).strip().splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            rows.append({
                "reward_fn":    parts[0],
                "total_return": _pct(parts[1]),
                "bah_return":   _pct(parts[2]),
                "beat_bah":     parts[3] == "True",
                "sharpe_ratio": float(parts[4]),
                "max_drawdown": float(parts[5]),
            })
        except (ValueError, IndexError):
            continue
    return rows


def parse_log_file(path: Path) -> list[dict]:
    text = path.read_text(errors="replace")
    starts = [m.start() for m in _TRAINING_HEADER.finditer(text)]
    if not starts:
        return []

    records = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        seg = text[start:end]
        cfg = _parse_config(seg)
        for row in _parse_results(seg):
            records.append({**cfg, **row, "source_file": path.name})
    return records


def load_logs(logs_dir: Path, debug: bool = False) -> pd.DataFrame:
    # Collect all rl_portfolio_<jobid>.log and rl_portfolio_<jobid>.err files,
    # then restrict to the single latest job (highest numeric job ID).
    candidates = [
        f for f in logs_dir.iterdir()
        if re.match(r"rl_portfolio_\d+\.(log|err)$", f.name)
    ]
    if not candidates:
        raise SystemExit(f"No rl_portfolio_<jobid>.log/.err files found in {logs_dir}")

    latest_job_id = max(int(re.search(r"rl_portfolio_(\d+)\.", f.name).group(1)) for f in candidates)
    selected = sorted(f for f in candidates if f"rl_portfolio_{latest_job_id}." in f.name)
    print(f"\n  Latest job ID: {latest_job_id}  ({len(selected)} file(s): {[f.name for f in selected]})")

    all_records = []
    for f in selected:
        records = parse_log_file(f)
        print(f"  {f.name}: {len(records)} records")
        all_records.extend(records)

    df = pd.DataFrame(all_records)
    if df.empty:
        raise SystemExit("No records parsed — check that log files match expected format.")

    # ── Pre-dedup diagnostic ──────────────────────────────────────────────────
    if debug:
        diag_cols = ["source_file", "agent", "reward_fn", "total_return"]
        print("\n  [DEBUG] All records before deduplication:")
        print("  " + "  ".join(f"{c:<35}" if c == "source_file" else f"{c:<15}" for c in diag_cols))
        print("  " + "-" * 80)
        for _, row in df[diag_cols].iterrows():
            print("  " + f"  {row['source_file']:<35}{row['agent']:<15}"
                  f"{row['reward_fn']:<15}{row['total_return']:<15.2f}")

    # ── Drop exact duplicates (same run logged in both .log and .err) ─────────
    exact_dedup_keys = ["agent", "reward_fn", "total_return", "sharpe_ratio", "max_drawdown"]
    before = len(df)
    df = df.drop_duplicates(subset=exact_dedup_keys).reset_index(drop=True)
    if (dropped := before - len(df)):
        print(f"\n  Dropped {dropped} exact duplicates.")

    # ── Warn on remaining conflicts ───────────────────────────────────────────
    key = ["agent", "reward_fn"]
    counts = df.groupby(key).size()
    conflicts = counts[counts > 1]
    if not conflicts.empty:
        print(f"\n  WARNING: {len(conflicts)} (agent, reward_fn) combos have multiple distinct results.")
        if debug:
            for idx in conflicts.index:
                rows = df[(df["agent"] == idx[0]) & (df["reward_fn"] == idx[1])]
                for _, r in rows.iterrows():
                    print(f"    {idx}  total_return={r['total_return']:.2f}%  src={r['source_file']}")
        df = df.groupby(key, sort=False).last().reset_index()

    return df


# ── Tables ────────────────────────────────────────────────────────────────────

def print_config_table(df: pd.DataFrame):
    ppo_cols = ["agent", "timesteps", "seed", "batch_size",
                "n_steps", "n_epochs", "learning_rate", "gamma", "gae_lambda",
                "clip_range", "ent_coef", "transaction_cost", "window_size"]
    sac_cols = ["agent", "timesteps", "seed", "batch_size",
                "buffer_size", "learning_starts", "train_freq", "tau",
                "learning_rate", "gamma", "ent_coef", "transaction_cost", "window_size"]

    for agent, cols in [("PPO", ppo_cols), ("SAC", sac_cols)]:
        sub = df[df["agent"] == agent].drop_duplicates(subset=["agent"])
        if sub.empty:
            continue
        existing = [c for c in cols if c in sub.columns and sub[c].notna().any()]
        print(f"\n{'─' * 64}")
        print(f"  {agent} Configuration")
        print(f"{'─' * 64}")
        print(sub[existing].to_string(index=False))


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["agent", "reward_fn",
            "total_return", "bah_return", "sharpe_ratio", "max_drawdown", "beat_bah"]
    return df[cols].sort_values(["agent", "reward_fn"]).reset_index(drop=True)


def print_summary_table(pivot: pd.DataFrame):
    fmt = pivot.copy()
    fmt["total_return"] = fmt["total_return"].map(lambda x: f"{x:+.2f}%")
    fmt["bah_return"]   = fmt["bah_return"].map(lambda x: f"{x:+.2f}%")
    fmt["sharpe_ratio"] = fmt["sharpe_ratio"].map(lambda x: f"{x:.4f}")
    fmt["max_drawdown"] = fmt["max_drawdown"].map(lambda x: f"{x:.4f}")
    fmt["beat_bah"]     = fmt["beat_bah"].map(lambda x: "Yes" if x else "No")
    fmt = fmt.rename(columns={
        "agent": "Agent", "reward_fn": "Reward Fn",
        "total_return": "Total Return", "bah_return": "B&H Return",
        "beat_bah": "Beat B&H", "sharpe_ratio": "Sharpe", "max_drawdown": "Max Drawdown",
    })
    print("\n" + "=" * 75)
    print("RESULTS SUMMARY")
    print("=" * 75)
    print(fmt.to_string(index=False))
    print("=" * 75)


# ── Plot constants ────────────────────────────────────────────────────────────

REWARD_FN_ORDER  = ["pnl", "sharpe", "drawdown"]
AGENT_COLORS     = {"PPO": "#4C72B0", "SAC": "#DD8452"}
REWARD_FN_TITLES = {"pnl": "PnL", "sharpe": "Sharpe", "drawdown": "Drawdown"}


# ── Plot functions ────────────────────────────────────────────────────────────

def plot_metric(df, metric, ylabel, title, out_path, add_bah=False):
    agents  = sorted(df["agent"].unique())
    rfns    = [r for r in REWARD_FN_ORDER if r in df["reward_fn"].unique()]
    x       = np.arange(len(rfns))
    width   = 0.35
    offsets = np.linspace(-(len(agents) - 1) / 2, (len(agents) - 1) / 2, len(agents)) * width

    fig, ax = plt.subplots(figsize=(8, 5))
    max_val = 0.0
    for offset, agent in zip(offsets, agents):
        values = [
            df.loc[(df["agent"] == agent) & (df["reward_fn"] == r), metric].iloc[0]
            if not df[(df["agent"] == agent) & (df["reward_fn"] == r)].empty else np.nan
            for r in rfns
        ]
        ax.bar(x + offset, values, width, label=agent,
               color=AGENT_COLORS.get(agent), alpha=0.85, edgecolor="white")
        max_val = max(max_val, *[v for v in values if not np.isnan(v)], 0)

    if add_bah:
        bah = df["bah_return"].mean()
        ax.axhline(bah, color="crimson", linestyle="--", linewidth=1.4,
                   label=f"B&H ({bah:.2f}%)", zorder=3)
        max_val = max(max_val, bah)

    ax.set_ylim(0, max_val * 1.18 if max_val > 0 else 1)
    for offset, agent in zip(offsets, agents):
        values = [
            df.loc[(df["agent"] == agent) & (df["reward_fn"] == r), metric].iloc[0]
            if not df[(df["agent"] == agent) & (df["reward_fn"] == r)].empty else np.nan
            for r in rfns
        ]
        for xi, val in zip(x + offset, values):
            if not np.isnan(val):
                ax.text(xi, val + ax.get_ylim()[1] * 0.012,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([REWARD_FN_TITLES.get(r, r) for r in rfns])
    ax.set_xlabel("Reward Function")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=9)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_heatmap(df, metric, title, out_path, fmt=".3f"):
    agents  = sorted(df["agent"].unique())
    rfns    = [r for r in REWARD_FN_ORDER if r in df["reward_fn"].unique()]
    col_labels = [REWARD_FN_TITLES.get(r, r) for r in rfns]

    mat = pd.DataFrame(index=agents, columns=col_labels, dtype=float)
    for agent in agents:
        for rfn, col in zip(rfns, col_labels):
            mask = (df["agent"] == agent) & (df["reward_fn"] == rfn)
            row = df[mask]
            mat.loc[agent, col] = row[metric].iloc[0] if not row.empty else np.nan

    fig, ax = plt.subplots(figsize=(7, 3))
    sns.heatmap(mat.astype(float), ax=ax, annot=True, fmt=fmt,
                cmap="RdYlGn", linewidths=0.5, cbar=True, annot_kws={"size": 11})
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Reward Function")
    ax.set_ylabel("Agent")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ── Drawdown penalty sweep plots ──────────────────────────────────────────────

def plot_penalty_sweep(sweep_csv: Path, output_dir: Path):
    df = pd.read_csv(sweep_csv)

    for col in ("total_return", "bah_return", "pct_buy", "pct_hold", "pct_sell"):
        if df[col].dtype == object:
            df[col] = df[col].str.strip().str.rstrip("%").str.lstrip("+").astype(float)

    agents    = sorted(df["agent"].unique()) if "agent" in df.columns else ["PPO"]
    penalties = sorted(df["penalty"].unique())
    bah       = df["bah_return"].iloc[0]

    # ── Fig 1: performance metrics vs penalty (one line per agent) ────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Drawdown Penalty Sweep — Performance vs Coefficient", fontsize=13, fontweight="bold")

    perf_metrics = [
        ("total_return", "Total Return (%)", True),
        ("sharpe_ratio", "Sharpe Ratio",     False),
        ("max_drawdown", "Max Drawdown",     False),
    ]
    for ax, (col, ylabel, show_bah) in zip(axes, perf_metrics):
        for agent in agents:
            sub = df[df["agent"] == agent].sort_values("penalty") if "agent" in df.columns else df
            color = AGENT_COLORS.get(agent, "#333333")
            ax.plot(sub["penalty"], sub[col], marker="o", linewidth=2,
                    color=color, label=agent)
            for x, y in zip(sub["penalty"], sub[col]):
                ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7.5, color=color)
        if show_bah:
            ax.axhline(bah, color="crimson", linestyle="--", linewidth=1.4,
                       label=f"B&H ({bah:.2f}%)")
        ax.set_xlabel("Drawdown Penalty Coefficient")
        ax.set_ylabel(ylabel)
        ax.set_xticks(penalties)
        ax.legend(fontsize=8)
        sns.despine(ax=ax)

    plt.tight_layout()
    out = output_dir / "sweep_performance.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out.name}")

    # ── Fig 2: action distribution vs penalty (one subplot per agent) ─────────
    fig, axes = plt.subplots(1, len(agents), figsize=(7 * len(agents), 4), squeeze=False)
    fig.suptitle("Drawdown Penalty Sweep — Action Distribution vs Coefficient",
                 fontsize=12, fontweight="bold")

    for ax, agent in zip(axes[0], agents):
        sub = df[df["agent"] == agent].sort_values("penalty") if "agent" in df.columns else df
        x = np.arange(len(sub))
        width = 0.5
        ax.bar(x, sub["pct_buy"],  width, label="Buy",  color="#2ca02c", alpha=0.85)
        ax.bar(x, sub["pct_hold"], width, bottom=sub["pct_buy"],
               label="Hold", color="#ff7f0e", alpha=0.85)
        ax.bar(x, sub["pct_sell"], width, bottom=sub["pct_buy"] + sub["pct_hold"],
               label="Sell", color="#d62728", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([str(p) for p in sub["penalty"]])
        ax.set_xlabel("Drawdown Penalty Coefficient")
        ax.set_ylabel("Action Share (%)")
        ax.set_ylim(0, 110)
        ax.set_title(agent, fontweight="bold")
        ax.legend(fontsize=9)
        sns.despine(ax=ax)

    plt.tight_layout()
    out = output_dir / "sweep_action_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out.name}")

    # ── Fig 3: mean_penalty_term vs penalty (one line per agent) ─────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.suptitle("Drawdown Penalty Sweep — Mean Penalty Term vs Coefficient",
                 fontsize=12, fontweight="bold")

    for agent in agents:
        sub = df[df["agent"] == agent].sort_values("penalty") if "agent" in df.columns else df
        color = AGENT_COLORS.get(agent, "#333333")
        ax.plot(sub["penalty"], sub["mean_penalty_term"], marker="o", linewidth=2,
                color=color, label=agent)
        for x_val, y_val in zip(sub["penalty"], sub["mean_penalty_term"]):
            ax.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5, color=color)
    ax.set_xlabel("Drawdown Penalty Coefficient")
    ax.set_ylabel("Mean Penalty Term per Step")
    ax.set_xticks(penalties)
    ax.legend(fontsize=9)
    sns.despine(ax=ax)

    plt.tight_layout()
    out = output_dir / "sweep_penalty_term.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out.name}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Parse training logs and generate tables + plots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--logs-dir",   default="logs",        help="Directory with rl_portfolio_*.log/.err files (default: logs/)")
    parser.add_argument("--output-dir", default="eval/output", help="Where to write outputs (default: eval/output/)")
    parser.add_argument("--sweep-csv",  default="results/drawdown_penalty_sweep/sweep_results.csv",
                        help="Path to sweep_results.csv (default: results/drawdown_penalty_sweep/sweep_results.csv)")
    parser.add_argument("--debug",      action="store_true",
                        help="Print every parsed record before deduplication and show conflict detail")
    args = parser.parse_args()

    logs_dir   = Path(args.logs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nParsing logs in: {logs_dir.resolve()}")
    df = load_logs(logs_dir, debug=args.debug)
    print(f"\n  Total unique records: {len(df)}")
    print(f"  Agents: {sorted(df['agent'].unique())}")
    print(f"  Reward fns: {sorted(df['reward_fn'].unique())}")

    df.to_csv(output_dir / "results.csv", index=False)
    print(f"\n  Saved: results.csv")

    print_config_table(df)

    pivot = build_summary_table(df)
    print_summary_table(pivot)
    pivot.to_csv(output_dir / "summary_table.csv", index=False)
    print(f"  Saved: summary_table.csv")

    sns.set_theme(style="whitegrid", palette="muted")
    print("\nGenerating plots...")

    plot_metric(df, "total_return", "Total Return (%)",
                "Total Return — PPO vs SAC by Reward Function",
                output_dir / "total_return.png", add_bah=True)
    plot_metric(df, "sharpe_ratio", "Sharpe Ratio",
                "Sharpe Ratio — PPO vs SAC by Reward Function",
                output_dir / "sharpe_ratio.png")
    plot_metric(df, "max_drawdown", "Max Drawdown",
                "Max Drawdown — PPO vs SAC by Reward Function",
                output_dir / "max_drawdown.png")
    plot_heatmap(df, "total_return", "Total Return — PPO vs SAC",
                 output_dir / "heatmap_total_return.png")
    plot_heatmap(df, "sharpe_ratio", "Sharpe Ratio — PPO vs SAC",
                 output_dir / "heatmap_sharpe_ratio.png")

    sweep_csv = Path(args.sweep_csv)
    if sweep_csv.exists():
        print("\nGenerating penalty sweep plots...")
        plot_penalty_sweep(sweep_csv, output_dir)
    else:
        print(f"\n  Skipping penalty sweep plots (not found: {sweep_csv})")

    print(f"\nAll outputs written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
