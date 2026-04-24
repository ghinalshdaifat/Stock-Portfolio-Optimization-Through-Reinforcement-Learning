#!/usr/bin/env python3
"""
evaluate_logs.py — Parse capital sweep training logs and produce tables + plots.

Run from the project root:
    python eval/evaluate_logs.py [--logs-dir logs/] [--output-dir eval/output/]

Outputs (inside --output-dir):
    results.csv              full parsed records (one row per agent × capital × reward_fn)
    summary_table.csv        pivoted summary
    total_return.png         grouped bar: total return by capital, agent, reward_fn
    sharpe_ratio.png         grouped bar: sharpe ratio
    max_drawdown.png         grouped bar: max drawdown
    heatmap_total_return.png agent × capital heatmap for total return
    heatmap_sharpe_ratio.png agent × capital heatmap for sharpe ratio
    beat_bah.png             ✓/✗ heatmap showing which configs beat buy-and-hold
    capital_sensitivity.png  line plots: all metrics vs capital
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
        "initial_capital":  _re_int(r"Initial Capital:\s*\$([\d,]+)", seg),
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


def load_logs(logs_dir: Path, debug: bool = False, keep: str = "last") -> pd.DataFrame:
    all_records = []
    for f in sorted(logs_dir.glob("*.log")):
        if f.name.startswith("."):
            continue
        records = parse_log_file(f)
        print(f"  {f.name}: {len(records)} records")
        all_records.extend(records)

    df = pd.DataFrame(all_records)
    if df.empty:
        raise SystemExit("No records parsed — check that log files match expected format.")

    # ── Pre-dedup diagnostic ──────────────────────────────────────────────────
    if debug:
        diag_cols = ["source_file", "agent", "initial_capital", "reward_fn", "total_return"]
        print("\n  [DEBUG] All records before deduplication:")
        print("  " + "  ".join(f"{c:<35}" if c == "source_file" else f"{c:<15}" for c in diag_cols))
        print("  " + "-" * 95)
        for _, row in df[diag_cols].iterrows():
            print("  " + f"  {row['source_file']:<35}{row['agent']:<15}"
                  f"{str(row['initial_capital']):<15}{row['reward_fn']:<15}{row['total_return']:<15.2f}")

    # ── Drop exact duplicates (identical run logged in multiple files) ─────────
    exact_dedup_keys = ["agent", "initial_capital", "reward_fn",
                        "total_return", "sharpe_ratio", "max_drawdown"]
    before = len(df)
    df = df.drop_duplicates(subset=exact_dedup_keys).reset_index(drop=True)
    if (dropped := before - len(df)):
        print(f"\n  Dropped {dropped} exact duplicates (same run in multiple files).")

    df["initial_capital"] = df["initial_capital"].astype(int)

    # ── Detect batch conflicts: multiple distinct results per (agent, cap, rfn) ─
    key = ["agent", "initial_capital", "reward_fn"]
    counts = df.groupby(key).size()
    conflicts = counts[counts > 1]
    if not conflicts.empty:
        print(f"\n  WARNING: {len(conflicts)} (agent, capital, reward_fn) combos have results")
        print(f"  from multiple distinct batch jobs (different metrics, not exact duplicates).")
        print(f"  Using --keep={keep!r} to resolve. Use --keep first|last to change.\n")
        if debug:
            print("  Conflicting keys:")
            for idx in conflicts.index:
                rows = df[(df["agent"] == idx[0]) & (df["initial_capital"] == idx[1]) & (df["reward_fn"] == idx[2])]
                for _, r in rows.iterrows():
                    print(f"    {idx}  total_return={r['total_return']:.2f}%  src={r['source_file']}")

        # Keep first or last occurrence per (agent, capital, reward_fn)
        if keep == "last":
            df = df.groupby(key, sort=False).last().reset_index()
        else:
            df = df.groupby(key, sort=False).first().reset_index()

    return df


# ── Tables ────────────────────────────────────────────────────────────────────

def print_config_table(df: pd.DataFrame):
    ppo_cols = ["agent", "initial_capital", "timesteps", "seed", "batch_size",
                "n_steps", "n_epochs", "learning_rate", "gamma", "gae_lambda",
                "clip_range", "ent_coef", "transaction_cost", "window_size"]
    sac_cols = ["agent", "initial_capital", "timesteps", "seed", "batch_size",
                "buffer_size", "learning_starts", "train_freq", "tau",
                "learning_rate", "gamma", "ent_coef", "transaction_cost", "window_size"]

    for agent, cols in [("PPO", ppo_cols), ("SAC", sac_cols)]:
        sub = df[df["agent"] == agent].drop_duplicates(subset=["agent", "initial_capital"])
        if sub.empty:
            continue
        existing = [c for c in cols if c in sub.columns and sub[c].notna().any()]
        print(f"\n{'─' * 64}")
        print(f"  {agent} Configuration")
        print(f"{'─' * 64}")
        print(sub[existing].sort_values("initial_capital").to_string(index=False))


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["agent", "initial_capital", "reward_fn",
            "total_return", "bah_return", "sharpe_ratio", "max_drawdown", "beat_bah"]
    return df[cols].sort_values(["agent", "initial_capital", "reward_fn"]).reset_index(drop=True)


def print_summary_table(pivot: pd.DataFrame):
    fmt = pivot.copy()
    fmt["total_return"]    = fmt["total_return"].map(lambda x: f"{x:+.2f}%")
    fmt["bah_return"]      = fmt["bah_return"].map(lambda x: f"{x:+.2f}%")
    fmt["sharpe_ratio"]    = fmt["sharpe_ratio"].map(lambda x: f"{x:.4f}")
    fmt["max_drawdown"]    = fmt["max_drawdown"].map(lambda x: f"{x:.4f}")
    fmt["beat_bah"]        = fmt["beat_bah"].map(lambda x: "Yes" if x else "No")
    fmt["initial_capital"] = fmt["initial_capital"].map(lambda x: f"${x:,}")
    fmt = fmt.rename(columns={
        "agent": "Agent", "initial_capital": "Capital", "reward_fn": "Reward Fn",
        "total_return": "Total Return", "bah_return": "B&H Return",
        "beat_bah": "Beat B&H", "sharpe_ratio": "Sharpe", "max_drawdown": "Max Drawdown",
    })
    print("\n" + "=" * 90)
    print("RESULTS SUMMARY")
    print("=" * 90)
    print(fmt.to_string(index=False))
    print("=" * 90)


# ── Plot constants ────────────────────────────────────────────────────────────

REWARD_FN_ORDER  = ["pnl", "sharpe", "drawdown"]
CAPITAL_ORDER    = [50_000, 100_000, 500_000]
CAPITAL_LABELS   = {50_000: "$50k", 100_000: "$100k", 500_000: "$500k"}
AGENT_COLORS     = {"PPO": "#4C72B0", "SAC": "#DD8452"}
REWARD_FN_TITLES = {"pnl": "PnL Reward", "sharpe": "Sharpe Reward", "drawdown": "Drawdown Reward"}


def _clabel(v):
    return CAPITAL_LABELS.get(int(v), f"${int(v):,}")


# ── Plot functions ────────────────────────────────────────────────────────────

def _grouped_bar(ax, df_sub, metric, agents, capitals, ylabel, title, bah_value=None):
    x = np.arange(len(capitals))
    width = 0.35
    offsets = np.linspace(-(len(agents) - 1) / 2, (len(agents) - 1) / 2, len(agents)) * width

    max_val = 0.0
    for offset, agent in zip(offsets, agents):
        values = []
        for cap in capitals:
            mask = (df_sub["agent"] == agent) & (df_sub["initial_capital"] == cap)
            row = df_sub[mask]
            values.append(row[metric].iloc[0] if not row.empty else np.nan)
        bars = ax.bar(x + offset, values, width, label=agent,
                      color=AGENT_COLORS.get(agent), alpha=0.85, edgecolor="white")
        for v in values:
            if not np.isnan(v):
                max_val = max(max_val, v)

    if bah_value is not None:
        ax.axhline(bah_value, color="crimson", linestyle="--", linewidth=1.4,
                   label=f"B&H ({bah_value:.2f}%)", zorder=3)

    # Annotate bars after ylim is set
    ax.set_ylim(0, max(max_val, bah_value or 0) * 1.18 if max_val > 0 else 1)
    for offset, agent in zip(offsets, agents):
        values = []
        for cap in capitals:
            mask = (df_sub["agent"] == agent) & (df_sub["initial_capital"] == cap)
            row = df_sub[mask]
            values.append(row[metric].iloc[0] if not row.empty else np.nan)
        for xi, val in zip(x + offset, values):
            if not np.isnan(val):
                ax.text(xi, val + ax.get_ylim()[1] * 0.012,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([_clabel(c) for c in capitals])
    ax.set_xlabel("Initial Capital")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8)
    sns.despine(ax=ax)


def plot_metric_by_reward_fn(df, metric, ylabel, title, out_path, add_bah=False):
    agents   = sorted(df["agent"].unique())
    capitals = [c for c in CAPITAL_ORDER if c in df["initial_capital"].unique()]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, rfn in zip(axes, REWARD_FN_ORDER):
        df_sub = df[df["reward_fn"] == rfn]
        bah = df_sub["bah_return"].mean() if add_bah and not df_sub.empty else None
        _grouped_bar(ax, df_sub, metric, agents, capitals, ylabel,
                     REWARD_FN_TITLES[rfn], bah_value=bah)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_heatmap(df, metric, title, out_path, fmt=".3f"):
    agents   = sorted(df["agent"].unique())
    capitals = [c for c in CAPITAL_ORDER if c in df["initial_capital"].unique()]

    fig, axes = plt.subplots(1, len(REWARD_FN_ORDER), figsize=(14, 3.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, rfn in zip(axes, REWARD_FN_ORDER):
        df_sub = df[df["reward_fn"] == rfn]
        mat = pd.DataFrame(index=agents, columns=[_clabel(c) for c in capitals], dtype=float)
        for agent in agents:
            for cap in capitals:
                mask = (df_sub["agent"] == agent) & (df_sub["initial_capital"] == cap)
                row = df_sub[mask]
                mat.loc[agent, _clabel(cap)] = row[metric].iloc[0] if not row.empty else np.nan
        sns.heatmap(mat.astype(float), ax=ax, annot=True, fmt=fmt,
                    cmap="RdYlGn", linewidths=0.5, cbar=True, annot_kws={"size": 10})
        ax.set_title(REWARD_FN_TITLES[rfn], fontweight="bold")
        ax.set_xlabel("Initial Capital")
        ax.set_ylabel("")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_capital_sensitivity(df, out_path):
    agents   = sorted(df["agent"].unique())
    capitals = [c for c in CAPITAL_ORDER if c in df["initial_capital"].unique()]
    clabels  = [_clabel(c) for c in capitals]
    metrics  = [
        ("total_return", "Total Return (%)"),
        ("sharpe_ratio", "Sharpe Ratio"),
        ("max_drawdown", "Max Drawdown"),
    ]

    fig, axes = plt.subplots(len(metrics), len(REWARD_FN_ORDER), figsize=(16, 10))
    fig.suptitle("Capital Sensitivity", fontsize=14, fontweight="bold")

    for row_i, (metric, mlabel) in enumerate(metrics):
        for col_i, rfn in enumerate(REWARD_FN_ORDER):
            ax = axes[row_i][col_i]
            df_sub = df[df["reward_fn"] == rfn]
            if row_i == 0:
                ax.set_title(REWARD_FN_TITLES[rfn], fontweight="bold")
            for agent in agents:
                vals = []
                for cap in capitals:
                    mask = (df_sub["agent"] == agent) & (df_sub["initial_capital"] == cap)
                    r = df_sub[mask]
                    vals.append(r[metric].iloc[0] if not r.empty else np.nan)
                ax.plot(clabels, vals, marker="o", label=agent,
                        color=AGENT_COLORS.get(agent), linewidth=2, markersize=7)
                for xi, val in enumerate(vals):
                    if not np.isnan(val):
                        ax.annotate(f"{val:.2f}", (clabels[xi], val),
                                    textcoords="offset points", xytext=(0, 7),
                                    ha="center", fontsize=7.5)
            if col_i == 0:
                ax.set_ylabel(mlabel, fontsize=9)
            ax.set_xlabel("Initial Capital", fontsize=8)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            sns.despine(ax=ax)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Parse capital sweep logs and generate tables + plots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--logs-dir",   default="logs",        help="Directory with *.log files (default: logs/)")
    parser.add_argument("--output-dir", default="eval/output", help="Where to write outputs (default: eval/output/)")
    parser.add_argument("--keep",       default="last",        choices=["first", "last"],
                        help="When multiple batch jobs exist for the same (agent, capital, reward_fn), "
                             "keep 'first' or 'last' occurrence (default: last)")
    parser.add_argument("--debug",      action="store_true",
                        help="Print every parsed record before deduplication and show conflict detail")
    args = parser.parse_args()

    logs_dir   = Path(args.logs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nParsing logs in: {logs_dir.resolve()}")
    df = load_logs(logs_dir, debug=args.debug, keep=args.keep)
    print(f"\n  Total unique records: {len(df)}")
    print(f"  Agents: {sorted(df['agent'].unique())}")
    print(f"  Capitals: {sorted(df['initial_capital'].unique())}")
    print(f"  Reward fns: {sorted(df['reward_fn'].unique())}")

    # Save raw CSV
    df.to_csv(output_dir / "results.csv", index=False)
    print(f"\n  Saved: results.csv")

    # Config tables
    print_config_table(df)

    # Summary table
    pivot = build_summary_table(df)
    print_summary_table(pivot)
    pivot.to_csv(output_dir / "summary_table.csv", index=False)
    print(f"  Saved: summary_table.csv")

    # Plots
    sns.set_theme(style="whitegrid", palette="muted")
    print("\nGenerating plots...")

    plot_metric_by_reward_fn(
        df, "total_return", "Total Return (%)",
        "Total Return by Capital and Reward Function",
        output_dir / "total_return.png", add_bah=True,
    )
    plot_metric_by_reward_fn(
        df, "sharpe_ratio", "Sharpe Ratio",
        "Sharpe Ratio by Capital and Reward Function",
        output_dir / "sharpe_ratio.png",
    )
    plot_metric_by_reward_fn(
        df, "max_drawdown", "Max Drawdown",
        "Max Drawdown by Capital and Reward Function",
        output_dir / "max_drawdown.png",
    )
    plot_heatmap(
        df, "total_return",
        "Total Return — PPO vs SAC",
        output_dir / "heatmap_total_return.png",
    )
    plot_heatmap(
        df, "sharpe_ratio",
        "Sharpe Ratio — PPO vs SAC",
        output_dir / "heatmap_sharpe_ratio.png",
    )
    plot_capital_sensitivity(df, output_dir / "capital_sensitivity.png")

    print(f"\nAll outputs written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
