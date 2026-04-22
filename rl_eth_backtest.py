"""
ETH/USDT cross-asset backtest using the v3 BTC-trained RL model.
Tests whether the agent learned general trading ability or BTC-specific patterns.
Backtest period: 2024-07-01 onwards (same as BTC test set).
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import BTCTradingEnv, TOP_FEATURES
from config import INITIAL_CAPITAL
from exchange import fetch_ohlcv_df

# v3 features: Top-15 + Fibonacci + Vegas + MTF (no Volume)
_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]

MODEL_PATH = "data/rl_ppo_v3_model.zip"
ETH_CACHE  = "data/ETH_USDT_1h.pkl"
PLOT_PATH  = "logs/rl_eth_backtest.png"


def load_eth_data():
    try:
        with open(ETH_CACHE, "rb") as f:
            df = pickle.load(f)
        train_rows = (df.index < VALIDATION_START).sum()
        if train_rows < 1000:
            print(f"Cache too short ({len(df):,} candles, {train_rows} pre-test). Re-fetching in chunks...")
            raise FileNotFoundError
        print(f"Loaded ETH from cache ({len(df):,} candles, {train_rows:,} pre-test)")
    except FileNotFoundError:
        # BingX rejects >~700 day queries; fetch in two 600-day chunks and merge
        import time
        import pandas as pd
        frames = []
        for chunk_days_ago in [1300, 700]:
            try:
                print(f"  Fetching chunk starting ~{chunk_days_ago} days ago...")
                chunk = fetch_ohlcv_df("ETH/USDT", "1h", chunk_days_ago)
                frames.append(chunk)
                print(f"  Got {len(chunk):,} candles")
                time.sleep(1)
            except Exception as e:
                print(f"  Chunk {chunk_days_ago}d failed: {e}")
        if not frames:
            raise RuntimeError("Could not fetch ETH data")
        df = pd.concat(frames).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        with open(ETH_CACHE, "wb") as f:
            pickle.dump(df, f)
        print(f"Saved ETH: {len(df):,} candles")
    return df


def build_eth_env_data(df_full):
    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)

    prices = df["close"].values
    X_all  = df[V3_FEATURES].values

    test_mask  = df.index >= VALIDATION_START
    train_mask = df.index < VALIDATION_START
    train_n    = train_mask.sum()

    scaler = StandardScaler()
    if train_n >= 100:
        scaler.fit(X_all[train_mask])
        print(f"ETH Train: {train_n:,} candles | Test: {test_mask.sum():,} candles")
    else:
        # BingX only returns ~1yr ETH history; fit scaler on all data (ok for cross-asset eval)
        scaler.fit(X_all)
        print(f"NOTE: No pre-test ETH data available — scaler fit on full ETH dataset")
        print(f"ETH Test: {test_mask.sum():,} candles")

    X_scaled = scaler.transform(X_all)
    print(f"Feature set: {len(V3_FEATURES)} features (v3 config)")

    return {
        "features": X_scaled[test_mask],
        "prices":   prices[test_mask],
    }


def run_backtest(model, data, label="ETH Test"):
    env = BTCTradingEnv(
        features  = data["features"],
        prices    = data["prices"],
        start_idx = 0,
    )
    obs, _ = env.reset()
    done   = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))

    stats  = env.get_stats()
    trades = env.trades

    capital  = INITIAL_CAPITAL
    peak     = INITIAL_CAPITAL
    max_dd   = 0.0
    pnl_list = []
    for t in trades:
        pnl = capital * t["size"] * t["pnl_pct"]
        capital += pnl
        pnl_list.append(pnl)
        peak   = max(peak, capital)
        max_dd = max(max_dd, (peak - capital) / (peak + 1e-10))

    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL
    sharpe = (np.mean(pnl_list) / (np.std(pnl_list) + 1e-10)) * np.sqrt(252) if len(pnl_list) > 1 else 0

    print(f"\n=== {label} ===")
    print(f"Total trades  : {stats['total_trades']}")
    print(f"Win rate      : {stats['win_rate']:.1%}")
    print(f"Total return  : {total_return:.1%}")
    print(f"Final capital : ${capital:.2f}")
    print(f"Sharpe        : {sharpe:.2f}")
    print(f"Max drawdown  : {max_dd:.1%}")
    if trades:
        avg_size = np.mean([t["size"] for t in trades])
        print(f"Avg position  : {avg_size:.1%}")

    return {
        "total_trades": stats["total_trades"],
        "win_rate": stats["win_rate"],
        "total_return": total_return,
        "final_capital": capital,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }, trades


def save_plot(result, trades, eth_prices):
    import os
    os.makedirs("logs", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("RL PPO v3 (BTC-trained) — ETH/USDT Backtest (2024-07-01~)", fontsize=14, fontweight="bold")

    # Equity curve
    capital = INITIAL_CAPITAL
    equity  = [capital]
    for t in trades:
        capital += capital * t["size"] * t["pnl_pct"]
        equity.append(capital)
    axes[0].plot(equity, color="#f59e0b", linewidth=1.2)
    axes[0].axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.5)
    axes[0].fill_between(range(len(equity)), INITIAL_CAPITAL, equity,
                         where=[e >= INITIAL_CAPITAL for e in equity], alpha=0.2, color="green")
    axes[0].fill_between(range(len(equity)), INITIAL_CAPITAL, equity,
                         where=[e < INITIAL_CAPITAL for e in equity], alpha=0.2, color="red")
    axes[0].set_title(f"Equity Curve\nReturn: {result['total_return']*100:.1f}%")
    axes[0].set_xlabel("Trade #")
    axes[0].set_ylabel("Capital ($)")
    axes[0].grid(alpha=0.3)

    # PnL per trade
    pnls = [t["pnl_pct"] * t["size"] * 100 for t in trades]
    if pnls:
        colors = ["#22c55e" if p > 0 else "#ef4444" for p in pnls]
        axes[1].bar(range(len(pnls)), pnls, color=colors, alpha=0.7, width=1.0)
        axes[1].axhline(y=0, color="black", linewidth=0.8)
        axes[1].set_title(f"PnL per Trade\nWin: {result['win_rate']*100:.1f}%  Sharpe: {result['sharpe']:.2f}")
        axes[1].set_xlabel("Trade #")
        axes[1].set_ylabel("PnL (%)")
        axes[1].grid(alpha=0.3, axis="y")

    # ETH price + trade markers
    axes[2].plot(eth_prices, color="#6366f1", linewidth=0.8, alpha=0.8)
    axes[2].set_title(f"ETH Price (test period)\nTrades: {result['total_trades']}  MaxDD: {result['max_drawdown']*100:.1f}%")
    axes[2].set_xlabel("Hour")
    axes[2].set_ylabel("ETH Price ($)")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {PLOT_PATH}")


if __name__ == "__main__":
    print("Loading ETH/USDT data...")
    df_eth = load_eth_data()

    print("\nBuilding features...")
    eth_data = build_eth_env_data(df_eth)

    print(f"\nLoading model: {MODEL_PATH}")
    model = PPO.load(MODEL_PATH)

    print("\nRunning backtest on ETH test set (2024-07-01~)...")
    result, trades = run_backtest(model, eth_data)

    save_plot(result, trades, eth_data["prices"])

    print("\n" + "="*58)
    print("CROSS-ASSET COMPARISON (test set, same period):")
    print("="*58)
    print(f"{'Asset':<18} {'Return':>8} {'Win Rate':>9} {'Sharpe':>8}")
    print("-"*58)
    print(f"{'BTC (v3 2M)':<18} {'595.4%':>8} {'66.8%':>9} {'6.08':>8}")
    print(f"{'ETH (v3 2M)':<18} {result['total_return']*100:>7.1f}% "
          f"{result['win_rate']*100:>8.1f}% {result['sharpe']:>8.2f}")
    print("="*58)
    print("\nDone!")
