"""
Multi-coin backtest using the v3 BTC-trained RL model.
Tests generalizability across 5 altcoins.
Backtest period: 2024-07-01 onwards.
"""
import pickle
import time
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
DATA_DIR   = "data"
PLOT_PATH  = "logs/rl_multi_backtest.png"

COINS = ["SOL/USDT", "BNB/USDT", "XRP/USDT", "AVAX/USDT", "DOGE/USDT"]


def load_coin_data(symbol: str):
    safe = symbol.replace("/", "_")
    cache = f"{DATA_DIR}/{safe}_1h.pkl"
    try:
        with open(cache, "rb") as f:
            df = pickle.load(f)
        print(f"  Loaded {symbol} from cache ({len(df):,} candles)")
    except FileNotFoundError:
        print(f"  Fetching {symbol} ...")
        try:
            df = fetch_ohlcv_df(symbol, "1h", 700)
        except Exception as e:
            print(f"  ERROR: {e}")
            return None
        with open(cache, "wb") as f:
            pickle.dump(df, f)
        print(f"  Saved {symbol}: {len(df):,} candles")
        time.sleep(1)
    return df


def build_coin_data(df_full):
    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)

    prices    = df["close"].values
    X_all     = df[V3_FEATURES].values
    test_mask = df.index >= VALIDATION_START
    train_mask = df.index < VALIDATION_START

    scaler = StandardScaler()
    if train_mask.sum() >= 100:
        scaler.fit(X_all[train_mask])
    else:
        scaler.fit(X_all)

    X_scaled = scaler.transform(X_all)
    return {
        "features": X_scaled[test_mask],
        "prices":   prices[test_mask],
        "n_test":   test_mask.sum(),
    }


def run_backtest(model, data):
    if data["n_test"] < 100:
        return None, []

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

    trades  = env.trades
    stats   = env.get_stats()
    capital = INITIAL_CAPITAL
    peak    = INITIAL_CAPITAL
    max_dd  = 0.0
    pnl_list = []
    for t in trades:
        pnl = capital * t["size"] * t["pnl_pct"]
        capital += pnl
        pnl_list.append(pnl)
        peak   = max(peak, capital)
        max_dd = max(max_dd, (peak - capital) / (peak + 1e-10))

    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL
    sharpe = (np.mean(pnl_list) / (np.std(pnl_list) + 1e-10)) * np.sqrt(252) if len(pnl_list) > 1 else 0

    return {
        "trades":       stats["total_trades"],
        "win_rate":     stats["win_rate"],
        "total_return": total_return,
        "final_capital": capital,
        "sharpe":       sharpe,
        "max_drawdown": max_dd,
        "avg_size":     np.mean([t["size"] for t in trades]) if trades else 0,
    }, trades


def save_plot(results):
    import os
    os.makedirs("logs", exist_ok=True)
    symbols = list(results.keys())
    returns = [results[s]["total_return"] * 100 for s in symbols]
    win_rates = [results[s]["win_rate"] * 100 for s in symbols]
    sharpes = [results[s]["sharpe"] for s in symbols]

    # Include BTC reference
    all_symbols = ["BTC"] + [s.split("/")[0] for s in symbols]
    all_returns = [595.4] + returns
    all_win_rates = [66.8] + win_rates
    all_sharpes = [6.08] + sharpes

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("RL PPO v3 (BTC-trained) — Cross-Asset Generalization Test", fontsize=14, fontweight="bold")

    colors = ["#7c3aed"] + ["#f59e0b", "#22c55e", "#3b82f6", "#ef4444", "#8b5cf6"]

    axes[0].bar(all_symbols, all_returns, color=colors, alpha=0.85)
    axes[0].axhline(y=0, color="black", linewidth=0.8)
    axes[0].set_title("Total Return (%)")
    axes[0].set_ylabel("Return (%)")
    axes[0].grid(alpha=0.3, axis="y")
    for i, v in enumerate(all_returns):
        axes[0].text(i, v + 5, f"{v:.0f}%", ha="center", fontsize=9)

    axes[1].bar(all_symbols, all_win_rates, color=colors, alpha=0.85)
    axes[1].axhline(y=50, color="gray", linestyle="--", alpha=0.5, label="50% baseline")
    axes[1].set_title("Win Rate (%)")
    axes[1].set_ylabel("Win Rate (%)")
    axes[1].set_ylim(0, 85)
    axes[1].grid(alpha=0.3, axis="y")
    for i, v in enumerate(all_win_rates):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)

    axes[2].bar(all_symbols, all_sharpes, color=colors, alpha=0.85)
    axes[2].axhline(y=0, color="black", linewidth=0.8)
    axes[2].set_title("Sharpe Ratio")
    axes[2].set_ylabel("Sharpe")
    axes[2].grid(alpha=0.3, axis="y")
    for i, v in enumerate(all_sharpes):
        axes[2].text(i, v + 0.1, f"{v:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {PLOT_PATH}")


if __name__ == "__main__":
    print(f"Loading model: {MODEL_PATH}")
    model = PPO.load(MODEL_PATH)

    all_results = {}

    print("\n" + "="*65)
    print(f"{'Coin':<12} {'Return':>8} {'Win Rate':>9} {'Sharpe':>8} {'MaxDD':>7} {'Trades':>7}")
    print("-"*65)
    print(f"{'BTC (train)':<12} {'595.4%':>8} {'66.8%':>9} {'6.08':>8} {'?':>7} {'~1400':>7}")

    for symbol in COINS:
        coin = symbol.split("/")[0]
        print(f"\nFetching {symbol}...")
        df = load_coin_data(symbol)
        if df is None:
            print(f"  SKIP {symbol}")
            continue

        data = build_coin_data(df)
        if data["n_test"] < 100:
            print(f"  {coin}: not enough test data ({data['n_test']} candles)")
            continue

        result, _ = run_backtest(model, data)
        if result is None:
            continue

        all_results[symbol] = result
        print(f"{coin:<12} {result['total_return']*100:>7.1f}% {result['win_rate']*100:>8.1f}% "
              f"{result['sharpe']:>8.2f} {result['max_drawdown']*100:>6.1f}% {result['trades']:>7}")

    print("="*65)

    if all_results:
        save_plot(all_results)

    # Summary stats
    if all_results:
        returns = [r["total_return"] for r in all_results.values()]
        win_rates = [r["win_rate"] for r in all_results.values()]
        sharpes = [r["sharpe"] for r in all_results.values()]
        print(f"\nAltcoin Average: Return {np.mean(returns)*100:.1f}%  "
              f"Win Rate {np.mean(win_rates)*100:.1f}%  Sharpe {np.mean(sharpes):.2f}")

    print("\nDone!")
