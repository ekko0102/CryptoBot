"""
Generate equity curves for all coins to show stability of returns.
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

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]
MODEL_PATH  = "data/rl_ppo_v3_model.zip"

COINS = {
    "BTC": "data/BTC_USDT_1h.pkl",
    "ETH": "data/ETH_USDT_1h.pkl",
    "SOL": "data/SOL_USDT_1h.pkl",
    "BNB": "data/BNB_USDT_1h.pkl",
    "XRP": "data/XRP_USDT_1h.pkl",
    "AVAX":"data/AVAX_USDT_1h.pkl",
    "DOGE":"data/DOGE_USDT_1h.pkl",
}


def get_equity(model, cache_path):
    with open(cache_path, "rb") as f:
        df_full = pickle.load(f)

    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)
    X_all     = df[V3_FEATURES].values
    prices    = df["close"].values
    test_mask = df.index >= VALIDATION_START
    train_mask= df.index < VALIDATION_START

    scaler = StandardScaler()
    scaler.fit(X_all[train_mask] if train_mask.sum() >= 100 else X_all)
    X_scaled = scaler.transform(X_all)

    data = {"features": X_scaled[test_mask], "prices": prices[test_mask]}
    if len(data["features"]) < 100:
        return None, 0, 0

    env = BTCTradingEnv(features=data["features"], prices=data["prices"], start_idx=0)
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))

    trades = env.trades
    capital = INITIAL_CAPITAL
    equity = [capital]
    for t in trades:
        capital += capital * t["size"] * t["pnl_pct"]
        equity.append(capital)

    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL
    win_rate = sum(1 for t in trades if t["win"]) / len(trades) if trades else 0
    return equity, total_return, win_rate


if __name__ == "__main__":
    model = PPO.load(MODEL_PATH)

    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    fig.suptitle("RL PPO v3 — Equity Curves (資金曲線) per Coin", fontsize=14, fontweight="bold")
    axes_flat = axes.flatten()

    coin_colors = {
        "BTC": "#f7931a", "ETH": "#627eea", "SOL": "#9945ff",
        "BNB": "#f3ba2f", "XRP": "#00aae4", "AVAX": "#e84142", "DOGE": "#c2a633"
    }

    for i, (coin, path) in enumerate(COINS.items()):
        ax = axes_flat[i]
        try:
            equity, ret, wr = get_equity(model, path)
        except Exception as e:
            ax.set_title(f"{coin}\nERROR")
            continue

        if equity is None:
            ax.set_title(f"{coin}\nNo data")
            continue

        color = coin_colors.get(coin, "#7c3aed")
        ax.plot(equity, color=color, linewidth=1.2)
        ax.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.6)
        ax.fill_between(range(len(equity)), INITIAL_CAPITAL, equity,
                        where=[e >= INITIAL_CAPITAL for e in equity],
                        alpha=0.2, color="green")
        ax.fill_between(range(len(equity)), INITIAL_CAPITAL, equity,
                        where=[e < INITIAL_CAPITAL for e in equity],
                        alpha=0.3, color="red")

        # Mark drawdown periods
        peak = INITIAL_CAPITAL
        max_dd = 0
        for v in equity:
            peak = max(peak, v)
            dd = (peak - v) / peak
            max_dd = max(max_dd, dd)

        ax.set_title(f"{coin}  Return: {ret*100:.0f}%\nWin: {wr*100:.1f}%  MaxDD: {max_dd*100:.1f}%",
                     fontsize=10)
        ax.set_xlabel("Trade #", fontsize=8)
        ax.set_ylabel("Capital ($)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)

    # Hide unused subplot
    axes_flat[-1].set_visible(False)

    plt.tight_layout()
    path = "logs/rl_equity_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
