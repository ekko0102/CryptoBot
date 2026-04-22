"""
Compare all 4 RL models (v3/v8/v9/v10) on the same test set.
Plots: equity curves, win rate bars, buy size distributions.
"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from stable_baselines3 import PPO
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import TOP_FEATURES, STOP_LOSS, TAKE_PROFIT, MAX_HELD
from rl_env_v8 import V8_ACTIONS
from rl_env_v9 import V9_ACTIONS
from rl_env_v10 import V10_ACTIONS
from config import INITIAL_CAPITAL

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]
TOTAL_FEE = 0.0011


def prepare_data():
    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)
    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)
    X_all = df[V3_FEATURES].values
    prices = df["close"].values
    timestamps = df.index
    train_mask = df.index < VALIDATION_START
    test_mask  = df.index >= VALIDATION_START
    scaler = StandardScaler().fit(X_all[train_mask])
    X_scaled = scaler.transform(X_all)
    # volatility for v10
    returns = pd.Series(prices).pct_change().fillna(0)
    rolling_vol = returns.rolling(24, min_periods=3).std().fillna(returns.std())
    p95 = rolling_vol.quantile(0.95)
    vol_all = np.clip(rolling_vol.values / (p95 + 1e-10), 0.0, 1.0).astype(np.float32)
    return {
        "features":   X_scaled[test_mask],
        "prices":     prices[test_mask],
        "timestamps": timestamps[test_mask],
        "volatility": vol_all[test_mask],
    }


def run_backtest(model, data, actions_dict, forced_sell_action, n_pos_feats=4, max_pos_norm=0.30):
    feat = data["features"]
    prices = data["prices"]
    ts = data["timestamps"]
    capital = INITIAL_CAPITAL
    pos_size = 0.0
    avg_entry = 0.0
    pos_pnl = 0.0
    steps_held = 0
    entry_ts = None
    equity = [(ts[0], capital)]
    trades = []

    for i in range(len(feat) - 1):
        price = prices[i]
        in_pos = pos_size > 0
        if in_pos:
            pos_pnl = (price - avg_entry) / avg_entry
            steps_held += 1

        if n_pos_feats == 3:  # v3
            pos_feats = np.array([float(in_pos), float(pos_pnl), float(steps_held / MAX_HELD)], dtype=np.float32)
        else:
            pos_feats = np.array([float(pos_size > 0), float(pos_pnl),
                                  float(steps_held / MAX_HELD), float(pos_size / max_pos_norm)], dtype=np.float32)

        obs = np.concatenate([feat[i].astype(np.float32), pos_feats])
        action = int(model.predict(obs, deterministic=True)[0])

        if in_pos and (pos_pnl <= -STOP_LOSS or pos_pnl >= TAKE_PROFIT or steps_held >= MAX_HELD):
            action = forced_sell_action

        label, kind, size = actions_dict[action]

        if kind == "buy" and not in_pos:
            pos_size = size
            avg_entry = price * (1 + TOTAL_FEE)
            steps_held = 0
            pos_pnl = 0.0
            entry_ts = ts[i]
        elif kind == "sell" and in_pos:
            exit_price = price * (1 - TOTAL_FEE)
            pnl_pct = (exit_price - avg_entry) / avg_entry
            closed = pos_size * size
            hold_h = (ts[i] - entry_ts).total_seconds() / 3600 if entry_ts else 0
            pnl_usd = capital * closed * pnl_pct
            capital += pnl_usd
            trades.append({
                "pnl_pct": pnl_pct, "size": closed, "sell_frac": size,
                "win": pnl_pct > 0, "hold_hours": hold_h, "exit_ts": ts[i],
            })
            equity.append((ts[i], capital))
            pos_size = pos_size * (1 - size)
            if pos_size < 1e-4:
                pos_size = 0.0
                avg_entry = 0.0
                pos_pnl = 0.0
                steps_held = 0
                entry_ts = None

    wins = sum(1 for t in trades if t["win"])
    total_ret = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL
    peak, max_dd = INITIAL_CAPITAL, 0.0
    for _, v in equity:
        peak = max(peak, v)
        max_dd = max(max_dd, (peak - v) / (peak + 1e-10))
    return {
        "trades": trades, "equity": equity, "capital": capital,
        "total_ret": total_ret, "max_dd": max_dd,
        "win_rate": wins / len(trades) if trades else 0,
        "n_trades": len(trades),
    }


if __name__ == "__main__":
    print("Loading data...")
    data = prepare_data()
    print(f"Test candles: {len(data['prices']):,}")

    print("Loading models...")
    v3_actions = {
        0: ("HOLD", "hold", 0.0), 1: ("BUY 10%", "buy", 0.10),
        2: ("BUY 20%", "buy", 0.20), 3: ("BUY 30%", "buy", 0.30), 4: ("SELL", "sell", 1.0),
    }
    models_cfg = [
        ("v3",  "data/rl_ppo_v3_model.zip",  v3_actions,  4,  3, 0.30),
        ("v8",  "data/rl_ppo_v8_model.zip",  V8_ACTIONS,  9,  4, 0.30),
        ("v9",  "data/rl_ppo_v9_model.zip",  V9_ACTIONS,  19, 4, 0.40),
        ("v10", "data/rl_ppo_v10_model.zip", V10_ACTIONS, 19, 4, 0.40),
    ]

    results = {}
    for name, path, actions, forced_sell, n_pos, max_pos in models_cfg:
        print(f"  Backtesting {name}...")
        model = PPO.load(path)
        r = run_backtest(model, data, actions, forced_sell, n_pos, max_pos)
        results[name] = r
        print(f"    {name}: ret={r['total_ret']*100:.1f}%  WR={r['win_rate']*100:.1f}%  "
              f"MaxDD={r['max_dd']*100:.1f}%  trades={r['n_trades']}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    colors = {"v3": "#4f86c6", "v8": "#e84142", "v9": "#f5a623", "v10": "#7c3aed"}
    names = ["v3", "v8", "v9", "v10"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("RL Model Comparison  (Test Set: 2024-07 ~ now)", fontsize=14, fontweight="bold")

    # 1. Equity Curves
    ax = axes[0, 0]
    for name in names:
        r = results[name]
        eq_ts  = [x[0] for x in r["equity"]]
        eq_val = [x[1] for x in r["equity"]]
        ax.plot(eq_ts, eq_val, label=f"{name} ({r['total_ret']*100:+.0f}%)", color=colors[name], linewidth=1.3)
    ax.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.6)
    ax.set_title("Equity Curves")
    ax.set_ylabel("Capital ($)")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    ax.grid(alpha=0.3)

    # 2. Win Rate bars
    ax = axes[0, 1]
    wr_vals = [results[n]["win_rate"] * 100 for n in names]
    bars = ax.bar(names, wr_vals, color=[colors[n] for n in names], alpha=0.85, width=0.5)
    ax.set_ylim(0, 105)
    ax.axhline(y=50, color="gray", linestyle=":", alpha=0.6)
    ax.set_title("Win Rate (%)")
    ax.set_ylabel("Win Rate (%)")
    for bar, wr, n in zip(bars, wr_vals, names):
        nt = results[n]["n_trades"]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{wr:.1f}%\n({nt} trades)", ha="center", va="bottom", fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    # 3. Total Return vs Max Drawdown
    ax = axes[1, 0]
    x = np.arange(len(names))
    w = 0.35
    ret_vals = [results[n]["total_ret"] * 100 for n in names]
    dd_vals  = [results[n]["max_dd"] * 100 for n in names]
    bars1 = ax.bar(x - w / 2, ret_vals, w, label="Total Return (%)", color=[colors[n] for n in names], alpha=0.85)
    bars2 = ax.bar(x + w / 2, dd_vals,  w, label="Max Drawdown (%)", color=[colors[n] for n in names], alpha=0.4, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("Total Return vs Max Drawdown")
    ax.set_ylabel("Percent (%)")
    ax.legend(fontsize=9)
    for bar, v in zip(bars1, ret_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10, f"{v:.0f}%", ha="center", fontsize=8)
    for bar, v in zip(bars2, dd_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{v:.1f}%", ha="center", fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    # 4. Buy size distribution
    ax = axes[1, 1]
    size_buckets = {}
    for name in names:
        for t in results[name]["trades"]:
            sf = t["sell_frac"]
            orig = round(t["size"] / sf * 100, 1) if sf > 0 else 0
            key = f"{orig:.1f}%"
            if key not in size_buckets:
                size_buckets[key] = {n: 0 for n in names}
            size_buckets[key][name] += 1
    sorted_sizes = sorted(size_buckets.keys(), key=lambda x: float(x.replace("%", "")))
    x2 = np.arange(len(sorted_sizes))
    w2 = 0.2
    for i, name in enumerate(names):
        vals = [size_buckets[s][name] for s in sorted_sizes]
        ax.bar(x2 + i * w2 - 1.5 * w2, vals, w2, label=name, color=colors[name], alpha=0.85)
    ax.set_xticks(x2)
    ax.set_xticklabels(sorted_sizes, rotation=45, fontsize=7)
    ax.set_title("Buy Size Distribution by Model")
    ax.set_ylabel("# Trades")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    out = "logs/rl_model_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out}")
