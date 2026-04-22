"""
RL Strategy Analysis — 回測深度分析
1. 資金曲線（以時間為橫軸，線性 + log 兩種）
2. 複利資金驗證（以當前資金計算倉位大小）
3. 熊市期間勝率與資金變化分析
"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

from stable_baselines3 import PPO
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import BTCTradingEnv, TOP_FEATURES, BASE_FEE, DELAY_COST, STOP_LOSS, TAKE_PROFIT, MAX_HELD, ACTION_SIZES
from config import INITIAL_CAPITAL

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]
MODEL_PATH    = "data/rl_ppo_v3_model.zip"
TOTAL_FEE     = BASE_FEE + DELAY_COST


def run_backtest_with_timestamps(model, df_full):
    """
    Run backtest and return:
    - equity_curve: list of (timestamp, capital)  ← 每筆交易後更新
    - trades_df: DataFrame with timestamp, pnl_pct, size, win, capital
    - timestamps_all: all hourly timestamps in test period
    - prices_all: all hourly prices in test period
    """
    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)

    X_all      = df[V3_FEATURES].values
    prices_arr = df["close"].values
    timestamps = df.index

    test_mask  = df.index >= VALIDATION_START
    train_mask = df.index < VALIDATION_START

    scaler = StandardScaler()
    scaler.fit(X_all[train_mask] if train_mask.sum() >= 100 else X_all)
    X_scaled = scaler.transform(X_all)

    feat_test   = X_scaled[test_mask]
    price_test  = prices_arr[test_mask]
    ts_test     = timestamps[test_mask]

    # --- Manual backtest loop to record timestamps ---
    capital      = INITIAL_CAPITAL
    in_position  = False
    entry_price  = 0.0
    position_size= 0.0
    position_pnl = 0.0
    steps_held   = 0
    entry_ts     = None

    equity_curve = [(ts_test[0], capital)]  # (timestamp, capital)
    trades       = []

    n = len(feat_test)
    for i in range(n - 1):
        price = price_test[i]
        ts    = ts_test[i]

        # Update unrealised PnL + check forced close
        forced_sell = False
        if in_position:
            position_pnl = (price - entry_price) / entry_price
            steps_held  += 1
            if (position_pnl <= -STOP_LOSS or
                    position_pnl >= TAKE_PROFIT or
                    steps_held >= MAX_HELD):
                forced_sell = True

        # Get model decision
        pos_feats = np.array([
            float(in_position),
            float(position_pnl),
            float(steps_held / MAX_HELD),
        ], dtype=np.float32)
        obs    = np.concatenate([feat_test[i].astype(np.float32), pos_feats])
        action = int(model.predict(obs, deterministic=True)[0])

        if forced_sell:
            action = 4

        # Execute
        if action in (1, 2, 3) and not in_position:
            in_position   = True
            entry_price   = price * (1 + TOTAL_FEE)
            position_size = ACTION_SIZES[action]
            steps_held    = 0
            position_pnl  = 0.0
            entry_ts      = ts

        elif action == 4 and in_position:
            exit_price = price * (1 - TOTAL_FEE)
            pnl_pct    = (exit_price - entry_price) / entry_price
            # Compounding: position dollar = current capital × size fraction
            pnl_dollar = capital * position_size * pnl_pct
            capital   += pnl_dollar
            trades.append({
                "entry_ts":  entry_ts,
                "exit_ts":   ts,
                "pnl_pct":   pnl_pct,
                "size":      position_size,
                "win":       pnl_pct > 0,
                "capital":   capital,
                "btc_price": price,
            })
            equity_curve.append((ts, capital))
            in_position   = False
            entry_price   = 0.0
            position_pnl  = 0.0
            steps_held    = 0
            position_size = 0.0
            entry_ts      = None

    # Force close at end
    if in_position:
        price      = price_test[-1]
        ts         = ts_test[-1]
        exit_price = price * (1 - TOTAL_FEE)
        pnl_pct    = (exit_price - entry_price) / entry_price
        pnl_dollar = capital * position_size * pnl_pct
        capital   += pnl_dollar
        trades.append({
            "entry_ts":  entry_ts,
            "exit_ts":   ts,
            "pnl_pct":   pnl_pct,
            "size":      position_size,
            "win":       pnl_pct > 0,
            "capital":   capital,
            "btc_price": price,
        })
        equity_curve.append((ts, capital))

    trades_df       = pd.DataFrame(trades)
    timestamps_all  = ts_test
    prices_all      = price_test
    return equity_curve, trades_df, timestamps_all, prices_all


def identify_bear_markets(timestamps_all, prices_all, min_decline_pct=15, min_duration_days=30):
    """
    識別熊市期間：從局部高點下跌超過 min_decline_pct%
    且持續超過 min_duration_days 天的區間
    """
    prices_s = pd.Series(prices_all, index=timestamps_all)
    # Rolling 30-day high
    rolling_high = prices_s.rolling("30D").max()

    drawdown = (prices_s - rolling_high) / rolling_high  # negative

    # Bear = sustained drawdown > min_decline_pct
    bear_mask = drawdown < -(min_decline_pct / 100)

    # Group consecutive bear periods
    bear_periods = []
    in_bear = False
    start   = None
    for ts, is_bear in bear_mask.items():
        if is_bear and not in_bear:
            in_bear = True
            start   = ts
        elif not is_bear and in_bear:
            in_bear = False
            duration = (ts - start).days
            if duration >= min_duration_days:
                bear_periods.append((start, ts))
    if in_bear:
        duration = (timestamps_all[-1] - start).days
        if duration >= min_duration_days:
            bear_periods.append((start, timestamps_all[-1]))

    return bear_periods


def analyze_bear_periods(trades_df, bear_periods):
    """Compute win rate and return during each bear market period."""
    results = []
    for start, end in bear_periods:
        mask = (trades_df["exit_ts"] >= start) & (trades_df["exit_ts"] <= end)
        sub  = trades_df[mask]
        if len(sub) == 0:
            continue
        wins     = sub["win"].sum()
        total    = len(sub)
        win_rate = wins / total
        cum_ret  = sub["pnl_pct"].sum() * 100  # approximate
        results.append({
            "start":    start,
            "end":      end,
            "days":     (end - start).days,
            "trades":   total,
            "wins":     wins,
            "win_rate": win_rate,
            "cum_ret":  cum_ret,
        })
    return pd.DataFrame(results)


def plot_analysis(equity_curve, trades_df, timestamps_all, prices_all, bear_periods, bear_stats=None):
    eq_ts  = [x[0] for x in equity_curve]
    eq_val = [x[1] for x in equity_curve]

    plt.rcParams["font.family"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei", "DejaVu Sans"]

    fig = plt.figure(figsize=(18, 20))
    fig.suptitle("RL PPO v3 — BTC Backtest Deep Analysis", fontsize=16, fontweight="bold", y=0.98)

    gs = fig.add_gridspec(4, 2, hspace=0.45, wspace=0.3)

    # ─── 1. Linear equity curve (with time) ─────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(eq_ts, eq_val, color="#f7931a", linewidth=1.5, zorder=3)
    ax1.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.6)
    ax1.fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                     where=[v >= INITIAL_CAPITAL for v in eq_val],
                     alpha=0.2, color="green", zorder=2)
    ax1.fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                     where=[v < INITIAL_CAPITAL for v in eq_val],
                     alpha=0.3, color="red", zorder=2)
    for start, end in bear_periods:
        ax1.axvspan(start, end, alpha=0.12, color="blue", zorder=1)
    ax1.set_title("Equity Curve (Linear) — Blue = Bear Market", fontsize=11)
    ax1.set_ylabel("Capital ($)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)
    ax1.grid(alpha=0.3)
    total_ret = (eq_val[-1] - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    ax1.set_title(f"Equity Curve (Linear) — Total Return: {total_ret:.1f}%  Blue = Bear Market", fontsize=11)

    # ─── 2. Log equity curve ────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, :])
    ax2.semilogy(eq_ts, eq_val, color="#f7931a", linewidth=1.5, zorder=3)
    ax2.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.6)
    for start, end in bear_periods:
        ax2.axvspan(start, end, alpha=0.12, color="blue", zorder=1)
    ax2.set_title("Equity Curve (Log Scale) — Exponential growth = straight line", fontsize=11)
    ax2.set_ylabel("Capital ($ log scale)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30)
    ax2.grid(alpha=0.3, which="both")

    # ─── 3. BTC price + bear shading ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(timestamps_all, prices_all, color="#627eea", linewidth=0.8)
    for start, end in bear_periods:
        ax3.axvspan(start, end, alpha=0.2, color="blue")
    ax3.set_title("BTC Price + Bear Market Shading", fontsize=10)
    ax3.set_ylabel("BTC Price ($)")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=30)
    ax3.grid(alpha=0.3)

    # ─── 4. Win rate rolling ────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 1])
    if len(trades_df) > 20:
        trades_df_s = trades_df.set_index("exit_ts").sort_index()
        rolling_wr  = trades_df_s["win"].rolling(30, min_periods=5).mean() * 100
        ax4.plot(rolling_wr.index, rolling_wr.values, color="purple", linewidth=1.2)
        ax4.axhline(y=50, color="gray", linestyle=":", alpha=0.6)
        for start, end in bear_periods:
            ax4.axvspan(start, end, alpha=0.15, color="blue")
    ax4.set_title("Rolling Win Rate (30-trade MA)", fontsize=10)
    ax4.set_ylabel("Win Rate (%)")
    ax4.set_ylim(0, 100)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30)
    ax4.grid(alpha=0.3)

    # ─── 5. BTC price + Win rate overlay (dual axis) ────────────────────────
    ax5_price = fig.add_subplot(gs[3, :])
    prices_s = pd.Series(prices_all, index=timestamps_all)

    color_price = "#627eea"
    color_wr    = "#e84142"

    ax5_price.plot(timestamps_all, prices_all, color=color_price, linewidth=1.0,
                   alpha=0.8, label="BTC Price")
    ax5_price.set_ylabel("BTC Price ($)", color=color_price)
    ax5_price.tick_params(axis="y", labelcolor=color_price)
    ax5_price.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax5_price.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax5_price.xaxis.get_majorticklabels(), rotation=30)

    ax5_wr = ax5_price.twinx()
    if len(trades_df) > 20:
        trades_df_s2 = trades_df.set_index("exit_ts").sort_index()
        rolling_wr2  = trades_df_s2["win"].rolling(30, min_periods=5).mean() * 100
        # Resample to hourly so it aligns with price timestamps
        wr_reindexed = rolling_wr2.reindex(
            rolling_wr2.index.union(timestamps_all)
        ).interpolate(method="time").reindex(timestamps_all)
        ax5_wr.plot(timestamps_all, wr_reindexed.values, color=color_wr,
                    linewidth=1.2, alpha=0.9, label="Win Rate (30-trade MA)")
        ax5_wr.axhline(y=50, color="gray", linestyle=":", alpha=0.5)
    ax5_wr.set_ylabel("Win Rate (%)", color=color_wr)
    ax5_wr.tick_params(axis="y", labelcolor=color_wr)
    ax5_wr.set_ylim(0, 100)

    for start, end in bear_periods:
        ax5_price.axvspan(start, end, alpha=0.12, color="blue", zorder=1)

    lines1, labels1 = ax5_price.get_legend_handles_labels()
    lines2, labels2 = ax5_wr.get_legend_handles_labels()
    ax5_price.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax5_price.set_title("BTC Price vs Win Rate Overlay — Blue = Bear Market", fontsize=11)
    ax5_price.grid(alpha=0.3)


    out = "logs/rl_deep_analysis.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    return out


def print_summary(equity_curve, trades_df, bear_stats):
    eq_val     = [x[1] for x in equity_curve]
    total_ret  = (eq_val[-1] - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    wins       = trades_df["win"].sum()
    total      = len(trades_df)
    win_rate   = wins / total * 100 if total > 0 else 0

    # Max drawdown
    peak = INITIAL_CAPITAL
    max_dd = 0
    for v in eq_val:
        peak   = max(peak, v)
        dd     = (peak - v) / peak
        max_dd = max(max_dd, dd)

    print("\n" + "="*55)
    print("Q1 驗證：倉位大小計算方式")
    print("="*55)
    print("→ 使用「當前資金」計算倉位（複利）")
    print(f"  例：資金 $100 → 30% = $30  |  資金 $110 → 30% = $33")
    print(f"  模式：pnl_dollar = capital × size_pct × pnl_pct")

    print("\n" + "="*55)
    print("Q2 回測整體績效")
    print("="*55)
    print(f"  期間:       {equity_curve[0][0].date()} ~ {equity_curve[-1][0].date()}")
    print(f"  總報酬:     {total_ret:+.1f}%")
    print(f"  期末資金:   ${eq_val[-1]:,.2f}  (初始 ${INITIAL_CAPITAL})")
    print(f"  總交易數:   {total} 筆")
    print(f"  總勝率:     {win_rate:.1f}%")
    print(f"  最大回撤:   {max_dd*100:.1f}%")

    print("\n" + "="*55)
    print("Q3 熊市期間統計")
    print("="*55)
    if len(bear_stats) == 0:
        print("  未偵測到明顯熊市期間（>15% 跌幅，>30 天）")
    else:
        for _, r in bear_stats.iterrows():
            print(f"\n  [{r['start'].strftime('%Y-%m-%d')} ~ {r['end'].strftime('%Y-%m-%d')}]  {int(r['days'])} 天")
            print(f"    交易數:  {int(r['trades'])} 筆")
            print(f"    勝率:    {r['win_rate']*100:.1f}%")
            print(f"    累積報酬(近似): {r['cum_ret']:+.1f}%")
    print()


if __name__ == "__main__":
    print("Loading model and data...")
    model = PPO.load(MODEL_PATH)

    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)

    print("Running backtest with timestamp tracking...")
    equity_curve, trades_df, timestamps_all, prices_all = run_backtest_with_timestamps(model, df_full)

    print("Identifying bear market periods...")
    bear_periods = identify_bear_markets(timestamps_all, prices_all, min_decline_pct=15, min_duration_days=30)
    bear_stats   = analyze_bear_periods(trades_df, bear_periods)

    print_summary(equity_curve, trades_df, bear_stats)

    print("Generating plots...")
    plot_analysis(equity_curve, trades_df, timestamps_all, prices_all, bear_periods, bear_stats)
    print("Done!")
