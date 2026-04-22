"""
RL PPO v10 — Fine-tune from v8 with risk-aware reward
Reward: size² × volatility penalty on entry + heavier loss multiplier
Action space: same 20 actions as v9 (BUY 2.5-40%, SELL 33/67/100%)
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import TOP_FEATURES, STOP_LOSS, TAKE_PROFIT, MAX_HELD
from rl_env_v10 import BTCTradingEnvV10, N_ACTIONS, V10_ACTIONS, TOTAL_FEE
from config import INITIAL_CAPITAL

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]

V8_MODEL_PATH  = "data/rl_ppo_v8_model.zip"
V10_MODEL_PATH = "data/rl_ppo_v10_model.zip"
PLOT_PATH      = "logs/rl_v10_results.png"
FINETUNE_STEPS = 2_000_000
N_ENVS         = 4


class ProgressCallback(BaseCallback):
    def __init__(self, total):
        super().__init__()
        self.total = total
        self.last  = 0

    def _on_step(self):
        if self.num_timesteps - self.last >= 100_000:
            self.last = self.num_timesteps
            pct = self.num_timesteps / self.total * 100
            print(f"  [{self.num_timesteps:>8,} / {self.total:,}  ({pct:.0f}%)]")
        return True


def compute_volatility(prices: np.ndarray, window: int = 24) -> np.ndarray:
    """Compute rolling hourly return std, normalized to [0, 1]."""
    returns = pd.Series(prices).pct_change().fillna(0)
    rolling_vol = returns.rolling(window, min_periods=3).std().fillna(returns.std())
    p95 = rolling_vol.quantile(0.95)
    normalized = np.clip(rolling_vol.values / (p95 + 1e-10), 0.0, 1.0)
    return normalized.astype(np.float32)


def prepare_data():
    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)
    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)

    X_all      = df[V3_FEATURES].values
    prices     = df["close"].values
    timestamps = df.index

    test_mask  = df.index >= VALIDATION_START
    train_mask = df.index < VALIDATION_START

    scaler = StandardScaler()
    scaler.fit(X_all[train_mask])
    X_scaled = scaler.transform(X_all)

    # Compute volatility for full dataset
    vol_all = compute_volatility(prices)

    train_data = {
        "features":   X_scaled[train_mask],
        "prices":     prices[train_mask],
        "volatility": vol_all[train_mask],
        "timestamps": timestamps[train_mask],
    }
    test_data = {
        "features":   X_scaled[test_mask],
        "prices":     prices[test_mask],
        "volatility": vol_all[test_mask],
        "timestamps": timestamps[test_mask],
    }

    print(f"Train: {train_mask.sum():,} | Test: {test_mask.sum():,} candles")
    print(f"Volatility (test) — mean: {vol_all[test_mask].mean():.3f}  "
          f"p95: {vol_all[test_mask].max():.3f}")
    return train_data, test_data


def make_env_fn(data, seed=0):
    def _init():
        n     = len(data["features"])
        rng   = np.random.default_rng(seed)
        start = int(rng.integers(0, n // 2))
        return BTCTradingEnvV10(
            features   = data["features"],
            prices     = data["prices"],
            volatility = data["volatility"],
            start_idx  = start,
        )
    return _init


def transfer_weights(src_model, dst_model):
    src_state = src_model.policy.state_dict()
    dst_state = dst_model.policy.state_dict()
    transferred, skipped = 0, 0
    for k, v in src_state.items():
        if "action_net" in k:
            skipped += 1
            continue
        if k in dst_state and dst_state[k].shape == v.shape:
            dst_state[k] = v.clone()
            transferred += 1
        else:
            skipped += 1
    dst_model.policy.load_state_dict(dst_state)
    print(f"Transferred {transferred} tensors from v8  (skipped {skipped})")
    return dst_model


def run_backtest(model, data):
    feat_test  = data["features"]
    price_test = data["prices"]
    vol_test   = data["volatility"]
    ts_test    = data["timestamps"]

    position_size = 0.0
    avg_entry     = 0.0
    position_pnl  = 0.0
    steps_held    = 0
    entry_ts      = None
    capital       = INITIAL_CAPITAL
    equity_curve  = [(ts_test[0], capital)]
    trades        = []

    for i in range(len(feat_test) - 1):
        price = price_test[i]
        ts    = ts_test[i]
        vol   = float(vol_test[i])
        in_pos = position_size > 0

        if in_pos:
            position_pnl = (price - avg_entry) / avg_entry
            steps_held  += 1

        pos_feats = np.array([
            float(position_size > 0), float(position_pnl),
            float(steps_held / MAX_HELD), float(position_size / 0.40),
        ], dtype=np.float32)
        obs    = np.concatenate([feat_test[i].astype(np.float32), pos_feats])
        action = int(model.predict(obs, deterministic=True)[0])

        if in_pos and (position_pnl <= -STOP_LOSS or position_pnl >= TAKE_PROFIT or steps_held >= MAX_HELD):
            action = 19

        label, kind, size = V10_ACTIONS[action]

        if kind == "buy" and not (position_size > 0):
            position_size = size
            avg_entry     = price * (1 + TOTAL_FEE)
            steps_held    = 0
            position_pnl  = 0.0
            entry_ts      = ts

        elif kind == "sell" and position_size > 0:
            exit_price = price * (1 - TOTAL_FEE)
            pnl_pct    = (exit_price - avg_entry) / avg_entry
            closed     = position_size * size
            hold_h     = (ts - entry_ts).total_seconds() / 3600 if entry_ts else 0
            pnl_usd    = capital * closed * pnl_pct
            capital   += pnl_usd
            trades.append({
                "exit_ts":   ts, "entry_ts": entry_ts,
                "hold_hours": round(hold_h, 1),
                "pnl_pct":   pnl_pct, "size": closed,
                "sell_frac": size, "win": pnl_pct > 0,
                "capital":   capital, "sell_type": label,
                "volatility_at_entry": vol,
            })
            equity_curve.append((ts, capital))
            position_size = position_size * (1 - size)
            if position_size < 1e-4:
                position_size = 0.0
                avg_entry     = 0.0
                position_pnl  = 0.0
                steps_held    = 0
                entry_ts      = None

    wins      = sum(1 for t in trades if t["win"])
    total_ret = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL
    peak, max_dd = INITIAL_CAPITAL, 0.0
    for _, v in equity_curve:
        peak   = max(peak, v)
        max_dd = max(max_dd, (peak - v) / (peak + 1e-10))

    print(f"\n=== v10 Backtest (2024-07 ~ now) ===")
    print(f"Total trades : {len(trades)}")
    print(f"Win rate     : {wins/len(trades):.1%}" if trades else "n/a")
    print(f"Total return : {total_ret:.1%}")
    print(f"Final capital: ${capital:.2f}")
    print(f"Max drawdown : {max_dd:.1%}")

    buy_sizes = {}
    for t in trades:
        s = round(t["size"] / t["sell_frac"] * 100, 1) if t["sell_frac"] > 0 else 0
        buy_sizes[s] = buy_sizes.get(s, 0) + 1
    print("Buy size dist:", {f"{k:.1f}%": v for k, v in sorted(buy_sizes.items(), key=lambda x: -x[1])[:8]})

    return {"total_trades": len(trades), "win_rate": wins/len(trades) if trades else 0,
            "total_return": total_ret, "final_capital": capital,
            "max_drawdown": max_dd}, equity_curve, trades


def save_plots(result, equity_curve, trades, test_data):
    eq_ts  = [x[0] for x in equity_curve]
    eq_val = [x[1] for x in equity_curve]
    ts_all = test_data["timestamps"]
    p_all  = test_data["prices"]
    v_all  = test_data["volatility"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f"RL PPO v10 (risk-aware reward from v8)  "
        f"Return: {result['total_return']*100:.1f}%  WR: {result['win_rate']*100:.1f}%",
        fontsize=13, fontweight="bold"
    )

    # 1. Equity curve
    ax = axes[0, 0]
    ax.plot(eq_ts, eq_val, color="#7c3aed", linewidth=1.2)
    ax.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.5)
    ax.fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                    where=[v >= INITIAL_CAPITAL for v in eq_val], alpha=0.2, color="green")
    ax.fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                    where=[v < INITIAL_CAPITAL for v in eq_val], alpha=0.2, color="red")
    ax.set_title(f"Equity Curve  MaxDD: {result['max_drawdown']*100:.1f}%")
    ax.set_ylabel("Capital ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    ax.grid(alpha=0.3)

    # 2. Buy size distribution
    ax = axes[0, 1]
    tdf = pd.DataFrame(trades)
    if len(tdf):
        orig_size = (tdf["size"] / tdf["sell_frac"] * 100).round(1)
        sc = orig_size.value_counts().sort_index()
        ax.bar([f"{s:.1f}%" for s in sc.index], sc.values, color="#7c3aed", alpha=0.8)
        ax.set_title("Buy Size Distribution (v10)")
        ax.set_xlabel("Position Size")
        ax.set_ylabel("# Trades")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3, axis="y")

    # 3. Volatility vs position size scatter
    ax = axes[1, 0]
    if len(tdf):
        ax.scatter(tdf["volatility_at_entry"], orig_size,
                   alpha=0.3, s=8, color="#e84142")
        ax.set_xlabel("Volatility at Entry")
        ax.set_ylabel("Position Size (%)")
        ax.set_title("Volatility vs Position Size\n(should slope down if reward is working)")
        ax.grid(alpha=0.3)

    # 4. Rolling win rate (30-day)
    ax = axes[1, 1]
    if len(tdf):
        tdf2 = tdf.set_index("exit_ts").sort_index()
        tdf2["win_int"] = tdf2["win"].astype(int)
        window = pd.Timedelta(days=30)
        wr_vals = []
        for ts in ts_all:
            mask = (tdf2.index > ts - window) & (tdf2.index <= ts)
            sub = tdf2.loc[mask]
            wr_vals.append(sub["win_int"].mean() * 100 if len(sub) >= 3 else np.nan)
        ax.plot(ts_all, wr_vals, color="#e84142", linewidth=1.0)
        ax.axhline(y=50, color="gray", linestyle=":", alpha=0.5)
        ax.axhline(y=80, color="green", linestyle="--", alpha=0.4)
        ax.set_title("Win Rate (30-day rolling)")
        ax.set_ylabel("Win Rate (%)")
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {PLOT_PATH}")


if __name__ == "__main__":
    print("=" * 55)
    print("RL PPO v10 — Risk-aware reward, fine-tune from v8")
    print("=" * 55)

    train_data, test_data = prepare_data()

    print(f"\nLoading v8: {V8_MODEL_PATH}")
    v8_model = PPO.load(V8_MODEL_PATH)

    print("Building v10 environments...")
    vec_env = DummyVecEnv([make_env_fn(train_data, seed=i) for i in range(N_ENVS)])

    v10_model = PPO(
        "MlpPolicy", vec_env,
        learning_rate = 1e-4,
        n_steps       = 2048,
        batch_size    = 512,
        n_epochs      = 10,
        gamma         = 0.99,
        gae_lambda    = 0.95,
        clip_range    = 0.15,
        ent_coef      = 0.01,
        policy_kwargs = dict(net_arch=[256, 256]),
        verbose       = 0,
        device        = "cpu",
    )

    print("\nTransferring v8 weights → v10...")
    v10_model = transfer_weights(v8_model, v10_model)

    print(f"\nFine-tuning for {FINETUNE_STEPS:,} steps...")
    v10_model.learn(
        total_timesteps     = FINETUNE_STEPS,
        callback            = ProgressCallback(FINETUNE_STEPS),
        reset_num_timesteps = True,
    )

    v10_model.save(V10_MODEL_PATH)
    print(f"Saved: {V10_MODEL_PATH}")

    print("\nRunning backtest...")
    result, equity_curve, trades = run_backtest(v10_model, test_data)

    save_plots(result, equity_curve, trades, test_data)
    print("\nDone!")
