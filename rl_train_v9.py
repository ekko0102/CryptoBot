"""
RL PPO v9 — Fine-tune from v8 with further extended action space
Buy: 2.5~40% in 2.5% steps (16 options)
Sell: 33/67/100% of position
"""
import os
import pickle
import numpy as np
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
from rl_env_v9 import BTCTradingEnvV9, N_ACTIONS, V9_ACTIONS, TOTAL_FEE
from config import INITIAL_CAPITAL

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]

V8_MODEL_PATH  = "data/rl_ppo_v8_model.zip"
V9_MODEL_PATH  = "data/rl_ppo_v9_model.zip"
PLOT_PATH      = "logs/rl_v9_results.png"
FINETUNE_STEPS = 3_000_000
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
    train_data = {"features": X_scaled[train_mask], "prices": prices[train_mask], "timestamps": timestamps[train_mask]}
    test_data  = {"features": X_scaled[test_mask],  "prices": prices[test_mask],  "timestamps": timestamps[test_mask]}
    print(f"Train: {train_mask.sum():,} | Test: {test_mask.sum():,} candles")
    return train_data, test_data


def make_env_fn(data, seed=0):
    def _init():
        n     = len(data["features"])
        rng   = np.random.default_rng(seed)
        start = int(rng.integers(0, n // 2))
        return BTCTradingEnvV9(features=data["features"], prices=data["prices"], start_idx=start)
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
        in_pos = position_size > 0
        if in_pos:
            position_pnl = (price - avg_entry) / avg_entry
            steps_held  += 1
        pos_feats = np.array([float(position_size > 0), float(position_pnl),
                              float(steps_held / MAX_HELD), float(position_size / 0.40)], dtype=np.float32)
        obs    = np.concatenate([feat_test[i].astype(np.float32), pos_feats])
        action = int(model.predict(obs, deterministic=True)[0])
        if in_pos and (position_pnl <= -STOP_LOSS or position_pnl >= TAKE_PROFIT or steps_held >= MAX_HELD):
            action = 19
        label, kind, size = V9_ACTIONS[action]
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
            trades.append({"exit_ts": ts, "entry_ts": entry_ts, "hold_hours": round(hold_h,1),
                           "pnl_pct": pnl_pct, "size": closed, "sell_frac": size,
                           "win": pnl_pct > 0, "capital": capital, "sell_type": label})
            equity_curve.append((ts, capital))
            position_size = position_size * (1 - size)
            if position_size < 1e-4:
                position_size = 0.0
                avg_entry     = 0.0
                position_pnl  = 0.0
                steps_held    = 0
                entry_ts      = None

    wins = sum(1 for t in trades if t["win"])
    total_ret = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL
    peak, max_dd = INITIAL_CAPITAL, 0.0
    for _, v in equity_curve:
        peak   = max(peak, v)
        max_dd = max(max_dd, (peak - v) / (peak + 1e-10))

    print(f"\n=== v9 Backtest (2024-07 ~ now) ===")
    print(f"Total trades : {len(trades)}")
    print(f"Win rate     : {wins/len(trades):.1%}" if trades else "n/a")
    print(f"Total return : {total_ret:.1%}")
    print(f"Final capital: ${capital:.2f}")
    print(f"Max drawdown : {max_dd:.1%}")

    # Buy size distribution
    buy_sizes = {}
    for t in trades:
        orig_size = round(t['size'] / t['sell_frac'], 3) if t['sell_frac'] < 1 else round(t['size'], 3)
        buy_sizes[orig_size] = buy_sizes.get(orig_size, 0) + 1
    print("Buy size distribution:", {f"{k*100:.1f}%": v for k,v in sorted(buy_sizes.items())})

    return {"total_trades": len(trades), "win_rate": wins/len(trades) if trades else 0,
            "total_return": total_ret, "final_capital": capital, "max_drawdown": max_dd}, equity_curve, trades


def save_plots(result, equity_curve, trades, timestamps_all, prices_all):
    eq_ts  = [x[0] for x in equity_curve]
    eq_val = [x[1] for x in equity_curve]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f"RL PPO v9 (fine-tuned from v8)  Return: {result['total_return']*100:.1f}%  WR: {result['win_rate']*100:.1f}%",
                 fontsize=13, fontweight="bold")

    # Equity curve
    axes[0].plot(eq_ts, eq_val, color="#7c3aed", linewidth=1.2)
    axes[0].axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.5)
    axes[0].fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                         where=[v >= INITIAL_CAPITAL for v in eq_val], alpha=0.2, color="green")
    axes[0].fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                         where=[v < INITIAL_CAPITAL for v in eq_val], alpha=0.2, color="red")
    axes[0].set_title(f"Equity Curve  MaxDD: {result['max_drawdown']*100:.1f}%")
    axes[0].set_ylabel("Capital ($)")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=30)
    axes[0].grid(alpha=0.3)

    # Buy size distribution
    import pandas as pd
    tdf = pd.DataFrame(trades)
    if len(tdf):
        size_counts = (tdf["size"] * 100).round(1).value_counts().sort_index()
        axes[1].bar([f"{s:.1f}%" for s in size_counts.index], size_counts.values,
                    color="#7c3aed", alpha=0.8)
        axes[1].set_title("Exit Size Distribution (closed portion)")
        axes[1].set_xlabel("Closed Size (% of capital)")
        axes[1].set_ylabel("# Exits")
        axes[1].tick_params(axis="x", rotation=45)
        axes[1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {PLOT_PATH}")


if __name__ == "__main__":
    print("=" * 55)
    print("RL PPO v9 — Fine-tune from v8 (20 actions)")
    print("=" * 55)

    train_data, test_data = prepare_data()

    print(f"\nLoading v8 model: {V8_MODEL_PATH}")
    v8_model = PPO.load(V8_MODEL_PATH)

    print("Building v9 environments...")
    vec_env = DummyVecEnv([make_env_fn(train_data, seed=i) for i in range(N_ENVS)])

    v9_model = PPO(
        "MlpPolicy", vec_env,
        learning_rate = 5e-5,     # low LR for fine-tuning
        n_steps       = 2048,
        batch_size    = 512,
        n_epochs      = 10,
        gamma         = 0.99,
        gae_lambda    = 0.95,
        clip_range    = 0.12,
        ent_coef      = 0.015,    # higher entropy → more exploration of small sizes
        policy_kwargs = dict(net_arch=[256, 256]),
        verbose       = 0,
        device        = "cpu",
    )

    print("\nTransferring v8 weights → v9...")
    v9_model = transfer_weights(v8_model, v9_model)

    print(f"\nFine-tuning for {FINETUNE_STEPS:,} steps...")
    v9_model.learn(total_timesteps=FINETUNE_STEPS, callback=ProgressCallback(FINETUNE_STEPS),
                   reset_num_timesteps=True)

    v9_model.save(V9_MODEL_PATH)
    print(f"Saved: {V9_MODEL_PATH}")

    print("\nRunning backtest...")
    result, equity_curve, trades = run_backtest(v9_model, test_data)

    save_plots(result, equity_curve, trades, test_data["timestamps"], test_data["prices"])
    print("\nDone!")
