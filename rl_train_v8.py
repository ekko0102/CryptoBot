"""
RL PPO v8 — Fine-tune from v3 with extended action space
New actions: BUY 5/10/15/20/25/30%, SELL 33/67/100% of position
Copies v3 MLP extractor + value net weights, re-initializes action head only.
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import TOP_FEATURES
from rl_env_v8 import BTCTradingEnvV8, N_ACTIONS, V8_ACTIONS
from config import INITIAL_CAPITAL

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]

V3_MODEL_PATH = "data/rl_ppo_v3_model.zip"
V8_MODEL_PATH = "data/rl_ppo_v8_model.zip"
PLOT_PATH     = "logs/rl_v8_results.png"
FINETUNE_STEPS = 1_000_000   # fine-tune steps (v3 was 2M from scratch)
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

    train_data = {"features": X_scaled[train_mask], "prices": prices[train_mask],
                  "timestamps": timestamps[train_mask]}
    test_data  = {"features": X_scaled[test_mask],  "prices": prices[test_mask],
                  "timestamps": timestamps[test_mask]}

    print(f"Train: {train_mask.sum():,} candles | Test: {test_mask.sum():,} candles")
    print(f"Feature dim: {X_scaled.shape[1]} + 4 pos = {X_scaled.shape[1]+4} state size")
    return train_data, test_data


def make_env_fn(data, seed=0):
    def _init():
        n     = len(data["features"])
        rng   = np.random.default_rng(seed)
        start = int(rng.integers(0, n // 2))
        return BTCTradingEnvV8(
            features  = data["features"],
            prices    = data["prices"],
            start_idx = start,
        )
    return _init


def transfer_v3_weights(v3_model, v8_model):
    """
    Copy shared MLP extractor + value net from v3 → v8.
    Action net (5 outputs → 10 outputs) is NOT copied; it starts fresh.
    """
    v3_state = v3_model.policy.state_dict()
    v8_state = v8_model.policy.state_dict()

    transferred = 0
    skipped     = 0
    for k, v in v3_state.items():
        if "action_net" in k:
            # Skip — output size differs (5 vs 10)
            skipped += 1
            continue
        if k in v8_state and v8_state[k].shape == v.shape:
            v8_state[k] = v.clone()
            transferred += 1
        else:
            skipped += 1

    v8_model.policy.load_state_dict(v8_state)
    print(f"Transferred {transferred} weight tensors from v3  (skipped {skipped})")
    return v8_model


def run_backtest(model, data, label="Test"):
    env = BTCTradingEnvV8(
        features  = data["features"],
        prices    = data["prices"],
        start_idx = 0,
    )
    obs, _ = env.reset()
    done   = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))

    trades = env.trades
    ts     = data["timestamps"]

    # Reconstruct equity with compounding
    capital      = INITIAL_CAPITAL
    equity_curve = [(ts[0], capital)]
    trades_out   = []
    idx          = 0
    for t in trades:
        capital += capital * t["size"] * t["pnl_pct"]
        trades_out.append({**t, "capital": capital})
        equity_curve.append((ts[min(idx, len(ts)-1)], capital))
        idx += 1

    wins = sum(1 for t in trades if t["win"])
    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL

    peak   = INITIAL_CAPITAL
    max_dd = 0.0
    for v in [x[1] for x in equity_curve]:
        peak   = max(peak, v)
        max_dd = max(max_dd, (peak - v) / (peak + 1e-10))

    print(f"\n=== v8 {label} ===")
    print(f"Total trades  : {len(trades)}")
    print(f"Win rate      : {wins/len(trades):.1%}" if trades else "Win rate: n/a")
    print(f"Total return  : {total_return:.1%}")
    print(f"Final capital : ${capital:.2f}")
    print(f"Max drawdown  : {max_dd:.1%}")

    # Action distribution
    sell_frac_counts = {0.33: 0, 0.67: 0, 1.0: 0}
    size_counts      = {}
    for t in trades:
        sf = round(t.get("sell_frac", 1.0), 2)
        sell_frac_counts[sf] = sell_frac_counts.get(sf, 0) + 1
        s = round(t["size"] / t.get("sell_frac", 1.0), 2)
        size_counts[s] = size_counts.get(s, 0) + 1

    print(f"Sell breakdown: SELL33%={sell_frac_counts.get(0.33,0)}  "
          f"SELL67%={sell_frac_counts.get(0.67,0)}  "
          f"SELL100%={sell_frac_counts.get(1.0,0)}")

    return {
        "total_trades": len(trades),
        "win_rate":     wins / len(trades) if trades else 0,
        "total_return": total_return,
        "final_capital": capital,
        "max_drawdown": max_dd,
    }, equity_curve, trades


def save_plots(result_v8, equity_v8, trades_v8, test_ts):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"RL PPO v8 — BTC/USDT (Fine-tuned from v3)  Return: {result_v8['total_return']*100:.1f}%",
                 fontsize=13, fontweight="bold")

    # Equity curve
    eq_ts  = [x[0] for x in equity_v8]
    eq_val = [x[1] for x in equity_v8]
    axes[0].plot(eq_ts, eq_val, color="#7c3aed", linewidth=1.2)
    axes[0].axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.5)
    axes[0].fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                         where=[v >= INITIAL_CAPITAL for v in eq_val],
                         alpha=0.2, color="green")
    axes[0].fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                         where=[v < INITIAL_CAPITAL for v in eq_val],
                         alpha=0.2, color="red")
    axes[0].set_title(f"Equity Curve\nReturn: {result_v8['total_return']*100:.1f}%  "
                      f"MaxDD: {result_v8['max_drawdown']*100:.1f}%")
    axes[0].set_ylabel("Capital ($)")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=30)
    axes[0].grid(alpha=0.3)

    # PnL per trade
    pnls = [t["pnl_pct"] * t["size"] * 100 for t in trades_v8]
    if pnls:
        colors = ["#22c55e" if p > 0 else "#ef4444" for p in pnls]
        axes[1].bar(range(len(pnls)), pnls, color=colors, alpha=0.7, width=1.0)
        axes[1].axhline(y=0, color="black", linewidth=0.8)
        axes[1].set_title(f"PnL per Trade\nWin Rate: {result_v8['win_rate']*100:.1f}%")
        axes[1].set_xlabel("Trade #")
        axes[1].set_ylabel("PnL (% of capital)")
        axes[1].grid(alpha=0.3, axis="y")

    # Action distribution (sell type)
    sf_labels = ["SELL 33%", "SELL 67%", "SELL ALL"]
    sf_vals   = [
        sum(1 for t in trades_v8 if abs(t.get("sell_frac",1.0) - 0.33) < 0.01),
        sum(1 for t in trades_v8 if abs(t.get("sell_frac",1.0) - 0.67) < 0.01),
        sum(1 for t in trades_v8 if abs(t.get("sell_frac",1.0) - 1.00) < 0.01),
    ]
    axes[2].bar(sf_labels, sf_vals, color=["#f59e0b", "#ef4444", "#7c3aed"], alpha=0.8)
    axes[2].set_title("Exit Type Distribution")
    axes[2].set_ylabel("# Exits")
    axes[2].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {PLOT_PATH}")


if __name__ == "__main__":
    print("=" * 55)
    print("RL PPO v8 — Fine-tune from v3 (extended action space)")
    print("=" * 55)

    train_data, test_data = prepare_data()
    n_feat = train_data["features"].shape[1]

    # ── Load v3 ─────────────────────────────────────────────────────────────
    print(f"\nLoading v3 model: {V3_MODEL_PATH}")
    v3_model = PPO.load(V3_MODEL_PATH)

    # ── Create v8 env & model ────────────────────────────────────────────────
    print("Building v8 training environments...")
    vec_env = DummyVecEnv([make_env_fn(train_data, seed=i) for i in range(N_ENVS)])

    v8_model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate  = 1e-4,       # lower LR for fine-tuning
        n_steps        = 2048,
        batch_size     = 512,
        n_epochs       = 10,
        gamma          = 0.99,
        gae_lambda     = 0.95,
        clip_range     = 0.15,        # tighter clip for fine-tuning
        ent_coef       = 0.005,
        policy_kwargs  = dict(net_arch=[256, 256]),
        verbose        = 0,
        device         = "cpu",       # CPU faster for MLP policy
    )

    # ── Transfer v3 weights ──────────────────────────────────────────────────
    print("\nTransferring v3 weights → v8...")
    v8_model = transfer_v3_weights(v3_model, v8_model)

    # ── Fine-tune ────────────────────────────────────────────────────────────
    print(f"\nFine-tuning for {FINETUNE_STEPS:,} steps...")
    v8_model.learn(
        total_timesteps = FINETUNE_STEPS,
        callback        = ProgressCallback(FINETUNE_STEPS),
        reset_num_timesteps = True,
    )

    v8_model.save(V8_MODEL_PATH)
    print(f"\nSaved: {V8_MODEL_PATH}")

    # ── Backtest ─────────────────────────────────────────────────────────────
    print("\nRunning backtest (2024-07 ~ now)...")
    result, equity_curve, trades = run_backtest(v8_model, test_data, label="Test 2024-07~now")

    save_plots(result, equity_curve, trades, test_data["timestamps"])
    print("\nDone!")
