"""
RL PPO v11 — Fine-tune from v10 on 30-minute candles
Same risk-aware reward as v10, MAX_HELD=144 (72h wall-clock).
Records training reward progression and plots training curve + backtest.
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from collections import deque

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import TOP_FEATURES, STOP_LOSS, TAKE_PROFIT

# v11 uses same split as all other models
V11_VALIDATION_START = "2024-07-01"
from rl_env_v11 import BTCTradingEnvV11, N_ACTIONS, V11_ACTIONS, TOTAL_FEE, MAX_HELD
from config import INITIAL_CAPITAL

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]

V10_MODEL_PATH = "data/rl_ppo_v10_model.zip"
V11_MODEL_PATH = "data/rl_ppo_v11_model.zip"
PLOT_PATH      = "logs/rl_v11_results.png"
FINETUNE_STEPS = 2_000_000
N_ENVS         = 4
CHECK_INTERVAL = 50_000   # record reward every N steps


def compute_volatility(prices: np.ndarray, window: int = 48) -> np.ndarray:
    """Rolling 48-candle (24h on 30m) return std, normalized to [0,1]."""
    returns = pd.Series(prices).pct_change().fillna(0)
    rolling_vol = returns.rolling(window, min_periods=3).std().fillna(returns.std())
    p95 = rolling_vol.quantile(0.95)
    return np.clip(rolling_vol.values / (p95 + 1e-10), 0.0, 1.0).astype(np.float32)


# ── Callbacks ────────────────────────────────────────────────────────────────
class TrainingTracker(BaseCallback):
    """Records mean episode reward every CHECK_INTERVAL steps for plotting."""
    def __init__(self, total, check_interval=50_000):
        super().__init__()
        self.total          = total
        self.check_interval = check_interval
        self.last_check     = 0
        self.history        = []  # list of (timestep, mean_ep_reward)

    def _on_step(self):
        if self.num_timesteps - self.last_check >= self.check_interval:
            self.last_check = self.num_timesteps
            pct = self.num_timesteps / self.total * 100
            # Read mean episode reward from ep_info_buffer (requires Monitor wrapper)
            if len(self.model.ep_info_buffer) > 0:
                mean_rew = np.mean([ep["r"] for ep in self.model.ep_info_buffer])
                self.history.append((self.num_timesteps, float(mean_rew)))
                print(f"  [{self.num_timesteps:>8,} / {self.total:,}  ({pct:.0f}%)]  "
                      f"ep_rew_mean: {mean_rew:.4f}")
            else:
                print(f"  [{self.num_timesteps:>8,} / {self.total:,}  ({pct:.0f}%)]")
        return True


# ── Data ─────────────────────────────────────────────────────────────────────
def prepare_data():
    data_path = "data/BTC_USDT_30m.pkl"
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"{data_path} not found. Run fetch_30m_data.py first."
        )
    with open(data_path, "rb") as f:
        df_full = pickle.load(f)

    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)

    X_all      = df[V3_FEATURES].values
    prices     = df["close"].values
    timestamps = df.index

    # v11 uses its own split (30m data only goes back ~1 year)
    train_mask = df.index < V11_VALIDATION_START
    test_mask  = df.index >= V11_VALIDATION_START

    scaler = StandardScaler()
    scaler.fit(X_all[train_mask])
    X_scaled = scaler.transform(X_all)

    # 24h volatility window = 48 candles on 30m
    vol_all = compute_volatility(prices, window=48)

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

    print(f"Train: {train_mask.sum():,} candles | Test: {test_mask.sum():,} candles")
    print(f"Date range: {timestamps[0]} ~ {timestamps[-1]}")
    return train_data, test_data, scaler


def make_env_fn(data, seed=0):
    def _init():
        n     = len(data["features"])
        rng   = np.random.default_rng(seed)
        start = int(rng.integers(0, n // 2))
        env   = BTCTradingEnvV11(
            features   = data["features"],
            prices     = data["prices"],
            volatility = data["volatility"],
            start_idx  = start,
        )
        return Monitor(env)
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
    print(f"Transferred {transferred} tensors from v10  (skipped {skipped})")
    return dst_model


# ── Backtest ─────────────────────────────────────────────────────────────────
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
        price  = price_test[i]
        ts     = ts_test[i]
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

        if in_pos and (position_pnl <= -STOP_LOSS or
                       position_pnl >= TAKE_PROFIT or
                       steps_held >= MAX_HELD):
            action = 19

        label, kind, size = V11_ACTIONS[action]

        if kind == "buy" and not in_pos:
            position_size = size
            avg_entry     = price * (1 + TOTAL_FEE)
            steps_held    = 0
            position_pnl  = 0.0
            entry_ts      = ts

        elif kind == "sell" and in_pos:
            exit_price = price * (1 - TOTAL_FEE)
            pnl_pct    = (exit_price - avg_entry) / avg_entry
            closed     = position_size * size
            hold_h     = (ts - entry_ts).total_seconds() / 3600 if entry_ts else 0
            pnl_usd    = capital * closed * pnl_pct
            capital   += pnl_usd
            trades.append({
                "exit_ts":    ts, "entry_ts": entry_ts,
                "hold_hours": round(hold_h, 1),
                "pnl_pct":    pnl_pct, "size": closed,
                "sell_frac":  size, "win": pnl_pct > 0,
                "capital":    capital,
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

    print(f"\n=== v11 Backtest (2024-07 ~ now, 30m candles) ===")
    print(f"Total trades : {len(trades)}")
    print(f"Win rate     : {wins/len(trades):.1%}" if trades else "n/a")
    print(f"Total return : {total_ret:.1%}")
    print(f"Final capital: ${capital:.2f}")
    print(f"Max drawdown : {max_dd:.1%}")

    return {"total_trades": len(trades), "win_rate": wins/len(trades) if trades else 0,
            "total_return": total_ret, "final_capital": capital,
            "max_drawdown": max_dd}, equity_curve, trades


# ── Plot ─────────────────────────────────────────────────────────────────────
def save_plots(result, equity_curve, trades, test_data, training_history):
    eq_ts  = [x[0] for x in equity_curve]
    eq_val = [x[1] for x in equity_curve]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f"RL PPO v11 (30m candles, fine-tuned from v10)  "
        f"Return: {result['total_return']*100:.1f}%  WR: {result['win_rate']*100:.1f}%",
        fontsize=13, fontweight="bold"
    )

    # 1. Backtest equity curve
    ax = axes[0, 0]
    ax.plot(eq_ts, eq_val, color="#7c3aed", linewidth=1.2)
    ax.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.5)
    ax.fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                    where=[v >= INITIAL_CAPITAL for v in eq_val], alpha=0.2, color="green")
    ax.fill_between(eq_ts, INITIAL_CAPITAL, eq_val,
                    where=[v < INITIAL_CAPITAL for v in eq_val], alpha=0.2, color="red")
    ax.set_title(f"Backtest Equity Curve  MaxDD: {result['max_drawdown']*100:.1f}%")
    ax.set_ylabel("Capital ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    ax.grid(alpha=0.3)

    # 2. Training reward curve
    ax = axes[0, 1]
    if training_history:
        steps = [x[0] for x in training_history]
        rewards = [x[1] for x in training_history]
        ax.plot(steps, rewards, color="#e84142", linewidth=1.3)
        ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
        ax.set_title("Training Reward Curve (mean episode reward)")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Mean Episode Reward")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No training history", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Training Reward Curve")

    # 3. Buy size distribution
    ax = axes[1, 0]
    tdf = pd.DataFrame(trades)
    if len(tdf):
        orig_size = (tdf["size"] / tdf["sell_frac"] * 100).round(1)
        sc = orig_size.value_counts().sort_index()
        ax.bar([f"{s:.1f}%" for s in sc.index], sc.values, color="#7c3aed", alpha=0.8)
        ax.set_title("Buy Size Distribution (v11)")
        ax.set_xlabel("Position Size")
        ax.set_ylabel("# Trades")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3, axis="y")

    # 4. Rolling 30-day win rate (computed at each 30m candle)
    ax = axes[1, 1]
    if len(tdf):
        ts_all = test_data["timestamps"]
        tdf2   = tdf.set_index("exit_ts").sort_index()
        tdf2["win_int"] = tdf2["win"].astype(int)
        window  = pd.Timedelta(days=30)
        wr_vals = []
        # Sample every 2h (4 candles) to reduce compute
        sample_ts = ts_all[::4]
        for ts in sample_ts:
            mask = (tdf2.index > ts - window) & (tdf2.index <= ts)
            sub  = tdf2.loc[mask]
            wr_vals.append(sub["win_int"].mean() * 100 if len(sub) >= 3 else np.nan)
        ax.plot(sample_ts, wr_vals, color="#e84142", linewidth=1.0)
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

    # Also save training history as CSV
    if training_history:
        hist_df = pd.DataFrame(training_history, columns=["timestep", "mean_ep_reward"])
        hist_df.to_csv("logs/rl_v11_training_history.csv", index=False)
        print("Saved: logs/rl_v11_training_history.csv")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("RL PPO v11 — 30m candles, fine-tune from v10")
    print("=" * 55)

    train_data, test_data, scaler = prepare_data()

    # Save scaler for live trader
    import pickle as pkl
    with open("data/rl_v11_scaler.pkl", "wb") as f:
        pkl.dump(scaler, f)
    print("Saved: data/rl_v11_scaler.pkl")

    print(f"\nLoading v10: {V10_MODEL_PATH}")
    v10_model = PPO.load(V10_MODEL_PATH)

    print("Building v11 environments...")
    vec_env = DummyVecEnv([make_env_fn(train_data, seed=i) for i in range(N_ENVS)])

    v11_model = PPO(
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

    print("\nTransferring v10 weights → v11...")
    v11_model = transfer_weights(v10_model, v11_model)

    tracker = TrainingTracker(FINETUNE_STEPS, check_interval=CHECK_INTERVAL)

    print(f"\nFine-tuning for {FINETUNE_STEPS:,} steps...")
    v11_model.learn(
        total_timesteps     = FINETUNE_STEPS,
        callback            = tracker,
        reset_num_timesteps = True,
    )

    v11_model.save(V11_MODEL_PATH)
    print(f"Saved: {V11_MODEL_PATH}")
    print(f"Training reward history: {len(tracker.history)} checkpoints recorded")

    print("\nRunning backtest...")
    result, equity_curve, trades = run_backtest(v11_model, test_data)

    save_plots(result, equity_curve, trades, test_data, tracker.history)
    print("\nDone!")
