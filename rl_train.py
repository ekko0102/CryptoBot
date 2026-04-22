"""
Phase 3 v2: RL PPO Agent — improved environment with:
- Variable position sizing (10/20/30%)
- Reward proportional to position size
- Random start episodes (run to end of dataset)
- XGBoost confidence + LSTM predictions as features
- 2M timesteps
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from rl_env import BTCTradingEnv, build_env_data
from config import INITIAL_CAPITAL, TRADE_SIZE_PCT

PLOT_DIR        = "logs"
MODEL_PATH      = "data/rl_ppo_v6_15m_model.zip"
TOTAL_TIMESTEPS = 15_000_000
N_ENVS          = 4   # parallel environments with different random starts


class ProgressCallback(BaseCallback):
    def __init__(self, check_every=100_000):
        super().__init__()
        self.check_every = check_every
        self.last_check  = 0

    def _on_step(self):
        if self.num_timesteps - self.last_check >= self.check_every:
            self.last_check = self.num_timesteps
            pct = self.num_timesteps / TOTAL_TIMESTEPS * 100
            print(f"  [{self.num_timesteps:>9,} / {TOTAL_TIMESTEPS:,}  ({pct:.0f}%)]")
        return True


def make_env_fn(data, seed=0):
    """Create env factory with random start position."""
    def _init():
        n = len(data["features"])
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, n // 2))
        return BTCTradingEnv(
            features  = data["features"],
            prices    = data["prices"],
            start_idx = start,
        )
    return _init


def run_backtest(model, data, label="Test"):
    """Deterministic evaluation on full dataset (start=0)."""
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

    print(f"\n=== RL PPO v2 - {label} ===")
    print(f"Total trades  : {stats['total_trades']}")
    print(f"Win rate      : {stats['win_rate']:.1%}")
    print(f"Total return  : {total_return:.1%}")
    print(f"Final capital : ${capital:.2f}")
    print(f"Sharpe        : {sharpe:.2f}")
    print(f"Max drawdown  : {max_dd:.1%}")

    # Action distribution
    actions_taken = [t.get("action", 0) for t in trades]
    buy_sizes = [t["size"] for t in trades]
    if buy_sizes:
        avg_size = np.mean(buy_sizes)
        print(f"Avg position  : {avg_size:.1%}")

    return {
        "strategy": "RL PPO v2",
        "total_trades": stats["total_trades"],
        "win_rate": round(stats["win_rate"], 4),
        "total_return": round(total_return, 4),
        "final_capital": round(capital, 2),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
    }, trades


def save_plots(test_result, test_trades):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("RL PPO v2 — BTC/USDT Trading", fontsize=14, fontweight="bold")

    # Equity curve
    capital = INITIAL_CAPITAL
    equity  = [capital]
    for t in test_trades:
        capital += capital * t["size"] * t["pnl_pct"]
        equity.append(capital)
    axes[0].plot(equity, color="#7c3aed", linewidth=1.2)
    axes[0].axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.5)
    axes[0].fill_between(range(len(equity)), INITIAL_CAPITAL, equity,
                         where=[e >= INITIAL_CAPITAL for e in equity],
                         alpha=0.2, color="green")
    axes[0].fill_between(range(len(equity)), INITIAL_CAPITAL, equity,
                         where=[e < INITIAL_CAPITAL for e in equity],
                         alpha=0.2, color="red")
    axes[0].set_title(f"Equity Curve (Test)\nReturn: {test_result['total_return']*100:.1f}%")
    axes[0].set_xlabel("Trade #")
    axes[0].set_ylabel("Capital ($)")
    axes[0].grid(alpha=0.3)

    # PnL per trade
    pnls = [t["pnl_pct"] * t["size"] * 100 for t in test_trades]
    if pnls:
        colors = ["#22c55e" if p > 0 else "#ef4444" for p in pnls]
        axes[1].bar(range(len(pnls)), pnls, color=colors, alpha=0.7, width=1.0)
        axes[1].axhline(y=0, color="black", linewidth=0.8)
        axes[1].set_title(f"PnL per Trade\nWin: {test_result['win_rate']*100:.1f}%")
        axes[1].set_xlabel("Trade #")
        axes[1].set_ylabel("PnL (% of capital)")
        axes[1].grid(alpha=0.3, axis="y")

    # Position size distribution
    sizes = [t["size"] * 100 for t in test_trades]
    if sizes:
        size_labels = ["10%", "20%", "30%"]
        size_counts = [sizes.count(10), sizes.count(20), sizes.count(30)]
        axes[2].bar(size_labels, size_counts, color=["#a78bfa", "#7c3aed", "#5b21b6"], alpha=0.8)
        axes[2].set_title("Position Size Distribution")
        axes[2].set_xlabel("Position Size")
        axes[2].set_ylabel("# Trades")
        axes[2].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "rl_v2_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {path}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\nBuilding environments (Fibonacci + Vegas Tunnel + Multi-TF features)...")
    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)

    train_data, test_data = build_env_data(df_full)
    print(f"Train: {len(train_data['prices']):,} | Test: {len(test_data['prices']):,}")
    print(f"State size: {train_data['features'].shape[1] + 6} features")

    # ── Vectorised envs with different random starts ─────────────────────────
    env_fns = [make_env_fn(train_data, seed=i) for i in range(N_ENVS)]
    vec_env = DummyVecEnv(env_fns)

    # ── PPO Agent ─────────────────────────────────────────────────────────────
    model = PPO(
        policy        = "MlpPolicy",
        env           = vec_env,
        learning_rate = 3e-4,
        n_steps       = 2048,
        batch_size    = 128,
        n_epochs      = 10,
        gamma         = 0.99,
        gae_lambda    = 0.95,
        clip_range    = 0.2,
        ent_coef      = 0.005,
        vf_coef       = 0.5,
        max_grad_norm = 0.5,
        policy_kwargs = dict(net_arch=[256, 256, 128]),
        verbose       = 0,
        device        = "cuda" if torch.cuda.is_available() else "cpu",
    )

    print(f"\nTraining PPO v2 for {TOTAL_TIMESTEPS:,} timesteps | {N_ENVS} parallel envs...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=ProgressCallback())
    model.save(MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\nEvaluating on train set...")
    train_result, train_trades = run_backtest(model, train_data, "Train")

    print("\nEvaluating on test set (unseen)...")
    test_result, test_trades = run_backtest(model, test_data, "Test")

    save_plots(test_result, test_trades)

    print("\n" + "="*58)
    print("COMPARISON (test set):")
    print("="*58)
    print(f"{'Model':<18} {'Return':>8} {'Win Rate':>9} {'Sharpe':>8}")
    print("-"*58)
    print(f"{'XGBoost ML':<18} {'~+6.8%':>8} {'54.5%':>9} {'-':>8}")
    print(f"{'LSTM Regressor':<18} {'-':>8} {'59.5%':>9} {'-':>8}")
    print(f"{'RL PPO v1':<18} {'-45.4%':>8} {'38.5%':>9} {'-2.60':>8}")
    print(f"{'RL PPO v3':<18} {'595.4%':>8} {'66.8%':>9} {'6.08':>8}")
    print(f"{'RL PPO v5':<18} {'361.5%':>8} {'56.0%':>9} {'4.14':>8}")
    print(f"{'RL PPO v6(v3+vol)':<18} {'464.3%':>8} {'63.0%':>9} {'5.23':>8}")
    print(f"{'RL PPO v7(v6-fib)':<18} {'364.3%':>8} {'56.6%':>9} {'4.42':>8}")
    print(f"{'RL PPO v3 5M':<18} {'547.1%':>8} {'64.7%':>9} {'5.62':>8}")
    print(f"{'RL PPO v6 5M':<18} {'490.7%':>8} {'65.1%':>9} {'5.70':>8}")
    print(f"{'RL PPO v6 10M':<18} {'549.7%':>8} {'62.2%':>9} {'5.27':>8}")
    print(f"{'RL PPO v6 15M':<18} {test_result['total_return']*100:>7.1f}% "
          f"{test_result['win_rate']*100:>8.1f}% {test_result['sharpe']:>8.2f}")
    print("="*58)
    print("\nDone!")
