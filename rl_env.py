"""
BTC Trading Gym Environment v2 — improved reward shaping and variable position sizing.
State includes XGBoost top features + XGB confidence + LSTM predictions + position info.
"""
import numpy as np
import pickle
import torch
import gymnasium as gym
from gymnasium import spaces

from ml_features import add_features, FEATURE_COLS, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START

# Top-15 XGBoost features + all extended RL features (no AI predictions)
TOP_FEATURES = [
    "bb_pos", "rsi_21", "halving_cos", "halving_sin", "month_cos",
    "halving_days", "halving_cycle_pos", "price_vs_sma200", "dayofweek",
    "sma_ratio_50_200", "month_sin", "atr_norm", "macd_norm",
    "sma_ratio_21_50", "rsi_14",
]

# v6_5m: Top-15 + Fibonacci + Vegas + MTF + Volume (all features)
RL_FEATURES = TOP_FEATURES + RL_EXTRA_FEATURE_COLS

# Position features: [has_position, position_pnl_pct, steps_held_norm]
N_POS_FEATURES = 3
STATE_SIZE = len(RL_FEATURES) + N_POS_FEATURES

BASE_FEE      = 0.001    # 0.1% exchange maker fee (same as v3)
DELAY_COST    = 0.0001  # 500ms execution delay ~0.01% price impact
STOP_LOSS     = 0.03    # 3%
TAKE_PROFIT   = 0.06    # 6%
MAX_HELD      = 72      # max candles in position

# Position size per action
ACTION_SIZES = {0: 0.0, 1: 0.10, 2: 0.20, 3: 0.30, 4: 0.0}
# 0=Hold, 1=Buy10%, 2=Buy20%, 3=Buy30%, 4=Sell

HOLD_PENALTY   = -0.001   # tiny per-step penalty for doing nothing in cash
OVERTRADING_PENALTY = -0.02  # penalty for buying when already in position


class BTCTradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, prices: np.ndarray, start_idx: int = 0):
        """
        features  : (n, 38) RL feature set, scaled
        prices    : (n,) close prices
        start_idx : where this episode starts in the array
        """
        super().__init__()
        self.features  = features
        self.prices    = prices
        self.start_idx = start_idx
        self.n         = len(features)

        # Actions: 0=Hold, 1=Buy10%, 2=Buy20%, 3=Buy30%, 4=Sell
        self.action_space      = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(STATE_SIZE,), dtype=np.float32
        )

    def _get_obs(self):
        feat = self.features[self.idx].astype(np.float32)
        pos  = np.array([
            float(self.in_position),
            float(self.position_pnl),
            float(self.steps_held / MAX_HELD),
        ], dtype=np.float32)
        return np.concatenate([feat, pos])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx          = self.start_idx
        self.in_position  = False
        self.entry_price  = 0.0
        self.position_pnl = 0.0
        self.steps_held   = 0
        self.position_size = 0.0  # fraction of capital in this trade
        self.trades       = []
        return self._get_obs(), {}

    def step(self, action):
        price  = self.prices[self.idx]
        reward = 0.0

        # ── Update unrealised PnL ────────────────────────────────────────────
        if self.in_position:
            self.position_pnl = (price - self.entry_price) / self.entry_price
            self.steps_held  += 1

            # Forced close: stop loss / take profit / max hold
            if (self.position_pnl <= -STOP_LOSS or
                    self.position_pnl >= TAKE_PROFIT or
                    self.steps_held >= MAX_HELD):
                action = 4  # force sell

        # ── Execute action ───────────────────────────────────────────────────
        # Fixed fee = exchange fee + 500ms execution delay cost
        # (slippage_est in features lets agent LEARN to avoid thin markets,
        #  but actual execution cost uses a realistic fixed estimate)
        total_fee = BASE_FEE + DELAY_COST

        if action in (1, 2, 3):  # BUY
            if self.in_position:
                reward = OVERTRADING_PENALTY   # punish buying while already in
            else:
                self.in_position   = True
                self.entry_price   = price * (1 + total_fee)
                self.position_size = ACTION_SIZES[action]
                self.steps_held    = 0
                self.position_pnl  = 0.0

        elif action == 4:  # SELL
            if self.in_position:
                exit_price = price * (1 - total_fee)
                pnl_pct    = (exit_price - self.entry_price) / self.entry_price
                # Reward proportional to position size: bigger bet → bigger win/loss
                reward = pnl_pct * self.position_size * 100
                self.trades.append({
                    "pnl_pct": pnl_pct,
                    "size": self.position_size,
                    "win": pnl_pct > 0,
                })
                self.in_position  = False
                self.position_pnl = 0.0
                self.steps_held   = 0
                self.entry_price  = 0.0
                self.position_size = 0.0
            # Selling when not in position = no-op (no reward/penalty)

        else:  # HOLD (action == 0)
            if not self.in_position:
                reward = HOLD_PENALTY   # discourage doing nothing in cash
            # If in position and holding: reward tiny unrealised pnl signal
            elif self.in_position:
                reward = self.position_pnl * self.position_size * 0.1

        # Advance
        self.idx += 1
        done = self.idx >= self.n - 1

        # Force close at end of episode
        if done and self.in_position:
            price  = self.prices[self.idx]
            exit_price = price * (1 - total_fee)
            pnl_pct    = (exit_price - self.entry_price) / self.entry_price
            reward += pnl_pct * self.position_size * 100
            self.trades.append({
                "pnl_pct": pnl_pct,
                "size": self.position_size,
                "win": pnl_pct > 0,
            })
            self.in_position = False

        return self._get_obs(), reward, done, False, {}

    def get_stats(self):
        if not self.trades:
            return {"total_trades": 0, "win_rate": 0.0, "total_return": 0.0}
        wins = sum(1 for t in self.trades if t["win"])
        # Approximate total return (additive PnL, each trade on 100 capital)
        total_return = sum(t["pnl_pct"] * t["size"] for t in self.trades)
        return {
            "total_trades": len(self.trades),
            "win_rate": wins / len(self.trades),
            "total_return": total_return,
        }


def build_env_data(df_full):
    """
    Returns train_data and test_data dicts with keys:
      features (n, 38), prices (n,)
    Uses extended features: Top-15 XGBoost + Fibonacci + Vegas Tunnel + Multi-TF
    """
    from sklearn.preprocessing import StandardScaler

    # Add all features (extended=True for Fibonacci + Vegas + MTF)
    df = add_features(df_full.copy(), extended=True)
    df = df.dropna(subset=RL_FEATURES)

    prices = df["close"].values
    X_all  = df[RL_FEATURES].values

    # Scale using only train data
    train_mask = df.index < VALIDATION_START
    test_mask  = df.index >= VALIDATION_START

    scaler = StandardScaler()
    scaler.fit(X_all[train_mask])
    X_scaled = scaler.transform(X_all)

    train_data = {
        "features": X_scaled[train_mask],
        "prices":   prices[train_mask],
    }
    test_data = {
        "features": X_scaled[test_mask],
        "prices":   prices[test_mask],
    }
    print(f"RL feature set: {len(RL_FEATURES)} features "
          f"(15 XGB + {len(RL_EXTRA_FEATURE_COLS)} extended)")
    return train_data, test_data
