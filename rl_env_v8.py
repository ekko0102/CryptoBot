"""
BTCTradingEnv v8 — Extended action space
Buy: 5/10/15/20/25/30%  (6 options)
Sell: 33/67/100% of position  (3 options, allows partial exit)
Hold: 1

Total: 10 actions
Position tracking supports partial sells with avg entry price.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rl_env import TOP_FEATURES, BASE_FEE, DELAY_COST, STOP_LOSS, TAKE_PROFIT, MAX_HELD

TOTAL_FEE = BASE_FEE + DELAY_COST

# ── v8 Action Space ──────────────────────────────────────────────────────────
V8_ACTIONS = {
    0:  ("HOLD",      "hold",   0.00),
    1:  ("BUY 5%",    "buy",    0.05),
    2:  ("BUY 10%",   "buy",    0.10),
    3:  ("BUY 15%",   "buy",    0.15),
    4:  ("BUY 20%",   "buy",    0.20),
    5:  ("BUY 25%",   "buy",    0.25),
    6:  ("BUY 30%",   "buy",    0.30),
    7:  ("SELL 33%",  "sell",   0.33),
    8:  ("SELL 67%",  "sell",   0.67),
    9:  ("SELL ALL",  "sell",   1.00),
}
N_ACTIONS = len(V8_ACTIONS)

# Feature size: same as v3 (TOP_FEATURES + RL_EXTRA_FEATURE_COLS minus volume)
# Position state: has_position, position_pnl, steps_held_norm, position_size_norm
N_POS_FEATURES = 4

HOLD_PENALTY        = -0.001
OVERTRADING_PENALTY = -0.02


class BTCTradingEnvV8(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, prices: np.ndarray,
                 start_idx: int = 0, n_features: int = None):
        super().__init__()
        self.features  = features
        self.prices    = prices
        self.start_idx = start_idx
        self.n         = len(features)
        self.n_feat    = features.shape[1] if n_features is None else n_features

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_feat + N_POS_FEATURES,),
            dtype=np.float32
        )

    def _get_obs(self):
        feat = self.features[self.idx].astype(np.float32)
        pos  = np.array([
            float(self.position_size > 0),           # has_position
            float(self.position_pnl),                 # unrealised pnl
            float(self.steps_held / MAX_HELD),        # steps norm
            float(self.position_size / 0.30),         # position size norm (0=none, 1=max 30%)
        ], dtype=np.float32)
        return np.concatenate([feat, pos])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx            = self.start_idx
        self.position_size  = 0.0    # fraction of capital currently deployed
        self.avg_entry_price= 0.0
        self.position_pnl   = 0.0
        self.steps_held     = 0
        self.trades         = []
        return self._get_obs(), {}

    def step(self, action: int):
        price  = self.prices[self.idx]
        reward = 0.0
        info   = V8_ACTIONS[action]
        label, kind, size = info

        in_position = self.position_size > 0

        # ── Update unrealised PnL ─────────────────────────────────────────────
        if in_position:
            self.position_pnl = (price - self.avg_entry_price) / self.avg_entry_price
            self.steps_held  += 1

            # Forced close on stop-loss / take-profit / max-hold
            if (self.position_pnl <= -STOP_LOSS or
                    self.position_pnl >= TAKE_PROFIT or
                    self.steps_held >= MAX_HELD):
                action = 9   # force SELL ALL
                kind   = "sell"
                size   = 1.00

        # ── Execute action ────────────────────────────────────────────────────
        if kind == "buy":
            if in_position:
                reward = OVERTRADING_PENALTY   # can't add to position
            else:
                self.position_size   = size
                self.avg_entry_price = price * (1 + TOTAL_FEE)
                self.steps_held      = 0
                self.position_pnl    = 0.0

        elif kind == "sell":
            if in_position:
                sell_fraction = size          # fraction of position to close
                exit_price    = price * (1 - TOTAL_FEE)
                pnl_pct       = (exit_price - self.avg_entry_price) / self.avg_entry_price
                closed_size   = self.position_size * sell_fraction

                reward = pnl_pct * closed_size * 100

                self.trades.append({
                    "pnl_pct":      pnl_pct,
                    "size":         closed_size,
                    "sell_frac":    sell_fraction,
                    "win":          pnl_pct > 0,
                })

                self.position_size = self.position_size * (1 - sell_fraction)
                if self.position_size < 1e-4:
                    # fully closed
                    self.position_size   = 0.0
                    self.avg_entry_price = 0.0
                    self.position_pnl    = 0.0
                    self.steps_held      = 0
            # Sell when not in position → no-op

        else:  # HOLD
            in_pos = self.position_size > 0
            if not in_pos:
                reward = HOLD_PENALTY
            else:
                reward = self.position_pnl * self.position_size * 0.1

        # Advance
        self.idx += 1
        done = self.idx >= self.n - 1

        # Force close remaining position at end of episode
        if done and self.position_size > 0:
            price      = self.prices[self.idx]
            exit_price = price * (1 - TOTAL_FEE)
            pnl_pct    = (exit_price - self.avg_entry_price) / self.avg_entry_price
            reward    += pnl_pct * self.position_size * 100
            self.trades.append({
                "pnl_pct":   pnl_pct,
                "size":      self.position_size,
                "sell_frac": 1.0,
                "win":       pnl_pct > 0,
            })
            self.position_size = 0.0

        return self._get_obs(), reward, done, False, {}

    def get_stats(self):
        if not self.trades:
            return {"total_trades": 0, "win_rate": 0.0, "total_return": 0.0}
        wins = sum(1 for t in self.trades if t["win"])
        total_return = sum(t["pnl_pct"] * t["size"] for t in self.trades)
        return {
            "total_trades": len(self.trades),
            "win_rate":     wins / len(self.trades),
            "total_return": total_return,
        }
