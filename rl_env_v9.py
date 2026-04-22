"""
BTCTradingEnv v9 — Further extended action space
Buy: 2.5/5/7.5/10/12.5/15/17.5/20/22.5/25/27.5/30/32.5/35/37.5/40%  (16 options)
Sell: 33/67/100% of position  (3 options)
Hold: 1

Total: 20 actions
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rl_env import BASE_FEE, DELAY_COST, STOP_LOSS, TAKE_PROFIT, MAX_HELD

TOTAL_FEE = BASE_FEE + DELAY_COST

# ── v9 Action Space ──────────────────────────────────────────────────────────
V9_ACTIONS = {
    0:  ("HOLD",        "hold",  0.000),
    1:  ("BUY 2.5%",   "buy",   0.025),
    2:  ("BUY 5%",     "buy",   0.05),
    3:  ("BUY 7.5%",   "buy",   0.075),
    4:  ("BUY 10%",    "buy",   0.10),
    5:  ("BUY 12.5%",  "buy",   0.125),
    6:  ("BUY 15%",    "buy",   0.15),
    7:  ("BUY 17.5%",  "buy",   0.175),
    8:  ("BUY 20%",    "buy",   0.20),
    9:  ("BUY 22.5%",  "buy",   0.225),
    10: ("BUY 25%",    "buy",   0.25),
    11: ("BUY 27.5%",  "buy",   0.275),
    12: ("BUY 30%",    "buy",   0.30),
    13: ("BUY 32.5%",  "buy",   0.325),
    14: ("BUY 35%",    "buy",   0.35),
    15: ("BUY 37.5%",  "buy",   0.375),
    16: ("BUY 40%",    "buy",   0.40),
    17: ("SELL 33%",   "sell",  0.33),
    18: ("SELL 67%",   "sell",  0.67),
    19: ("SELL ALL",   "sell",  1.00),
}
N_ACTIONS = len(V9_ACTIONS)

N_POS_FEATURES  = 4
HOLD_PENALTY    = -0.001
OVERTRADING_PENALTY = -0.02


class BTCTradingEnvV9(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, prices: np.ndarray,
                 start_idx: int = 0):
        super().__init__()
        self.features  = features
        self.prices    = prices
        self.start_idx = start_idx
        self.n         = len(features)
        self.n_feat    = features.shape[1]

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_feat + N_POS_FEATURES,),
            dtype=np.float32
        )

    def _get_obs(self):
        feat = self.features[self.idx].astype(np.float32)
        pos  = np.array([
            float(self.position_size > 0),
            float(self.position_pnl),
            float(self.steps_held / MAX_HELD),
            float(self.position_size / 0.40),   # norm by new max 40%
        ], dtype=np.float32)
        return np.concatenate([feat, pos])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx             = self.start_idx
        self.position_size   = 0.0
        self.avg_entry_price = 0.0
        self.position_pnl    = 0.0
        self.steps_held      = 0
        self.trades          = []
        return self._get_obs(), {}

    def step(self, action: int):
        price  = self.prices[self.idx]
        reward = 0.0
        label, kind, size = V9_ACTIONS[action]

        in_position = self.position_size > 0

        if in_position:
            self.position_pnl = (price - self.avg_entry_price) / self.avg_entry_price
            self.steps_held  += 1
            if (self.position_pnl <= -STOP_LOSS or
                    self.position_pnl >= TAKE_PROFIT or
                    self.steps_held >= MAX_HELD):
                action = 19   # force SELL ALL
                kind   = "sell"
                size   = 1.00

        if kind == "buy":
            if in_position:
                reward = OVERTRADING_PENALTY
            else:
                self.position_size   = size
                self.avg_entry_price = price * (1 + TOTAL_FEE)
                self.steps_held      = 0
                self.position_pnl    = 0.0

        elif kind == "sell":
            if in_position:
                exit_price  = price * (1 - TOTAL_FEE)
                pnl_pct     = (exit_price - self.avg_entry_price) / self.avg_entry_price
                closed_size = self.position_size * size
                reward      = pnl_pct * closed_size * 100
                self.trades.append({
                    "pnl_pct":   pnl_pct,
                    "size":      closed_size,
                    "sell_frac": size,
                    "win":       pnl_pct > 0,
                })
                self.position_size = self.position_size * (1 - size)
                if self.position_size < 1e-4:
                    self.position_size   = 0.0
                    self.avg_entry_price = 0.0
                    self.position_pnl    = 0.0
                    self.steps_held      = 0

        else:  # HOLD
            if not in_position:
                reward = HOLD_PENALTY
            else:
                reward = self.position_pnl * self.position_size * 0.1

        self.idx += 1
        done = self.idx >= self.n - 1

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
