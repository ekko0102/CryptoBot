"""
BTCTradingEnv v12 — Position pyramiding (adding to existing positions)
Based on v10 reward structure. Key difference from v10:
  - BUY when in position: ADD to existing position (weighted avg entry price update)
  - Max total position: 40%
  - If already at 40%: overtrading penalty
  - If buy would partially fill (current + buy > 40%): cap at 40%
  - steps_held continues from first entry (not reset on add)
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rl_env import BASE_FEE, DELAY_COST, STOP_LOSS, TAKE_PROFIT, MAX_HELD

TOTAL_FEE = BASE_FEE + DELAY_COST
MAX_POSITION = 0.40

# Same 20-action space as v9/v10/v11
V12_ACTIONS = {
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
N_ACTIONS      = len(V12_ACTIONS)
N_POS_FEATURES = 4

HOLD_PENALTY        = -0.001
OVERTRADING_PENALTY = -0.02   # when already at max position and tries to buy
VOL_SCALE           = 5.0
LOSS_MULTIPLIER     = 1.5


class BTCTradingEnvV12(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, prices: np.ndarray,
                 volatility: np.ndarray, start_idx: int = 0):
        super().__init__()
        self.features   = features
        self.prices     = prices
        self.volatility = volatility
        self.start_idx  = start_idx
        self.n          = len(features)
        self.n_feat     = features.shape[1]

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_feat + N_POS_FEATURES,),
            dtype=np.float32,
        )

    def _get_obs(self):
        feat = self.features[self.idx].astype(np.float32)
        pos  = np.array([
            float(self.position_size > 0),
            float(self.position_pnl),
            float(self.steps_held / MAX_HELD),
            float(self.position_size / MAX_POSITION),  # how full the position is (0~1)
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
        vol    = float(self.volatility[self.idx])
        reward = 0.0
        label, kind, size = V12_ACTIONS[action]

        in_position = self.position_size > 0

        # Update PnL and check forced close
        if in_position:
            self.position_pnl = (price - self.avg_entry_price) / self.avg_entry_price
            self.steps_held  += 1
            if (self.position_pnl <= -STOP_LOSS or
                    self.position_pnl >= TAKE_PROFIT or
                    self.steps_held >= MAX_HELD):
                action = 19
                label, kind, size = V12_ACTIONS[19]

        if kind == "buy":
            space_left = MAX_POSITION - self.position_size
            if space_left < 1e-4:
                # Already at max position
                reward = OVERTRADING_PENALTY
            else:
                actual_add = min(size, space_left)
                entry_price_with_fee = price * (1 + TOTAL_FEE)

                # Update weighted average entry price
                if self.position_size > 0:
                    total = self.position_size + actual_add
                    self.avg_entry_price = (
                        self.avg_entry_price * self.position_size +
                        entry_price_with_fee * actual_add
                    ) / total
                else:
                    # First entry
                    self.avg_entry_price = entry_price_with_fee
                    self.steps_held      = 0
                    self.position_pnl    = 0.0

                self.position_size += actual_add

                # Risk-aware entry penalty based on amount added
                entry_penalty = (actual_add ** 2) * vol * VOL_SCALE
                reward = -entry_penalty

        elif kind == "sell":
            if in_position:
                exit_price  = price * (1 - TOTAL_FEE)
                pnl_pct     = (exit_price - self.avg_entry_price) / self.avg_entry_price
                closed_size = self.position_size * size

                if pnl_pct >= 0:
                    reward = pnl_pct * closed_size * 100
                else:
                    reward = pnl_pct * closed_size * 100 * LOSS_MULTIPLIER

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
            mult = 1.0 if pnl_pct >= 0 else LOSS_MULTIPLIER
            reward += pnl_pct * self.position_size * 100 * mult
            self.trades.append({
                "pnl_pct":   pnl_pct,
                "size":      self.position_size,
                "sell_frac": 1.0,
                "win":       pnl_pct > 0,
            })
            self.position_size = 0.0

        return self._get_obs(), reward, done, False, {}
