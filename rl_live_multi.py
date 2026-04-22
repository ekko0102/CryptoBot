"""
RL Multi-Model Paper Trader
Runs v3 / v8 / v9 / v10 / v12 simultaneously (1h loop).
Every hour: fetches latest BTC candle → each model decides → sends one consolidated Discord report.
"""
import os
import json
import time
import pickle
import logging
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from sklearn.preprocessing import StandardScaler

from stable_baselines3 import PPO

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import TOP_FEATURES
from rl_env_v8 import V8_ACTIONS
from rl_env_v9 import V9_ACTIONS
from rl_env_v10 import V10_ACTIONS
from rl_env_v12 import V12_ACTIONS, MAX_POSITION as V12_MAX_POS
from config import INITIAL_CAPITAL
from exchange import get_exchange, fetch_ohlcv_df

TW_TZ = timezone(timedelta(hours=8))
def tw_now(): return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M")

# ── Config ───────────────────────────────────────────────────────────────────
SYMBOL       = "BTC/USDT"
LOOP_SECONDS = 3600
PAPER_CAPITAL= 100.0

_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]

BASE_FEE    = 0.001
DELAY_COST  = 0.0001
TOTAL_FEE   = BASE_FEE + DELAY_COST
STOP_LOSS   = 0.03
TAKE_PROFIT = 0.06
MAX_HELD_1H = 72

DISCORD_TOKEN   = open(os.path.expanduser("~/.claude/channels/discord/.env")).read().strip().split("=", 1)[1]
DISCORD_CHANNEL = "1487841686792175651"

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/rl_multi_trader.log"), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# ── Discord ───────────────────────────────────────────────────────────────────
def discord_notify(msg: str):
    try:
        requests.post(
            f"https://discord.com/api/v10/channels/{DISCORD_CHANNEL}/messages",
            headers={"Authorization": f"Bot {DISCORD_TOKEN}", "Content-Type": "application/json"},
            json={"content": msg}, timeout=10,
        )
    except Exception as e:
        log.warning(f"Discord notify failed: {e}")

# ── Scaler ────────────────────────────────────────────────────────────────────
def build_scaler(df_hist: pd.DataFrame) -> StandardScaler:
    scaler_path = "data/rl_v3_scaler.pkl"
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            return pickle.load(f)
    df = add_features(df_hist.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)
    train_mask = df.index < VALIDATION_START
    X_train = df[V3_FEATURES].values[train_mask]
    scaler = StandardScaler().fit(X_train)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    return scaler

def compute_volatility_single(df_recent: pd.DataFrame, window=24, p95_ref=None) -> float:
    returns = df_recent["close"].pct_change().fillna(0)
    rolling_vol = returns.rolling(window, min_periods=3).std()
    cur_vol = float(rolling_vol.iloc[-1]) if not rolling_vol.empty else 0.0
    p95 = p95_ref if p95_ref else float(rolling_vol.quantile(0.95)) + 1e-10
    return float(np.clip(cur_vol / p95, 0.0, 1.0))

# ── Single model state ────────────────────────────────────────────────────────
class ModelState:
    def __init__(self, name: str, state_path: str, max_pos: float = 0.30,
                 max_held: int = MAX_HELD_1H, allow_pyramid: bool = False):
        self.name          = name
        self.state_path    = state_path
        self.max_pos       = max_pos
        self.max_held      = max_held
        self.allow_pyramid = allow_pyramid
        self.capital       = PAPER_CAPITAL
        self.in_position   = False
        self.entry_price   = 0.0
        self.position_size = 0.0
        self.position_pnl  = 0.0
        self.steps_held    = 0
        self.trades        = []
        self._load()

    def _load(self):
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path) as f:
                s = json.load(f)
            self.capital       = s.get("capital", PAPER_CAPITAL)
            self.in_position   = s.get("in_position", False)
            self.entry_price   = s.get("entry_price", 0.0)
            self.position_size = s.get("position_size", 0.0)
            self.position_pnl  = s.get("position_pnl", 0.0)
            self.steps_held    = s.get("steps_held", 0)
            self.trades        = s.get("trades", [])
            log.info(f"[{self.name}] State restored | capital=${self.capital:.2f} "
                     f"| in_position={self.in_position}"
                     + (f" | entry=${self.entry_price:,.2f}" if self.in_position else ""))
        except Exception as e:
            log.warning(f"[{self.name}] Could not load state: {e}")

    def save(self):
        with open(self.state_path, "w") as f:
            json.dump({
                "capital": self.capital, "in_position": self.in_position,
                "entry_price": self.entry_price, "position_size": self.position_size,
                "position_pnl": self.position_pnl, "steps_held": self.steps_held,
                "trades": self.trades,
            }, f, indent=2)

    def get_obs_v3(self, feat_scaled: np.ndarray) -> np.ndarray:
        pos = np.array([
            float(self.in_position), float(self.position_pnl),
            float(self.steps_held / self.max_held),
        ], dtype=np.float32)
        return np.concatenate([feat_scaled, pos])

    def get_obs_v8plus(self, feat_scaled: np.ndarray) -> np.ndarray:
        pos = np.array([
            float(self.position_size > 0), float(self.position_pnl),
            float(self.steps_held / self.max_held),
            float(self.position_size / self.max_pos),
        ], dtype=np.float32)
        return np.concatenate([feat_scaled, pos])

    def update_pnl(self, price: float):
        if self.in_position or self.position_size > 0:
            self.position_pnl = (price - self.entry_price) / self.entry_price
            self.steps_held  += 1

    def check_forced_close(self) -> bool:
        if not (self.in_position or self.position_size > 0):
            return False
        return (self.position_pnl <= -STOP_LOSS or
                self.position_pnl >= TAKE_PROFIT or
                self.steps_held >= self.max_held)

    def execute_buy(self, price: float, size: float):
        ep_fee = price * (1 + TOTAL_FEE)
        if self.allow_pyramid:
            space_left = self.max_pos - self.position_size
            actual_add = min(size, space_left)
            if actual_add < 1e-4:
                return False
            if self.position_size > 0:
                total = self.position_size + actual_add
                self.entry_price = (
                    self.entry_price * self.position_size + ep_fee * actual_add
                ) / total
            else:
                self.entry_price  = ep_fee
                self.steps_held   = 0
                self.position_pnl = 0.0
            self.position_size += actual_add
            self.in_position    = True
            return True
        else:
            if self.in_position or self.position_size > 0:
                return False
            self.in_position   = True
            self.position_size = size
            self.entry_price   = ep_fee
            self.steps_held    = 0
            self.position_pnl  = 0.0
            return True

    def execute_sell(self, price: float, sell_frac: float = 1.0):
        if not (self.in_position or self.position_size > 0):
            return 0.0
        exit_price = price * (1 - TOTAL_FEE)
        pnl_pct    = (exit_price - self.entry_price) / self.entry_price
        closed     = self.position_size * sell_frac
        pnl_usd    = self.capital * closed * pnl_pct
        self.capital += pnl_usd
        self.trades.append({"pnl_pct": pnl_pct, "size": closed, "win": pnl_pct > 0})
        self.position_size = self.position_size * (1 - sell_frac)
        if self.position_size < 1e-4:
            self.position_size  = 0.0
            self.in_position    = False
            self.entry_price    = 0.0
            self.position_pnl   = 0.0
            self.steps_held     = 0
        return pnl_pct

    def summary_line(self) -> str:
        ret = (self.capital - PAPER_CAPITAL) / PAPER_CAPITAL * 100
        wins  = sum(1 for t in self.trades if t["win"])
        total = len(self.trades)
        wr    = f"{wins/total:.0%}" if total > 0 else "n/a"
        in_pos = self.position_size > 0 or self.in_position
        if in_pos:
            sign = "+" if self.position_pnl >= 0 else ""
            sl = self.entry_price * (1 - STOP_LOSS)
            tp = self.entry_price * (1 + TAKE_PROFIT)
            pos_str = (f"持倉 {self.position_size*100:.1f}%  "
                       f"浮損益:{sign}{self.position_pnl*100:.2f}%  "
                       f"停損:${sl:,.0f}  停利:${tp:,.0f}  持有:{self.steps_held}h")
        else:
            pos_str = "空倉（現金）"
        return f"${self.capital:.2f} ({'+' if ret>=0 else ''}{ret:.1f}%)  勝率:{wr}/{total}筆  {pos_str}"


def step_model(name, model, state: ModelState, obs, actions_dict, price: float,
               forced_sell_action: int):
    forced = state.check_forced_close()
    if forced:
        action = forced_sell_action
    else:
        action = int(model.predict(obs, deterministic=True)[0])

    label, kind, size = actions_dict[action]

    if kind == "buy":
        ok = state.execute_buy(price, size)
        if not ok:
            return label, "Ignored (position full)" if state.allow_pyramid else "Ignored (in position)"
        return label, f"BUY {size*100:.1f}% @ ${price:,.0f}"
    elif kind == "sell":
        if not (state.position_size > 0 or state.in_position):
            return label, "Ignored (no position)"
        pnl = state.execute_sell(price, size)
        reason = "stop-loss"  if forced and state.position_pnl <= -STOP_LOSS else \
                 "take-profit" if forced and state.position_pnl >= TAKE_PROFIT else \
                 "max-hold"   if forced else "model"
        sign = "+" if pnl >= 0 else ""
        return label, f"SELL {size*100:.0f}% @ ${price:,.0f}  PnL:{sign}{pnl*100:.2f}%  ({reason})"
    else:
        return label, "HOLD"


# ── Main loop ─────────────────────────────────────────────────────────────────
def run():
    log.info("=" * 55)
    log.info("RL Multi-Model Paper Trader starting (v3/v8/v9/v10/v12 @ 1h)...")
    log.info("=" * 55)

    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_hist_1h = pickle.load(f)
    scaler = build_scaler(df_hist_1h)

    models = {
        "v3":  PPO.load("data/rl_ppo_v3_model.zip"),
        "v8":  PPO.load("data/rl_ppo_v8_model.zip"),
        "v9":  PPO.load("data/rl_ppo_v9_model.zip"),
        "v10": PPO.load("data/rl_ppo_v10_model.zip"),
        "v12": PPO.load("data/rl_ppo_v12_model.zip"),
    }
    log.info("All 5 models loaded.")

    states = {
        "v3":  ModelState("v3",  "logs/state_v3.json",  max_pos=0.30, max_held=MAX_HELD_1H),
        "v8":  ModelState("v8",  "logs/state_v8.json",  max_pos=0.30, max_held=MAX_HELD_1H),
        "v9":  ModelState("v9",  "logs/state_v9.json",  max_pos=0.40, max_held=MAX_HELD_1H),
        "v10": ModelState("v10", "logs/state_v10.json", max_pos=0.40, max_held=MAX_HELD_1H),
        "v12": ModelState("v12", "logs/state_v12.json", max_pos=V12_MAX_POS, max_held=MAX_HELD_1H,
                          allow_pyramid=True),
    }

    if not os.path.exists("logs/state_v3.json") and os.path.exists("logs/rl_live_state.json"):
        import shutil
        shutil.copy("logs/rl_live_state.json", "logs/state_v3.json")
        states["v3"] = ModelState("v3", "logs/state_v3.json", max_pos=0.30, max_held=MAX_HELD_1H)
        log.info("v3: inherited state from old rl_live_trader.")

    v3_actions = {0: ("HOLD","hold",0.0), 1: ("BUY 10%","buy",0.10),
                  2: ("BUY 20%","buy",0.20), 3: ("BUY 30%","buy",0.30), 4: ("SELL","sell",1.0)}

    hist_returns = df_hist_1h["close"].pct_change().fillna(0)
    vol_p95 = float(hist_returns.rolling(24, min_periods=3).std().quantile(0.95))

    log.info("Starting main loop (1h)...")
    while True:
        try:
            log.info(f"--- {tw_now()} ---")

            df_recent = fetch_ohlcv_df(SYMBOL, "1h", 30)
            price = float(df_recent["close"].iloc[-1])
            log.info(f"BTC: ${price:,.2f}")

            df_feat = add_features(df_recent.copy(), extended=True)
            df_feat = df_feat.dropna(subset=V3_FEATURES)
            if len(df_feat) == 0:
                log.warning("Feature computation failed, skipping.")
                time.sleep(LOOP_SECONDS)
                continue

            row_raw    = df_feat[V3_FEATURES].values[-1:]
            feat_scaled = scaler.transform(row_raw)[0].astype(np.float32)
            vol_norm   = compute_volatility_single(df_recent, window=24, p95_ref=vol_p95)

            results = {}
            for name in ["v3", "v8", "v9", "v10", "v12"]:
                st = states[name]
                st.update_pnl(price)

                if name == "v3":
                    obs = st.get_obs_v3(feat_scaled)
                    actions_dict = v3_actions
                    forced_sell  = 4
                elif name == "v8":
                    obs = st.get_obs_v8plus(feat_scaled)
                    actions_dict = V8_ACTIONS
                    forced_sell  = 9
                elif name == "v9":
                    obs = st.get_obs_v8plus(feat_scaled)
                    actions_dict = V9_ACTIONS
                    forced_sell  = 19
                elif name == "v10":
                    obs = st.get_obs_v8plus(feat_scaled)
                    actions_dict = V10_ACTIONS
                    forced_sell  = 19
                else:  # v12
                    obs = st.get_obs_v8plus(feat_scaled)
                    actions_dict = V12_ACTIONS
                    forced_sell  = 19

                intent, executed = step_model(name, models[name], st, obs,
                                              actions_dict, price, forced_sell)
                st.save()
                results[name] = (intent, executed)
                log.info(f"  [{name}] intent={intent}  executed={executed}")

            lines = [
                f"**📊 Multi-Model Paper Trading Report**",
                f"```",
                f"Time:  {tw_now()} (台灣時間)",
                f"BTC:   ${price:,.2f}",
                f"{'─'*52}",
            ]
            for name in ["v3", "v8", "v9", "v10", "v12"]:
                st = states[name]
                intent, executed = results[name]
                tag = "[v12 加倉]" if name == "v12" else f"[{name}]    "
                lines.append(f"{tag}  Intent: {intent:<14}  {executed}")
                lines.append(f"          {st.summary_line()}")
                lines.append(f"{'─'*52}")
            lines.append("```")
            discord_notify("\n".join(lines))

        except Exception as e:
            log.error(f"Step error: {e}", exc_info=True)

        log.info(f"Sleeping {LOOP_SECONDS}s...")
        time.sleep(LOOP_SECONDS)


if __name__ == "__main__":
    run()
