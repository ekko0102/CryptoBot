"""
RL Live Trader — Paper Trading Mode
- Fetches latest BTC/USDT 1h candles every hour
- Computes v3 features, feeds to PPO v3 model
- Simulates trades (paper mode) or executes real orders (live mode)
- Logs all decisions with P&L tracking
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

TW_TZ = timezone(timedelta(hours=8))
def tw_now(): return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M")

from stable_baselines3 import PPO
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, RL_EXTRA_FEATURE_COLS
from ml_model import VALIDATION_START
from rl_env import TOP_FEATURES
from config import INITIAL_CAPITAL
from exchange import get_exchange, fetch_ohlcv_df

# ── Config ──────────────────────────────────────────────────────────
SYMBOL        = "BTC/USDT"
MODEL_PATH    = "data/rl_ppo_v3_model.zip"
SCALER_PATH   = "data/rl_v3_scaler.pkl"
LOG_PATH      = "logs/rl_live_trader.log"
TRADE_LOG     = "logs/rl_live_trades.csv"
STATE_PATH    = "logs/rl_live_state.json"
PAPER_CAPITAL = 100.0          # simulated starting capital ($)
LOOP_SECONDS  = 3600           # check every hour (1 candle)
WARMUP_CANDLES = 500           # candles needed before first prediction

# Discord notification
DISCORD_TOKEN   = open(os.path.expanduser("~/.claude/channels/discord/.env")).read().strip().split("=", 1)[1]
DISCORD_CHANNEL = "1487841686792175651"

# v3 features: Top-15 + Fibonacci + Vegas + MTF (no Volume)
_VOLUME_FEATS = {"vol_ratio", "vol_change_3", "obv_norm", "vol_ratio_4h", "vol_ratio_1d"}
V3_FEATURES   = TOP_FEATURES + [f for f in RL_EXTRA_FEATURE_COLS if f not in _VOLUME_FEATS]

BASE_FEE    = 0.001
DELAY_COST  = 0.0001
TOTAL_FEE   = BASE_FEE + DELAY_COST
STOP_LOSS   = 0.03
TAKE_PROFIT = 0.06
MAX_HELD    = 72

ACTION_SIZES = {0: 0.0, 1: 0.10, 2: 0.20, 3: 0.30, 4: 0.0}
ACTION_NAMES = {0: "HOLD", 1: "BUY 10%", 2: "BUY 20%", 3: "BUY 30%", 4: "SELL"}

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)


def build_or_load_scaler(df_hist: pd.DataFrame) -> StandardScaler:
    """Fit scaler on historical train data, cache to disk."""
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        log.info(f"Loaded scaler from {SCALER_PATH}")
        return scaler

    log.info("Fitting StandardScaler on train data...")
    df = add_features(df_hist.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)
    train_mask = df.index < VALIDATION_START
    X_train = df[V3_FEATURES].values[train_mask]
    if len(X_train) == 0:
        X_train = df[V3_FEATURES].values  # fallback
    scaler = StandardScaler().fit(X_train)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    log.info(f"Scaler saved to {SCALER_PATH}")
    return scaler


def compute_state(df_recent: pd.DataFrame, scaler: StandardScaler,
                  in_position: bool, position_pnl: float, steps_held: int) -> np.ndarray:
    """Compute the 40-dim state vector from recent candles."""
    df = add_features(df_recent.copy(), extended=True)
    df = df.dropna(subset=V3_FEATURES)
    if len(df) == 0:
        return None

    row = df[V3_FEATURES].values[-1:]   # latest candle
    row_scaled = scaler.transform(row)[0].astype(np.float32)

    pos_feats = np.array([
        float(in_position),
        float(position_pnl),
        float(steps_held / MAX_HELD),
    ], dtype=np.float32)

    return np.concatenate([row_scaled, pos_feats])


def discord_notify(message: str):
    """Send a message to Discord channel via bot API."""
    try:
        requests.post(
            f"https://discord.com/api/v10/channels/{DISCORD_CHANNEL}/messages",
            headers={"Authorization": f"Bot {DISCORD_TOKEN}", "Content-Type": "application/json"},
            json={"content": message},
            timeout=10,
        )
    except Exception as e:
        log.warning(f"Discord notify failed: {e}")


def log_trade(timestamp, action_name, price, pnl_pct, capital, size, note=""):
    """Append trade to CSV log."""
    row = {
        "timestamp": timestamp,
        "action":    action_name,
        "price":     round(price, 2),
        "pnl_pct":   round(pnl_pct * 100, 4),
        "capital":   round(capital, 4),
        "size_pct":  round(size * 100, 1),
        "note":      note,
    }
    df_row = pd.DataFrame([row])
    write_header = not os.path.exists(TRADE_LOG)
    df_row.to_csv(TRADE_LOG, mode="a", header=write_header, index=False)


class RLPaperTrader:
    def __init__(self, model: PPO, scaler: StandardScaler, paper: bool = True):
        self.model       = model
        self.scaler      = scaler
        self.paper       = paper
        self.exchange    = get_exchange() if not paper else None

        # Default state — will be overwritten by load_state if file exists
        self.capital      = PAPER_CAPITAL
        self.in_position  = False
        self.entry_price  = 0.0
        self.position_pnl = 0.0
        self.steps_held   = 0
        self.position_size= 0.0
        self.trades       = []

        self._load_state()
        log.info(f"RLPaperTrader initialized | mode={'PAPER' if paper else 'LIVE'} | "
                 f"capital=${self.capital:.2f} | in_position={self.in_position} | model={MODEL_PATH}")

    def _save_state(self):
        state = {
            "capital":       self.capital,
            "in_position":   self.in_position,
            "entry_price":   self.entry_price,
            "position_pnl":  self.position_pnl,
            "steps_held":    self.steps_held,
            "position_size": self.position_size,
            "trades":        self.trades,
        }
        with open(STATE_PATH, "w") as f:
            json.dump(state, f, indent=2)

    def _load_state(self):
        if not os.path.exists(STATE_PATH):
            return
        try:
            with open(STATE_PATH) as f:
                state = json.load(f)
            self.capital       = state["capital"]
            self.in_position   = state["in_position"]
            self.entry_price   = state["entry_price"]
            self.position_pnl  = state["position_pnl"]
            self.steps_held    = state["steps_held"]
            self.position_size = state["position_size"]
            self.trades        = state["trades"]
            log.info(f"State restored from {STATE_PATH} | "
                     f"capital=${self.capital:.2f} | in_position={self.in_position}"
                     + (f" | entry=${self.entry_price:,.2f}" if self.in_position else ""))
        except Exception as e:
            log.warning(f"Could not load state: {e}")

    def get_current_price(self) -> float:
        df = fetch_ohlcv_df(SYMBOL, "1h", 2)
        return float(df["close"].iloc[-1])

    def fetch_recent_candles(self, n: int = 600) -> pd.DataFrame:
        """Fetch enough candles to compute all features (MTF needs 200+ days for EMA200)."""
        return fetch_ohlcv_df(SYMBOL, "1h", n // 24 + 10)

    def update_position(self, price: float):
        """Update unrealised P&L and check stop-loss / take-profit."""
        if not self.in_position:
            return None, None

        self.position_pnl = (price - self.entry_price) / self.entry_price
        self.steps_held  += 1

        # Force close
        if (self.position_pnl <= -STOP_LOSS or
                self.position_pnl >= TAKE_PROFIT or
                self.steps_held >= MAX_HELD):
            reason = ("stop-loss" if self.position_pnl <= -STOP_LOSS else
                      "take-profit" if self.position_pnl >= TAKE_PROFIT else "max-hold")
            return 4, reason  # force sell
        return None, None

    def execute_action(self, action: int, price: float, note: str = "model"):
        now = tw_now()

        if action in (1, 2, 3) and not self.in_position:
            size = ACTION_SIZES[action]
            self.in_position    = True
            self.entry_price    = price * (1 + TOTAL_FEE)
            self.position_size  = size
            self.steps_held     = 0
            self.position_pnl   = 0.0
            log.info(f"  BUY {size*100:.0f}% @ ${price:,.2f}  entry=${self.entry_price:,.2f}  ({note})")
            log_trade(now, ACTION_NAMES[action], price, 0.0, self.capital, size, note)

        elif action == 4 and self.in_position:
            exit_price = price * (1 - TOTAL_FEE)
            pnl_pct    = (exit_price - self.entry_price) / self.entry_price
            pnl_dollar = self.capital * self.position_size * pnl_pct
            self.capital    += pnl_dollar
            self.trades.append({"pnl_pct": pnl_pct, "size": self.position_size, "win": pnl_pct > 0})

            emoji = "+" if pnl_pct > 0 else "-"
            log.info(f"  SELL @ ${price:,.2f}  PnL={emoji}{abs(pnl_pct)*100:.2f}%  "
                     f"capital=${self.capital:.2f}  ({note})")
            log_trade(now, "SELL", price, pnl_pct, self.capital, self.position_size, note)

            self.in_position   = False
            self.entry_price   = 0.0
            self.position_pnl  = 0.0
            self.steps_held    = 0
            self.position_size = 0.0
        else:
            log.info(f"  HOLD @ ${price:,.2f}  "
                     f"{'pos_pnl=' + f'{self.position_pnl*100:.2f}%' if self.in_position else 'cash'}")

    def step(self):
        """One trading cycle: fetch data → compute state → predict → execute."""
        try:
            log.info(f"--- {tw_now()} (台灣時間) ---")
            df_recent = self.fetch_recent_candles(600)
            price = float(df_recent["close"].iloc[-1])
            log.info(f"  {SYMBOL} price: ${price:,.2f}  capital=${self.capital:.2f}")

            # Check forced close first
            forced_action, reason = self.update_position(price)
            if forced_action is not None:
                self.execute_action(forced_action, price, note=reason)
                self._save_state()
                self._send_hourly_report(price, forced_action)
                return

            # Compute state and get model action
            state = compute_state(df_recent, self.scaler,
                                  self.in_position, self.position_pnl, self.steps_held)
            if state is None:
                log.warning("  Could not compute state, skipping")
                return

            action, _ = self.model.predict(state, deterministic=True)
            action = int(action)
            log.info(f"  Model action: {ACTION_NAMES[action]} (raw={action})")
            self.execute_action(action, price, note="model")
            self._save_state()
            self._send_hourly_report(price, action)

        except Exception as e:
            log.error(f"  Step error: {e}", exc_info=True)

    def _send_hourly_report(self, price: float, action: int):
        ret = (self.capital - PAPER_CAPITAL) / PAPER_CAPITAL
        wins = sum(1 for t in self.trades if t["win"])
        total = len(self.trades)
        win_str = f"{wins/total:.1%}" if total > 0 else "n/a"

        # Determine what actually happened vs model intent
        if action in (1, 2, 3) and self.in_position:
            exec_line = f"執行: 無動作（已持倉，忽略買入）"
        elif action in (1, 2, 3) and not self.in_position:
            exec_line = f"執行: 買入 {ACTION_SIZES[action]*100:.0f}%"
        elif action == 4 and self.in_position:
            exec_line = f"執行: 賣出平倉"
        elif action == 4 and not self.in_position:
            exec_line = f"執行: 無動作（無倉位）"
        else:
            exec_line = f"執行: 持有觀察"

        if self.in_position:
            pnl_sign = "+" if self.position_pnl >= 0 else ""
            sl_price = self.entry_price * (1 - 0.03)
            tp_price = self.entry_price * (1 + 0.06)
            pos_line = (f"倉位: BTC {self.position_size*100:.0f}%  "
                        f"未實現: {pnl_sign}{self.position_pnl*100:.2f}%  持有: {self.steps_held}h\n"
                        f"停損: ${sl_price:,.0f}  停利: ${tp_price:,.0f}")
        else:
            pos_line = "倉位: 空倉（現金）"

        msg = (
            f"**📊 BTC Paper Trading 每小時報告**\n"
            f"```\n"
            f"時間:   {tw_now()} (台灣時間)\n"
            f"BTC:    ${price:,.2f}\n"
            f"模型意圖: {ACTION_NAMES[action]}\n"
            f"{exec_line}\n"
            f"{pos_line}\n"
            f"────────────────────\n"
            f"資金:   ${self.capital:.2f}  ({'+' if ret>=0 else ''}{ret*100:.2f}%)\n"
            f"交易:   {total} 筆  勝率: {win_str}\n"
            f"```"
        )
        discord_notify(msg)

    def print_summary(self):
        wins  = sum(1 for t in self.trades if t["win"])
        total = len(self.trades)
        ret   = (self.capital - PAPER_CAPITAL) / PAPER_CAPITAL
        win_str = f"{wins/total:.1%}" if total > 0 else "n/a"
        log.info(f"\n{'='*50}")
        log.info(f"Summary: {total} trades | win={win_str} | "
                 f"return={ret:.1%} | capital=${self.capital:.2f}")
        log.info(f"{'='*50}")


def run_paper_trading():
    log.info("="*50)
    log.info(f"Starting RL Paper Trader | {SYMBOL} | ${PAPER_CAPITAL} start")
    log.info("="*50)

    # Load model
    model = PPO.load(MODEL_PATH)
    log.info(f"Model loaded: {MODEL_PATH}")

    # Load/build scaler using BTC historical data
    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_hist = pickle.load(f)
    scaler = build_or_load_scaler(df_hist)

    trader = RLPaperTrader(model=model, scaler=scaler, paper=True)

    log.info(f"Starting loop (every {LOOP_SECONDS}s = 1h). Ctrl+C to stop.")
    try:
        while True:
            trader.step()
            trader.print_summary()
            log.info(f"Sleeping {LOOP_SECONDS}s until next candle...")
            time.sleep(LOOP_SECONDS)
    except KeyboardInterrupt:
        log.info("Stopped by user.")
        trader.print_summary()


if __name__ == "__main__":
    run_paper_trading()
