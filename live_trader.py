"""
Live Trader
- Loads best strategy from evaluator every STRATEGY_REVIEW_DAYS
- Executes real orders on BingX via CCXT
- Runs in a loop every LIVE_LOOP_SECONDS
"""
import time
import logging
import os
from datetime import datetime, timedelta
import pandas as pd

from exchange import get_exchange, fetch_ohlcv_df
from evaluator import best_strategy
from data_fetcher import fetch_all
from config import (
    SYMBOLS, TIMEFRAME, EVAL_WINDOW_DAYS,
    TRADE_SIZE_PCT, STOP_LOSS_PCT, TAKE_PROFIT_PCT,
    LIVE_LOOP_SECONDS, STRATEGY_REVIEW_DAYS, INITIAL_CAPITAL
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/live_trader.log"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)


class LiveTrader:
    def __init__(self):
        self.exchange = get_exchange()
        self.current_strategy = None
        self.current_symbol = None
        self.position = None          # {"symbol", "qty", "entry_price", "side"}
        self.last_review = datetime.min
        self.capital = INITIAL_CAPITAL

    def refresh_strategy(self):
        log.info("Evaluating strategies...")
        data = fetch_all()
        name, symbol, metrics = best_strategy(data, EVAL_WINDOW_DAYS)
        if name:
            log.info(f"Best strategy: {name} on {symbol} "
                     f"(win_rate={metrics.get('win_rate', 0):.1%}, "
                     f"return={metrics.get('total_return', 0):.1%})")
            self.current_strategy = name
            self.current_symbol = symbol
        self.last_review = datetime.now()

    def get_signal(self) -> int:
        """Returns 1 (buy), -1 (sell), 0 (hold) for the current strategy+symbol."""
        from strategies import ALL_STRATEGIES
        strat = next((s for s in ALL_STRATEGIES if s.name == self.current_strategy), None)
        if strat is None:
            return 0

        df = fetch_ohlcv_df(self.current_symbol, TIMEFRAME, since_days=90)
        df_signals = strat.generate_signals(df)
        last_signal = df_signals["signal"].iloc[-1]
        return int(last_signal)

    def get_balance(self) -> float:
        bal = self.exchange.fetch_balance()
        return bal["USDT"]["free"]

    def place_order(self, side: str, symbol: str, usdt_amount: float):
        ticker = self.exchange.fetch_ticker(symbol)
        price = ticker["last"]
        qty = usdt_amount / price
        qty = self.exchange.amount_to_precision(symbol, qty)
        order = self.exchange.create_order(symbol, "market", side, qty)
        log.info(f"Order placed: {side} {qty} {symbol} @ ~{price:.2f}")
        return order, price

    def run(self):
        log.info("Live trader started.")
        while True:
            try:
                # Re-evaluate strategy periodically
                if (datetime.now() - self.last_review).days >= STRATEGY_REVIEW_DAYS:
                    self.refresh_strategy()

                if not self.current_strategy:
                    log.warning("No strategy selected yet.")
                    time.sleep(LIVE_LOOP_SECONDS)
                    continue

                signal = self.get_signal()
                symbol = self.current_symbol

                # Check stop loss / take profit on open position
                if self.position:
                    ticker = self.exchange.fetch_ticker(symbol)
                    price = ticker["last"]
                    entry = self.position["entry_price"]
                    pnl_pct = (price - entry) / entry

                    should_close = (
                        pnl_pct <= -STOP_LOSS_PCT or
                        pnl_pct >= TAKE_PROFIT_PCT or
                        signal == -1
                    )
                    if should_close:
                        log.info(f"Closing position: pnl={pnl_pct:.2%}")
                        self.place_order("sell", symbol, self.position["qty"] * price)
                        self.position = None

                # Open position on buy signal
                if signal == 1 and not self.position:
                    balance = self.get_balance()
                    trade_usdt = balance * TRADE_SIZE_PCT
                    if trade_usdt >= 5:  # BingX min order ~5 USDT
                        order, price = self.place_order("buy", symbol, trade_usdt)
                        qty = trade_usdt / price
                        self.position = {"symbol": symbol, "qty": qty, "entry_price": price}
                    else:
                        log.warning(f"Balance too low: {balance:.2f} USDT")

            except Exception as e:
                log.error(f"Error in main loop: {e}")

            time.sleep(LIVE_LOOP_SECONDS)


if __name__ == "__main__":
    trader = LiveTrader()
    trader.run()
