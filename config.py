"""
Global configuration for CryptoBot.
Edit this file to change trading parameters.
"""

# ── Symbols to trade ─────────────────────────────────────────────────────────
SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
]

# ── Timeframe ─────────────────────────────────────────────────────────────────
TIMEFRAME = "1h"          # candle size: 1m 5m 15m 1h 4h 1d
BACKTEST_DAYS = 730       # how many days of history to fetch (2 years)

# ── Strategy evaluation window ────────────────────────────────────────────────
# When selecting "best recent strategy", look back this many days
EVAL_WINDOW_DAYS = 30     # 30 = use last 30 days to rank strategies

# ── Capital & risk ────────────────────────────────────────────────────────────
INITIAL_CAPITAL = 100.0   # USDT
TRADE_SIZE_PCT  = 0.20    # use 20% of capital per trade (20 USDT)
MAX_OPEN_TRADES = 3       # max simultaneous open positions
STOP_LOSS_PCT   = 0.03    # 3% stop loss per trade
TAKE_PROFIT_PCT = 0.06    # 6% take profit per trade
MAKER_FEE       = 0.001   # 0.1% fee (BingX spot)
TAKER_FEE       = 0.001

# ── Live trading ──────────────────────────────────────────────────────────────
LIVE_LOOP_SECONDS  = 60   # check every 60 seconds
STRATEGY_REVIEW_DAYS = 30 # re-evaluate best strategy every 30 days

# ── Meta-backtest ─────────────────────────────────────────────────────────────
# Compare: Dynamic (rolling best) vs each fixed strategy
META_EVAL_WINDOW_DAYS = 30   # rolling window for dynamic selection inside meta-test
