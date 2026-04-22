"""
BingX exchange wrapper via CCXT.
"""
import os
import ccxt
from dotenv import load_dotenv

load_dotenv()

def get_exchange(sandbox: bool = False) -> ccxt.bingx:
    exchange = ccxt.bingx({
        "apiKey": os.getenv("BINGX_API_KEY", ""),
        "secret": os.getenv("BINGX_SECRET", ""),
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    if sandbox:
        exchange.set_sandbox_mode(True)
    return exchange


def fetch_ohlcv_df(symbol: str, timeframe: str, since_days: int) -> "pd.DataFrame":
    """Fetch historical OHLCV candles and return as DataFrame."""
    import pandas as pd
    import time

    exchange = get_exchange()
    since_ms = int((time.time() - since_days * 86400) * 1000)

    all_candles = []
    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=1000)
        if not candles:
            break
        all_candles.extend(candles)
        if len(candles) < 1000:
            break
        since_ms = candles[-1][0] + 1
        time.sleep(exchange.rateLimit / 1000)

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df
