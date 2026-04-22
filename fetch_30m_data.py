"""
Download BTC/USDT 30m historical data from Binance (public API, no key needed)
Save to data/BTC_USDT_30m.pkl
"""
import time
import pickle
import pandas as pd
import ccxt

SYMBOL    = "BTC/USDT"
TIMEFRAME = "30m"
OUT_PATH  = "data/BTC_USDT_30m.pkl"
SINCE_DAYS = 1500  # ~4 years


def fetch_all(symbol, timeframe, since_days):
    exchange = ccxt.binance({
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    since_ms = int((time.time() - since_days * 86400) * 1000)
    all_candles = []
    print(f"Fetching {symbol} {timeframe} from Binance ({since_days} days ago)...")
    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=1000)
        if not candles:
            break
        all_candles.extend(candles)
        last_ts = pd.to_datetime(candles[-1][0], unit="ms")
        print(f"  {len(all_candles):>8,} candles  up to {last_ts}", end="\r")
        if len(candles) < 1000:
            break
        since_ms = candles[-1][0] + 1
        time.sleep(exchange.rateLimit / 1000)
    print(f"\nTotal: {len(all_candles):,} candles")

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df = df[~df.index.duplicated(keep="first")]
    df.sort_index(inplace=True)
    return df


if __name__ == "__main__":
    df = fetch_all(SYMBOL, TIMEFRAME, SINCE_DAYS)
    print(f"Date range: {df.index[0]} ~ {df.index[-1]}")
    print(f"Candles: {len(df):,}")
    with open(OUT_PATH, "wb") as f:
        pickle.dump(df, f)
    print(f"Saved: {OUT_PATH}")
