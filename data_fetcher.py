"""
Download and cache historical OHLCV data for all configured symbols.
Run this first: python data_fetcher.py
"""
import os
import pickle
import time
import pandas as pd
from exchange import fetch_ohlcv_df
from config import SYMBOLS, TIMEFRAME, BACKTEST_DAYS

DATA_DIR = "data"


def get_cache_path(symbol: str, timeframe: str) -> str:
    safe = symbol.replace("/", "_")
    return os.path.join(DATA_DIR, f"{safe}_{timeframe}.pkl")


def load_or_fetch(symbol: str, timeframe: str, days: int, force_refresh: bool = False) -> pd.DataFrame:
    path = get_cache_path(symbol, timeframe)
    if os.path.exists(path) and not force_refresh:
        with open(path, "rb") as f:
            df = pickle.load(f)
        print(f"  Loaded {symbol} from cache ({len(df)} candles)")
        return df

    print(f"  Fetching {symbol} {timeframe} ({days} days)...")
    df = fetch_ohlcv_df(symbol, timeframe, days)
    with open(path, "wb") as f:
        pickle.dump(df, f)
    print(f"  Saved {symbol}: {len(df)} candles")
    return df


def fetch_all(force_refresh: bool = False) -> dict:
    """Returns {symbol: DataFrame}"""
    data = {}
    for symbol in SYMBOLS:
        try:
            data[symbol] = load_or_fetch(symbol, TIMEFRAME, BACKTEST_DAYS, force_refresh)
            time.sleep(0.5)
        except Exception as e:
            print(f"  ERROR fetching {symbol}: {e}")
    return data


if __name__ == "__main__":
    print("Fetching historical data...")
    fetch_all(force_refresh=True)
    print("Done.")
