"""
MACD Strategy
Buy when MACD line crosses above signal line (histogram turns positive).
Sell when MACD line crosses below signal line.
"""
import pandas as pd
from .base import BaseStrategy


class MacdStrategy(BaseStrategy):
    name = "MACD"

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        ema_fast = df["close"].ewm(span=self.fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=self.slow, adjust=False).mean()
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=self.signal, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        df["signal"] = 0
        df.loc[(df["macd_hist"] > 0) & (df["macd_hist"].shift(1) <= 0), "signal"] = 1
        df.loc[(df["macd_hist"] < 0) & (df["macd_hist"].shift(1) >= 0), "signal"] = -1

        return df
