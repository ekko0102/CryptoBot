"""
EMA Crossover Strategy
Buy when fast EMA crosses above slow EMA.
Sell when fast EMA crosses below slow EMA.
"""
import pandas as pd
from .base import BaseStrategy


class EmaCrossStrategy(BaseStrategy):
    name = "EMA Cross"

    def __init__(self, fast: int = 9, slow: int = 21):
        self.fast = fast
        self.slow = slow

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["ema_fast"] = df["close"].ewm(span=self.fast, adjust=False).mean()
        df["ema_slow"] = df["close"].ewm(span=self.slow, adjust=False).mean()

        df["signal"] = 0
        # Fast crosses above slow → buy
        df.loc[(df["ema_fast"] > df["ema_slow"]) & (df["ema_fast"].shift(1) <= df["ema_slow"].shift(1)), "signal"] = 1
        # Fast crosses below slow → sell
        df.loc[(df["ema_fast"] < df["ema_slow"]) & (df["ema_fast"].shift(1) >= df["ema_slow"].shift(1)), "signal"] = -1

        return df
