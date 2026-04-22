"""
Donchian Channel Breakout Strategy
Buy when price breaks above N-period high.
Sell when price breaks below N-period low.
"""
import pandas as pd
from .base import BaseStrategy


class BreakoutStrategy(BaseStrategy):
    name = "Breakout"

    def __init__(self, period: int = 20):
        self.period = period

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["upper"] = df["high"].rolling(self.period).max().shift(1)
        df["lower"] = df["low"].rolling(self.period).min().shift(1)

        df["signal"] = 0
        df.loc[df["close"] > df["upper"], "signal"] = 1
        df.loc[df["close"] < df["lower"], "signal"] = -1

        return df
