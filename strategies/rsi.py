"""
RSI Mean Reversion Strategy
Buy when RSI crosses above oversold level (e.g. 30 → 35).
Sell when RSI crosses below overbought level (e.g. 70 → 65).
"""
import pandas as pd
from .base import BaseStrategy


class RsiStrategy(BaseStrategy):
    name = "RSI"

    def __init__(self, period: int = 14, oversold: float = 30, overbought: float = 70):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    def _rsi(self, series: pd.Series) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(self.period).mean()
        loss = (-delta.clip(upper=0)).rolling(self.period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["rsi"] = self._rsi(df["close"])

        df["signal"] = 0
        # Crosses out of oversold → buy
        df.loc[(df["rsi"] > self.oversold) & (df["rsi"].shift(1) <= self.oversold), "signal"] = 1
        # Crosses into overbought → sell
        df.loc[(df["rsi"] > self.overbought) & (df["rsi"].shift(1) <= self.overbought), "signal"] = -1

        return df
