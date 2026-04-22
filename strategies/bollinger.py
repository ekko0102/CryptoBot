"""
Bollinger Band Mean Reversion Strategy
Buy when price touches lower band (oversold).
Sell when price touches upper band (overbought).
"""
import pandas as pd
from .base import BaseStrategy


class BollingerStrategy(BaseStrategy):
    name = "Bollinger"

    def __init__(self, period: int = 20, std_dev: float = 2.0):
        self.period = period
        self.std_dev = std_dev

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["sma"] = df["close"].rolling(self.period).mean()
        df["std"] = df["close"].rolling(self.period).std()
        df["upper"] = df["sma"] + self.std_dev * df["std"]
        df["lower"] = df["sma"] - self.std_dev * df["std"]

        df["signal"] = 0
        # Price touches or crosses lower band → buy
        df.loc[(df["close"] <= df["lower"]) & (df["close"].shift(1) > df["lower"].shift(1)), "signal"] = 1
        # Price touches or crosses upper band → sell
        df.loc[(df["close"] >= df["upper"]) & (df["close"].shift(1) < df["upper"].shift(1)), "signal"] = -1

        return df
