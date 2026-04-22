"""Base class for all strategies."""
import pandas as pd
from abc import ABC, abstractmethod


class BaseStrategy(ABC):
    name: str = "base"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Given OHLCV DataFrame, return DataFrame with a 'signal' column:
          1  = buy
         -1  = sell / short
          0  = hold / no action
        """
        pass
