from .ema_cross import EmaCrossStrategy
from .macd import MacdStrategy
from .rsi import RsiStrategy
from .breakout import BreakoutStrategy
from .bollinger import BollingerStrategy

ALL_STRATEGIES = [
    EmaCrossStrategy(),
    MacdStrategy(),
    RsiStrategy(),
    BreakoutStrategy(),
    BollingerStrategy(),
]
