"""
Backtest engine.
Simulates a strategy on historical OHLCV data and returns performance metrics.
"""
import pandas as pd
import numpy as np
from config import (
    INITIAL_CAPITAL, TRADE_SIZE_PCT, STOP_LOSS_PCT,
    TAKE_PROFIT_PCT, MAKER_FEE
)


def run_backtest(
    df: pd.DataFrame,
    strategy,
    initial_capital: float = INITIAL_CAPITAL,
    trade_size_pct: float = TRADE_SIZE_PCT,
    stop_loss_pct: float = STOP_LOSS_PCT,
    take_profit_pct: float = TAKE_PROFIT_PCT,
    fee: float = MAKER_FEE,
) -> dict:
    """
    Run a single strategy backtest on df.
    Returns a dict of performance metrics.
    """
    df = strategy.generate_signals(df.copy())
    df = df.dropna()

    capital = initial_capital
    position = 0.0      # quantity held
    entry_price = 0.0
    trades = []

    for i, (ts, row) in enumerate(df.iterrows()):
        price = row["close"]
        sig = row["signal"]

        # Check stop loss / take profit on open position
        if position > 0:
            pnl_pct = (price - entry_price) / entry_price
            if pnl_pct <= -stop_loss_pct or pnl_pct >= take_profit_pct or sig == -1:
                # Close position
                proceeds = position * price * (1 - fee)
                pnl = proceeds - (position * entry_price * (1 + fee))
                capital += proceeds
                trades.append({
                    "entry": entry_price, "exit": price,
                    "pnl": pnl, "pnl_pct": pnl_pct,
                    "win": pnl > 0, "ts_exit": ts,
                })
                position = 0.0
                entry_price = 0.0

        # Open position on buy signal
        if sig == 1 and position == 0:
            trade_capital = capital * trade_size_pct
            cost = trade_capital * (1 + fee)
            if cost <= capital:
                position = trade_capital / price
                entry_price = price
                capital -= cost

    # Close any remaining open position at last price
    if position > 0:
        price = df["close"].iloc[-1]
        proceeds = position * price * (1 - fee)
        pnl = proceeds - (position * entry_price * (1 + fee))
        capital += proceeds
        trades.append({
            "entry": entry_price, "exit": price,
            "pnl": pnl, "pnl_pct": (price - entry_price) / entry_price,
            "win": pnl > 0, "ts_exit": df.index[-1],
        })

    # ── Metrics ──────────────────────────────────────────────────────────────
    total_trades = len(trades)
    wins = sum(1 for t in trades if t["win"])
    win_rate = wins / total_trades if total_trades > 0 else 0.0
    total_return = (capital - initial_capital) / initial_capital
    pnl_list = [t["pnl"] for t in trades]
    avg_pnl = np.mean(pnl_list) if pnl_list else 0.0

    # Sharpe ratio (annualised, daily returns proxy)
    if len(pnl_list) > 1:
        daily_ret = pd.Series(pnl_list) / initial_capital
        sharpe = (daily_ret.mean() / (daily_ret.std() + 1e-10)) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown
    equity = initial_capital
    peak = initial_capital
    max_dd = 0.0
    for t in trades:
        equity += t["pnl"]
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        max_dd = max(max_dd, dd)

    return {
        "strategy": strategy.name,
        "total_trades": total_trades,
        "win_rate": round(win_rate, 4),
        "total_return": round(total_return, 4),
        "final_capital": round(capital, 2),
        "avg_pnl": round(avg_pnl, 4),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
        "trades": trades,
    }
