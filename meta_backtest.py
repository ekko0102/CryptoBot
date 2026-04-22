"""
Meta Backtest — Dynamic Strategy Rotation vs Fixed Strategies

Simulates over the full historical dataset:
  - DYNAMIC: Every `eval_window` days, re-evaluate all strategies on the
    PREVIOUS window and deploy the best one for the NEXT window.
  - FIXED:   Each strategy runs unchanged for the entire period.

Compares final capital and metrics side by side.
"""
import pandas as pd
import numpy as np
from backtest import run_backtest
from strategies import ALL_STRATEGIES
from config import INITIAL_CAPITAL, META_EVAL_WINDOW_DAYS


def meta_backtest(data: dict, eval_window_days: int = META_EVAL_WINDOW_DAYS) -> dict:
    """
    data: {symbol: DataFrame}
    Returns dict with results for dynamic strategy + each fixed strategy.
    """
    # Use BTC/USDT as primary symbol for simplicity; can be extended
    symbol = "BTC/USDT" if "BTC/USDT" in data else list(data.keys())[0]
    df = data[symbol].copy()

    window = pd.Timedelta(days=eval_window_days)
    start = df.index[0]
    end = df.index[-1]

    # ── DYNAMIC strategy ─────────────────────────────────────────────────────
    dyn_capital = INITIAL_CAPITAL
    dyn_periods = []
    current = start + window  # need one full window to evaluate from

    while current < end:
        period_end = current + window
        if period_end > end:
            period_end = end

        # Evaluate on PREVIOUS window to pick best strategy
        eval_start = current - window
        df_eval = df[(df.index >= eval_start) & (df.index < current)]

        best_strat = None
        best_score = -999
        for strategy in ALL_STRATEGIES:
            if len(df_eval) < 20:
                continue
            try:
                m = run_backtest(df_eval, strategy, initial_capital=dyn_capital)
                score = m["win_rate"] * 0.5 + m["total_return"] * 0.3 + max(0, m["sharpe"]) * 0.2
                if score > best_score:
                    best_score = score
                    best_strat = strategy
                    best_m = m
            except Exception:
                pass

        if best_strat is None:
            current = period_end
            continue

        # Run best strategy on NEXT window (the current period)
        df_trade = df[(df.index >= current) & (df.index < period_end)]
        if len(df_trade) >= 10:
            result = run_backtest(df_trade, best_strat, initial_capital=dyn_capital)
            dyn_capital = result["final_capital"]
            dyn_periods.append({
                "period_start": str(current.date()),
                "period_end": str(period_end.date()),
                "strategy_used": best_strat.name,
                "win_rate": result["win_rate"],
                "return": result["total_return"],
                "capital_end": round(dyn_capital, 2),
            })

        current = period_end

    dyn_total_return = (dyn_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL

    # ── FIXED strategies ─────────────────────────────────────────────────────
    fixed_results = {}
    for strategy in ALL_STRATEGIES:
        m = run_backtest(df, strategy, initial_capital=INITIAL_CAPITAL)
        fixed_results[strategy.name] = {
            "final_capital": m["final_capital"],
            "total_return": m["total_return"],
            "win_rate": m["win_rate"],
            "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "total_trades": m["total_trades"],
        }

    return {
        "symbol": symbol,
        "dynamic": {
            "final_capital": round(dyn_capital, 2),
            "total_return": round(dyn_total_return, 4),
            "periods": dyn_periods,
        },
        "fixed": fixed_results,
    }


def print_meta_results(results: dict):
    print(f"\n{'='*60}")
    print(f"META BACKTEST RESULTS — {results['symbol']}")
    print(f"{'='*60}")

    print(f"\n{'DYNAMIC (Rolling Best Strategy)':}")
    dyn = results["dynamic"]
    print(f"  Final Capital : ${dyn['final_capital']:.2f}")
    print(f"  Total Return  : {dyn['total_return']*100:.1f}%")
    print(f"\n  Period breakdown:")
    for p in dyn["periods"]:
        sign = "+" if p["return"] >= 0 else ""
        print(f"    {p['period_start']} → {p['period_end']}  "
              f"[{p['strategy_used']:12s}]  "
              f"{sign}{p['return']*100:.1f}%  "
              f"${p['capital_end']}")

    print(f"\n{'FIXED STRATEGIES':}")
    print(f"  {'Strategy':<14} {'Final $':>8} {'Return':>8} {'WinRate':>8} {'Sharpe':>7} {'MaxDD':>7}")
    print(f"  {'-'*60}")
    for name, m in results["fixed"].items():
        print(f"  {name:<14} "
              f"${m['final_capital']:>7.2f} "
              f"{m['total_return']*100:>7.1f}% "
              f"{m['win_rate']*100:>7.1f}% "
              f"{m['sharpe']:>7.2f} "
              f"{m['max_drawdown']*100:>6.1f}%")

    print(f"\n{'='*60}")
    best_fixed = max(results["fixed"].items(), key=lambda x: x[1]["total_return"])
    print(f"Best fixed strategy: {best_fixed[0]} ({best_fixed[1]['total_return']*100:.1f}%)")
    print(f"Dynamic strategy:    {dyn['total_return']*100:.1f}%")
    winner = "DYNAMIC" if dyn["total_return"] > best_fixed[1]["total_return"] else f"FIXED ({best_fixed[0]})"
    print(f"\nWINNER: {winner}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    from data_fetcher import fetch_all
    print("Loading data...")
    data = fetch_all()
    print("Running meta-backtest...")
    results = meta_backtest(data)
    print_meta_results(results)
