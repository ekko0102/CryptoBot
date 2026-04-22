"""
Strategy Evaluator
- Runs all strategies on all symbols for a given time window
- Ranks them by win_rate * sharpe (composite score)
- Returns the best strategy name
"""
import pandas as pd
from backtest import run_backtest
from strategies import ALL_STRATEGIES
from config import EVAL_WINDOW_DAYS


def evaluate_all(
    data: dict,
    window_days: int = EVAL_WINDOW_DAYS,
) -> pd.DataFrame:
    """
    data: {symbol: DataFrame}
    Returns a DataFrame with metrics for every (strategy, symbol) combo,
    sorted by composite score descending.
    """
    results = []
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=window_days)
    # Make cutoff timezone-naive for comparison
    cutoff = cutoff.tz_localize(None)

    for symbol, df in data.items():
        # Slice to evaluation window
        df_window = df[df.index >= cutoff]
        if len(df_window) < 50:
            continue  # not enough data

        for strategy in ALL_STRATEGIES:
            try:
                m = run_backtest(df_window, strategy)
                m["symbol"] = symbol
                results.append(m)
            except Exception as e:
                print(f"  Skipping {strategy.name} / {symbol}: {e}")

    if not results:
        return pd.DataFrame()

    df_res = pd.DataFrame(results)
    # Composite score: win_rate weighted with sharpe (both normalised)
    df_res["score"] = df_res["win_rate"] * 0.5 + df_res["total_return"] * 0.3 + df_res["sharpe"].clip(lower=0) * 0.2
    df_res.sort_values("score", ascending=False, inplace=True)
    df_res.reset_index(drop=True, inplace=True)
    return df_res


def best_strategy(data: dict, window_days: int = EVAL_WINDOW_DAYS):
    """Returns (strategy_name, symbol, metrics_dict) for the current best."""
    df = evaluate_all(data, window_days)
    if df.empty:
        return None, None, {}
    top = df.iloc[0]
    return top["strategy"], top["symbol"], top.to_dict()


def print_leaderboard(df: pd.DataFrame):
    if df.empty:
        print("No results.")
        return
    cols = ["strategy", "symbol", "win_rate", "total_return", "sharpe", "max_drawdown", "total_trades", "score"]
    print(df[cols].to_string(index=True))
