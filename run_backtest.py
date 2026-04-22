"""
Quick backtest runner — tests all strategies on all symbols and prints leaderboard.
Run: python run_backtest.py
"""
from data_fetcher import fetch_all
from evaluator import evaluate_all, print_leaderboard
from config import BACKTEST_DAYS

if __name__ == "__main__":
    print(f"Loading {BACKTEST_DAYS} days of historical data...")
    data = fetch_all()

    print("\nRunning backtest on ALL strategies x ALL symbols...")
    df_results = evaluate_all(data, window_days=BACKTEST_DAYS)
    print_leaderboard(df_results)

    if not df_results.empty:
        top = df_results.iloc[0]
        print(f"\nBEST: {top['strategy']} on {top['symbol']}")
        print(f"  Win Rate     : {top['win_rate']*100:.1f}%")
        print(f"  Total Return : {top['total_return']*100:.1f}%")
        print(f"  Sharpe       : {top['sharpe']:.2f}")
        print(f"  Max Drawdown : {top['max_drawdown']*100:.1f}%")
        print(f"  # Trades     : {top['total_trades']}")
