"""
ML Strategy Backtest
Runs the trained XGBoost model on the held-out test set and
compares performance against rule-based strategies.
"""
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, FEATURE_COLS
from ml_model import VALIDATION_START, MODEL_PATH, SCALER_PATH
from backtest import run_backtest
from strategies import ALL_STRATEGIES
from config import INITIAL_CAPITAL, TRADE_SIZE_PCT, STOP_LOSS_PCT, TAKE_PROFIT_PCT, MAKER_FEE


def run_ml_backtest(
    df: pd.DataFrame,
    confidence_threshold: float = 0.55,
    initial_capital: float = INITIAL_CAPITAL,
    trade_size_pct: float = TRADE_SIZE_PCT,
    stop_loss_pct: float = STOP_LOSS_PCT,
    take_profit_pct: float = TAKE_PROFIT_PCT,
    fee: float = MAKER_FEE,
) -> dict:
    """Backtest the XGBoost model on df (should be test set only)."""
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    df = add_features(df.copy())
    df = df.dropna(subset=FEATURE_COLS)

    X = scaler.transform(df[FEATURE_COLS])
    proba = model.predict_proba(X)[:, 1]
    df["ml_signal"] = 0
    df.loc[proba >= confidence_threshold, "ml_signal"] = 1
    df.loc[proba <= (1 - confidence_threshold), "ml_signal"] = -1

    # Simulate trades
    capital = initial_capital
    position = 0.0
    entry_price = 0.0
    trades = []

    for ts, row in df.iterrows():
        price = row["close"]
        sig = row["ml_signal"]

        if position > 0:
            pnl_pct = (price - entry_price) / entry_price
            if pnl_pct <= -stop_loss_pct or pnl_pct >= take_profit_pct or sig == -1:
                proceeds = position * price * (1 - fee)
                pnl = proceeds - (position * entry_price * (1 + fee))
                capital += proceeds
                trades.append({"pnl": pnl, "pnl_pct": pnl_pct, "win": pnl > 0})
                position = 0.0

        if sig == 1 and position == 0:
            trade_capital = capital * trade_size_pct
            cost = trade_capital * (1 + fee)
            if cost <= capital:
                position = trade_capital / price
                entry_price = price
                capital -= cost

    if position > 0:
        price = df["close"].iloc[-1]
        proceeds = position * price * (1 - fee)
        pnl = proceeds - (position * entry_price * (1 + fee))
        capital += proceeds
        trades.append({"pnl": pnl, "pnl_pct": (price - entry_price) / entry_price, "win": pnl > 0})

    total_trades = len(trades)
    wins = sum(1 for t in trades if t["win"])
    win_rate = wins / total_trades if total_trades > 0 else 0
    total_return = (capital - initial_capital) / initial_capital
    pnl_list = [t["pnl"] for t in trades]
    sharpe = (np.mean(pnl_list) / (np.std(pnl_list) + 1e-10)) * np.sqrt(252) if len(pnl_list) > 1 else 0

    equity = initial_capital
    peak = initial_capital
    max_dd = 0.0
    for t in trades:
        equity += t["pnl"]
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / (peak + 1e-10))

    return {
        "strategy": "XGBoost ML",
        "total_trades": total_trades,
        "win_rate": round(win_rate, 4),
        "total_return": round(total_return, 4),
        "final_capital": round(capital, 2),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
    }


if __name__ == "__main__":
    # Load full BTC data
    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)

    # Test set only (never seen during training)
    df_test = df_full[df_full.index >= VALIDATION_START].copy()
    print(f"Test set: {df_test.index[0].date()} → {df_test.index[-1].date()} ({len(df_test):,} candles)\n")

    # ── ML backtest ───────────────────────────────────────────────────────────
    print("Running XGBoost ML backtest...")
    ml_result = run_ml_backtest(df_test)

    # ── Rule-based strategies on same test set ────────────────────────────────
    print("Running rule-based strategies on same test set...\n")
    rule_results = []
    for strategy in ALL_STRATEGIES:
        r = run_backtest(df_test, strategy)
        rule_results.append(r)

    # ── Print comparison ──────────────────────────────────────────────────────
    all_results = [ml_result] + rule_results
    df_res = pd.DataFrame(all_results)[["strategy","final_capital","total_return","win_rate","sharpe","max_drawdown","total_trades"]]
    df_res = df_res.sort_values("total_return", ascending=False).reset_index(drop=True)

    print("=" * 70)
    print(f"COMPARISON: ML vs Rule-Based  (Test period: {VALIDATION_START} → now)")
    print(f"Starting capital: ${INITIAL_CAPITAL}")
    print("=" * 70)
    print(f"\n{'#':<3} {'Strategy':<15} {'Final $':>8} {'Return':>8} {'WinRate':>8} {'Sharpe':>7} {'MaxDD':>7} {'Trades':>7}")
    print("-" * 70)
    for i, row in df_res.iterrows():
        marker = " << BEST" if i == 0 else ""
        print(f"{i+1:<3} {row['strategy']:<15} "
              f"${row['final_capital']:>7.2f} "
              f"{row['total_return']*100:>7.1f}% "
              f"{row['win_rate']*100:>7.1f}% "
              f"{row['sharpe']:>7.2f} "
              f"{row['max_drawdown']*100:>6.1f}% "
              f"{int(row['total_trades']):>7}{marker}")
    print("=" * 70)

    best = df_res.iloc[0]
    print(f"\nBEST: {best['strategy']} | Return: {best['total_return']*100:.1f}% | Win Rate: {best['win_rate']*100:.1f}%")
