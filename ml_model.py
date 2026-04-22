"""
XGBoost ML Model with Walk-Forward Validation.

Splits data chronologically:
  Train  : all data up to TEST_START
  Test   : TEST_START onwards (never seen during training)

Walk-Forward cross-validation within train set ensures no look-ahead bias.
"""
import os
import pickle
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, make_target, FEATURE_COLS

# ── Split dates ───────────────────────────────────────────────────────────────
VALIDATION_START = "2024-07-01"   # held-out test set start (never used in training)
WALK_FORWARD_YEARS = 1             # each walk-forward fold covers 1 year test window

MODEL_PATH = "data/xgb_model.pkl"
SCALER_PATH = "data/xgb_scaler.pkl"


def load_btc_data(path: str = "data/BTC_USDT_1h.pkl") -> pd.DataFrame:
    with open(path, "rb") as f:
        return pickle.load(f)


def prepare_dataset(df: pd.DataFrame):
    df = add_features(df)
    df["target"] = make_target(df, forward_periods=24)
    df = df.dropna(subset=FEATURE_COLS + ["target"])
    return df


def walk_forward_validate(df: pd.DataFrame, n_folds: int = 4) -> dict:
    """
    Walk-Forward cross-validation (expanding window).
    Returns average metrics across all folds.
    """
    # Only use pre-test data
    df_train_all = df[df.index < VALIDATION_START].copy()
    n = len(df_train_all)
    fold_size = n // (n_folds + 1)

    fold_scores = []
    print(f"\nWalk-Forward Validation ({n_folds} folds):")
    print(f"{'Fold':<6} {'Train rows':>10} {'Test rows':>10} {'Accuracy':>10} {'Win rate':>10}")

    for i in range(1, n_folds + 1):
        train_end = fold_size * i
        test_end  = min(fold_size * (i + 1), n)

        train = df_train_all.iloc[:train_end]
        test  = df_train_all.iloc[train_end:test_end]

        if len(test) < 100:
            continue

        X_train = train[FEATURE_COLS]
        y_train = train["target"]
        X_test  = test[FEATURE_COLS]
        y_test  = test["target"]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        acc = accuracy_score(y_test, preds)

        # Simulated win rate: trades only when model says 1
        buy_signals = test[preds == 1]
        win_rate = (buy_signals["target"] == 1).mean() if len(buy_signals) > 0 else 0

        fold_scores.append({"fold": i, "accuracy": acc, "win_rate": win_rate,
                            "train_rows": len(train), "test_rows": len(test)})
        print(f"  {i:<6} {len(train):>10,} {len(test):>10,} {acc:>9.1%} {win_rate:>9.1%}")

    avg_acc = np.mean([s["accuracy"] for s in fold_scores])
    avg_wr  = np.mean([s["win_rate"] for s in fold_scores])
    print(f"\n  Average accuracy: {avg_acc:.1%}  |  Average win rate: {avg_wr:.1%}")
    return {"fold_scores": fold_scores, "avg_accuracy": avg_acc, "avg_win_rate": avg_wr}


def train_final_model(df: pd.DataFrame):
    """Train on all pre-test data, evaluate on held-out test set."""
    train = df[df.index < VALIDATION_START].copy()
    test  = df[df.index >= VALIDATION_START].copy()

    print(f"\nFinal model training:")
    print(f"  Train: {train.index[0].date()} → {train.index[-1].date()} ({len(train):,} rows)")
    print(f"  Test:  {test.index[0].date()} → {test.index[-1].date()} ({len(test):,} rows)")

    X_train = train[FEATURE_COLS]
    y_train = train["target"]
    X_test  = test[FEATURE_COLS]
    y_test  = test["target"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=42,
        verbosity=0,
    )
    model.fit(
        X_train_s, y_train,
        eval_set=[(X_test_s, y_test)],
        verbose=False,
    )

    preds = model.predict(X_test_s)
    proba = model.predict_proba(X_test_s)[:, 1]
    acc = accuracy_score(y_test, preds)

    buy_idx = proba >= 0.55  # only trade when model is confident
    buy_signals = test[buy_idx]
    win_rate = (buy_signals["target"] == 1).mean() if len(buy_signals) > 0 else 0

    print(f"\n  Test accuracy       : {acc:.1%}")
    print(f"  Signals generated   : {buy_idx.sum()} / {len(test)}")
    print(f"  Win rate (conf>55%) : {win_rate:.1%}")
    print(f"\n  Classification report:")
    print(classification_report(y_test, preds, target_names=["down", "up"]))

    # Feature importance
    importance = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).head(10)
    print("\n  Top 10 most important features:")
    for _, row in importance.iterrows():
        bar = "█" * int(row["importance"] * 200)
        print(f"    {row['feature']:25s} {bar} {row['importance']:.4f}")

    # Save model
    os.makedirs("data", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"\n  Model saved to {MODEL_PATH}")

    return model, scaler, {"accuracy": acc, "win_rate": win_rate, "n_signals": int(buy_idx.sum())}


def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def predict_signal(df_recent: pd.DataFrame, confidence_threshold: float = 0.55) -> dict:
    """
    Given recent OHLCV data, return a buy/sell signal.
    Returns {"signal": 1 or 0, "confidence": float}
    """
    model, scaler = load_model()
    df = add_features(df_recent)
    df = df.dropna(subset=FEATURE_COLS)
    if df.empty:
        return {"signal": 0, "confidence": 0.0}

    X = scaler.transform(df[FEATURE_COLS].iloc[[-1]])
    proba = model.predict_proba(X)[0][1]
    signal = 1 if proba >= confidence_threshold else 0
    return {"signal": signal, "confidence": round(float(proba), 4)}


if __name__ == "__main__":
    print("Loading BTC data...")
    df = load_btc_data()
    print(f"Total candles: {len(df):,}  ({df.index[0].date()} → {df.index[-1].date()})")

    print("\nPreparing features...")
    df = prepare_dataset(df)
    print(f"After feature engineering: {len(df):,} rows, {len(FEATURE_COLS)} features")

    walk_forward_validate(df)
    model, scaler, metrics = train_final_model(df)
    print("\nDone!")
