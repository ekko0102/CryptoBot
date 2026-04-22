"""
LSTM Regression Model — predicts 24h future return % instead of up/down binary.
Reports RMSE, MAE, and generates buy signals when predicted return > threshold.
Uses best hyperparams found by Optuna: seq=72, hidden=256, layers=3, dropout=0.3
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ml_features import add_features, FEATURE_COLS
from ml_model import VALIDATION_START

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN    = 72
BATCH_SIZE = 512
EPOCHS     = 80
LR         = 4.93e-3
HIDDEN     = 256
NUM_LAYERS = 3
DROPOUT    = 0.30

BUY_THRESHOLD  =  0.015   # predict >+1.5% → buy signal
SELL_THRESHOLD = -0.015   # predict <-1.5% → ignore / avoid

MODEL_PATH  = "data/lstm_reg_model.pt"
SCALER_PATH = "data/lstm_reg_scaler.pkl"
TARGET_SCALER_PATH = "data/lstm_reg_target_scaler.pkl"
PLOT_DIR    = "logs"


def make_target_return(df: pd.DataFrame, forward_periods: int = 24) -> pd.Series:
    """Future return % as float (regression target)."""
    return df["close"].shift(-forward_periods) / df["close"] - 1


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, i):
        return self.X[i:i+self.seq_len], self.y[i+self.seq_len]


class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.drop(out)
        return self.fc(out).squeeze(-1)


def train_lstm_regressor(df: pd.DataFrame):
    print(f"\nDevice: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = add_features(df.copy())
    df["target"] = make_target_return(df, forward_periods=24)
    df = df.dropna(subset=FEATURE_COLS + ["target"])

    train = df[df.index < VALIDATION_START]
    test  = df[df.index >= VALIDATION_START]
    print(f"Train: {len(train):,}  |  Test: {len(test):,}")

    feature_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(train[FEATURE_COLS].values)
    X_test  = feature_scaler.transform(test[FEATURE_COLS].values)

    # Scale target too (return % has small range, helps training)
    target_scaler = StandardScaler()
    y_train = target_scaler.fit_transform(train["target"].values.reshape(-1, 1)).ravel()
    y_test_raw = test["target"].values  # keep raw for RMSE in % terms

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(feature_scaler, f)
    with open(TARGET_SCALER_PATH, "wb") as f:
        pickle.dump(target_scaler, f)

    train_ds = SequenceDataset(X_train, y_train, SEQ_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model     = LSTMRegressor(len(FEATURE_COLS), HIDDEN, NUM_LAYERS, DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    history = {"train_rmse": [], "val_rmse": []}
    best_val_rmse = float("inf")

    # Build val loader from last 20% of train
    split = int(len(X_train) * 0.80)
    val_ds = SequenceDataset(X_train[split:], y_train[split:], SEQ_LEN)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\n{'Epoch':>6} {'Train RMSE':>11} {'Val RMSE':>10}")
    print("-" * 32)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_preds, t_targets = [], []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_preds.extend(out.detach().cpu().numpy())
            t_targets.extend(yb.cpu().numpy())
        scheduler.step()

        t_rmse = np.sqrt(mean_squared_error(t_targets, t_preds))

        model.eval()
        v_preds, v_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb.to(DEVICE))
                v_preds.extend(out.cpu().numpy())
                v_targets.extend(yb.numpy())
        v_rmse = np.sqrt(mean_squared_error(v_targets, v_preds))

        history["train_rmse"].append(t_rmse)
        history["val_rmse"].append(v_rmse)

        if v_rmse < best_val_rmse:
            best_val_rmse = v_rmse
            torch.save(model.state_dict(), MODEL_PATH)

        if epoch % 10 == 0 or epoch == 1:
            print(f"{epoch:>6}   {t_rmse:>10.4f}   {v_rmse:>9.4f}")

    print(f"\nBest val RMSE (scaled): {best_val_rmse:.4f}")

    # ── Test set evaluation ───────────────────────────────────────────────────
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    test_ds = SequenceDataset(X_test, np.zeros(len(X_test)), SEQ_LEN)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    raw_preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            out = model(xb.to(DEVICE))
            raw_preds.extend(out.cpu().numpy())

    # Inverse-transform predictions to real % returns
    pred_returns = target_scaler.inverse_transform(
        np.array(raw_preds).reshape(-1, 1)
    ).ravel()

    # Align with test labels (offset by SEQ_LEN due to dataset windowing)
    actual_returns = y_test_raw[SEQ_LEN:]
    pred_returns   = pred_returns[:len(actual_returns)]

    rmse_pct = np.sqrt(mean_squared_error(actual_returns, pred_returns)) * 100
    mae_pct  = mean_absolute_error(actual_returns, pred_returns) * 100

    print(f"\n=== LSTM Regressor — Test Set ===")
    print(f"RMSE : {rmse_pct:.4f}%")
    print(f"MAE  : {mae_pct:.4f}%")

    # Signal quality
    buy_mask  = pred_returns >= BUY_THRESHOLD
    n_signals = buy_mask.sum()
    if n_signals > 0:
        win_rate = (actual_returns[buy_mask] > 0).mean()
        avg_gain = actual_returns[buy_mask].mean() * 100
        print(f"\nBuy signals (pred >= +{BUY_THRESHOLD:.1%}): {n_signals}")
        print(f"Win rate on signals : {win_rate:.1%}")
        print(f"Avg actual return   : {avg_gain:+.4f}%")
    else:
        print(f"\nNo buy signals at threshold {BUY_THRESHOLD:.1%}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("LSTM Regressor — BTC/USDT 24h Return Prediction", fontsize=14, fontweight="bold")

    # Training curve
    epochs_range = range(1, EPOCHS + 1)
    axes[0].plot(epochs_range, history["train_rmse"], label="Train RMSE", color="#7c3aed")
    axes[0].plot(epochs_range, history["val_rmse"],   label="Val RMSE",   color="#f87171", linestyle="--")
    axes[0].set_title("Training Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("RMSE (scaled)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Predicted vs Actual scatter
    sample = min(2000, len(pred_returns))
    axes[1].scatter(actual_returns[:sample] * 100, pred_returns[:sample] * 100,
                    alpha=0.2, s=5, color="#7c3aed")
    lim = max(abs(actual_returns[:sample] * 100).max(), abs(pred_returns[:sample] * 100).max())
    axes[1].plot([-lim, lim], [-lim, lim], "r--", linewidth=1, label="Perfect prediction")
    axes[1].set_title(f"Predicted vs Actual\nRMSE={rmse_pct:.3f}%  MAE={mae_pct:.3f}%")
    axes[1].set_xlabel("Actual Return (%)")
    axes[1].set_ylabel("Predicted Return (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Prediction distribution
    axes[2].hist(pred_returns * 100, bins=80, color="#7c3aed", alpha=0.7, label="Predicted")
    axes[2].hist(actual_returns * 100, bins=80, color="#f87171", alpha=0.5, label="Actual")
    axes[2].axvline(x=BUY_THRESHOLD * 100,  color="green",  linestyle="--", label=f"Buy threshold (+{BUY_THRESHOLD:.1%})")
    axes[2].axvline(x=SELL_THRESHOLD * 100, color="orange", linestyle="--", label=f"Sell threshold ({SELL_THRESHOLD:.1%})")
    axes[2].set_title("Return Distribution")
    axes[2].set_xlabel("Return (%)")
    axes[2].set_ylabel("Count")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "lstm_regressor.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved: {plot_path}")

    return {
        "rmse_pct": rmse_pct,
        "mae_pct": mae_pct,
        "n_signals": int(n_signals),
        "win_rate": float(win_rate) if n_signals > 0 else 0,
    }


if __name__ == "__main__":
    print("Loading BTC data...")
    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)
    print(f"{len(df_full):,} candles  ({df_full.index[0].date()} to {df_full.index[-1].date()})")

    results = train_lstm_regressor(df_full)
    print("\nDone!")
