"""
LSTM Dual-Output — predicts r1 (next 1h return) and r24 (24h return).
Designed to feed predictions into RL as additional state features.
Uses Optuna to find best hyperparameters.
"""
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from ml_features import add_features, FEATURE_COLS
from ml_model import VALIDATION_START

DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRIALS     = 30
TUNE_EPOCHS  = 40
FINAL_EPOCHS = 120

MODEL_PATH         = "data/lstm_dual_model.pt"
SCALER_PATH        = "data/lstm_dual_scaler.pkl"
TARGET_SCALER_PATH = "data/lstm_dual_target_scaler.pkl"
PLOT_DIR           = "logs"

TARGET_COLS = ["r_1", "r_24"]


def make_dual_target(df: pd.DataFrame) -> pd.DataFrame:
    r1  = df["close"].shift(-1)  / df["close"] - 1
    r24 = df["close"].shift(-24) / df["close"] - 1
    return pd.DataFrame({"r_1": r1, "r_24": r24}, index=df.index)


class DualDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray, seq_len: int):
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, i):
        return self.X[i:i+self.seq_len], self.Y[i+self.seq_len]


class LSTMDual(nn.Module):
    def __init__(self, input_size, hidden, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, 2)  # [r1, r24]

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.drop(out)
        return self.fc(out)   # (batch, 2)


def prepare_data(df_full):
    df = add_features(df_full.copy())
    target_df = make_dual_target(df)
    df = pd.concat([df, target_df], axis=1)
    df = df.dropna(subset=FEATURE_COLS + TARGET_COLS)
    return df


def make_loaders(df, seq_len, batch_size):
    train = df[df.index < VALIDATION_START]
    split = int(len(train) * 0.80)
    tr, val = train.iloc[:split], train.iloc[split:]

    f_sc = StandardScaler()
    X_tr  = f_sc.fit_transform(tr[FEATURE_COLS].values)
    X_val = f_sc.transform(val[FEATURE_COLS].values)

    t_sc = StandardScaler()
    Y_tr  = t_sc.fit_transform(tr[TARGET_COLS].values)
    Y_val = t_sc.transform(val[TARGET_COLS].values)

    tr_ds  = DualDataset(X_tr,  Y_tr,  seq_len)
    val_ds = DualDataset(X_val, Y_val, seq_len)

    tr_loader  = DataLoader(tr_ds,  batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    return tr_loader, val_loader, f_sc, t_sc


def run_trial(df, seq_len, hidden, num_layers, dropout, lr, batch_size, epochs):
    tr_loader, val_loader, f_sc, t_sc = make_loaders(df, seq_len, batch_size)
    model = LSTMDual(len(FEATURE_COLS), hidden, num_layers, dropout).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.MSELoss()

    best_val_rmse = float("inf")
    for epoch in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb.to(DEVICE))
                preds.append(out.cpu().numpy())
                targets.append(yb.numpy())
        preds   = np.concatenate(preds)
        targets = np.concatenate(targets)
        val_rmse = np.sqrt(((preds - targets) ** 2).mean())

        # Penalise collapse
        if preds.std() < 0.01:
            return 999.0, model, f_sc, t_sc

        best_val_rmse = min(best_val_rmse, val_rmse)

    return best_val_rmse, model, f_sc, t_sc


def objective(trial, df):
    seq_len    = trial.suggest_categorical("seq_len",    [48, 72, 96, 168])
    hidden     = trial.suggest_categorical("hidden",     [128, 256, 512])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout    = trial.suggest_float("dropout", 0.1, 0.4, step=0.1)
    lr         = trial.suggest_float("lr", 5e-5, 3e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [256, 512])

    val_rmse, _, _, _ = run_trial(df, seq_len, hidden, num_layers, dropout, lr, batch_size, TUNE_EPOCHS)
    return val_rmse


def evaluate_on_test(model, f_sc, t_sc, df, seq_len):
    test = df[df.index >= VALIDATION_START]
    X_test    = f_sc.transform(test[FEATURE_COLS].values)
    Y_test_raw = test[TARGET_COLS].values

    test_ds = DualDataset(X_test, np.zeros((len(X_test), 2)), seq_len)
    loader  = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    raw_preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            out = model(xb.to(DEVICE))
            raw_preds.append(out.cpu().numpy())
    raw_preds = np.concatenate(raw_preds)
    pred_returns = t_sc.inverse_transform(raw_preds)   # (n, 2)

    actual = Y_test_raw[seq_len:seq_len + len(pred_returns)]
    pred   = pred_returns[:len(actual)]

    rmse_r1  = np.sqrt(mean_squared_error(actual[:, 0], pred[:, 0])) * 100
    rmse_r24 = np.sqrt(mean_squared_error(actual[:, 1], pred[:, 1])) * 100
    mae_r1   = mean_absolute_error(actual[:, 0], pred[:, 0]) * 100
    mae_r24  = mean_absolute_error(actual[:, 1], pred[:, 1]) * 100

    # Directional accuracy
    dir_r1  = (np.sign(pred[:, 0]) == np.sign(actual[:, 0])).mean()
    dir_r24 = (np.sign(pred[:, 1]) == np.sign(actual[:, 1])).mean()

    # Correlation (signal quality)
    corr_r1  = np.corrcoef(pred[:, 0], actual[:, 0])[0, 1]
    corr_r24 = np.corrcoef(pred[:, 1], actual[:, 1])[0, 1]

    print(f"\n=== LSTM Dual - Test Set ===")
    print(f"           {'r1 (1h)':>12}  {'r24 (24h)':>12}")
    print(f"RMSE     : {rmse_r1:>11.4f}%  {rmse_r24:>11.4f}%")
    print(f"MAE      : {mae_r1:>11.4f}%  {mae_r24:>11.4f}%")
    print(f"Dir Acc  : {dir_r1:>11.1%}  {dir_r24:>11.1%}")
    print(f"Corr     : {corr_r1:>11.4f}  {corr_r24:>11.4f}")

    # Signal quality: buy when r24 predicted >= +1.5%
    BUY_THR = 0.015
    buy_mask = pred[:, 1] >= BUY_THR
    n_signals = buy_mask.sum()
    if n_signals > 0:
        wr24 = (actual[buy_mask, 1] > 0).mean()
        avg_r24 = actual[buy_mask, 1].mean() * 100
        print(f"\nBuy signals (r24 >= +1.5%): {n_signals}")
        print(f"Win rate  : {wr24:.1%}")
        print(f"Avg r24   : {avg_r24:+.4f}%")

    return pred, actual, rmse_r1, rmse_r24, dir_r1, dir_r24


def save_plots(history, pred, actual, best_params):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("LSTM Dual Output: r1 (1h) + r24 (24h) Prediction", fontsize=14, fontweight="bold")

    # Training curve
    axes[0, 0].plot(history["train_rmse"], label="Train RMSE", color="#7c3aed")
    axes[0, 0].plot(history["val_rmse"],   label="Val RMSE",   color="#f87171", linestyle="--")
    axes[0, 0].set_title("Training Curve")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("RMSE (scaled)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # r1: Predicted vs Actual
    sample = min(2000, len(pred))
    axes[0, 1].scatter(actual[:sample, 0] * 100, pred[:sample, 0] * 100,
                       alpha=0.15, s=4, color="#7c3aed")
    lim = max(abs(actual[:sample, 0] * 100).max(), abs(pred[:sample, 0] * 100).max())
    axes[0, 1].plot([-lim, lim], [-lim, lim], "r--", linewidth=1)
    axes[0, 1].set_title("r1 (1h): Predicted vs Actual")
    axes[0, 1].set_xlabel("Actual (%)")
    axes[0, 1].set_ylabel("Predicted (%)")
    axes[0, 1].grid(alpha=0.3)

    # r24: Predicted vs Actual
    axes[1, 0].scatter(actual[:sample, 1] * 100, pred[:sample, 1] * 100,
                       alpha=0.15, s=4, color="#7c3aed")
    lim24 = max(abs(actual[:sample, 1] * 100).max(), abs(pred[:sample, 1] * 100).max())
    axes[1, 0].plot([-lim24, lim24], [-lim24, lim24], "r--", linewidth=1)
    axes[1, 0].set_title("r24 (24h): Predicted vs Actual")
    axes[1, 0].set_xlabel("Actual (%)")
    axes[1, 0].set_ylabel("Predicted (%)")
    axes[1, 0].grid(alpha=0.3)

    # Prediction distributions
    axes[1, 1].hist(pred[:, 0] * 100,   bins=60, alpha=0.6, color="#7c3aed", label="pred r1")
    axes[1, 1].hist(actual[:, 0] * 100, bins=60, alpha=0.4, color="#a78bfa", label="actual r1")
    axes[1, 1].hist(pred[:, 1] * 100,   bins=60, alpha=0.6, color="#f87171", label="pred r24")
    axes[1, 1].hist(actual[:, 1] * 100, bins=60, alpha=0.4, color="#fca5a5", label="actual r24")
    axes[1, 1].set_title("Return Distributions")
    axes[1, 1].set_xlabel("Return (%)")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    param_txt = (f"Best: seq={best_params['seq_len']} hidden={best_params['hidden']} "
                 f"layers={best_params['num_layers']} drop={best_params['dropout']:.1f} "
                 f"lr={best_params['lr']:.2e}")
    fig.text(0.5, 0.01, param_txt, ha="center", fontsize=9, color="gray")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    path = os.path.join(PLOT_DIR, "lstm_dual.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {path}")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Targets: r1 (1h) + r24 (24h) | Running {N_TRIALS} Optuna trials...\n")

    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)

    df = prepare_data(df_full)
    trial_rmses = []

    def wrapped_objective(trial):
        val = objective(trial, df)
        trial_rmses.append(val)
        best = min(trial_rmses)
        print(f"Trial {len(trial_rmses):>3}/{N_TRIALS}  val_rmse={val:.4f}  best={best:.4f}  "
              f"seq={trial.params['seq_len']} hidden={trial.params['hidden']} "
              f"layers={trial.params['num_layers']} drop={trial.params['dropout']:.1f} "
              f"lr={trial.params['lr']:.2e}")
        return val

    study = optuna.create_study(direction="minimize")
    study.optimize(wrapped_objective, n_trials=N_TRIALS)

    best = study.best_params
    print(f"\nBest params: {best}")
    print(f"Best val RMSE: {study.best_value:.4f}")

    # Retrain best model with full epochs + track history
    print(f"\nRetraining best model with {FINAL_EPOCHS} epochs...")
    tr_loader, val_loader, f_sc, t_sc = make_loaders(df, best["seq_len"], best["batch_size"])
    model = LSTMDual(len(FEATURE_COLS), best["hidden"], best["num_layers"], best["dropout"]).to(DEVICE)
    opt  = torch.optim.Adam(model.parameters(), lr=best["lr"], weight_decay=1e-4)
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FINAL_EPOCHS)
    crit = nn.MSELoss()

    history = {"train_rmse": [], "val_rmse": []}
    best_val = float("inf")

    print(f"\n{'Epoch':>6} {'Train RMSE':>11} {'Val RMSE':>10}")
    print("-" * 32)

    for epoch in range(1, FINAL_EPOCHS + 1):
        model.train()
        t_preds, t_tgts = [], []
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            t_preds.append(out.detach().cpu().numpy())
            t_tgts.append(yb.cpu().numpy())
        sch.step()
        t_rmse = np.sqrt(((np.concatenate(t_preds) - np.concatenate(t_tgts)) ** 2).mean())

        model.eval()
        v_preds, v_tgts = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb.to(DEVICE))
                v_preds.append(out.cpu().numpy())
                v_tgts.append(yb.numpy())
        v_rmse = np.sqrt(((np.concatenate(v_preds) - np.concatenate(v_tgts)) ** 2).mean())

        history["train_rmse"].append(t_rmse)
        history["val_rmse"].append(v_rmse)

        if v_rmse < best_val:
            best_val = v_rmse
            torch.save(model.state_dict(), MODEL_PATH)

        if epoch % 10 == 0 or epoch == 1:
            print(f"{epoch:>6}   {t_rmse:>10.4f}   {v_rmse:>9.4f}")

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(f_sc, f)
    with open(TARGET_SCALER_PATH, "wb") as f:
        pickle.dump(t_sc, f)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    pred, actual, rmse_r1, rmse_r24, dir_r1, dir_r24 = evaluate_on_test(model, f_sc, t_sc, df, best["seq_len"])

    save_plots(history, pred, actual, best)
    print(f"\nDone! Model saved to {MODEL_PATH}")
