"""
LSTM Seq2Seq — predicts the next 24 K-bar cumulative returns.
Output shape: (batch, 24) where output[h] = close[t+h+1] / close[t] - 1

Uses Optuna to search best seq_len, hidden, num_layers, dropout, lr, batch_size.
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

from ml_features import add_features, FEATURE_COLS
from ml_model import VALIDATION_START

DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HORIZON      = 24        # predict next 24 K-bars
N_TRIALS     = 30
TUNE_EPOCHS  = 40        # fast per trial
FINAL_EPOCHS = 120       # best model retrained
BUY_THRESHOLD = 0.015    # predicted r₂₄ >= +1.5% → buy signal

MODEL_PATH         = "data/lstm_s2s_model.pt"
SCALER_PATH        = "data/lstm_s2s_scaler.pkl"
TARGET_SCALER_PATH = "data/lstm_s2s_target_scaler.pkl"
PLOT_DIR           = "logs"


def make_multistep_target(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Returns DataFrame of shape (n, horizon): cumulative returns for each future step."""
    targets = {}
    for h in range(1, horizon + 1):
        targets[f"r_{h}"] = df["close"].shift(-h) / df["close"] - 1
    return pd.DataFrame(targets, index=df.index)


TARGET_COLS = [f"r_{h}" for h in range(1, HORIZON + 1)]


class Seq2SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray, seq_len: int):
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, i):
        return self.X[i:i+self.seq_len], self.Y[i+self.seq_len]


class LSTMSeq2Seq(nn.Module):
    def __init__(self, input_size, hidden, num_layers, dropout, horizon):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.drop(out)
        return self.fc(out)   # (batch, horizon)


def prepare_data(df_full):
    df = add_features(df_full.copy())
    target_df = make_multistep_target(df, HORIZON)
    df = pd.concat([df, target_df], axis=1)
    df = df.dropna(subset=FEATURE_COLS + TARGET_COLS)
    return df


def make_loaders(df, seq_len, batch_size, feature_scaler=None, target_scaler=None, fit=False):
    train = df[df.index < VALIDATION_START]
    split = int(len(train) * 0.80)
    tr, val = train.iloc[:split], train.iloc[split:]

    X_tr_raw = tr[FEATURE_COLS].values
    X_val_raw = val[FEATURE_COLS].values
    Y_tr_raw = tr[TARGET_COLS].values
    Y_val_raw = val[TARGET_COLS].values

    if fit or feature_scaler is None:
        feature_scaler = StandardScaler()
        X_tr = feature_scaler.fit_transform(X_tr_raw)
    else:
        X_tr = feature_scaler.transform(X_tr_raw)
    X_val = feature_scaler.transform(X_val_raw)

    if fit or target_scaler is None:
        target_scaler = StandardScaler()
        Y_tr = target_scaler.fit_transform(Y_tr_raw)
    else:
        Y_tr = target_scaler.transform(Y_tr_raw)
    Y_val = target_scaler.transform(Y_val_raw)

    tr_ds  = Seq2SeqDataset(X_tr,  Y_tr,  seq_len)
    val_ds = Seq2SeqDataset(X_val, Y_val, seq_len)

    tr_loader  = DataLoader(tr_ds,  batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return tr_loader, val_loader, feature_scaler, target_scaler


def run_trial(df, seq_len, hidden, num_layers, dropout, lr, batch_size, epochs, fit=True):
    tr_loader, val_loader, f_sc, t_sc = make_loaders(
        df, seq_len, batch_size, fit=fit
    )
    model = LSTMSeq2Seq(len(FEATURE_COLS), hidden, num_layers, dropout, HORIZON).to(DEVICE)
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
        # Penalise collapsed predictions (std near zero = predicting constant)
        pred_std = preds.std()
        if pred_std < 0.01:
            val_rmse = 999.0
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
    return val_rmse  # minimize


def evaluate_on_test(model, feature_scaler, target_scaler, df, seq_len):
    test = df[df.index >= VALIDATION_START]
    X_test = feature_scaler.transform(test[FEATURE_COLS].values)
    Y_test_raw = test[TARGET_COLS].values  # actual cumulative returns

    test_ds = Seq2SeqDataset(X_test, np.zeros((len(X_test), HORIZON)), seq_len)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    raw_preds = []
    model.eval()
    with torch.no_grad():
        for xb, _ in test_loader:
            out = model(xb.to(DEVICE))
            raw_preds.append(out.cpu().numpy())
    raw_preds = np.concatenate(raw_preds)

    # Inverse-transform
    pred_returns = target_scaler.inverse_transform(raw_preds)  # (n, 24)
    actual_returns = Y_test_raw[seq_len:seq_len + len(pred_returns)]
    pred_returns   = pred_returns[:len(actual_returns)]

    # RMSE per horizon step
    rmse_per_step = []
    for h in range(HORIZON):
        rmse_h = np.sqrt(((pred_returns[:, h] - actual_returns[:, h]) ** 2).mean()) * 100
        rmse_per_step.append(rmse_h)

    overall_rmse = np.mean(rmse_per_step)
    mae_h24 = np.abs(pred_returns[:, -1] - actual_returns[:, -1]).mean() * 100

    # Signal quality at horizon 24
    buy_mask = pred_returns[:, -1] >= BUY_THRESHOLD
    n_signals = buy_mask.sum()
    win_rate = float((actual_returns[buy_mask, -1] > 0).mean()) if n_signals > 0 else 0
    avg_return = float(actual_returns[buy_mask, -1].mean() * 100) if n_signals > 0 else 0

    print(f"\n=== LSTM Seq2Seq - Test Set ===")
    print(f"Avg RMSE across all 24 steps : {overall_rmse:.4f}%")
    print(f"MAE at hour 24               : {mae_h24:.4f}%")
    print(f"RMSE by step (h1~h24):")
    step_str = "  " + "  ".join([f"h{h+1}:{rmse_per_step[h]:.2f}%" for h in range(0, HORIZON, 4)])
    print(step_str)
    print(f"\nBuy signals (r24 pred >= +{BUY_THRESHOLD:.1%}): {n_signals}")
    if n_signals > 0:
        print(f"Win rate on signals : {win_rate:.1%}")
        print(f"Avg actual return   : {avg_return:+.4f}%")

    return pred_returns, actual_returns, rmse_per_step


def save_plots(history, pred_returns, actual_returns, rmse_per_step, best_params):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("LSTM Seq2Seq — BTC/USDT 24-Step Return Prediction", fontsize=14, fontweight="bold")

    # Training curve
    axes[0, 0].plot(history["train_rmse"], label="Train RMSE", color="#7c3aed")
    axes[0, 0].plot(history["val_rmse"],   label="Val RMSE",   color="#f87171", linestyle="--")
    axes[0, 0].set_title("Training Curve")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("RMSE (scaled)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # RMSE per horizon step
    axes[0, 1].plot(range(1, HORIZON+1), rmse_per_step, color="#7c3aed", marker="o", markersize=4)
    axes[0, 1].set_title("RMSE vs Prediction Horizon")
    axes[0, 1].set_xlabel("Hours Ahead")
    axes[0, 1].set_ylabel("RMSE (%)")
    axes[0, 1].grid(alpha=0.3)

    # Predicted vs Actual at hour 24
    sample = min(1500, len(pred_returns))
    axes[1, 0].scatter(actual_returns[:sample, -1] * 100, pred_returns[:sample, -1] * 100,
                       alpha=0.2, s=5, color="#7c3aed")
    lim = max(abs(actual_returns[:sample, -1] * 100).max(), abs(pred_returns[:sample, -1] * 100).max())
    axes[1, 0].plot([-lim, lim], [-lim, lim], "r--", linewidth=1, label="Perfect")
    axes[1, 0].set_title("Predicted vs Actual (Hour 24)")
    axes[1, 0].set_xlabel("Actual Return (%)")
    axes[1, 0].set_ylabel("Predicted Return (%)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Mean predicted path vs actual (average across all test samples)
    mean_pred   = pred_returns.mean(axis=0) * 100
    mean_actual = actual_returns.mean(axis=0) * 100
    axes[1, 1].plot(range(1, HORIZON+1), mean_pred,   label="Mean Predicted", color="#7c3aed", marker="o", markersize=3)
    axes[1, 1].plot(range(1, HORIZON+1), mean_actual, label="Mean Actual",    color="#f87171", marker="o", markersize=3, linestyle="--")
    axes[1, 1].axhline(y=0, color="gray", linestyle=":", alpha=0.5)
    axes[1, 1].set_title("Mean Predicted Path vs Actual")
    axes[1, 1].set_xlabel("Hours Ahead")
    axes[1, 1].set_ylabel("Mean Cumulative Return (%)")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    # Annotate best params
    param_txt = (f"Best: seq={best_params['seq_len']} hidden={best_params['hidden']} "
                 f"layers={best_params['num_layers']} drop={best_params['dropout']:.1f} "
                 f"lr={best_params['lr']:.2e}")
    fig.text(0.5, 0.01, param_txt, ha="center", fontsize=9, color="gray")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    path = os.path.join(PLOT_DIR, "lstm_seq2seq.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {path}")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Horizon: {HORIZON} steps | Running {N_TRIALS} Optuna trials...\n")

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

    # Retrain best model with more epochs + track history
    print(f"\nRetraining best model with {FINAL_EPOCHS} epochs...")
    tr_loader, val_loader, f_sc, t_sc = make_loaders(
        df, best["seq_len"], best["batch_size"], fit=True
    )
    model = LSTMSeq2Seq(len(FEATURE_COLS), best["hidden"], best["num_layers"],
                        best["dropout"], HORIZON).to(DEVICE)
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

    # Save scalers
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(f_sc, f)
    with open(TARGET_SCALER_PATH, "wb") as f:
        pickle.dump(t_sc, f)

    # Load best checkpoint and evaluate on test set
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    pred_returns, actual_returns, rmse_per_step = evaluate_on_test(model, f_sc, t_sc, df, best["seq_len"])

    save_plots(history, pred_returns, actual_returns, rmse_per_step, best)
    print("\nDone! Model saved to", MODEL_PATH)
