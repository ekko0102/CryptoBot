"""
Optuna hyperparameter search for LSTM model.
Automatically tries 30 combinations and finds the best configuration.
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
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

from ml_features import add_features, make_target, FEATURE_COLS
from ml_model import VALIDATION_START

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRIALS  = 30
EPOCHS    = 40     # faster per trial; best model retrained with 80 epochs
PLOT_DIR  = "logs"
BEST_PATH = "data/lstm_best_model.pt"
BEST_SCALER_PATH = "data/lstm_best_scaler.pkl"


class SequenceDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, seq_len):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.seq_len = seq_len
    def __len__(self):
        return len(self.X) - self.seq_len
    def __getitem__(self, i):
        return self.X[i:i+self.seq_len], self.y[i+self.seq_len]


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, 2)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(self.norm(out[:, -1, :])))


def make_loaders(df_full, seq_len, batch_size):
    df = add_features(df_full.copy())
    df["target"] = make_target(df, forward_periods=24)
    df = df.dropna(subset=FEATURE_COLS + ["target"])

    train = df[df.index < VALIDATION_START]
    # Use last 20% of train as validation for tuning (never use test set)
    split = int(len(train) * 0.80)
    tr, val = train.iloc[:split], train.iloc[split:]

    scaler = StandardScaler()
    X_tr  = scaler.fit_transform(tr[FEATURE_COLS].values)
    y_tr  = tr["target"].values
    X_val = scaler.transform(val[FEATURE_COLS].values)
    y_val = val["target"].values

    tr_ds  = SequenceDataset(X_tr, y_tr, seq_len)
    val_ds = SequenceDataset(X_val, y_val, seq_len)

    tr_loader  = DataLoader(tr_ds,  batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    return tr_loader, val_loader, scaler


def run_trial(df_full, seq_len, hidden, num_layers, dropout, lr, batch_size, epochs=EPOCHS):
    tr_loader, val_loader, scaler = make_loaders(df_full, seq_len, batch_size)
    model = LSTMClassifier(len(FEATURE_COLS), hidden, num_layers, dropout).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()

    best_val_acc = 0.0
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
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb.to(DEVICE))
                correct += (out.argmax(1) == yb.to(DEVICE)).sum().item()
                total   += len(yb)
        val_acc = correct / total
        best_val_acc = max(best_val_acc, val_acc)

    return best_val_acc, model, scaler


def objective(trial, df_full):
    seq_len    = trial.suggest_categorical("seq_len",    [48, 72, 96, 168])
    hidden     = trial.suggest_categorical("hidden",     [64, 128, 256])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout    = trial.suggest_float("dropout", 0.2, 0.6, step=0.1)
    lr         = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [256, 512, 1024])

    val_acc, _, _ = run_trial(df_full, seq_len, hidden, num_layers, dropout, lr, batch_size)
    return val_acc


def plot_optuna_results(study, trial_accs):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Optuna LSTM Hyperparameter Search", fontsize=14, fontweight="bold")

    # Trial history
    accs = [t * 100 for t in trial_accs]
    best_so_far = [max(accs[:i+1]) for i in range(len(accs))]
    axes[0].scatter(range(1, len(accs)+1), accs, alpha=0.6, color="#7c3aed", s=40, label="Trial val acc")
    axes[0].plot(range(1, len(best_so_far)+1), best_so_far, color="#f87171", linewidth=2, label="Best so far")
    axes[0].axhline(y=52.5, color="gray", linestyle=":", alpha=0.5, label="Baseline (52.5%)")
    axes[0].set_xlabel("Trial #")
    axes[0].set_ylabel("Val Accuracy (%)")
    axes[0].set_title("Search Progress")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Parameter importance (top params by variance of objective)
    params = ["seq_len", "hidden", "num_layers", "dropout", "lr", "batch_size"]
    importances = []
    for p in params:
        vals = [t.params[p] for t in study.trials if t.value is not None]
        obj_vals = [t.value for t in study.trials if t.value is not None]
        if len(set(vals)) > 1:
            corr = np.corrcoef(
                pd.factorize(vals)[0] if isinstance(vals[0], str) else vals,
                obj_vals
            )[0, 1]
            importances.append(abs(corr))
        else:
            importances.append(0)

    colors = ["#7c3aed" if i == importances.index(max(importances)) else "#a78bfa" for i in range(len(params))]
    axes[1].barh(params, importances, color=colors)
    axes[1].set_xlabel("Correlation with Val Accuracy")
    axes[1].set_title("Parameter Importance")
    axes[1].grid(alpha=0.3, axis="x")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "optuna_search.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Optuna plot saved: {path}")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Running {N_TRIALS} trials...\n")

    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)

    trial_accs = []

    def wrapped_objective(trial):
        val = objective(trial, df_full)
        trial_accs.append(val)
        best = max(trial_accs)
        print(f"Trial {len(trial_accs):>3}/{N_TRIALS}  val_acc={val:.1%}  best={best:.1%}  "
              f"seq={trial.params['seq_len']} hidden={trial.params['hidden']} "
              f"layers={trial.params['num_layers']} drop={trial.params['dropout']:.1f} "
              f"lr={trial.params['lr']:.2e}")
        return val

    study = optuna.create_study(direction="maximize")
    study.optimize(wrapped_objective, n_trials=N_TRIALS)

    best = study.best_params
    print(f"\nBest params: {best}")
    print(f"Best val acc: {study.best_value:.1%}")

    # Retrain best model with more epochs
    print(f"\nRetraining best model with 80 epochs...")
    val_acc, model, scaler = run_trial(
        df_full,
        seq_len    = best["seq_len"],
        hidden     = best["hidden"],
        num_layers = best["num_layers"],
        dropout    = best["dropout"],
        lr         = best["lr"],
        batch_size = best["batch_size"],
        epochs     = 80,
    )
    torch.save(model.state_dict(), BEST_PATH)
    with open(BEST_SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Best model saved. Final val acc: {val_acc:.1%}")

    plot_optuna_results(study, trial_accs)
    print("\nDone! Run ml_backtest.py to compare with XGBoost.")
