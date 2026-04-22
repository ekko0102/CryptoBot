"""
LSTM Model for BTC price direction prediction.
Uses sequences of past candles to predict next 24h direction.
Trains on GPU (RTX 4060) and saves training plots.
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ml_features import add_features, make_target, FEATURE_COLS
from ml_model import VALIDATION_START

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN    = 72       # use last 72 hours (3 days) as input sequence
BATCH_SIZE = 512
EPOCHS     = 60
LR         = 1e-3
HIDDEN     = 128
NUM_LAYERS = 2
DROPOUT    = 0.3

MODEL_PATH  = "data/lstm_model.pt"
SCALER_PATH = "data/lstm_scaler.pkl"
PLOT_DIR    = "logs"


# ── Dataset ───────────────────────────────────────────────────────────────────
class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, i):
        return self.X[i : i + self.seq_len], self.y[i + self.seq_len]


# ── Model ─────────────────────────────────────────────────────────────────────
class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
        )
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])   # take last timestep
        out = self.drop(out)
        return self.fc(out)


# ── Training ──────────────────────────────────────────────────────────────────
def train_lstm(df: pd.DataFrame):
    print(f"\nDevice: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = add_features(df.copy())
    df["target"] = make_target(df, forward_periods=24)
    df = df.dropna(subset=FEATURE_COLS + ["target"])

    train = df[df.index < VALIDATION_START]
    test  = df[df.index >= VALIDATION_START]
    print(f"Train: {len(train):,}  |  Test: {len(test):,}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURE_COLS].values)
    y_train = train["target"].values
    X_test  = scaler.transform(test[FEATURE_COLS].values)
    y_test  = test["target"].values

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    train_ds = SequenceDataset(X_train, y_train, SEQ_LEN)
    test_ds  = SequenceDataset(X_test,  y_test,  SEQ_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = LSTMClassifier(len(FEATURE_COLS), HIDDEN, NUM_LAYERS, DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    print(f"\n{'Epoch':>6} {'Train Loss':>11} {'Val Loss':>10} {'Train Acc':>10} {'Val Acc':>9}")
    print("-" * 52)

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item() * len(yb)
            t_correct += (out.argmax(1) == yb).sum().item()
            t_total += len(yb)
        scheduler.step()

        # Validate
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                v_loss += criterion(out, yb).item() * len(yb)
                v_correct += (out.argmax(1) == yb).sum().item()
                v_total += len(yb)

        tl = t_loss / t_total
        vl = v_loss / v_total
        ta = t_correct / t_total
        va = v_correct / v_total

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)

        if va > best_val_acc:
            best_val_acc = va
            torch.save(model.state_dict(), MODEL_PATH)

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:>6}   {tl:>10.4f}   {vl:>9.4f}   {ta:>9.1%}   {va:>8.1%}")

    print(f"\nBest val accuracy: {best_val_acc:.1%}  (saved to {MODEL_PATH})")

    # ── Save training plots ───────────────────────────────────────────────────
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("LSTM Training — BTC/USDT 1h", fontsize=14, fontweight="bold")

    epochs_range = range(1, EPOCHS + 1)

    # Loss
    axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", color="#7c3aed")
    axes[0].plot(epochs_range, history["val_loss"],   label="Val Loss",   color="#f87171", linestyle="--")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs_range, [a * 100 for a in history["train_acc"]], label="Train Acc", color="#7c3aed")
    axes[1].plot(epochs_range, [a * 100 for a in history["val_acc"]],   label="Val Acc",   color="#f87171", linestyle="--")
    axes[1].axhline(y=50, color="gray", linestyle=":", alpha=0.5, label="Random (50%)")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "lstm_training.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training plot saved: {plot_path}")

    return model, history, best_val_acc


def evaluate_lstm(df_test: pd.DataFrame, confidence_threshold: float = 0.55) -> dict:
    """Full evaluation on test set with classification report."""
    from ml_features import add_features, FEATURE_COLS

    model = LSTMClassifier(len(FEATURE_COLS), HIDDEN, NUM_LAYERS, DROPOUT).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    df = add_features(df_test.copy())
    df["target"] = make_target(df, forward_periods=24)
    df = df.dropna(subset=FEATURE_COLS + ["target"])

    X = scaler.transform(df[FEATURE_COLS].values)
    y = df["target"].values

    ds = SequenceDataset(X, y, SEQ_LEN)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_proba, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb.to(DEVICE))
            proba = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            all_proba.extend(proba)
            all_preds.extend((proba >= 0.5).astype(int))
            all_labels.extend(yb.numpy())

    all_proba  = np.array(all_proba)
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    confident = all_proba >= confidence_threshold
    win_rate  = (all_labels[confident] == 1).mean() if confident.sum() > 0 else 0

    print(f"\n=== LSTM Test Results ===")
    print(f"Accuracy      : {acc:.1%}")
    print(f"Signals (>{confidence_threshold:.0%}): {confident.sum()} / {len(all_preds)}")
    print(f"Win Rate      : {win_rate:.1%}")
    print(classification_report(all_labels, all_preds, target_names=["down", "up"]))

    return {"accuracy": acc, "win_rate": win_rate, "n_signals": int(confident.sum()),
            "proba": all_proba, "labels": all_labels}


if __name__ == "__main__":
    print("Loading BTC data...")
    with open("data/BTC_USDT_1h.pkl", "rb") as f:
        df_full = pickle.load(f)
    print(f"{len(df_full):,} candles  ({df_full.index[0].date()} to {df_full.index[-1].date()})")

    model, history, best_acc = train_lstm(df_full)

    print("\nEvaluating on test set...")
    df_test = df_full[df_full.index >= VALIDATION_START].copy()
    evaluate_lstm(df_test)
