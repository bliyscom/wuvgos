#!/usr/bin/env python3
"""
Task 3: PyTorch LSTM Prognostics & Remaining Useful Life (RUL) Prediction
==========================================================================
Trains a PyTorch LSTM model on VGOS station cable-delay telemetry to:
  1. Forecast the Hardware Health Index (HHI) over future time windows.
  2. Estimate the Remaining Useful Life (RUL) before a critical jitter threshold.

Data source: data/processed/master_maintenance_timeseries.csv
Output:      models/prognostics_lstm.pt   (trained checkpoint)
             results/prognostics/         (evaluation plots & metrics)

Author:  Babey Dimla Tonny
Project: PhD Research - VGOS-Troposphere
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# -----------------------------------------------
# Configuration
# -----------------------------------------------
DATA_PATH = "data/processed/master_maintenance_timeseries.csv"
MODEL_DIR = "models"
RESULTS_DIR = "results/prognostics"
CHECKPOINT_NAME = "prognostics_lstm.pt"

# Rolling window for computing scan-level jitter (HHI proxy)
ROLLING_WINDOW = 20  # scans

# Sequence modelling parameters
SEQ_LEN = 20       # Number of past scan-steps the LSTM sees
HORIZON = 1        # Predict 1 step ahead

# LSTM architecture
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

# Training hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 100
PATIENCE = 15      # Early stopping patience

# RUL threshold: HHI below this -> component "failed"
HHI_CRITICAL = 0.02

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# -----------------------------------------------
# 1. Data Loading & Feature Engineering
# -----------------------------------------------
def load_and_engineer(csv_path: str) -> pd.DataFrame:
    """
    Load raw scan-level telemetry and engineer rolling cable health features.

    All cable delay values are converted to picoseconds (ps) before computing
    rolling statistics to ensure numerical stability for the LSTM.

    For each station-session, scans are treated as sequential time-steps.
    Rolling statistics are computed over a window of ROLLING_WINDOW scans:
      - Roll_Jitter_ps:  rolling std of cable delay in ps (phase noise proxy)
      - Roll_Mean_ps:    rolling mean of cable delay in ps
      - Roll_Drift_ps:   rolling range (max - min) in ps
      - Cable_ps:        instantaneous cable delay in ps
      - TempC, AtmPres_hPa, RelHum_pct, Elevation_rad: raw features
      - HHI:             1 / (Roll_Jitter_ps + 1)
    """
    print("[1/6] Loading raw telemetry data ...")
    df = pd.read_csv(csv_path)
    print(f"      Loaded {len(df):,} scan records across "
          f"{df['Station'].nunique()} stations, "
          f"{df['Session'].nunique()} sessions.")

    # Sort by station, session, then scan order (row order within session)
    df = df.sort_values(["Station", "Session", "Time_s"]).reset_index(drop=True)

    # Convert cable delay from seconds to picoseconds for numerical stability
    df["Cable_ps"] = df["Cable_Delay_s"] * 1e12

    # Fill NaN in RelHum_pct with forward-fill then backward-fill per station
    df["RelHum_pct"] = df.groupby("Station")["RelHum_pct"].transform(
        lambda x: x.fillna(method="ffill").fillna(method="bfill")
    )
    # If any remain (entire station is NaN), fill with global median
    df["RelHum_pct"] = df["RelHum_pct"].fillna(df["RelHum_pct"].median())

    # Compute rolling cable statistics per station-session (in picoseconds)
    engineered = []
    for (station, session), grp in df.groupby(["Station", "Session"]):
        g = grp.copy()
        cable_ps = g["Cable_ps"]
        g["Roll_Jitter_ps"] = cable_ps.rolling(ROLLING_WINDOW, min_periods=2).std()
        g["Roll_Mean_ps"] = cable_ps.rolling(ROLLING_WINDOW, min_periods=2).mean()
        g["Roll_Drift_ps"] = (
            cable_ps.rolling(ROLLING_WINDOW, min_periods=2).max()
            - cable_ps.rolling(ROLLING_WINDOW, min_periods=2).min()
        )
        engineered.append(g)

    df = pd.concat(engineered, ignore_index=True)

    # Drop rows where rolling stats are NaN (initial window)
    before = len(df)
    df = df.dropna(subset=["Roll_Jitter_ps", "Roll_Mean_ps", "Roll_Drift_ps"]).reset_index(
        drop=True
    )
    print(f"      Dropped {before - len(df):,} initial-window NaN rows.")

    # Compute HHI from rolling jitter (already in picoseconds)
    df["HHI"] = 1.0 / (df["Roll_Jitter_ps"] + 1.0)

    print(f"      Engineered {len(df):,} scan-level records with rolling features.")
    print(f"      HHI range: [{df['HHI'].min():.4f}, {df['HHI'].max():.4f}]")
    print(f"      Roll_Jitter_ps range: [{df['Roll_Jitter_ps'].min():.2f}, "
          f"{df['Roll_Jitter_ps'].max():.2f}] ps")
    return df


# -----------------------------------------------
# 2. Sequence Construction
# -----------------------------------------------
FEATURE_COLS = [
    "Roll_Jitter_ps",
    "Roll_Mean_ps",
    "Roll_Drift_ps",
    "Cable_ps",
    "TempC",
    "AtmPres_hPa",
    "RelHum_pct",
    "Elevation_rad",
]
TARGET_COL = "HHI"


class HHISequenceDataset(Dataset):
    """
    Sliding-window dataset for time-series forecasting.

    Given a per-station chronological sequence of feature vectors,
    constructs (input, target) pairs:
        input  = features[t - SEQ_LEN : t]          shape (SEQ_LEN, n_features)
        target = HHI[t + HORIZON - 1]               shape (1,)
    """

    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            torch.tensor(self.targets[idx], dtype=torch.float32),
        )


def build_sequences(
    df,
    feature_scaler=None,
    target_scaler=None,
    fit=True,
):
    """
    Build sliding-window sequences per station-session.

    If fit=True, fits new scalers on the data (training mode).
    If fit=False, transforms using pre-fitted scalers (test mode).

    Returns:
        dataset:        HHISequenceDataset
        feature_scaler: fitted MinMaxScaler for features
        target_scaler:  fitted MinMaxScaler for target
        station_labels: list of station name for each sample
    """
    print("[2/6] Building sliding-window sequences ...")

    features_raw = df[FEATURE_COLS].values
    targets_raw = df[[TARGET_COL]].values

    if fit:
        feature_scaler = MinMaxScaler().fit(features_raw)
        target_scaler = MinMaxScaler().fit(targets_raw)

    features_scaled = feature_scaler.transform(features_raw)
    targets_scaled = target_scaler.transform(targets_raw).ravel()

    sequences, targets_out, station_labels = [], [], []

    for (station, session), grp in df.groupby(["Station", "Session"], sort=False):
        idx = grp.index.tolist()
        n = len(idx)
        if n < SEQ_LEN + HORIZON:
            continue

        feat = features_scaled[idx]
        tgt = targets_scaled[idx]

        for i in range(SEQ_LEN, n - HORIZON + 1):
            sequences.append(feat[i - SEQ_LEN : i])
            targets_out.append(tgt[i + HORIZON - 1])
            station_labels.append(station)

    print(
        f"      Created {len(sequences):,} sequences "
        f"(window={SEQ_LEN}, horizon={HORIZON})."
    )

    dataset = HHISequenceDataset(sequences, targets_out)
    return dataset, feature_scaler, target_scaler, station_labels


# -----------------------------------------------
# 3. LSTM Model Architecture
# -----------------------------------------------
class LSTMPrognostics(nn.Module):
    """
    Multi-layer LSTM regressor for Hardware Health Index forecasting.

    Architecture:
        Input (SEQ_LEN, n_features)
          -> LSTM (NUM_LAYERS, HIDDEN_SIZE, dropout)
          -> BatchNorm
          -> FC(HIDDEN_SIZE -> 32) -> ReLU -> Dropout
          -> FC(32 -> 1) -> Sigmoid
          -> Output: predicted HHI in [0, 1]
    """

    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.bn = nn.BatchNorm1d(hidden_size)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden)
        out = self.bn(last_hidden)
        out = self.drop(self.relu(self.fc1(out)))
        out = self.sigmoid(self.fc2(out))  # (batch, 1)
        return out.squeeze(-1)


# -----------------------------------------------
# 4. Training Loop with Early Stopping
# -----------------------------------------------
def train_model(model, train_loader, val_loader, num_epochs, lr, patience):
    """
    Train the LSTM model with Adam optimizer, MSE loss, and early stopping.
    """
    print(
        f"[3/6] Training LSTM model (epochs={num_epochs}, "
        f"lr={lr}, patience={patience}) ..."
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=patience // 3
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, num_epochs + 1):
        # -- Train --
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # -- Validate --
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_losses.append(loss.item())

        avg_train = np.mean(train_losses)
        avg_val = np.mean(val_losses)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        scheduler.step(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"      Epoch {epoch:>4d}/{num_epochs}  |  "
                f"Train Loss: {avg_train:.6f}  |  "
                f"Val Loss: {avg_val:.6f}  |  "
                f"Best: {best_val_loss:.6f}"
            )

        if epochs_no_improve >= patience:
            print(
                f"      Early stopping at epoch {epoch} "
                f"(no improvement for {patience} epochs)."
            )
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"      Training complete. Best validation loss: {best_val_loss:.6f}")
    return history


# -----------------------------------------------
# 5. Evaluation & RUL Estimation
# -----------------------------------------------
def evaluate_model(model, val_loader, target_scaler):
    """
    Evaluate the trained model on the validation set.
    Returns metrics dict with RMSE, MAE, R2 (in original HHI scale).
    """
    print("[4/6] Evaluating model on validation set ...")

    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            y_pred = model(X_batch)
            all_preds.append(y_pred.numpy())
            all_targets.append(y_batch.numpy())

    preds_scaled = np.concatenate(all_preds)
    targets_scaled = np.concatenate(all_targets)

    # Inverse-transform to original HHI scale
    preds_orig = target_scaler.inverse_transform(
        preds_scaled.reshape(-1, 1)
    ).ravel()
    targets_orig = target_scaler.inverse_transform(
        targets_scaled.reshape(-1, 1)
    ).ravel()

    # Compute metrics
    rmse = np.sqrt(np.mean((preds_orig - targets_orig) ** 2))
    mae = np.mean(np.abs(preds_orig - targets_orig))
    ss_res = np.sum((preds_orig - targets_orig) ** 2)
    ss_tot = np.sum((targets_orig - np.mean(targets_orig)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    metrics = {"RMSE": float(rmse), "MAE": float(mae), "R2": float(r2)}
    print(f"      RMSE  = {rmse:.6f}")
    print(f"      MAE   = {mae:.6f}")
    print(f"      R2    = {r2:.4f}")

    return metrics, preds_orig, targets_orig


def estimate_rul(
    model,
    last_window,
    feature_scaler,
    target_scaler,
    n_features,
    max_steps=50,
    threshold=HHI_CRITICAL,
):
    """
    Autoregressive RUL estimation.

    Starting from the last observed window, iteratively predict the next
    HHI value, append it to the window, and shift forward. If the
    predicted HHI drops below the critical threshold, the number of
    steps until failure is the Remaining Useful Life (RUL).
    """
    print("[5/6] Estimating Remaining Useful Life (RUL) ...")

    model.eval()
    window = last_window.copy()  # (SEQ_LEN, n_features)
    hhi_forecast = []
    rul = None

    for step in range(1, max_steps + 1):
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0)  # (1, SEQ, F)
        with torch.no_grad():
            pred_scaled = model(x).item()

        # Inverse-transform to original HHI
        pred_orig = target_scaler.inverse_transform(
            np.array([[pred_scaled]])
        ).ravel()[0]
        hhi_forecast.append(pred_orig)

        if pred_orig < threshold and rul is None:
            rul = step
            print(
                f"      WARNING: HHI crossed critical threshold ({threshold}) "
                f"at step {step}. RUL = {step} scans."
            )

        # Shift window: drop oldest row, append new row
        # Keep environmental features constant (last known),
        # update the Roll_Jitter (column 0) with the predicted HHI inverse
        new_row = window[-1].copy()
        # Update jitter from predicted HHI:
        # HHI = 1/(jitter_ps+1) -> jitter_ps = 1/HHI - 1
        pred_jitter_ps = max((1.0 / max(pred_orig, 1e-6)) - 1.0, 0.0)
        pred_jitter_s = pred_jitter_ps * 1e-12
        # Scale the jitter back to [0,1] range
        jitter_col_idx = 0
        dummy_row = np.zeros((1, n_features))
        dummy_row[0, jitter_col_idx] = pred_jitter_s
        jitter_scaled = feature_scaler.transform(dummy_row)[0, jitter_col_idx]
        new_row[jitter_col_idx] = jitter_scaled

        window = np.vstack([window[1:], new_row.reshape(1, -1)])

    if rul is None:
        print(
            f"      OK: HHI did not cross threshold ({threshold}) "
            f"within {max_steps} forecast steps. Station is healthy."
        )

    return rul, hhi_forecast


# -----------------------------------------------
# 6. Plotting & Output
# -----------------------------------------------
def save_plots(history, targets, preds, hhi_forecast, rul, results_dir, healthy_forecast=None, healthy_rul=None, bad_station="Degraded", good_station="Healthy"):
    """Generate and save evaluation plots."""
    print("[6/6] Generating plots ...")
    os.makedirs(results_dir, exist_ok=True)

    # -- Plot 1: Training & Validation Loss --
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history["train_loss"], label="Train Loss", linewidth=1.5)
    ax.plot(history["val_loss"], label="Val Loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("LSTM Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "training_loss.png"), dpi=150)
    plt.close(fig)

    # -- Plot 2: Actual vs Predicted HHI (last 500 samples for clarity) --
    fig, ax = plt.subplots(figsize=(12, 5))
    show_n = min(500, len(targets))
    x = np.arange(show_n)
    ax.plot(x, targets[-show_n:], label="Actual HHI", linewidth=1.0, alpha=0.8)
    ax.plot(x, preds[-show_n:], label="Predicted HHI", linewidth=1.0, alpha=0.8)
    ax.set_xlabel("Test Sequence Index (20-scan windows)")
    ax.set_ylabel("Hardware Health Index (HHI)")
    ax.set_title("LSTM HHI Prediction - Actual vs Predicted")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close(fig)

    # -- Plot 3: RUL Forecast --
    if hhi_forecast:
        fig, ax = plt.subplots(figsize=(10, 5))
        steps_bad = np.arange(1, len(hhi_forecast) + 1)
        ax.plot(steps_bad, hhi_forecast, "r-o", markersize=4, label=f"{bad_station} (Degraded)")
        
        if healthy_forecast:
            steps_good = np.arange(1, len(healthy_forecast) + 1)
            ax.plot(steps_good, healthy_forecast, "g-^", markersize=4, label=f"{good_station} (Healthy)")

        ax.axhline(
            y=HHI_CRITICAL,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=f"Critical Threshold (HHI = {HHI_CRITICAL})",
        )
        if rul is not None:
            ax.axvline(
                x=rul,
                color="orange",
                linestyle=":",
                linewidth=1.5,
                label=f"RUL = {rul} scans ({bad_station})",
            )
        ax.set_xlabel("Forecast Step (each = 1 scan)")
        ax.set_ylabel("Hardware Health Index (HHI)")
        ax.set_title("Autoregressive RUL Forecast - Degraded vs Healthy Station")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(results_dir, "rul_forecast.png"), dpi=150)
        plt.close(fig)

    print(f"      Plots saved to {results_dir}/")


# -----------------------------------------------
# Main Execution
# -----------------------------------------------
def main():
    print("=" * 70)
    print("  VGOS LSTM Prognostics & Remaining Useful Life (RUL) Prediction")
    print("=" * 70)

    # -- 1. Load & Engineer --
    df = load_and_engineer(DATA_PATH)

    # -- 2. Split by time: last 20% of each station-session -> validation --
    train_frames, val_frames = [], []
    for (station, session), grp in df.groupby(["Station", "Session"]):
        n = len(grp)
        if n < SEQ_LEN + HORIZON + 2:
            train_frames.append(grp)
            continue
        split_idx = int(n * 0.8)
        train_frames.append(grp.iloc[:split_idx])
        val_frames.append(grp.iloc[split_idx:])

    df_train = pd.concat(train_frames).reset_index(drop=True)
    df_val = (
        pd.concat(val_frames).reset_index(drop=True)
        if val_frames
        else None
    )

    if df_val is None or len(df_val) < SEQ_LEN + HORIZON:
        print("  WARNING: Not enough validation data. Using 80/20 on full dataset.")
        split = int(len(df) * 0.8)
        df_train = df.iloc[:split].reset_index(drop=True)
        df_val = df.iloc[split:].reset_index(drop=True)

    print(f"      Train: {len(df_train):,} scans  |  Val: {len(df_val):,} scans")

    # -- 3. Build sequences --
    train_ds, f_scaler, t_scaler, train_labels = build_sequences(
        df_train, fit=True
    )
    val_ds, _, _, val_labels = build_sequences(
        df_val, feature_scaler=f_scaler, target_scaler=t_scaler, fit=False
    )

    if len(train_ds) == 0:
        print(
            "ERROR: No training sequences could be created. "
            "Check data or reduce SEQ_LEN."
        )
        return
    if len(val_ds) == 0:
        print("WARNING: No validation sequences. Using training set for eval.")
        val_ds = train_ds
        val_labels = train_labels

    print(
        f"      Train sequences: {len(train_ds):,}  |  "
        f"Val sequences: {len(val_ds):,}"
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # -- 4. Initialize Model --
    n_features = len(FEATURE_COLS)
    model = LSTMPrognostics(
        input_size=n_features,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n      Model: LSTMPrognostics  |  Parameters: {total_params:,}")
    print(
        f"      Architecture: LSTM({n_features}->{HIDDEN_SIZE}, "
        f"layers={NUM_LAYERS}) -> FC(32) -> Sigmoid"
    )

    # -- 5. Train --
    history = train_model(
        model,
        train_loader,
        val_loader,
        num_epochs=NUM_EPOCHS,
        lr=LEARNING_RATE,
        patience=PATIENCE,
    )

    # -- 6. Evaluate --
    metrics, preds_orig, targets_orig = evaluate_model(model, val_loader, t_scaler)

    # -- 7. RUL Estimation --
    # Find the station with the worst (lowest) mean HHI in validation set
    val_hhi = df_val.groupby("Station")["HHI"].mean()
    worst_station = val_hhi.idxmin()
    print(
        f"\n      Most degraded station: {worst_station} "
        f"(mean HHI = {val_hhi[worst_station]:.4f})"
    )

    # Get the last SEQ_LEN scaled features from the worst station
    worst_data = df_val[df_val["Station"] == worst_station]
    if len(worst_data) >= SEQ_LEN:
        last_features = f_scaler.transform(
            worst_data[FEATURE_COLS].values[-SEQ_LEN:]
        )
        rul, hhi_forecast = estimate_rul(
            model,
            last_features,
            f_scaler,
            t_scaler,
            n_features=n_features,
            max_steps=50,
        )
    else:
        print(
            "      Not enough data for RUL estimation on worst station. "
            "Using full validation tail."
        )
        last_features = f_scaler.transform(df_val[FEATURE_COLS].values[-SEQ_LEN:])
        rul, hhi_forecast = estimate_rul(
            model,
            last_features,
            f_scaler,
            t_scaler,
            n_features=n_features,
            max_steps=50,
        )

    # Calculate RUL for best (healthiest) station with enough data
    val_hhi_sorted = val_hhi.sort_values(ascending=False)
    healthy_rul, healthy_forecast = None, None
    best_station = None
    for station_name, mean_hhi in val_hhi_sorted.items():
        if station_name == worst_station:
            continue  # skip the degraded station
        candidate_data = df_val[df_val["Station"] == station_name]
        print(
            f"      Checking station {station_name}: "
            f"mean HHI={mean_hhi:.4f}, val scans={len(candidate_data)}, "
            f"need>={SEQ_LEN}"
        )
        if len(candidate_data) >= SEQ_LEN:
            best_station = station_name
            print(
                f"      Selected healthiest station: {best_station} "
                f"(mean HHI = {mean_hhi:.4f}, {len(candidate_data)} val scans)"
            )
            last_features_best = f_scaler.transform(
                candidate_data[FEATURE_COLS].values[-SEQ_LEN:]
            )
            healthy_rul, healthy_forecast = estimate_rul(
                model,
                last_features_best,
                f_scaler,
                t_scaler,
                n_features=n_features,
                max_steps=50,
            )
            break
    
    if best_station is None:
        print("      WARNING: No healthy station has enough validation data for RUL comparison.")

    # -- 8. Save Model & Results --
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, CHECKPOINT_NAME)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_size": n_features,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "seq_len": SEQ_LEN,
                "horizon": HORIZON,
                "feature_cols": FEATURE_COLS,
                "target_col": TARGET_COL,
                "rolling_window": ROLLING_WINDOW,
            },
            "metrics": metrics,
        },
        model_path,
    )
    print(f"\n      Model checkpoint saved to: {model_path}")

    # Save metrics JSON
    metrics["rul_steps"] = rul
    metrics["rul_scans"] = rul
    metrics["worst_station"] = worst_station
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"      Metrics saved to: {metrics_path}")

    # -- 9. Generate Plots --
    save_plots(history, targets_orig, preds_orig, hhi_forecast, rul, RESULTS_DIR, healthy_forecast, healthy_rul, worst_station, best_station)

    print("\n" + "=" * 70)
    print("  TASK 3 COMPLETE")
    print(
        f"  Final Metrics:  RMSE={metrics['RMSE']:.6f}  "
        f"MAE={metrics['MAE']:.6f}  R2={metrics['R2']:.4f}"
    )
    if rul is not None:
        print(
            f"  RUL Estimate:   {rul} scans for station {worst_station}"
        )
    else:
        print(
            f"  RUL Estimate:   Station {worst_station} is healthy "
            f"(HHI stays above {HHI_CRITICAL})"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
