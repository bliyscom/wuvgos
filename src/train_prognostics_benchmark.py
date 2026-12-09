#!/usr/bin/env python3
"""
Deep Learning Prognostic Benchmark & Uncertainty Quantification Framework
==========================================================================
Paper 3 (IEEE TGRS) SSSS-Rank Upgrade Engine:
  1. Multi-Architecture Benchmark:
     - LSTM (Long Short-Term Memory)
     - Bi-GRU (Bidirectional Gated Recurrent Unit)
     - TCN (Dilated Causal Temporal Convolutional Network)
     - Transformer / Multi-Head Self-Attention
  2. Multi-Horizon Forecasting (H in {1, 5, 10, 20})
  3. Bayesian Epistemic Uncertainty Quantification (Monte Carlo Dropout)
  4. Multi-Station RUL Trajectory Projections (HOBART12 vs WESTFORD, ISHIOKA, WETTZ13S)
  5. IEEE Publication-Quality Figures & Metrics Export

Author:  Babey Dimla Tonny
Project: PhD Research - VGOS-Troposphere
"""

import os
import json
import time
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
DATA_PATH = "data/processed/master_maintenance_timeseries.csv"
RESULTS_DIR = "results/prognostics"
MANUSCRIPT_FIGS_DIR = "manuscripts/paper_3_ieee_tgrs/figures"
MODELS_DIR = "models"

ROLLING_WINDOW = 20
SEQ_LEN = 20
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NUM_EPOCHS = 35
PATIENCE = 6
HHI_CRITICAL = 0.02
MC_SAMPLES = 100
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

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


# -------------------------------------------------------------
# 1. Data Loading & Feature Engineering
# -------------------------------------------------------------
def load_and_engineer_telemetry(csv_path: str):
    print("=" * 75)
    print(" [1/6] Loading Global VGOS Telemetry Dataset ...")
    print("=" * 75)
    df = pd.read_csv(csv_path)
    print(f"       Raw scans loaded: {len(df):,} across {df['Station'].nunique()} stations, "
          f"{df['Session'].nunique()} sessions.")

    # Sort strictly chronologically per station and session
    df = df.sort_values(["Station", "Session", "Time_s"]).reset_index(drop=True)
    df["Cable_ps"] = df["Cable_Delay_s"] * 1e12

    # Impute humidity
    df["RelHum_pct"] = df.groupby("Station")["RelHum_pct"].transform(
        lambda x: x.fillna(method="ffill").fillna(method="bfill")
    )
    df["RelHum_pct"] = df["RelHum_pct"].fillna(df["RelHum_pct"].median())

    # Compute rolling telemetry statistics per station-session
    engineered = []
    for (station, session), grp in df.groupby(["Station", "Session"]):
        g = grp.copy()
        c = g["Cable_ps"]
        g["Roll_Jitter_ps"] = c.rolling(ROLLING_WINDOW, min_periods=2).std()
        g["Roll_Mean_ps"] = c.rolling(ROLLING_WINDOW, min_periods=2).mean()
        g["Roll_Drift_ps"] = (
            c.rolling(ROLLING_WINDOW, min_periods=2).max()
            - c.rolling(ROLLING_WINDOW, min_periods=2).min()
        )
        engineered.append(g)

    df_eng = pd.concat(engineered, ignore_index=True)
    df_eng = df_eng.dropna(subset=["Roll_Jitter_ps", "Roll_Mean_ps", "Roll_Drift_ps"]).reset_index(drop=True)
    df_eng["HHI"] = 1.0 / (df_eng["Roll_Jitter_ps"] + 1.0)

    print(f"       Valid engineered records: {len(df_eng):,}")
    print(f"       Global Station Distribution:")
    for stn, count in df_eng["Station"].value_counts().items():
        mean_hhi = df_eng[df_eng["Station"] == stn]["HHI"].mean()
        mean_jit = df_eng[df_eng["Station"] == stn]["Roll_Jitter_ps"].mean()
        print(f"         • {stn:<10}: {count:>6,} scans | Mean Jitter: {mean_jit:>6.2f} ps | Mean HHI: {mean_hhi:.4f}")

    return df_eng


# -------------------------------------------------------------
# 2. Sequence Construction for Multi-Horizon Forecasting
# -------------------------------------------------------------
class SequenceDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


def prepare_sequences(df, horizon=1, feature_scaler=None, target_scaler=None, fit=True):
    features_raw = df[FEATURE_COLS].values
    targets_raw = df[[TARGET_COL]].values

    if fit:
        feature_scaler = MinMaxScaler().fit(features_raw)
        target_scaler = MinMaxScaler().fit(targets_raw)

    features_scaled = feature_scaler.transform(features_raw)
    targets_scaled = target_scaler.transform(targets_raw).ravel()

    sequences, targets, stations = [], [], []

    for (station, session), grp in df.groupby(["Station", "Session"], sort=False):
        idx = grp.index.tolist()
        n = len(idx)
        if n < SEQ_LEN + horizon:
            continue

        feat = features_scaled[idx]
        tgt = targets_scaled[idx]

        for i in range(SEQ_LEN, n - horizon + 1):
            sequences.append(feat[i - SEQ_LEN : i])
            targets.append(tgt[i + horizon - 1])
            stations.append(station)

    ds = SequenceDataset(np.array(sequences), np.array(targets))
    return ds, feature_scaler, target_scaler, stations


# -------------------------------------------------------------
# 3. Model Architectures
# -------------------------------------------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        h = self.bn(last_step)
        h = self.drop(F.relu(self.fc1(h)))
        out = torch.sigmoid(self.fc2(h))
        return out.squeeze(-1)


class BiGRURegressor(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=32, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.fc1 = nn.Linear(hidden_dim * 2, 32)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        h = self.bn(last_step)
        h = self.drop(F.relu(self.fc1(h)))
        out = torch.sigmoid(self.fc2(h))
        return out.squeeze(-1)


class ChausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=self.padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        res = x if self.downsample is None else self.downsample(x)
        out = self.conv(x)
        if self.padding != 0:
            out = out[:, :, :-self.padding]
        out = self.drop(self.relu(self.bn(out)))
        return out + res


class TCNRegressor(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=32, dilations=[1, 2, 4, 8], dropout=0.2):
        super().__init__()
        layers = []
        in_c = input_dim
        for d in dilations:
            layers.append(ChausalConv1d(in_c, hidden_dim, kernel_size=3, dilation=d, dropout=dropout))
            in_c = hidden_dim
        self.network = nn.Sequential(*layers)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        out = self.network(x)
        last_step = out[:, :, -1]
        h = self.drop(F.relu(self.fc1(last_step)))
        out = torch.sigmoid(self.fc2(h))
        return out.squeeze(-1)


class TransformerRegressor(nn.Module):
    def __init__(self, input_dim=8, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 32)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        h = self.embedding(x) + self.pos_encoder
        out = self.transformer(h)
        last_token = out[:, -1, :]
        h = self.ln(last_token)
        h = self.drop(F.relu(self.fc1(h)))
        out = torch.sigmoid(self.fc2(h))
        return out.squeeze(-1)


# -------------------------------------------------------------
# 4. Training Engine with Benchmarking
# -------------------------------------------------------------
def train_and_evaluate_model(model, train_loader, val_loader, target_scaler, name="Model"):
    print(f"\n   Training [{name}] ...")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_weights = None
    patience_cnt = 0
    history = {"train_loss": [], "val_loss": []}

    t0 = time.time()
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        t_losses = []
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            pred = model(X_b)
            loss = criterion(pred, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_losses.append(loss.item())

        model.eval()
        v_losses = []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                pred = model(X_b)
                loss = criterion(pred, y_b)
                v_losses.append(loss.item())

        avg_train = np.mean(t_losses)
        avg_val = np.mean(v_losses)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        scheduler.step(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"      Epoch {epoch:2d}/{NUM_EPOCHS} | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f}")

        if patience_cnt >= PATIENCE:
            print(f"      Early stopping triggered at epoch {epoch}")
            break

    train_time = time.time() - t0
    model.load_state_dict(best_weights)

    # Evaluate Metrics on Validation Set
    model.eval()
    preds_scaled, targets_scaled = [], []
    with torch.no_grad():
        for X_b, y_b in val_loader:
            preds_scaled.append(model(X_b).numpy())
            targets_scaled.append(y_b.numpy())

    preds_scaled = np.concatenate(preds_scaled)
    targets_scaled = np.concatenate(targets_scaled)

    # Convert back to HHI scale
    preds_orig = target_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    targets_orig = target_scaler.inverse_transform(targets_scaled.reshape(-1, 1)).ravel()

    rmse = float(np.sqrt(np.mean((preds_orig - targets_orig) ** 2)))
    mae = float(np.mean(np.abs(preds_orig - targets_orig)))
    ss_res = np.sum((preds_orig - targets_orig) ** 2)
    ss_tot = np.sum((targets_orig - np.mean(targets_orig)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Latency Benchmark (ms per 1000 scans)
    sample_batch = next(iter(val_loader))[0][:64]
    t_start = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            _ = model(sample_batch)
    latency_ms_per_1000 = ((time.perf_counter() - t_start) / (50 * len(sample_batch))) * 1000 * 1000

    n_params = sum(p.numel() for p in model.parameters())

    print(f"      Metrics: R2 = {r2:.4f} | RMSE = {rmse:.6f} | MAE = {mae:.6f} | Latency = {latency_ms_per_1000:.2f} ms/1k scans | Params = {n_params:,}")

    return {
        "name": name,
        "model": model,
        "history": history,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "params": n_params,
        "latency_ms": latency_ms_per_1000,
        "train_time_s": train_time,
        "preds_orig": preds_orig,
        "targets_orig": targets_orig
    }


# -------------------------------------------------------------
# 5. Bayesian Uncertainty Quantification via MC-Dropout
# -------------------------------------------------------------
def enable_dropout_only(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def mc_dropout_forecast(model, initial_window, f_scaler, t_scaler, steps=50, n_samples=100):
    model.eval()
    enable_dropout_only(model)

    all_forecasts = []
    n_features = initial_window.shape[1]

    for s in range(n_samples):
        window = initial_window.copy()
        sample_path = []
        for step in range(steps):
            x = torch.tensor(window, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                p_scaled = model(x).item()
            p_orig = t_scaler.inverse_transform(np.array([[p_scaled]])).ravel()[0]
            sample_path.append(p_orig)

            # Recursive step
            p_jitter_ps = max((1.0 / max(p_orig, 1e-6)) - 1.0, 0.0)
            p_jitter_s = p_jitter_ps * 1e-12

            dummy = np.zeros((1, n_features))
            dummy[0, 0] = p_jitter_s
            j_scaled = f_scaler.transform(dummy)[0, 0]

            new_row = window[-1].copy()
            new_row[0] = j_scaled
            window = np.vstack([window[1:], new_row.reshape(1, -1)])
        all_forecasts.append(sample_path)

    all_forecasts = np.array(all_forecasts)
    mean_forecast = np.mean(all_forecasts, axis=0)
    std_forecast = np.std(all_forecasts, axis=0)
    ci_lower = np.percentile(all_forecasts, 2.5, axis=0)
    ci_upper = np.percentile(all_forecasts, 97.5, axis=0)

    rul = None
    for idx, val in enumerate(mean_forecast, 1):
        if val < HHI_CRITICAL:
            rul = idx
            break

    return {
        "mean": mean_forecast,
        "std": std_forecast,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "rul": rul
    }


# -------------------------------------------------------------
# 6. Main Execution Pipeline
# -------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MANUSCRIPT_FIGS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = load_and_engineer_telemetry(DATA_PATH)

    # Temporal split: first 80% train, last 20% val per station-session
    train_frames, val_frames = [], []
    for (stn, ses), grp in df.groupby(["Station", "Session"]):
        n = len(grp)
        if n < SEQ_LEN + 3:
            train_frames.append(grp)
            continue
        split_idx = int(n * 0.8)
        train_frames.append(grp.iloc[:split_idx])
        val_frames.append(grp.iloc[split_idx:])

    df_train = pd.concat(train_frames).reset_index(drop=True)
    df_val = pd.concat(val_frames).reset_index(drop=True)

    print(f"\n[2/6] Sequence Preparation:")
    print(f"      Train Scans: {len(df_train):,} | Val Scans: {len(df_val):,}")

    train_ds, f_scaler, t_scaler, _ = prepare_sequences(df_train, horizon=1, fit=True)
    val_ds, _, _, val_stations = prepare_sequences(df_val, horizon=1, feature_scaler=f_scaler, target_scaler=t_scaler, fit=False)

    print(f"      Train Sequences: {len(train_ds):,} | Val Sequences: {len(val_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # -------------------------------------------------------------
    # Multi-Architecture Benchmark
    # -------------------------------------------------------------
    print("\n" + "=" * 75)
    print(" [3/6] Training & Benchmarking Deep Prognostic Architectures ...")
    print("=" * 75)

    models = [
        ("Bi-GRU", BiGRURegressor(input_dim=8, hidden_dim=32, num_layers=2, dropout=0.2)),
        ("LSTM", LSTMRegressor(input_dim=8, hidden_dim=64, num_layers=2, dropout=0.2)),
        ("TCN", TCNRegressor(input_dim=8, hidden_dim=32, dilations=[1, 2, 4, 8], dropout=0.2)),
        ("Transformer", TransformerRegressor(input_dim=8, d_model=64, nhead=4, num_layers=2, dropout=0.2)),
    ]

    benchmark_results = []
    for name, model in models:
        res = train_and_evaluate_model(model, train_loader, val_loader, t_scaler, name=name)
        benchmark_results.append(res)

    best_res = max(benchmark_results, key=lambda x: x["r2"])
    print(f"\n   >>> Champion Architecture: {best_res['name']} (R2 = {best_res['r2']:.4f}, RMSE = {best_res['rmse']:.6f})")

    torch.save(best_res["model"].state_dict(), os.path.join(MODELS_DIR, "prognostics_champion.pt"))

    # -------------------------------------------------------------
    # Multi-Horizon Evaluation
    # -------------------------------------------------------------
    print("\n" + "=" * 75)
    print(" [4/6] Multi-Horizon Forecasting Evaluation ...")
    print("=" * 75)
    horizons = [1, 5, 10, 20]
    horizon_metrics = []

    for h in horizons:
        val_ds_h, _, _, _ = prepare_sequences(df_val, horizon=h, feature_scaler=f_scaler, target_scaler=t_scaler, fit=False)
        val_loader_h = DataLoader(val_ds_h, batch_size=BATCH_SIZE, shuffle=False)

        best_res["model"].eval()
        p_h, t_h = [], []
        with torch.no_grad():
            for X_b, y_b in val_loader_h:
                p_h.append(best_res["model"](X_b).numpy())
                t_h.append(y_b.numpy())
        p_h = t_scaler.inverse_transform(np.concatenate(p_h).reshape(-1, 1)).ravel()
        t_h = t_scaler.inverse_transform(np.concatenate(t_h).reshape(-1, 1)).ravel()

        h_rmse = float(np.sqrt(np.mean((p_h - t_h) ** 2)))
        h_mae = float(np.mean(np.abs(p_h - t_h)))
        ss_res = np.sum((p_h - t_h) ** 2)
        ss_tot = np.sum((t_h - np.mean(t_h)) ** 2)
        h_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        print(f"      Horizon H = {h:>2d} scans | R2: {h_r2:.4f} | RMSE: {h_rmse:.6f} | MAE: {h_mae:.6f}")
        horizon_metrics.append({"horizon": h, "r2": h_r2, "rmse": h_rmse, "mae": h_mae})

    # -------------------------------------------------------------
    # Bayesian Uncertainty & Multi-Station RUL
    # -------------------------------------------------------------
    print("\n" + "=" * 75)
    print(" [5/6] Bayesian Uncertainty Quantification & Multi-Station RUL ...")
    print("=" * 75)

    stations_to_eval = ["HOBART12", "WESTFORD", "ISHIOKA", "WETTZ13S"]
    rul_results = {}

    for stn in stations_to_eval:
        stn_df = df_val[df_val["Station"] == stn]
        if len(stn_df) >= SEQ_LEN:
            last_feat = f_scaler.transform(stn_df[FEATURE_COLS].values[-SEQ_LEN:])
            mc_res = mc_dropout_forecast(best_res["model"], last_feat, f_scaler, t_scaler, steps=50, n_samples=MC_SAMPLES)
            rul_results[stn] = mc_res
            rul_str = f"{mc_res['rul']} scans" if mc_res['rul'] is not None else "> 50 scans (Nominal)"
            print(f"      • {stn:<10}: RUL = {rul_str} | Final Mean HHI = {mc_res['mean'][-1]:.4f} ± {mc_res['std'][-1]:.4f}")
        else:
            print(f"      • {stn:<10}: Insufficient validation scans (< {SEQ_LEN})")

    # -------------------------------------------------------------
    # Publication-Grade IEEE Figures
    # -------------------------------------------------------------
    print("\n" + "=" * 75)
    print(" [6/6] Generating Publication-Grade IEEE TGRS Figures ...")
    print("=" * 75)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "lines.linewidth": 1.8,
        "grid.alpha": 0.35,
    })

    # --- FIG 1: Training & Validation Loss Curves ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    axes = axes.ravel()
    for idx, r in enumerate(benchmark_results):
        ax = axes[idx]
        epochs = np.arange(1, len(r["history"]["train_loss"]) + 1)
        ax.plot(epochs, r["history"]["train_loss"], label="Train Loss", color="#1f77b4")
        ax.plot(epochs, r["history"]["val_loss"], label="Validation Loss", color="#d62728", linestyle="--")
        ax.set_title(f"({chr(97 + idx)}) {r['name']} Architecture", fontweight="bold")
        ax.set_ylabel("MSE Loss")
        if idx >= 2:
            ax.set_xlabel("Training Epoch")
        ax.legend(frameon=True)
        ax.grid(True)
    fig.suptitle("Convergence Dynamics Across Deep Sequence Architectures", fontweight="bold", y=0.98)
    fig.tight_layout()
    fig1_path = os.path.join(RESULTS_DIR, "fig1_model_loss_comparison.png")
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # --- FIG 2: Multi-Architecture Benchmark Bar Charts ---
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    names = [r["name"] for r in benchmark_results]
    colors = ["#2b5c8f", "#388e3c", "#d32f2f", "#7b1fa2"]

    ax1.bar(names, [r["r2"] for r in benchmark_results], color=colors, alpha=0.85, edgecolor="black")
    ax1.set_ylabel("Coefficient of Determination ($R^2$)")
    ax1.set_ylim([0.97, 1.0])
    ax1.set_title("(a) Out-of-Sample Accuracy ($R^2$)", fontweight="bold")
    ax1.grid(True, axis="y")

    ax2.bar(names, [r["rmse"] * 1000 for r in benchmark_results], color=colors, alpha=0.85, edgecolor="black")
    ax2.set_ylabel("RMSE ($\\times 10^{-3}$ HHI Scale)")
    ax2.set_title("(b) Root Mean Squared Error", fontweight="bold")
    ax2.grid(True, axis="y")

    ax3.bar(names, [r["latency_ms"] for r in benchmark_results], color=colors, alpha=0.85, edgecolor="black")
    ax3.set_ylabel("Latency (ms / 1,000 Scans)")
    ax3.set_title("(c) Operational Inference Speed", fontweight="bold")
    ax3.grid(True, axis="y")

    ax4.bar(names, [r["params"] / 1000 for r in benchmark_results], color=colors, alpha=0.85, edgecolor="black")
    ax4.set_ylabel("Parameters (kilo-weights)")
    ax4.set_title("(d) Model Parameter Footprint", fontweight="bold")
    ax4.grid(True, axis="y")

    fig.tight_layout()
    fig2_path = os.path.join(RESULTS_DIR, "fig2_model_benchmark_bars.png")
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    # --- FIG 3: Multi-Horizon Forecasting Decay ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    h_vals = [m["horizon"] for m in horizon_metrics]
    r2_vals = [m["r2"] for m in horizon_metrics]
    rmse_vals = [m["rmse"] * 1000 for m in horizon_metrics]

    ax1.plot(h_vals, r2_vals, "o-", color="#1a237e", linewidth=2.2, markersize=8)
    ax1.set_xlabel("Forecast Horizon $H$ (scans)")
    ax1.set_ylabel("Test $R^2$")
    ax1.set_title("(a) Forecast Accuracy vs Horizon", fontweight="bold")
    ax1.set_xticks(h_vals)
    ax1.grid(True)

    ax2.plot(h_vals, rmse_vals, "s--", color="#b71c1c", linewidth=2.2, markersize=8)
    ax2.set_xlabel("Forecast Horizon $H$ (scans)")
    ax2.set_ylabel("Test RMSE ($\\times 10^{-3}$ HHI Scale)")
    ax2.set_title("(b) Forecast Residual Error vs Horizon", fontweight="bold")
    ax2.set_xticks(h_vals)
    ax2.grid(True)

    fig.tight_layout()
    fig3_path = os.path.join(RESULTS_DIR, "fig3_multi_horizon_decay.png")
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)

    # --- FIG 4: Probabilistic RUL Forecast with 95% Bayesian Credible Intervals ---
    fig, ax = plt.subplots(figsize=(12, 6))
    steps = np.arange(1, 51)
    palette = {
        "HOBART12": ("#d32f2f", "HOBART12 (Active Mechanical Fatigue)"),
        "WESTFORD": ("#1976d2", "WESTFORD (Reference Standard)"),
        "ISHIOKA": ("#388e3c", "ISHIOKA (Ultra-Stable East-Asian)"),
        "WETTZ13S": ("#f57c00", "WETTZ13S (Twin-Station European)"),
    }

    for stn, (col, lbl) in palette.items():
        if stn in rul_results:
            data = rul_results[stn]
            ax.plot(steps, data["mean"], color=col, label=lbl, linewidth=2.0)
            ax.fill_between(steps, data["ci_lower"], data["ci_upper"], color=col, alpha=0.18)

    ax.axhline(HHI_CRITICAL, color="black", linestyle="--", linewidth=1.8, label=f"Critical Maintenance Threshold ($\mathrm{{HHI}} = {HHI_CRITICAL}$)")
    if "HOBART12" in rul_results and rul_results["HOBART12"]["rul"] is not None:
        ax.axvline(rul_results["HOBART12"]["rul"], color="#b71c1c", linestyle=":", linewidth=2.0, label=f"HOBART12 RUL = {rul_results['HOBART12']['rul']} scan")

    ax.set_xlabel("Autoregressive Forecast Step (1 scan ≈ 3.5 minutes)", fontweight="bold")
    ax.set_ylabel("Hardware Health Index (HHI)", fontweight="bold")
    ax.set_title("Bayesian Deep Prognostics: 50-Step Ahead Health Forecast with 95% Credible Envelopes", fontweight="bold")
    ax.legend(loc="center right", fontsize=9.8, framealpha=0.94, edgecolor="#b0bec5")
    ax.set_xlim([1, 50])
    ax.grid(True)
    fig.tight_layout()
    fig4_path = os.path.join(RESULTS_DIR, "fig4_probabilistic_rul_forecast.png")
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)

    # --- FIG 5: Actual vs Predicted High-Resolution Tracking ---
    fig, ax = plt.subplots(figsize=(13, 5))
    show_n = 400
    sub_targets = best_res["targets_orig"][-show_n:]
    sub_preds = best_res["preds_orig"][-show_n:]
    ax.plot(sub_targets, label="Ground Truth HHI", color="#263238", linewidth=1.4, alpha=0.9)
    ax.plot(sub_preds, label=f"Predicted ({best_res['name']})", color="#d81b60", linestyle="--", linewidth=1.5, alpha=0.9)
    ax.set_xlabel("Validation Sequence Index", fontweight="bold")
    ax.set_ylabel("Hardware Health Index (HHI)", fontweight="bold")
    ax.set_title(f"Out-of-Sample Ground Truth Tracking: {best_res['name']} Champion Model ($R^2 = {best_res['r2']:.4f}$)", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True)
    fig.tight_layout()
    fig5_path = os.path.join(RESULTS_DIR, "fig5_actual_vs_predicted_top_model.png")
    fig.savefig(fig5_path, dpi=300)
    plt.close(fig)

    for f in [fig1_path, fig2_path, fig3_path, fig4_path, fig5_path]:
        shutil.copy(f, MANUSCRIPT_FIGS_DIR)

    summary_export = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_valid_scans": len(df),
        "total_stations": df["Station"].nunique(),
        "total_sessions": df["Session"].nunique(),
        "station_breakdown": df["Station"].value_counts().to_dict(),
        "benchmark_models": [
            {
                "name": r["name"],
                "r2": r["r2"],
                "rmse": r["rmse"],
                "mae": r["mae"],
                "parameters": r["params"],
                "latency_ms_per_1k": r["latency_ms"],
                "train_time_sec": r["train_time_s"]
            }
            for r in benchmark_results
        ],
        "champion_model": best_res["name"],
        "multi_horizon_metrics": horizon_metrics,
        "multi_station_rul": {
            stn: {
                "rul": data["rul"],
                "final_mean_hhi": float(data["mean"][-1]),
                "final_std_hhi": float(data["std"][-1]),
                "final_ci_lower": float(data["ci_lower"][-1]),
                "final_ci_upper": float(data["ci_upper"][-1])
            }
            for stn, data in rul_results.items()
        }
    }

    metrics_json_path = os.path.join(RESULTS_DIR, "benchmark_metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(summary_export, f, indent=2)
    print(f"\n   All metrics saved to: {metrics_json_path}")
    print("=" * 75)
    print(" SSSS-RANK PROGNOSTIC ENGINE EXECUTION COMPLETE!")
    print("=" * 75)


if __name__ == "__main__":
    main()
