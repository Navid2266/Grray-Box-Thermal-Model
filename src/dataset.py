"""Data loading, preprocessing, and sequence construction for thermal time-series."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_and_preprocess(csv_path):
    """Load CSV, drop incomplete rows, and apply global min-max scaling.

    Returns:
        scaled      : dict mapping column name → scaled numpy array (N, 1)
        global_min  : float
        global_max  : float
    """
    df = pd.read_csv(csv_path)
    cols = ['T1', 'T2', 'T3', 'T4', 'T_out']
    df[cols].replace("", float("nan"), inplace=True)
    df = df.dropna(subset=cols)

    data = {col: df[col].values.reshape(-1, 1) for col in cols}

    all_temps = np.concatenate(list(data.values()))
    global_min = float(np.min(all_temps))
    global_max = float(np.max(all_temps))

    scaled = {col: (data[col] - global_min) / (global_max - global_min) for col in cols}
    return scaled, global_min, global_max


def make_sequences(scaled, seq_length):
    """Build input/target sequences for each zone.

    Returns:
        X_zones      : list of 4 arrays, each (N, seq_length, 1)
        y_zones      : list of 4 arrays, each (N,)
        T_scaled     : numpy array (4, N)  — zone temperatures, scaled
        T_out_scaled : numpy array (N,)    — outdoor temperature, scaled
    """
    zone_cols = ['T1', 'T2', 'T3', 'T4']
    T_scaled = np.stack([scaled[z].squeeze() for z in zone_cols], axis=0)  # (4, N)
    T_out_scaled = scaled['T_out'].squeeze()                                 # (N,)

    X_zones, y_zones = [], []
    for j in range(4):
        X, y = [], []
        for i in range(len(T_scaled[j]) - seq_length):
            X.append(T_scaled[j, i:i + seq_length])
            y.append(T_scaled[j, i + seq_length])
        X_zones.append(np.array(X).reshape(-1, seq_length, 1))
        y_zones.append(np.array(y))

    return X_zones, y_zones, T_scaled, T_out_scaled


def split_and_combine(X_zones, y_zones, train_split, val_split):
    """Concatenate zones along the feature axis and split chronologically.

    Returns a dict with keys 'train', 'val', 'test', each mapping to (X, y):
        X : (N, seq_length * 4, 1)  — all zones concatenated
        y : (N, 4)                  — targets for all zones
    """
    n = len(X_zones[0])
    train_end = int(train_split * n)
    val_end   = train_end + int(val_split * n)

    slices = {'train': slice(0, train_end),
              'val':   slice(train_end, val_end),
              'test':  slice(val_end, None)}

    splits = {}
    for name, sl in slices.items():
        X = np.concatenate([Xz[sl] for Xz in X_zones], axis=1)
        y = np.stack([yz[sl] for yz in y_zones], axis=1)
        splits[name] = (X, y)
    return splits


def build_initial_conditions(T_scaled, T_out_scaled, idx):
    """Construct the 12-element ODE initial state at timestep idx.

    State layout: [T_in1..4 | T_e1..4 | T_e21, T_e23, T_e31, T_e41]
    Envelope nodes initialised as average of indoor/outdoor.
    Shared-wall nodes initialised as average of the two adjacent indoor zones.
    """
    T_in = np.array([T_scaled[j][idx] for j in range(4)], dtype=np.float32)

    T_e = np.array([(T_scaled[j][idx] + T_out_scaled[idx]) / 2
                    for j in range(4)], dtype=np.float32)

    T_shared = np.array([
        (T_scaled[1][idx] + T_scaled[0][idx]) / 2,  # T_e21 (zone 2 ↔ zone 1)
        (T_scaled[1][idx] + T_scaled[2][idx]) / 2,  # T_e23 (zone 2 ↔ zone 3)
        (T_scaled[2][idx] + T_scaled[0][idx]) / 2,  # T_e31 (zone 3 ↔ zone 1)
        (T_scaled[3][idx] + T_scaled[0][idx]) / 2,  # T_e41 (zone 4 ↔ zone 1)
    ], dtype=np.float32)

    return np.concatenate([T_in, T_e, T_shared])


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
