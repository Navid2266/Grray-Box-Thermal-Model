"""Training script for the Gray-Box Building Thermal Model.

Trains a GRU network (RCModel) to estimate per-step RC parameters,
which are fed into a physics-based ODE solver. Gradients flow
end-to-end through torchdiffeq back into the GRU.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from src.dataset import (load_and_preprocess, make_sequences,
                         split_and_combine, build_initial_conditions,
                         TimeSeriesDataset)
from src.model import RCModel
from src.thermal_ode import simulate


def train():
    # ── Data preparation ──────────────────────────────────────────────────────
    scaled, global_min, global_max = load_and_preprocess(config.TRAIN_CSV)
    X_zones, y_zones, T_scaled, T_out_scaled = make_sequences(scaled, config.SEQ_LENGTH)
    splits = split_and_combine(X_zones, y_zones, config.TRAIN_SPLIT, config.VAL_SPLIT)

    train_loader = DataLoader(
        TimeSeriesDataset(*splits['train']),
        batch_size=config.BATCH_SIZE, shuffle=False
    )

    data_min = torch.tensor(global_min, dtype=torch.float32)
    data_max = torch.tensor(global_max, dtype=torch.float32)

    # ── Model, optimiser, loss ────────────────────────────────────────────────
    model     = RCModel(config.INPUT_SIZE, config.HIDDEN_SIZE, config.NUM_R, config.NUM_C)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.MSELoss()

    best_loss = float('inf')

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        total_loss   = 0.0
        stored_start = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            predicted_R_C = model(inputs)

            if batch_idx >= 1:
                stored_start += config.SEQ_LENGTH

            for i in range(predicted_R_C.shape[0]):
                R_values = predicted_R_C[i, :config.NUM_R]
                C_values = predicted_R_C[i, config.NUM_R:]

                # Determine which timestep this prediction corresponds to
                if stored_start == 0 or i >= 1:
                    start_idx  = config.SEQ_LENGTH + i - 1
                    start_time = start_idx * config.TIMESTEP_SECONDS
                else:
                    start_idx  = stored_start + i - 1
                    start_time = start_idx * config.TIMESTEP_SECONDS
                end_time     = start_time + config.TIMESTEP_SECONDS
                stored_start = start_idx

                ic = build_initial_conditions(T_scaled, T_out_scaled, start_idx)
                pred_T = simulate(
                    R_values, C_values, ic, T_out_scaled,
                    start_time, end_time,
                    config.Q_IRRADIATION, config.SOLAR_FACTOR,
                    config.TIMESTEP_SECONDS, config.ODE_METHOD,
                    config.ODE_RTOL, config.ODE_ATOL
                ).unsqueeze(0)  # (1, 4)

                # Normalise prediction to match scaled targets
                pred_T_scaled = (pred_T - data_min) / (data_max - data_min)
                target = targets[0].unsqueeze(0)  # (1, 4)

                loss = criterion(pred_T_scaled, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{config.NUM_EPOCHS}]  Loss: {total_loss:.6f}")

        if total_loss < best_loss:
            best_loss = total_loss
            torch.save(model.state_dict(), config.CHECKPOINT_PATH)
            print(f"  -> Checkpoint saved (loss={best_loss:.6f})")


if __name__ == "__main__":
    train()
