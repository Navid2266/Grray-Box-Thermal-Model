"""Validation script: run a trained model on unseen data and plot results.

Loads the checkpoint produced by train.py, steps through the validation
dataset one timestep at a time, and saves a comparison figure.
"""

import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt

import config
from src.dataset import (load_and_preprocess, make_sequences,
                         build_initial_conditions)
from src.model import RCModel
from src.thermal_ode import simulate


def validate(checkpoint: str = str(config.CHECKPOINT_PATH),
             csv_path: str = str(config.VALIDATION_CSV),
             output_fig: str = "validation_results.png"):

    # ── Data ──────────────────────────────────────────────────────────────────
    scaled, global_min, global_max = load_and_preprocess(csv_path)
    X_zones, _, T_scaled, T_out_scaled = make_sequences(scaled, config.SEQ_LENGTH)

    X_all = np.concatenate(X_zones, axis=1)
    X_tensor = torch.tensor(X_all, dtype=torch.float32)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = RCModel(config.INPUT_SIZE, config.HIDDEN_SIZE, config.NUM_R, config.NUM_C)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    # ── Simulation ────────────────────────────────────────────────────────────
    simulated = []
    with torch.no_grad():
        for i in range(len(X_tensor)):
            inputs = X_tensor[i].unsqueeze(0)
            pred_R_C = model(inputs)
            R_values = pred_R_C[0, :config.NUM_R].tolist()
            C_values = pred_R_C[0, config.NUM_R:].tolist()

            start_idx  = config.SEQ_LENGTH + i - 1
            start_time = start_idx * config.TIMESTEP_SECONDS
            end_time   = start_time + config.TIMESTEP_SECONDS

            ic = build_initial_conditions(T_scaled, T_out_scaled, start_idx)
            pred_T = simulate(
                R_values, C_values, ic, T_out_scaled,
                start_time, end_time,
                config.Q_IRRADIATION, config.SOLAR_FACTOR,
                config.TIMESTEP_SECONDS, config.ODE_METHOD,
                config.ODE_RTOL, config.ODE_ATOL
            )
            simulated.append(pred_T.numpy())

    simulated = np.array(simulated)
    time_h    = np.arange(len(simulated)) * (config.TIMESTEP_SECONDS / 3600)

    # ── Plot ──────────────────────────────────────────────────────────────────
    zone_labels = ['Zone 1 (T1)', 'Zone 2 (T2)', 'Zone 3 (T3)', 'Zone 4 (T4)']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    for i, (ax, label) in enumerate(zip(axes.flat, zone_labels)):
        true = T_scaled[i][:len(simulated)]
        ax.plot(time_h, true,             label='Measured',  color='steelblue', lw=1.5)
        ax.plot(time_h, simulated[:, i],  label='Predicted', color='coral', ls='--', lw=1.5)
        ax.set_title(label)
        ax.set_ylabel('Temperature (normalised)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    for ax in axes[1]:
        ax.set_xlabel('Time (hours)')

    plt.suptitle('Gray-Box Thermal Model — Predicted vs. Measured', fontsize=13)
    plt.tight_layout()
    plt.savefig(output_fig, dpi=150)
    print(f"Figure saved → {output_fig}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(config.CHECKPOINT_PATH))
    parser.add_argument("--data",       default=str(config.VALIDATION_CSV))
    parser.add_argument("--output",     default="validation_results.png")
    args = parser.parse_args()
    validate(args.checkpoint, args.data, args.output)
