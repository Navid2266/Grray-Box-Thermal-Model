# Gray-Box Thermal System Modeling

**Gray-box modeling for building thermal simulation** — a hybrid methodology combining physics-based RC thermal networks with data-driven GRU parameter estimation.

*Sep 2023 – Dec 2024 · Manuscript in progress (co-authored with Assoc. Prof. H. Naderan Tahan, AUT)*

---

## Overview

Traditional white-box building models require detailed prior knowledge of construction materials and geometry. Purely black-box models lack physical interpretability. This project bridges both by:

1. **Parameterising** the building as a lumped **RC thermal network** — the physics remain explicit and interpretable.
2. **Estimating** the unknown R and C parameters in real-time using a **GRU neural network** trained on measured temperature data.
3. **Solving** the resulting ODE with a differentiable solver ([torchdiffeq](https://github.com/rtqichen/torchdiffeq)), so gradients flow end-to-end from the ODE solution back through the GRU.

This approach **reduces dependence on predefined white-box parameters** while preserving physical structure, and supports **transfer learning** for adaptation to new buildings with limited data.

---

## Thermal Network

The first floor is modelled as four coupled zones. Each zone has:
- An **indoor node** (T_in)
- An **envelope node** (T_e) representing the external wall layer
- **Shared-wall nodes** (T_e_NM) between adjacent zones

This yields a **12-state ODE** (`dT/dt = C⁻¹(AT + Bu)`) with **20 resistance** and **12 capacitance** parameters.

```
Zones:       T_in1 ── T_e1 ── T_ambient
              │                   ↑ T_aeq (solar)
             T_e21 (shared wall)
              │
             T_in2 ── T_e2 ── T_ambient
              ...
```

The outdoor temperature `T_a` is interpolated from measurements. Solar irradiance enters as an equivalent temperature offset `T_aeq = T_a + α·Q`.

---

## Model Architecture

```
Input: window of past zone temperatures
       (batch, seq_length, 1) per zone

GRU layer 1  →  Dropout  →  GRU layer 2  →  FC  →  Softplus
                                                         │
                                          ┌──────────────┘
                                  20 R values + 12 C values (all positive)
                                          │
                                   ThermalODEFunc
                                   (builds A, B, C matrices)
                                          │
                                   torchdiffeq.odeint (dopri5)
                                          │
                                   predicted T_in at next timestep
                                          │
                                      MSE loss  ←  measured T
```

---

## Project Structure

```
├── config.py          # All hyperparameters and file paths
├── train.py           # End-to-end training loop
├── validate.py        # Inference and result visualisation
├── src/
│   ├── dataset.py     # Data loading, global scaling, sequence creation
│   ├── model.py       # RCModel (GRU-based parameter estimator)
│   └── thermal_ode.py # ThermalODEFunc + simulate()
└── data/
    └── README.md      # Dataset format specification
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### 1 — Prepare data

Place `energydata_main.csv` and `validation_dataset.csv` in the `data/` folder.  
See [data/README.md](data/README.md) for the expected format.

### 2 — Train

```bash
python train.py
```

Checkpoints are saved to `best_model.pth` whenever training loss improves.  
All hyperparameters (epochs, hidden size, ODE tolerances, etc.) are in `config.py`.

### 3 — Validate

```bash
python validate.py
# or with explicit paths:
python validate.py --checkpoint best_model.pth --data data/validation_dataset.csv --output results.png
```

Produces a 2×2 subplot figure comparing predicted vs. measured temperatures for all four zones.

---

## Configuration

All tunable parameters live in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SEQ_LENGTH` | 2 | GRU input window (timesteps) |
| `HIDDEN_SIZE` | 128 | GRU hidden dimension |
| `NUM_R` / `NUM_C` | 20 / 12 | RC network size |
| `LEARNING_RATE` | 1e-4 | Adam learning rate |
| `NUM_EPOCHS` | 10 | Training epochs |
| `ODE_METHOD` | `dopri5` | torchdiffeq solver |
| `Q_IRRADIATION` | 100 | Solar irradiance [W/m²] |
