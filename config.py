from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR        = Path("data")
TRAIN_CSV       = DATA_DIR / "energydata_main.csv"
VALIDATION_CSV  = DATA_DIR / "validation_dataset.csv"
CHECKPOINT_PATH = Path("best_model.pth")

# ── Preprocessing ─────────────────────────────────────────────────────────────
SEQ_LENGTH   = 2      # input sequence length (timesteps)
TRAIN_SPLIT  = 0.70
VAL_SPLIT    = 0.15   # remainder goes to test

# ── Model ─────────────────────────────────────────────────────────────────────
INPUT_SIZE   = 1      # single temperature feature per zone per timestep
HIDDEN_SIZE  = 128
NUM_R        = 20     # thermal resistances [K/W]
NUM_C        = 12     # thermal capacitances [J/K]

# ── Training ──────────────────────────────────────────────────────────────────
LEARNING_RATE = 1e-4
NUM_EPOCHS    = 10
BATCH_SIZE    = 1

# ── ODE solver ────────────────────────────────────────────────────────────────
ODE_METHOD = "dopri5"
ODE_RTOL   = 1e-5
ODE_ATOL   = 1e-7

# ── Building physics ──────────────────────────────────────────────────────────
TIMESTEP_SECONDS = 600   # 10-minute measurement interval → 600 s
Q_IRRADIATION    = 100   # solar irradiance [W/m²]
SOLAR_FACTOR     = 0.2   # fraction added to equivalent outdoor temperature
