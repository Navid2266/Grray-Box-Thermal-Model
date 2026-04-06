# Dataset

Place your CSV files here. Two files are expected:

| File | Purpose |
|------|---------|
| `energydata_main.csv` | Training and evaluation data |
| `validation_dataset.csv` | Hold-out validation data |

## Expected format

Both files must contain these columns (column order does not matter):

| Column | Description |
|--------|-------------|
| `date`  | Timestamp (not used directly but must be present) |
| `T1`    | Zone 1 indoor temperature [°C] |
| `T2`    | Zone 2 indoor temperature [°C] |
| `T3`    | Zone 3 indoor temperature [°C] |
| `T4`    | Zone 4 indoor temperature [°C] |
| `T_out` | Outdoor temperature [°C] |

Measurements are assumed to be at **10-minute intervals**. Rows with missing values in any temperature column are dropped automatically.

## Building description

4-zone first floor (Belgian residential building, lat 50.5305°N, lon 3.6979°E).
Data collected at 10-minute resolution.
