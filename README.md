# Charge Without Spikes

## Project Overview

This project develops a demand forecasting and battery dispatch pipeline for electric vehicle charging hubs.

The pipeline processes historical meter readings, generates baseline and probabilistic demand forecasts, and optimizes battery charging and discharging decisions to reduce forecast daily peak grid demand.

## Project Structure

```text
ML2_Charge_Without_Spikes/
│
├── src/
│   ├── part1_clean.py
│   ├── part2_baseline.py
│   ├── part3_forecast.py
│   ├── part4_battery.py
│   ├── validate_part3.py
│   └── validate_part4.py
│
├── data/                   # Local input data (not committed)
├── out/                    # Generated CSV outputs
├── Makefile
├── README.md
├── NOTES.md
├── AI_USAGE.md
└── .gitignore
```

## Pipeline Architecture

```mermaid
flowchart TD
    A[Historical Meter Data] --> B[Part 1: Data Cleaning]
    B --> C[Clean Historical Readings]
    C --> D[Part 2: Rolling Baseline]
    C --> E[Part 3: Probabilistic Forecast]
    D --> E
    F[Upcoming Features] --> D
    F --> E
    E --> G[P50 and P90 Forecasts]
    H[Battery Specifications] --> I[Part 4: Battery Optimization]
    G --> I
    I --> J[Battery Dispatch Decisions]
    C --> K[part1_clean.csv]
    D --> L[part2_baseline.csv]
    G --> M[part3_forecast.csv]
    J --> N[part4_battery.csv]
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- GNU Make

## Pipeline Components

### Part 1 — Data Cleaning

- Reads historical meter readings.
- Converts Wh readings into kWh.
- Handles missing, non-numeric, zero and negative readings.
- Saves cleaned readings with two decimal places.

Output: `out/part1_clean.csv`

### Part 2 — Baseline Forecast

- Groups historical readings by hub, weekday and hour.
- Uses the latest four valid historical readings for the matching group.
- Calculates their average to generate a baseline prediction.

Output: `out/part2_baseline.csv`

### Part 3 — Probabilistic Demand Forecast

- Uses the rolling baseline as the P50 forecast.
- Trains a Gradient Boosting quantile regression model for P90.
- Uses hub, time and available upcoming features such as temperature, holidays and fleet events.
- Ensures P90 is not below P50.

Output: `out/part3_forecast.csv`

### Part 4 — Battery Optimization

- Uses linear programming with SciPy's HiGHS solver.
- Optimizes battery dispatch for each hub and day.
- Minimizes the forecast daily peak grid demand.
- Enforces battery power, capacity, energy balance and non-negative grid draw constraints.
- Starts and ends each daily optimization with an empty battery.

Output: `out/part4_battery.csv`

## Setup

Create and activate a Python virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn scipy
```

GNU Make must also be installed and available in the terminal.

## Run the Complete Pipeline

Place the input CSV files in the `data/` directory.

Run all four pipeline stages using one command:

```bash
make run DATA=./data OUT=./out
```

The pipeline generates all four output CSV files in the `out/` directory.

## Output Files

| File | Description |
|---|---|
| `part1_clean.csv` | Cleaned historical readings |
| `part2_baseline.csv` | Baseline demand predictions |
| `part3_forecast.csv` | P50 and P90 demand forecasts |
| `part4_battery.csv` | Battery dispatch decisions |

## Reproducibility

Each pipeline component can also be executed independently using its Python script. The complete workflow is orchestrated through the root-level Makefile.

The project uses command-line arguments to specify input and output directories, allowing the pipeline to run on different datasets with the same expected structure.