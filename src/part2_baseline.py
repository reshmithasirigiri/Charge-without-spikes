
import pandas as pd
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "kit" / "data"
OUTPUT_DIR = BASE_DIR / "out"

HISTORY_PATH = DATA_DIR / "history.csv"
UPCOMING_PATH = DATA_DIR / "upcoming.csv"
CLEAN_PATH = OUTPUT_DIR / "part1_clean.csv"

# Read datasets
history = pd.read_csv(HISTORY_PATH)
upcoming = pd.read_csv(UPCOMING_PATH)
clean = pd.read_csv(CLEAN_PATH)

# Attach cleaned kWh readings to historical records
history = history.merge(
    clean,
    on="row_id",
    how="left",
    validate="one_to_one"
)

# Convert dates into datetime format
history["date"] = pd.to_datetime(history["date"])
upcoming["date"] = pd.to_datetime(upcoming["date"])

# Extract weekday
history["weekday"] = history["date"].dt.day_of_week
upcoming["weekday"] = upcoming["date"].dt.day_of_week

# Sort historical readings chronologically
history = history.sort_values("date")

# Group historical data by hub, weekday and hour
groups = {
    key: group
    for key, group in history.groupby(
        ["hub_id", "weekday", "hour"]
    )
}

# Calculate baseline predictions
baseline_values = []

for _, row in upcoming.iterrows():

    key = (
        row["hub_id"],
        row["weekday"],
        row["hour"]
    )

    group = groups.get(key)

    if group is None:
        baseline_values.append(float("nan"))
        continue

    # Consider only historical readings before prediction date
    valid_readings = group.loc[
        group["date"] < row["date"], "kwh"
    ].dropna()

    # Select the last four valid readings
    last_four = valid_readings.tail(4)

    # Require four valid historical readings
    if len(last_four) == 4:
        prediction = sum(last_four) / 4
    else:
        prediction = float("nan")

    baseline_values.append(prediction)

# Create output
output = pd.DataFrame({
    "row_id": upcoming["row_id"],
    "baseline_kwh": baseline_values
})

# Save result
OUTPUT_DIR.mkdir(exist_ok=True)

output.to_csv(
    OUTPUT_DIR / "part2_baseline.csv",
    index=False,
    float_format="%.2f",
    na_rep=""
)

print("Part 2 completed successfully!")
print(output.head(10))
print("\nTotal predictions:", len(output))
print("Missing predictions:", output["baseline_kwh"].isna().sum())
