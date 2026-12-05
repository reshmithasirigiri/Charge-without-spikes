import pandas as pd
from pathlib import Path
# project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "kit" / "data" / "history.csv"

OUTPUT_DIR = BASE_DIR / "out"
OUTPUT_DIR.mkdir(exist_ok=True)
# historical data
df = pd.read_csv(DATA_PATH, dtype={"reading": "string"})

print("Dataset loaded successfully!")
print(df.head())
# Convert reading column into numeric values
df["reading"] = pd.to_numeric(
    df["reading"],
    errors="coerce"
)

#Wh into kWh
df.loc[df["reading_unit"] == "Wh", "reading"] /= 1000

# Remove zero and negative
df.loc[df["reading"] <= 0, "reading"] = float("nan")
# Round
df["kwh"] = df["reading"].round(2)
# Keep only the required columns
output = df[["row_id", "kwh"]]
# Save cleaned dataset
output.to_csv(
    OUTPUT_DIR / "part1_clean.csv",
    index=False,
    float_format="%.2f",
    na_rep=""
)

print("Part 1 completed successfully!")
print(output.head(10))
print("\nValidation Results")

print("Total rows:", len(output))
print("Missing readings:", output["kwh"].isna().sum())
print("Valid readings:", output["kwh"].notna().sum())
print("Negative readings:", (output["kwh"] < 0).sum())