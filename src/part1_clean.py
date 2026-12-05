
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Clean historical meter readings")
    parser.add_argument("--data", type=Path, default=Path("kit/data"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()

    # Create output folder if it does not exist
    args.out.mkdir(parents=True, exist_ok=True)

    # Load historical data
    data_path = args.data / "history.csv"
    df = pd.read_csv(data_path, dtype={"reading": "string"})

    print("Dataset loaded successfully!")
    print(df.head())

    # Convert readings into numeric values
    df["reading"] = pd.to_numeric(
        df["reading"],
        errors="coerce"
    )

    # Convert Wh into kWh
    df.loc[df["reading_unit"] == "Wh", "reading"] /= 1000

    # Remove zero and negative readings
    df.loc[df["reading"] <= 0, "reading"] = float("nan")

    # Round to 2 decimal places
    df["kwh"] = df["reading"].round(2)

    # Keep only required columns
    output = df[["row_id", "kwh"]]

    # Save cleaned dataset
    output.to_csv(
        args.out / "part1_clean.csv",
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


if __name__ == "__main__":
    main()
