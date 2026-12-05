
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Generate same-hub weekday hourly baseline predictions"
    )
    parser.add_argument("--data", type=Path, default=Path("kit/data"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()

    # Define input and output paths
    history_path = args.data / "history.csv"
    upcoming_path = args.data / "upcoming.csv"
    clean_path = args.out / "part1_clean.csv"

    args.out.mkdir(parents=True, exist_ok=True)

    # Read datasets
    history = pd.read_csv(history_path)
    upcoming = pd.read_csv(upcoming_path)
    clean = pd.read_csv(clean_path)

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

    # Group history by hub, weekday and hour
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

        # Use only readings before the prediction date
        valid_readings = group.loc[
            group["date"] < row["date"], "kwh"
        ].dropna()

        # Select the last four valid readings
        last_four = valid_readings.tail(4)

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
    output.to_csv(
        args.out / "part2_baseline.csv",
        index=False,
        float_format="%.2f",
        na_rep=""
    )

    print("Part 2 completed successfully!")
    print(output.head(10))
    print("\nTotal predictions:", len(output))
    print("Missing predictions:", output["baseline_kwh"].isna().sum())


if __name__ == "__main__":
    main()
